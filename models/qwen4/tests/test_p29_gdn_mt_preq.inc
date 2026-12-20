// models/qwen4/tests/test_p29_gdn_mt_preq.inc -- Phase 29: [P29] the multi-token GDN step (launch_gdn_fused_mt_step /
// launch_gdn_ab_mt_step_p18) with the fused o_proj quantizer (Q4GdnPreqOut epilogue, MAGNETO_Q4_GDN_MT_PREQ_P29).
//
// NOT a standalone TU. Wiring (the coordinator applies it; this file is never compiled on its own):
//   models/qwen4/tests/test_qwen4_kernels_gpu.cpp
//     #include "test_p29_gdn_mt_preq.inc"      // INSIDE the anonymous namespace, after the last test_p2*.inc include. Like
//                                             // test_p28_hs_gdn.inc it closes / reopens that namespace around its own include
//                                             // ("../kernels/qwen4_gdn.hpp", #pragma once: harmless if P28's include came first).
//     CHECK(qwen4_p29_gdn_mt_preq_gpu_test()); // in main(), last (after CHECK(qwen4_p28_hs_gdn_gpu_test())); counts its own CHECKs
//   Optionally, with the other pre-phase pins at the top of main(): set_qwen4_gdn_mt_preq_p29_override_for_test(0) (only the new
//   Q4GdnPreqOut mt overloads are affected by P29, so no older suite depends on it) -- this file pins every knob it needs itself.
// Harness used: CHECK, CHECK_OK, g_failures, gpu, sync, dalloc, dup, dl, upload_bytes, Rng (u64 / uni / gauss), rand_bf16, uni_bf16,
// BatchDev / make_batch, iota_i, check_bits, launch_gated_rmsnorm_had_quant_w14, gdn_conv_workspace_bytes, HipGraphExec. Every
// override this file touches is restored to -1 (also on a failing CHECK: RAII guard).
//
// (1) Knob: override -1 == MAGNETO_Q4_GDN_MT_PREQ_P29 env / default (on unless exactly "0"), 0 -> off, 1 -> on.
// (2) Property sweep, (nk, nv) in {(8, 16) TP=2 hpw 2, (16, 16) ratio 1 (waves 8-15 skip Phase C and only join the epilogue),
//     (16, 32) TP=1 hpw 4}, T in {2, 4, 8, 12, 16} (one sequence; head_dim 128, conv records + S records cold / out-of-place /
//     in-place + dummy -1 rows, rotating with T), W12 on (kMaxT 4 / 8 / 16) and W12 off (kMaxT 16 with T = 2 / 12), BOTH launchers:
//     * reference = P29 off, plain call + launch_gated_rmsnorm_had_quant_w14;
//     * P29 fused (preq + ticket; P29 counter +1), P29 on without ticket (plain kernel + w14), P29 off + preq (plain + w14),
//       P29 on plain signature + explicit w14, and (non-ab) the separate conv_only + recurrent_from_conv launches + preq
//       (MAGNETO_Q4_GDN_FUSE_CONV_MT off): o, conv records, S records and the WHOLE 0xA5-poisoned dense workspace (1 KiB `done`
//       header, a_scale, a_i8, tail guard) BITWISE == the reference; P29 counter +1 exactly on the fused variant, P18 counter +1
//       on every ab launch; the shared ticket buffer is all 0 after EVERY launch (self-reset; never cleared by the test).
// (3) Fallback contract (never silently skipped): T == 1 and B == 2 (2 x 4 tokens) with preq + ticket and P29 on -> plain kernel +
//     w14, counter +0, bitwise == reference.
// (4) Poisoned ticket words (0xFFFFFFFF, nk, nk + 5 on the rows < T) are sanitized in-kernel: bitwise == reference, ticket 0 after.
// (5) Back-to-back: fused launches with T = 16, 2, 12, 4, 8, 16, 2 (both launchers alternating) enqueued with NO host sync in between
//     on the same ticket buffer -> every step bitwise == its own reference, ticket 0 at the end.
// (6) HipGraph: the fused T = 8 launch captured once (counter +1 at capture only) and replayed 3x -> each replay bitwise == reference
//     and the ticket 0 after each replay.

} // namespace
#include "../kernels/qwen4_gdn.hpp"
namespace {
namespace p29t {

namespace mq = ::magneto::qwen4;

struct OverrideGuard {
    ~OverrideGuard() {
        mq::set_qwen4_gdn_mt_preq_p29_override_for_test(-1);
        mq::gdn_set_ab_mt_p18_override_for_test(-1);
        mq::gdn_set_fuse_conv_mt_override_for_test(-1);
        mq::gdn_set_step_w12_override_for_test(-1);
    }
};

// FP16 RNE encoder for test data (|v| within the normal range).
[[maybe_unused]] inline uint16_t f2h_rne(float v) {
    uint32_t u;
    std::memcpy(&u, &v, 4);
    const uint32_t s = (u >> 16) & 0x8000u;
    const int32_t  e = static_cast<int32_t>((u >> 23) & 0xFFu) - 127 + 15;
    if (e <= 0) return static_cast<uint16_t>(s);
    if (e >= 31) return static_cast<uint16_t>(s | 0x7BFFu);
    const uint32_t m   = (u & 0x7FFFFFu) >> 13;
    const uint32_t rem = u & 0x1FFFu;
    uint32_t       h   = (static_cast<uint32_t>(e) << 10) | m;
    if (rem > 0x1000u || (rem == 0x1000u && (m & 1u) != 0u)) ++h;
    return static_cast<uint16_t>(s | h);
}

// Random-sign FP16 magnitudes in [lo, hi] (o_proj suh).
[[maybe_unused]] inline std::vector<uint16_t> rand_scales(Rng& r, size_t n, double lo, double hi) {
    std::vector<uint16_t> v(n);
    for (auto& x : v) {
        const double mag = lo + (hi - lo) * r.uni();
        x                = f2h_rne(static_cast<float>((r.u64() & 1u) ? mag : -mag));
    }
    return v;
}

constexpr uint32_t kTicketWords = 64u;  // the qwen4_graph.cpp P28 ticket buffer holds max(max_tokens, 64) words

// ---- Q4GdnPreqOut rig for T rows of nv heads (dense_ws = 1 KiB done | a_scale [T] | a_i8 [T, nv * 128] | 512 B guard) ----
struct PreqRig {
    uint32_t     T = 0u, nv = 0u, K = 0u;
    uint64_t     a_scale_off = 0u, a_i8_off = 0u, ws_bytes = 0u;
    DeviceBuffer z, w, suh;

    void build(Rng& r, uint32_t T_, uint32_t nv_) {
        T           = T_;
        nv          = nv_;
        K           = nv * 128u;
        a_scale_off = 1024u;
        a_i8_off    = 1024u + ((uint64_t(T) * 4u + 255u) & ~255ULL);
        ws_bytes    = a_i8_off + uint64_t(T) * K + 512u;
        z           = dup(rand_bf16(r, size_t(T) * K, 1.0));
        w           = dup(uni_bf16(r, 128u, 0.5, 1.5));
        suh         = dup(rand_scales(r, K, 0.5, 1.5));
    }
    mq::Q4GdnPreqOut desc(const DeviceView& ws, const DeviceView& ticket) const {
        mq::Q4GdnPreqOut p{};
        p.z           = z.view();
        p.norm_w      = w.view();
        p.suh_f16     = suh.view();
        p.dense_ws    = ws;
        p.a_i8_off    = a_i8_off;
        p.a_scale_off = a_scale_off;
        p.done_off    = 0u;
        p.done_bytes  = 1024u;
        p.eps         = 1e-6f;
        p.ticket      = ticket;  // invalid view -> no ticket
        return p;
    }
};

// ---- one GDN step case: dims, batch, inputs, initial records ----
struct CaseData {
    GdnDims              d{};
    uint32_t             T = 0u, nk = 0u, nv = 0u;
    size_t               C = 0u, HD = 0u, num_recs = 0u, conv_elems = 0u, gdn_elems = 0u, o_elems = 0u;
    uint64_t             conv_stride = 0u, gdn_stride = 0u;
    std::vector<uint16_t> init_conv;
    std::vector<float>    init_gdn;
    DeviceBuffer          cw, Alog, dtb, qkv, ar, br, xab, wa, wb, cws;
    BatchDev              bd;
    PreqRig               pr;
};

[[maybe_unused]] inline void build_case(CaseData& c, Rng& r, uint32_t nk, uint32_t nv, const std::vector<int32_t>& cu,
                                        const std::vector<int32_t>& sin, const std::vector<int32_t>& sout) {
    c.d             = GdnDims{};
    c.d.num_k_heads = nk;
    c.d.num_v_heads = nv;
    c.nk            = nk;
    c.nv            = nv;
    c.T             = static_cast<uint32_t>(cu.back());
    c.C             = c.d.conv_channels();
    c.HD            = c.d.head_dim;
    int32_t maxrec  = 0;
    for (const int32_t v : sin) maxrec = std::max(maxrec, v);
    for (const int32_t v : sout) maxrec = std::max(maxrec, v);
    c.num_recs    = size_t(maxrec) + 1u;
    c.conv_stride = uint64_t(kQ4GdnConvHistory) * c.C * 2u;
    c.gdn_stride  = uint64_t(nv) * c.HD * c.HD * 4u;
    c.conv_elems  = c.num_recs * kQ4GdnConvHistory * c.C;
    c.gdn_elems   = c.num_recs * nv * c.HD * c.HD;
    c.o_elems     = size_t(c.T) * nv * c.HD;

    c.cw   = dup(uni_bf16(r, c.C * 4u, -0.5, 0.5));
    c.Alog = dup(uni_bf16(r, nv, -1.0, 1.0));
    c.dtb  = dup(uni_bf16(r, nv, -1.0, 1.0));
    c.qkv  = dup(rand_bf16(r, size_t(c.T) * c.C, 0.8));
    c.ar   = dup(rand_bf16(r, size_t(c.T) * nv, 1.2));
    c.br   = dup(rand_bf16(r, size_t(c.T) * nv, 1.2));
    c.xab  = dup(rand_bf16(r, size_t(c.T) * 2048u, 1.0));
    c.wa   = dup(rand_bf16(r, size_t(nv) * 2048u, 0.02));
    c.wb   = dup(rand_bf16(r, size_t(nv) * 2048u, 0.02));
    c.cws  = dalloc(gdn_conv_workspace_bytes(c.T, c.d));
    c.init_conv = rand_bf16(r, c.conv_elems, 0.5);
    c.init_gdn.assign(c.gdn_elems, 0.0f);
    for (auto& v : c.init_gdn) v = static_cast<float>(r.gauss() * 0.2);

    std::vector<int32_t> pos(c.T), slot(c.T);
    for (size_t s = 0; s + 1u < cu.size(); ++s) {
        for (int32_t t = cu[s]; t < cu[s + 1u]; ++t) {
            pos[size_t(t)]  = t - cu[s];
            slot[size_t(t)] = int32_t(s);
        }
    }
    c.bd = make_batch(cu, sin, sout, pos, slot);
    c.pr.build(r, c.T, nv);
}

// One sequence of T tokens. mode 0: cold (rin = -1), every token writes record t; mode 1: out-of-place (rin = 0), only the last
// token writes record 1; mode 2: in-place (rin = 0), every 4th token writes record 1 + t / 4, the last token writes record 0 (= rin),
// the others are dummy rows (-1).
[[maybe_unused]] inline void build_one_seq(CaseData& c, Rng& r, uint32_t nk, uint32_t nv, uint32_t T, int mode) {
    std::vector<int32_t> sout(T, -1);
    int32_t              rin = 0;
    if (mode == 0) {
        rin = -1;
        for (uint32_t t = 0; t < T; ++t) sout[t] = int32_t(t);
    } else if (mode == 1) {
        sout[T - 1u] = 1;
    } else {
        for (uint32_t t = 0; t + 1u < T; ++t) {
            if ((t & 3u) == 0u) sout[t] = int32_t(1u + t / 4u);
        }
        sout[T - 1u] = 0;
    }
    build_case(c, r, nk, nv, {0, int32_t(T)}, {rin}, sout);
}

struct RunBufs {
    DeviceBuffer conv, gdn, o, ws;
};

struct Res {
    std::vector<uint16_t> o, conv;
    std::vector<uint32_t> st;
    std::vector<uint8_t>  ws;
};

[[maybe_unused]] inline void prep_run(const CaseData& c, RunBufs& b) {
    b.conv = dup(c.init_conv);
    b.gdn  = dup(c.init_gdn);
    b.o    = dalloc(c.o_elems * 2u);
    b.ws   = dalloc(c.pr.ws_bytes, false);
    CHECK_OK(gpu.st->memset_async(b.ws.view(), 0xA5, c.pr.ws_bytes));
}

[[maybe_unused]] inline Res collect(const CaseData& c, const RunBufs& b) {
    Res res;
    res.o    = dl<uint16_t>(b.o.view(), c.o_elems);
    res.conv = dl<uint16_t>(b.conv.view(), c.conv_elems);
    res.st   = dl<uint32_t>(b.gdn.view(), c.gdn_elems);
    res.ws   = dl<uint8_t>(b.ws.view(), c.pr.ws_bytes);
    return res;
}

// Variants. kRef: P29 off, plain + w14. kFused: P29 on, preq + ticket. kNoTicket: P29 on, preq without ticket. kOffPreq: P29 off,
// preq + ticket. kPlain: P29 on, plain + explicit w14. kSepPreq (non-ab): FUSE_CONV_MT off (conv_only + recurrent_from_conv) + preq.
enum Variant : int { kRef = 0, kFused = 1, kNoTicket = 2, kOffPreq = 3, kPlain = 4, kSepPreq = 5 };

[[maybe_unused]] inline const char* variant_name(int v) {
    switch (v) {
    case kRef: return "ref";
    case kFused: return "p29-fused";
    case kNoTicket: return "p29-noticket";
    case kOffPreq: return "p29-off+preq";
    case kPlain: return "p29-plain+w14";
    default: return "sep-launches+preq";
    }
}

// Enqueue one variant (no sync). The P29 / FUSE_CONV_MT overrides are read on the host at enqueue time.
[[maybe_unused]] inline void enqueue(const CaseData& c, RunBufs& b, const DeviceBuffer& ticket, bool ab, int variant) {
    mq::set_qwen4_gdn_mt_preq_p29_override_for_test((variant == kRef || variant == kOffPreq) ? 0 : 1);
    mq::gdn_set_fuse_conv_mt_override_for_test(variant == kSepPreq ? 0 : 1);
    const bool          with_preq = variant == kFused || variant == kNoTicket || variant == kOffPreq || variant == kSepPreq;
    const bool          with_tk   = variant == kFused || variant == kOffPreq || variant == kSepPreq;
    const DeviceView    tkv       = with_tk ? ticket.view(0, uint64_t(c.T) * 4u) : DeviceView{};
    const auto          pq        = c.pr.desc(b.ws.view(), tkv);
    const SlotStateView cs{b.conv.view(), c.conv_stride}, gs{b.gdn.view(), c.gdn_stride};
    if (ab) {
        if (with_preq) {
            CHECK_OK(mq::launch_gdn_ab_mt_step_p18(*gpu.st, c.bd.b, c.d, c.xab.view(), c.wa.view(), c.wb.view(), 2048u, c.qkv.view(),
                                                   c.cw.view(), c.Alog.view(), c.dtb.view(), cs, gs, b.o.view(), pq));
        } else {
            CHECK_OK(mq::launch_gdn_ab_mt_step_p18(*gpu.st, c.bd.b, c.d, c.xab.view(), c.wa.view(), c.wb.view(), 2048u, c.qkv.view(),
                                                   c.cw.view(), c.Alog.view(), c.dtb.view(), cs, gs, b.o.view()));
        }
    } else if (with_preq) {
        CHECK_OK(mq::launch_gdn_fused_mt_step(*gpu.st, c.bd.b, c.d, c.qkv.view(), c.ar.view(), c.br.view(), c.cw.view(),
                                              c.Alog.view(), c.dtb.view(), cs, gs, b.o.view(), c.cws.view(), pq));
    } else {
        CHECK_OK(mq::launch_gdn_fused_mt_step(*gpu.st, c.bd.b, c.d, c.qkv.view(), c.ar.view(), c.br.view(), c.cw.view(),
                                              c.Alog.view(), c.dtb.view(), cs, gs, b.o.view(), c.cws.view()));
    }
    if (!with_preq) {
        CHECK_OK(launch_gated_rmsnorm_had_quant_w14(*gpu.st, b.o.view(), c.pr.z.view(), c.pr.w.view(), c.pr.suh.view(), b.ws.view(),
                                                    c.T, c.nv, 1e-6f, c.pr.a_i8_off, c.pr.a_scale_off, 0u, 1024u));
    }
}

[[maybe_unused]] inline bool ticket_zero(const DeviceBuffer& ticket) {
    const auto w  = dl<uint32_t>(ticket.view(), kTicketWords);
    bool       ok = true;
    for (const uint32_t v : w) ok = ok && v == 0u;
    return ok;
}

[[maybe_unused]] inline void compare_res(const std::string& tag, const CaseData& c, const Res& got, const Res& ref) {
    check_bits((tag + " o").c_str(), got.o.data(), ref.o.data(), c.o_elems * 2u);
    check_bits((tag + " conv").c_str(), got.conv.data(), ref.conv.data(), c.conv_elems * 2u);
    check_bits((tag + " state").c_str(), got.st.data(), ref.st.data(), c.gdn_elems * 4u);
    check_bits((tag + " dense_ws(done|a_scale|a_i8|guard)").c_str(), got.ws.data(), ref.ws.data(), c.pr.ws_bytes);
}

// Run one variant eagerly and check its launch counters + the ticket self-reset.
[[maybe_unused]] inline Res run_variant(const CaseData& c, const DeviceBuffer& ticket, bool ab, int variant, bool expect_fused) {
    RunBufs b;
    prep_run(c, b);
    const uint64_t f0 = mq::qwen4_gdn_mt_preq_p29_launches_for_test();
    const uint64_t a0 = mq::q4_gdn_ab_mt_p18_launches_for_test();
    enqueue(c, b, ticket, ab, variant);
    sync();
    const uint64_t df = mq::qwen4_gdn_mt_preq_p29_launches_for_test() - f0;
    const uint64_t da = mq::q4_gdn_ab_mt_p18_launches_for_test() - a0;
    CHECK(df == ((variant == kFused && expect_fused) ? 1u : 0u));
    CHECK(da == (ab ? 1u : 0u));
    CHECK(ticket_zero(ticket));
    return collect(c, b);
}

[[maybe_unused]] inline std::string case_tag(const CaseData& c, bool ab, const char* extra) {
    return std::string(ab ? "ab_mt" : "mt") + " nk=" + std::to_string(c.nk) + " nv=" + std::to_string(c.nv) +
           " T=" + std::to_string(c.T) + " B=" + std::to_string(c.bd.b.num_seqs) + " " + extra;
}

// Every variant of both launchers vs the P29-off reference.
[[maybe_unused]] inline void sweep_case(const CaseData& c, const DeviceBuffer& ticket, bool expect_fused, const char* extra) {
    for (const bool ab : {false, true}) {
        const Res ref = run_variant(c, ticket, ab, kRef, expect_fused);
        for (const int v : {int(kFused), int(kNoTicket), int(kOffPreq), int(kPlain), int(kSepPreq)}) {
            if (ab && v == kSepPreq) continue;  // the ab launcher has no separate-launch path
            const Res got = run_variant(c, ticket, ab, v, expect_fused);
            compare_res(case_tag(c, ab, extra) + " " + variant_name(v), c, got, ref);
        }
    }
}

// ================================================================================================================================
// (1) knob
// ================================================================================================================================
inline void test_knob() {
    std::printf("[p29-1] MAGNETO_Q4_GDN_MT_PREQ_P29 knob / override\n");
    const char* e        = std::getenv("MAGNETO_Q4_GDN_MT_PREQ_P29");
    const bool  env_on   = (e != nullptr && e[0] != '\0' && std::string(e) != "0");
    mq::set_qwen4_gdn_mt_preq_p29_override_for_test(-1);
    CHECK(mq::qwen4_gdn_mt_preq_p29_enabled() == env_on);
    mq::set_qwen4_gdn_mt_preq_p29_override_for_test(0);
    CHECK(!mq::qwen4_gdn_mt_preq_p29_enabled());
    mq::set_qwen4_gdn_mt_preq_p29_override_for_test(1);
    CHECK(mq::qwen4_gdn_mt_preq_p29_enabled());
    mq::set_qwen4_gdn_mt_preq_p29_override_for_test(7);
    CHECK(mq::qwen4_gdn_mt_preq_p29_enabled());
    mq::set_qwen4_gdn_mt_preq_p29_override_for_test(-1);
    CHECK(mq::qwen4_gdn_mt_preq_p29_enabled() == env_on);
}

// ================================================================================================================================
// (2) property sweep + (3) fallbacks + (4) poisoned tickets
// ================================================================================================================================
inline void test_sweep(const DeviceBuffer& ticket) {
    std::printf("[p29-2] GDN mt step + fused gated RMSNorm/WHT-128/INT8 (Q4GdnPreqOut), T = 2..16, nv in {16, 32}, W12 on/off\n");
    Rng r(0x29A1ULL);
    struct Dims {
        uint32_t nk, nv;
    };
    const uint32_t Ts[]    = {2u, 4u, 8u, 12u, 16u};
    const int      modes[] = {0, 2, 1, 2, 0};  // per T: cold / in-place + dummies / out-of-place
    for (const int w12 : {1, 0}) {
        mq::gdn_set_step_w12_override_for_test(w12);
        for (const Dims dd : {Dims{8u, 16u}, Dims{16u, 16u}, Dims{16u, 32u}}) {
            for (size_t i = 0; i < 5u; ++i) {
                const uint32_t T = Ts[i];
                if (w12 == 0 && T != 2u && T != 12u) continue;  // W12 off: kMaxT = 16 with a short / a mid-size T
                CaseData c;
                build_one_seq(c, r, dd.nk, dd.nv, T, modes[i]);
                const std::string extra = std::string("m=") + std::to_string(modes[i]) + " w12=" + std::to_string(w12);
                sweep_case(c, ticket, true, extra.c_str());
            }
        }
    }
    mq::gdn_set_step_w12_override_for_test(1);

    std::printf("[p29-3] fallbacks with a valid Q4GdnPreqOut: T == 1, B == 2 -> plain kernel + w14 (never skipped)\n");
    for (const Dims dd : {Dims{8u, 16u}, Dims{16u, 32u}}) {
        {
            CaseData c;
            build_one_seq(c, r, dd.nk, dd.nv, 1u, 1);
            sweep_case(c, ticket, false, "T=1");
        }
        {
            CaseData c;
            build_case(c, r, dd.nk, dd.nv, {0, 4, 8}, {0, 1}, {-1, -1, -1, 2, -1, -1, -1, 3});
            sweep_case(c, ticket, false, "B=2");
        }
    }

    std::printf("[p29-4] poisoned ticket words (>= nk) are sanitized in-kernel\n");
    for (const Dims dd : {Dims{8u, 16u}, Dims{16u, 16u}, Dims{16u, 32u}}) {
        CaseData c;
        build_one_seq(c, r, dd.nk, dd.nv, 16u, 1);
        for (const bool ab : {false, true}) {
            const Res            ref = run_variant(c, ticket, ab, kRef, true);
            std::vector<uint32_t> poison(kTicketWords, 0u);
            for (uint32_t t = 0; t < c.T; ++t) poison[t] = (t % 3u == 0u) ? 0xFFFFFFFFu : (t % 3u == 1u) ? dd.nk : dd.nk + 5u;
            upload_bytes(ticket.view(), poison.data(), uint64_t(kTicketWords) * 4u);
            const Res got = run_variant(c, ticket, ab, kFused, true);  // run_variant() CHECKs the ticket is all 0 afterwards
            compare_res(case_tag(c, ab, "poisoned ticket") + " p29-fused", c, got, ref);
        }
    }
}

// ================================================================================================================================
// (5) back-to-back fused launches on one ticket buffer, no host sync in between
// ================================================================================================================================
inline void test_back_to_back(const DeviceBuffer& ticket) {
    std::printf("[p29-5] back-to-back fused launches (T = 16, 2, 12, 4, 8, 16, 2), one ticket buffer, no sync in between\n");
    Rng r(0x29B2ULL);
    struct Step {
        CaseData c;
        RunBufs  b;
        Res      ref;
        bool     ab = false;
    };
    const uint32_t Ts[] = {16u, 2u, 12u, 4u, 8u, 16u, 2u};
    for (const uint32_t nv : {16u, 32u}) {
        const uint32_t                     nk = nv == 16u ? 8u : 16u;
        std::vector<std::unique_ptr<Step>> steps;
        for (size_t i = 0; i < 7u; ++i) {
            auto s = std::make_unique<Step>();
            build_one_seq(s->c, r, nk, nv, Ts[i], (i % 2u == 0u) ? 1 : 0);
            s->ab  = (i % 2u) != 0u;
            s->ref = run_variant(s->c, ticket, s->ab, kRef, true);
            prep_run(s->c, s->b);
            steps.push_back(std::move(s));
        }
        sync();
        const uint64_t f0 = mq::qwen4_gdn_mt_preq_p29_launches_for_test();
        for (auto& s : steps) enqueue(s->c, s->b, ticket, s->ab, kFused);
        sync();
        CHECK(mq::qwen4_gdn_mt_preq_p29_launches_for_test() - f0 == uint64_t(steps.size()));
        CHECK(ticket_zero(ticket));
        for (size_t i = 0; i < steps.size(); ++i) {
            const Res got = collect(steps[i]->c, steps[i]->b);
            compare_res(case_tag(steps[i]->c, steps[i]->ab, "back-to-back") + " step " + std::to_string(i), steps[i]->c, got,
                    steps[i]->ref);
        }
    }
}

// ================================================================================================================================
// (6) HipGraph capture / replay of the fused launch
// ================================================================================================================================
inline void test_graph(const DeviceBuffer& ticket) {
    std::printf("[p29-6] HipGraph: fused mt step + preq captured once, replayed 3x (ticket self-reset per replay)\n");
    Rng r(0x29C3ULL);
    for (const bool ab : {false, true}) {
        CaseData c;
        build_one_seq(c, r, 16u, 32u, 8u, 1);  // out-of-place: every replay reads rin = 0 and rewrites record 1
        const Res ref = run_variant(c, ticket, ab, kRef, true);
        RunBufs   b;
        prep_run(c, b);
        sync();
        const uint64_t                f0 = mq::qwen4_gdn_mt_preq_p29_launches_for_test();
        std::unique_ptr<HipGraphExec> exec;
        CHECK_OK(gpu.st->begin_capture());
        enqueue(c, b, ticket, ab, kFused);
        CHECK_OK(gpu.st->end_capture(&exec));
        CHECK(exec != nullptr);
        CHECK(mq::qwen4_gdn_mt_preq_p29_launches_for_test() - f0 == 1u);
        if (!exec) continue;
        for (int rep = 0; rep < 3; ++rep) {
            CHECK_OK(gpu.st->memset_async(b.ws.view(), 0xA5, c.pr.ws_bytes));
            CHECK_OK(gpu.st->memset_async(b.o.view(), 0x00, c.o_elems * 2u));
            CHECK_OK(gpu.st->launch_graph(*exec));
            sync();
            CHECK(ticket_zero(ticket));
            compare_res(case_tag(c, ab, "graph") + " replay " + std::to_string(rep), c, collect(c, b), ref);
        }
        CHECK(mq::qwen4_gdn_mt_preq_p29_launches_for_test() - f0 == 1u);  // replays never touch the host counter
    }
}

} // namespace p29t

[[maybe_unused]] bool qwen4_p29_gdn_mt_preq_gpu_test() {
    const int           f0 = g_failures;
    p29t::OverrideGuard guard;
    ::magneto::qwen4::gdn_set_ab_mt_p18_override_for_test(1);  // the ab launcher needs the P18 knob
    ::magneto::qwen4::gdn_set_fuse_conv_mt_override_for_test(1);
    ::magneto::qwen4::gdn_set_step_w12_override_for_test(1);
    const DeviceBuffer ticket = dalloc(uint64_t(p29t::kTicketWords) * 4u);  // zero-filled ONCE, never cleared again
    p29t::test_knob();
    p29t::test_sweep(ticket);
    p29t::test_back_to_back(ticket);
    p29t::test_graph(ticket);
    return g_failures == f0;
}
