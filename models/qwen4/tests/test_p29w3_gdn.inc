// models/qwen4/tests/test_p29w3_gdn.inc -- Phase 29 Wave 3: [P29W3] k_q4_gdn_ab_mt_step_p29w3, the 4 x 128-thread split of the fused
// a / b + conv + qk-norm + recurrent multi-token GDN step (launch_gdn_ab_mt_step_p18, MAGNETO_Q4_GDN_MT_P29W3).
//
// NOT a standalone TU. Wiring (the coordinator applies it; this file is never compiled on its own):
//   models/qwen4/tests/test_qwen4_kernels_gpu.cpp
//     #include "test_p29w3_gdn.inc"        // INSIDE the anonymous namespace, after the last test_p29*.inc include. Like
//                                         // test_p29_gdn_mt_preq.inc it closes / reopens that namespace around its own include
//                                         // ("../kernels/qwen4_gdn.hpp", #pragma once: harmless if an earlier include came first).
//     CHECK(qwen4_p29w3_gdn_gpu_test());   // in main(), last; also counts its own CHECKs
// Harness used: CHECK, CHECK_OK, g_failures, gpu, sync, dalloc, dup, dl, upload_bytes, Rng (u64 / uni / gauss), rand_bf16, uni_bf16,
// BatchDev / make_batch, check_bits, launch_gated_rmsnorm_had_quant_w14, HipGraphExec. Every override this file touches is restored to
// -1 (also on a failing CHECK: RAII guard).
//
// (1) Knob: override -1 == MAGNETO_Q4_GDN_MT_P29W3 env / opt-in default (off unless "1"), 0 -> off, 1 / 7 -> on, -1 -> env again.
// (2) Parity sweep, (nk, nv) in {(8, 16) TP=2, (16, 32) TP=1}: reference = knob 0 (k_q4_gdn_ab_mt_step_p18<true, 4 | 8>), candidate =
//     knob 1 (P29W3 counter +1, P18 counter +1 on both): o (0x5A-poisoned before the launch), the WHOLE conv record buffer and the WHOLE
//     S record buffer BITWISE identical.
//     * one sequence, nt in {2, 3, 5, 8} x every record mode (cold rin < 0, out-of-place, in-place last token, in-place token 0,
//       verify-style per-token records, no writes at all: rin >= 0 and rin < 0 with mixed -1 / record tok_out);
//     * num_seqs 2 and 4 with mixed lengths (nt = 1 rows inside a T >= 2 batch included) and mixed modes per sequence (records of
//       different sequences are disjoint, as in production);
//     * in-place cases (the 1-workgroup in-kernel path) are re-run twice more with knob 1 and must stay bitwise identical.
// (3) Fallbacks (counter +0, bitwise == knob 0): T == 1; T == 9 (> 8); ratio 1 (nk = nv = 16); non-vec8 (qkv_raw 8 B misaligned);
//     a valid Q4GdnPreqOut with P29 off (P18 kernel + w14; dense ws bitwise == knob 0) and with P29 on + ticket (fused P29 kernel,
//     P29 counter +1; o / records / dense ws bitwise == knob 0).
// (4) HipGraph: a knob-1 launch over B = 2 (one in-place, one verify-style sequence) captured once (counter +1 at capture only), the
//     records re-uploaded and o poisoned before each of 3 replays -> each replay bitwise == the eager knob-0 reference.

} // namespace
#include "../kernels/qwen4_gdn.hpp"
namespace {
namespace p29w3t {

namespace mq = ::magneto::qwen4;

struct OverrideGuard {
    ~OverrideGuard() {
        mq::set_qwen4_gdn_mt_p29w3_override_for_test(-1);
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

constexpr uint32_t kTicketWords = 64u;

// Record modes of one sequence (fresh record ids are allocated per case, so sequences never share records).
enum Mode : int {
    kCold       = 0,  // rin = -1, every token writes a fresh record
    kOutOfPlace = 1,  // rin = fresh, only the last token writes (another fresh record)
    kInPlace    = 2,  // rin = fresh, even intermediate tokens write fresh records, odd ones -1, the LAST token writes rin
    kVerify     = 3,  // rin = fresh, every token writes a fresh record (the verify version-record layout)
    kInPlace0   = 4,  // rin = fresh, token 0 writes rin, the others fresh records / -1 alternating
    kNoWrite    = 5,  // rin = fresh, every token -1
    kColdMixed  = 6,  // rin = -1, alternating -1 / fresh
};
constexpr int kNumModes = 7;

[[maybe_unused]] inline const char* mode_name(int m) {
    switch (m) {
    case kCold: return "cold";
    case kOutOfPlace: return "oop";
    case kInPlace: return "inplace-last";
    case kVerify: return "verify";
    case kInPlace0: return "inplace-t0";
    case kNoWrite: return "nowrite";
    default: return "cold-mixed";
    }
}

struct SeqSpec {
    uint32_t len  = 1u;
    int      mode = kCold;
};

struct Case {
    GdnDims               d{};
    uint32_t              T = 0u, nk = 0u, nv = 0u;
    size_t                C = 0u, HD = 0u, num_recs = 0u, conv_elems = 0u, gdn_elems = 0u, o_elems = 0u;
    uint64_t              conv_stride = 0u, gdn_stride = 0u;
    bool                  inplace = false;  // some sequence rewrites its own input record
    std::vector<uint16_t> init_conv;
    std::vector<float>    init_gdn;
    DeviceBuffer          cw, Alog, dtb, qkv, xab, wa, wb;
    BatchDev              bd;
    std::string           tag;
    // Q4GdnPreqOut rig (dense_ws = 1 KiB done | a_scale [T] | a_i8 [T, nv * 128] | 512 B guard)
    DeviceBuffer          z, nw, suh;
    uint64_t              a_scale_off = 0u, a_i8_off = 0u, ws_bytes = 0u;
};

[[maybe_unused]] inline void build_case(Case& c, Rng& r, uint32_t nk, uint32_t nv, const std::vector<SeqSpec>& seqs) {
    c.d             = GdnDims{};
    c.d.num_k_heads = nk;
    c.d.num_v_heads = nv;
    c.nk            = nk;
    c.nv            = nv;
    std::vector<int32_t> cu{0}, sin, sout, pos, slot;
    int32_t              next = 0;
    c.inplace               = false;
    c.tag                   = "nk=" + std::to_string(nk) + " nv=" + std::to_string(nv) + " seqs={";
    for (size_t s = 0; s < seqs.size(); ++s) {
        const SeqSpec& q = seqs[s];
        c.tag += (s ? "," : "") + std::to_string(q.len) + ":" + mode_name(q.mode);
        const bool cold = q.mode == kCold || q.mode == kColdMixed;
        const int32_t rin = cold ? -1 : next++;
        sin.push_back(rin);
        for (uint32_t t = 0; t < q.len; ++t) {
            const bool last = t + 1u == q.len;
            int32_t    o    = -1;
            switch (q.mode) {
            case kCold: o = next++; break;
            case kOutOfPlace: o = last ? next++ : -1; break;
            case kInPlace: o = last ? rin : ((t & 1u) == 0u ? next++ : -1); break;
            case kVerify: o = next++; break;
            case kInPlace0: o = (t == 0u) ? rin : ((t & 1u) == 1u ? next++ : -1); break;
            case kNoWrite: o = -1; break;
            default: o = ((t & 1u) == 1u || last) ? next++ : -1; break;
            }
            if (o >= 0 && o == rin) c.inplace = true;
            sout.push_back(o);
            pos.push_back(int32_t(t));
            slot.push_back(int32_t(s));
        }
        cu.push_back(cu.back() + int32_t(q.len));
    }
    c.tag += "}";
    c.T           = static_cast<uint32_t>(cu.back());
    c.C           = c.d.conv_channels();
    c.HD          = c.d.head_dim;
    c.num_recs    = size_t(std::max(next, 1));
    c.conv_stride = uint64_t(kQ4GdnConvHistory) * c.C * 2u;
    c.gdn_stride  = uint64_t(nv) * c.HD * c.HD * 4u;
    c.conv_elems  = c.num_recs * kQ4GdnConvHistory * c.C;
    c.gdn_elems   = c.num_recs * nv * c.HD * c.HD;
    c.o_elems     = size_t(c.T) * nv * c.HD;

    c.cw        = dup(uni_bf16(r, c.C * 4u, -0.5, 0.5));
    c.Alog      = dup(uni_bf16(r, nv, -1.0, 1.0));
    c.dtb       = dup(uni_bf16(r, nv, -1.0, 1.0));
    c.qkv       = dup(rand_bf16(r, size_t(c.T) * c.C + 8u, 0.8));  // +8 elements: room for the misaligned (non-vec8) view
    c.xab       = dup(rand_bf16(r, size_t(c.T) * 2048u, 1.0));
    c.wa        = dup(rand_bf16(r, size_t(nv) * 2048u, 0.02));
    c.wb        = dup(rand_bf16(r, size_t(nv) * 2048u, 0.02));
    c.init_conv = rand_bf16(r, c.conv_elems, 0.5);
    c.init_gdn.assign(c.gdn_elems, 0.0f);
    for (auto& v : c.init_gdn) v = static_cast<float>(r.gauss() * 0.2);
    c.bd = make_batch(cu, sin, sout, pos, slot);

    const uint64_t K = uint64_t(nv) * 128u;
    c.a_scale_off    = 1024u;
    c.a_i8_off       = 1024u + ((uint64_t(c.T) * 4u + 255u) & ~255ULL);
    c.ws_bytes       = c.a_i8_off + uint64_t(c.T) * K + 512u;
    c.z              = dup(rand_bf16(r, size_t(c.T) * K, 1.0));
    c.nw             = dup(uni_bf16(r, 128u, 0.5, 1.5));
    std::vector<uint16_t> sv(K);
    for (auto& v : sv) {
        const double mag = 0.5 + r.uni();
        v                = f2h_rne(static_cast<float>((r.u64() & 1u) ? mag : -mag));
    }
    c.suh = dup(sv);
}

struct Bufs {
    DeviceBuffer conv, gdn, o, ws;
};

struct Res {
    std::vector<uint16_t> o, conv;
    std::vector<uint32_t> st;
    std::vector<uint8_t>  ws;
};

[[maybe_unused]] inline void prep(const Case& c, Bufs& b) {
    b.conv = dup(c.init_conv);
    b.gdn  = dup(c.init_gdn);
    b.o    = dalloc(c.o_elems * 2u, false);
    CHECK_OK(gpu.st->memset_async(b.o.view(), 0x5A, c.o_elems * 2u));
    b.ws = dalloc(c.ws_bytes, false);
    CHECK_OK(gpu.st->memset_async(b.ws.view(), 0xA5, c.ws_bytes));
}

[[maybe_unused]] inline Res collect(const Case& c, const Bufs& b, bool with_ws) {
    Res res;
    res.o    = dl<uint16_t>(b.o.view(), c.o_elems);
    res.conv = dl<uint16_t>(b.conv.view(), c.conv_elems);
    res.st   = dl<uint32_t>(b.gdn.view(), c.gdn_elems);
    if (with_ws) res.ws = dl<uint8_t>(b.ws.view(), c.ws_bytes);
    return res;
}

[[maybe_unused]] inline void compare(const std::string& tag, const Case& c, const Res& got, const Res& ref) {
    check_bits((tag + " o").c_str(), got.o.data(), ref.o.data(), c.o_elems * 2u);
    check_bits((tag + " conv").c_str(), got.conv.data(), ref.conv.data(), c.conv_elems * 2u);
    check_bits((tag + " state").c_str(), got.st.data(), ref.st.data(), c.gdn_elems * 4u);
    if (!got.ws.empty() && !ref.ws.empty()) {
        check_bits((tag + " dense_ws").c_str(), got.ws.data(), ref.ws.data(), c.ws_bytes);
    }
}

// Launch variants of launch_gdn_ab_mt_step_p18.
enum Launch : int { kPlain = 0, kMisaligned = 1, kPreqNoP29 = 2, kPreqP29 = 3 };

// Enqueue one launch (no sync) with the P29W3 knob `knob` (0 / 1).
[[maybe_unused]] inline void enqueue(const Case& c, Bufs& b, int knob, int launch, const DeviceBuffer* ticket) {
    mq::set_qwen4_gdn_mt_p29w3_override_for_test(knob);
    mq::set_qwen4_gdn_mt_preq_p29_override_for_test(launch == kPreqP29 ? 1 : 0);
    const SlotStateView cs{b.conv.view(), c.conv_stride}, gs{b.gdn.view(), c.gdn_stride};
    const uint64_t      qkv_bytes = uint64_t(c.T) * c.C * 2u;
    const DeviceView    qkv       = launch == kMisaligned ? c.qkv.view().slice(8u, qkv_bytes) : c.qkv.view().slice(0u, qkv_bytes);
    if (launch == kPreqNoP29 || launch == kPreqP29) {
        mq::Q4GdnPreqOut p{};
        p.z           = c.z.view();
        p.norm_w      = c.nw.view();
        p.suh_f16     = c.suh.view();
        p.dense_ws    = b.ws.view();
        p.a_i8_off    = c.a_i8_off;
        p.a_scale_off = c.a_scale_off;
        p.done_off    = 0u;
        p.done_bytes  = 1024u;
        p.eps         = 1e-6f;
        if (launch == kPreqP29 && ticket != nullptr) p.ticket = ticket->view(0, uint64_t(c.T) * 4u);
        CHECK_OK(mq::launch_gdn_ab_mt_step_p18(*gpu.st, c.bd.b, c.d, c.xab.view(), c.wa.view(), c.wb.view(), 2048u, qkv,
                                               c.cw.view(), c.Alog.view(), c.dtb.view(), cs, gs, b.o.view(), p));
    } else {
        CHECK_OK(mq::launch_gdn_ab_mt_step_p18(*gpu.st, c.bd.b, c.d, c.xab.view(), c.wa.view(), c.wb.view(), 2048u, qkv,
                                               c.cw.view(), c.Alog.view(), c.dtb.view(), cs, gs, b.o.view()));
    }
}

// Run eagerly; CHECK the P29W3 (+ P18 / P29) counters.
[[maybe_unused]] inline Res run(const Case& c, int knob, int launch, bool expect_p29w3, const DeviceBuffer* ticket = nullptr) {
    Bufs b;
    prep(c, b);
    const uint64_t w0 = mq::qwen4_gdn_mt_p29w3_launches_for_test();
    const uint64_t a0 = mq::q4_gdn_ab_mt_p18_launches_for_test();
    const uint64_t p0 = mq::qwen4_gdn_mt_preq_p29_launches_for_test();
    enqueue(c, b, knob, launch, ticket);
    sync();
    CHECK(mq::qwen4_gdn_mt_p29w3_launches_for_test() - w0 == (expect_p29w3 ? 1u : 0u));
    CHECK(mq::q4_gdn_ab_mt_p18_launches_for_test() - a0 == 1u);
    CHECK(mq::qwen4_gdn_mt_preq_p29_launches_for_test() - p0 == (launch == kPreqP29 ? 1u : 0u));
    return collect(c, b, launch == kPreqNoP29 || launch == kPreqP29);
}

// knob 0 reference vs knob 1 candidate (+ 2 extra knob-1 runs for in-place cases).
[[maybe_unused]] inline void parity(const Case& c, bool expect_p29w3, const char* extra) {
    const Res ref = run(c, 0, kPlain, false);
    const int reps = (c.inplace && expect_p29w3) ? 3 : 1;
    for (int i = 0; i < reps; ++i) {
        const Res got = run(c, 1, kPlain, expect_p29w3);
        compare("p29w3 " + c.tag + " " + extra + " rep " + std::to_string(i), c, got, ref);
    }
}

// ================================================================================================================================
// (1) knob
// ================================================================================================================================
inline void test_knob() {
    std::printf("[p29w3-1] MAGNETO_Q4_GDN_MT_P29W3 knob / override\n");
    const char* e      = std::getenv("MAGNETO_Q4_GDN_MT_P29W3");
    const bool  env_on = e != nullptr && std::string(e) == "1";
    mq::set_qwen4_gdn_mt_p29w3_override_for_test(-1);
    CHECK(mq::qwen4_gdn_mt_p29w3_enabled() == env_on);
    mq::set_qwen4_gdn_mt_p29w3_override_for_test(0);
    CHECK(!mq::qwen4_gdn_mt_p29w3_enabled());
    mq::set_qwen4_gdn_mt_p29w3_override_for_test(1);
    CHECK(mq::qwen4_gdn_mt_p29w3_enabled());
    mq::set_qwen4_gdn_mt_p29w3_override_for_test(7);
    CHECK(mq::qwen4_gdn_mt_p29w3_enabled());
    mq::set_qwen4_gdn_mt_p29w3_override_for_test(-1);
    CHECK(mq::qwen4_gdn_mt_p29w3_enabled() == env_on);
    // counter reset hook
    mq::qwen4_gdn_reset_mt_p29w3_launches_for_test();
    CHECK(mq::qwen4_gdn_mt_p29w3_launches_for_test() == 0u);
    // host shape gate
    CHECK(mq::gdn_mt_p29w3_shape_ok(2u, 8u, 16u) && mq::gdn_mt_p29w3_shape_ok(8u, 16u, 32u));
    CHECK(!mq::gdn_mt_p29w3_shape_ok(1u, 8u, 16u) && !mq::gdn_mt_p29w3_shape_ok(9u, 16u, 32u));
    CHECK(!mq::gdn_mt_p29w3_shape_ok(4u, 16u, 16u));
}

struct Dims {
    uint32_t nk, nv;
};

// ================================================================================================================================
// (2) parity sweep
// ================================================================================================================================
inline void test_parity() {
    std::printf("[p29w3-2] P29W3 vs P18 (knob 0): o / conv records / S records bitwise, nt in {1, 2, 3, 5, 8}, B in {1, 2, 4}\n");
    Rng r(0x2933ULL);
    for (const Dims dd : {Dims{8u, 16u}, Dims{16u, 32u}}) {
        // one sequence: every nt x every record mode
        for (const uint32_t nt : {2u, 3u, 5u, 8u}) {
            for (int m = 0; m < kNumModes; ++m) {
                Case c;
                build_case(c, r, dd.nk, dd.nv, {SeqSpec{nt, m}});
                parity(c, true, "B=1");
            }
        }
        // two sequences, mixed lengths / modes (nt = 1 rows included)
        const std::vector<std::vector<SeqSpec>> b2 = {
            {{3u, kOutOfPlace}, {5u, kInPlace}},
            {{1u, kInPlace}, {7u, kVerify}},
            {{5u, kCold}, {1u, kOutOfPlace}},
            {{2u, kInPlace0}, {2u, kNoWrite}},
            {{4u, kColdMixed}, {3u, kInPlace}},
            {{1u, kCold}, {1u, kVerify}},
        };
        for (const auto& sq : b2) {
            Case c;
            build_case(c, r, dd.nk, dd.nv, sq);
            parity(c, true, "B=2");
        }
        // four sequences, mixed
        const std::vector<std::vector<SeqSpec>> b4 = {
            {{1u, kCold}, {2u, kOutOfPlace}, {3u, kInPlace}, {2u, kVerify}},
            {{2u, kInPlace0}, {1u, kNoWrite}, {1u, kInPlace}, {3u, kColdMixed}},
            {{1u, kInPlace}, {1u, kInPlace}, {1u, kOutOfPlace}, {1u, kCold}},
            {{3u, kVerify}, {1u, kVerify}, {2u, kVerify}, {2u, kOutOfPlace}},
        };
        for (const auto& sq : b4) {
            Case c;
            build_case(c, r, dd.nk, dd.nv, sq);
            parity(c, true, "B=4");
        }
    }
}

// ================================================================================================================================
// (3) fallbacks
// ================================================================================================================================
inline void test_fallbacks(const DeviceBuffer& ticket) {
    std::printf("[p29w3-3] fallbacks: T == 1, T == 9, ratio 1, non-vec8, valid Q4GdnPreqOut (P29 off / on)\n");
    Rng r(0x2934ULL);
    for (const Dims dd : {Dims{8u, 16u}, Dims{16u, 32u}}) {
        for (const int m : {int(kOutOfPlace), int(kInPlace)}) {
            Case c;
            build_case(c, r, dd.nk, dd.nv, {SeqSpec{1u, m}});
            parity(c, false, "T=1 fallback");
        }
        {
            Case c;
            build_case(c, r, dd.nk, dd.nv, {SeqSpec{9u, kVerify}});
            parity(c, false, "T=9 fallback");
        }
        {
            Case c;
            build_case(c, r, dd.nk, dd.nv, {SeqSpec{3u, kOutOfPlace}, SeqSpec{2u, kInPlace}});
            const Res ref = run(c, 0, kMisaligned, false);
            const Res got = run(c, 1, kMisaligned, false);
            compare("p29w3 " + c.tag + " non-vec8 fallback", c, got, ref);
        }
        for (const uint32_t T : {4u, 8u}) {
            Case c;
            build_case(c, r, dd.nk, dd.nv, {SeqSpec{T, T == 4u ? int(kInPlace) : int(kOutOfPlace)}});
            const Res plain_ref = run(c, 0, kPlain, false);
            // P29 off + preq: P18 kernel + w14 (P29W3 never engages with a valid Q4GdnPreqOut)
            const Res ref_np = run(c, 0, kPreqNoP29, false);
            const Res got_np = run(c, 1, kPreqNoP29, false);
            compare("p29w3 " + c.tag + " preq/P29-off fallback", c, got_np, ref_np);
            Res got_np_nows = got_np;
            got_np_nows.ws.clear();
            compare("p29w3 " + c.tag + " preq/P29-off vs plain", c, got_np_nows, plain_ref);
            // P29 on + preq + ticket: the fused P29 kernel (one sequence, 2 <= T <= 16)
            const Res ref_p = run(c, 0, kPreqP29, false, &ticket);
            const Res got_p = run(c, 1, kPreqP29, false, &ticket);
            compare("p29w3 " + c.tag + " preq/P29-fused fallback", c, got_p, ref_p);
            const auto tk = dl<uint32_t>(ticket.view(), kTicketWords);
            bool       tz = true;
            for (const uint32_t v : tk) tz = tz && v == 0u;
            CHECK(tz);
        }
    }
    {
        Case c;
        build_case(c, r, 16u, 16u, {SeqSpec{4u, kOutOfPlace}});
        parity(c, false, "ratio=1 fallback");
    }
    {
        Case c;
        build_case(c, r, 16u, 16u, {SeqSpec{2u, kInPlace}, SeqSpec{3u, kVerify}});
        parity(c, false, "ratio=1 fallback");
    }
}

// ================================================================================================================================
// (4) HipGraph capture + 3 replays
// ================================================================================================================================
inline void test_graph() {
    std::printf("[p29w3-4] HipGraph: P29W3 launch captured once, replayed 3x (records re-uploaded per replay)\n");
    Rng r(0x2935ULL);
    for (const Dims dd : {Dims{8u, 16u}, Dims{16u, 32u}}) {
        Case c;
        build_case(c, r, dd.nk, dd.nv, {SeqSpec{3u, kInPlace}, SeqSpec{5u, kVerify}});
        const Res ref = run(c, 0, kPlain, false);
        Bufs      b;
        prep(c, b);
        sync();
        const uint64_t                w0 = mq::qwen4_gdn_mt_p29w3_launches_for_test();
        std::unique_ptr<HipGraphExec> exec;
        CHECK_OK(gpu.st->begin_capture());
        enqueue(c, b, 1, kPlain, nullptr);
        CHECK_OK(gpu.st->end_capture(&exec));
        CHECK(exec != nullptr);
        CHECK(mq::qwen4_gdn_mt_p29w3_launches_for_test() - w0 == 1u);
        if (!exec) continue;
        for (int rep = 0; rep < 3; ++rep) {
            upload_bytes(b.conv.view(), c.init_conv.data(), c.conv_elems * 2u);
            upload_bytes(b.gdn.view(), c.init_gdn.data(), c.gdn_elems * 4u);
            CHECK_OK(gpu.st->memset_async(b.o.view(), 0x5A, c.o_elems * 2u));
            CHECK_OK(gpu.st->launch_graph(*exec));
            sync();
            compare("p29w3 " + c.tag + " graph replay " + std::to_string(rep), c, collect(c, b, false), ref);
        }
        CHECK(mq::qwen4_gdn_mt_p29w3_launches_for_test() - w0 == 1u);  // replays never touch the host counter
    }
}

} // namespace p29w3t

[[maybe_unused]] bool qwen4_p29w3_gdn_gpu_test() {
    const int             f0 = g_failures;
    p29w3t::OverrideGuard guard;
    ::magneto::qwen4::gdn_set_ab_mt_p18_override_for_test(1);  // the ab launcher needs the P18 knob
    ::magneto::qwen4::gdn_set_fuse_conv_mt_override_for_test(1);
    ::magneto::qwen4::gdn_set_step_w12_override_for_test(1);
    const DeviceBuffer ticket = dalloc(uint64_t(p29w3t::kTicketWords) * 4u);  // zero-filled ONCE (P29 tickets self-reset)
    p29w3t::test_knob();
    p29w3t::test_parity();
    p29w3t::test_fallbacks(ticket);
    p29w3t::test_graph();
    return g_failures == f0;
}
