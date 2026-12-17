// models/qwen4/tests/test_p20_w4_p2p_df.inc -- [p20-w4] TP=2 P2P decode wire / 1wg wide kernel / 8K F32 route + DFlash collect plan.
//
// NOT a standalone TU and it #includes nothing. Included INSIDE the anonymous namespace of `test_qwen4_kernels_gpu.cpp` (like every
// other .inc there), AFTER the harness helpers (gpu, sync, dalloc, dup, dl, upload_bytes, f2b, b2f, Rng, rand_bf16, CHECK, CHECK_OK)
// and `#include "p2p_allreduce.hpp"`. Like test_p17_w1_hc_p2p.inc it briefly CLOSES that anonymous namespace to forward-declare the
// external-linkage qwen4 test hooks in `magneto::qwen4` (so no qwen4_kernels.hpp edit is needed), then reopens it. Wire it up
// (coordinator; e.g. right after `#include "test_p19_w2_prefill_fuse.inc"`):
//
//     #include "test_p20_w4_p2p_df.inc"
//     ...
//     test_p20_w4_p2p_df_gpu();   // in main(), after the other P2P tests
//
// Every helper lives in the inner namespace `p20_w4_test`; every override is reset to -1 by an RAII guard (also on early exit).
//
// Asserts:
//   KNOB.   MAGNETO_Q4_P2P_DEC_WBF16_P20 precedence: the [P14-W3] MAGNETO_Q4_P2P_DECODE_WIRE_BF16 override / SET env wins (0 -> F32,
//           1 -> BF16); otherwise the P20 knob (override 1 / 0, default = env, on unless "0") decides the recurrent wire for every
//           T (1..16 and batched verify T = 256); prefill (T >= 64) / small non-recurrent T are unaffected; hidden % 8 != 0 never BF16.
//           The hc_write `recurrent` routing flag follows the P20 knob only.
//   ROUTE.  p2p_hc_write_route truth table on a bulk-capable and a bulk-less 64-block state (T = 2048 = the 8K prefill chunk shape,
//           H = 2048): F32 wire -> bulk F32 (bulk state, both 8K knob values), chunked vec8 (bulk-less, 8K ON, P19 knob on), vec8
//           (8K OFF / P19 knob explicitly off / captured / T < kP2PBulkF32MinTokens), scalar (hidden % 8 != 0); BF16 wire -> INT8
//           bulk (eager, not recurrent) vs wbf16 for recurrent calls, eager AND captured (T = 256 and 2048).
//   8K.     T = 2048 F32-wire launch on the bulk-less state: 8K ON (chunked: one main-channel epoch, chunk-flag bank posted) and 8K OFF
//           (vec8: one epoch, chunk bank untouched) are BITWISE equal to each other and to the host reference, both round modes; the
//           bulk state's bulk F32 call == host reference (bulk counter +1, main epoch unchanged); slot_bytes overflow (T = 2049 F32) is
//           rejected with nothing enqueued; a BF16-wire T = 2048 eager call takes the INT8 wire (nonfinite == 0, rel-L2 of the h update
//           <= 3e-2 vs the exact F32 reference) while the same call flagged recurrent is the exact wbf16 result bit for bit.
//   WIDE.   MAGNETO_Q4_P2P_1WG_WIDE_P20: dispatch predicate table (legacy blocks_per_token / effective tables UNCHANGED); for T in
//           {1, 2, 3, 4, 5, 8, 13, 16} x mode {2, 1} x wire x round (prefetch alternating): wide ON == wide OFF (legacy 1wg) == multi-block
//           fused (h, hn bitwise), h == host reference, hn within 2e-5 rel of a double-precision RMSNorm reference; seq1wg words ==
//           the legacy per-index counts after the whole run (no reset).
//   ROWS.   rows_exact: one T = 4 / 8 / 16 wide call == T x (T = 1) wide calls on the same rows, h and hn BITWISE (both wires / rounds).
//   MIX.    wide / legacy mode 1 / mode 4 (4 WGs) / shard / multi-block calls interleaved on ONE live state with no reset: every call
//           exact; legacy + shard seq lines == expected.
//   GRAPH.  a captured [wide T = 4 mixer (F32 wire) + wide T = 1 MoE (BF16 wire, round)] pair replayed x4 with fresh device inputs,
//           eager legacy / wide calls interleaved between replays: every replay == the eager wide AND the eager legacy sequence bitwise.
//   DFLASH. MAGNETO_Q4_DFLASH_DRAFT_OPT_P20 collect plan: TP = 1 -> 1 stream; TP = 2 -> 1 (knob on) / 2 (knob off = legacy). The draft
//           ids themselves are unaffected by construction (host synchronization only); their 0-bit-diff / T = 0 parity check needs the
//           real drafter + target (tatooine `spec=dflash`, MAGNETO_Q4_DFLASH_DRAFT_OPT_P20 = 0 / 1) and is not covered here.

} // namespace
namespace magneto::qwen4 {
void     qwen4_p2p_set_dec_wbf16_p20_override_for_test(int v);
void     qwen4_p2p_set_decode_wire_bf16_override_for_test(int v);
bool     qwen4_p2p_reduce_wire_bf16_for_test(bool recurrent, uint32_t num_tokens, uint32_t hidden);
bool     qwen4_p2p_hc_write_recurrent_flag_for_test(bool recurrent);
uint32_t qwen4_dflash_collect_sync_streams_p20(uint32_t tp);
void     qwen4_dflash_set_draft_opt_p20_override_for_test(int v);
bool     qwen4_dflash_draft_opt_p20_enabled_for_test();
} // namespace magneto::qwen4
namespace {
namespace p20_w4_test {

namespace kp = ::magneto::k_p2p;
constexpr uint32_t kH  = kp::kP2PNormHidden;  // 2048
constexpr uint32_t kHc = kp::kP2PNormHc;      // 4

struct Guard {
    ~Guard() {
        ::magneto::qwen4::qwen4_p2p_set_dec_wbf16_p20_override_for_test(-1);
        ::magneto::qwen4::qwen4_p2p_set_decode_wire_bf16_override_for_test(-1);
        ::magneto::qwen4::qwen4_dflash_set_draft_opt_p20_override_for_test(-1);
        kp::p2p_set_1wg_override_for_test(-1);
        kp::p2p_set_1wg_shard_override_for_test(-1);
        kp::p2p_set_1wg_wide_p20_override_for_test(-1);
        kp::p2p_set_1wg_prefetch_override_for_test(-1);
        kp::p2p_set_8k_bulk_p20_override_for_test(-1);
        kp::p2p_set_bulk_attn_p19_override_for_test(-1);
        kp::p2p_set_vec8_chunk_override_for_test(-1);
        kp::p2p_set_prefill_mode_override_for_test(-1);
        kp::p2p_set_bulk_opt_override_for_test(-1);
        kp::p2p_set_sdma_bulk_p17_override_for_test(-1);
    }
};

// MAGNETO_Q4_P2P_DECODE_WIRE_BF16 as the graph parses it: -1 unset / empty, 1 exactly "1", 0 any other value.
int env_decode_wire() {
    const char* e = std::getenv("MAGNETO_Q4_P2P_DECODE_WIRE_BF16");
    if (e == nullptr || e[0] == '\0') return -1;
    return std::strcmp(e, "1") == 0 ? 1 : 0;
}
// Opt-in knob (pruned default 0): on only when exactly "1".
bool env_on_unless_zero(const char* name) {
    const char* e = std::getenv(name);
    return e != nullptr && std::strcmp(e, "1") == 0;
}

// h' = bf16(bf16(h) + w * y): the device expression, evaluated exactly (float product of two floats is exact in double).
uint16_t hc_upd(uint16_t hb, float w, float y) {
    const float  pf  = static_cast<float>(static_cast<double>(w) * static_cast<double>(y));
    const double sum = static_cast<double>(b2f(hb)) + static_cast<double>(pf);
    return f2b(static_cast<float>(sum));
}

// Loopback (peer == self) host reference of h after one fused AllReduce + hc_write: y = x + x (wire: bf16(x) + bf16(x)), rnd: 1x RNE.
std::vector<uint16_t> host_h(const std::vector<float>& x, const std::vector<uint16_t>& h0, const std::vector<float>& inj, uint32_t T,
                             bool rnd, bool wire, uint32_t hidden = kH) {
    std::vector<uint16_t> out = h0;
    for (size_t t = 0; t < T; ++t) {
        for (size_t c = 0; c < hidden; ++c) {
            const float xv = wire ? b2f(f2b(x[t * hidden + c])) : x[t * hidden + c];
            float       y  = xv + xv;
            if (rnd) y = b2f(f2b(y));
            for (size_t s = 0; s < kHc; ++s) {
                uint16_t& hb = out[(t * kHc + s) * hidden + c];
                hb           = hc_upd(hb, inj[t * kHc + s], y);
            }
        }
    }
    return out;
}

// hn vs a double-precision zero-centered RMSNorm of the (bitwise checked) h': |hn - ref| <= 2e-5 |ref| + 1e-6.
bool hn_close(const std::vector<uint16_t>& h, const std::vector<float>& hn, const std::vector<uint16_t>& nw, uint32_t T, float eps,
              double* max_rel) {
    bool ok = true;
    for (size_t t = 0; t < T; ++t) {
        for (size_t s = 0; s < kHc; ++s) {
            const size_t row = (t * kHc + s) * kH;
            double       ss  = 0.0;
            for (size_t c = 0; c < kH; ++c) {
                const double v = static_cast<double>(b2f(h[row + c]));
                ss += v * v;
            }
            const double inv = 1.0 / std::sqrt(ss / double(kH) + double(eps));
            for (size_t c = 0; c < kH; ++c) {
                const double ref = static_cast<double>(b2f(h[row + c])) * inv * (1.0 + static_cast<double>(b2f(nw[s * kH + c])));
                const double got = static_cast<double>(hn[row + c]);
                const double d   = std::fabs(got - ref);
                if (!(d <= 2e-5 * std::fabs(ref) + 1e-6)) ok = false;
                if (max_rel != nullptr && std::fabs(ref) > 1e-3) *max_rel = std::max(*max_rel, d / std::fabs(ref));
            }
        }
    }
    return ok;
}

// Inputs of one fused hc_write + RMSNorm call (T tokens).
struct NormIn {
    std::vector<float>    x, inj;
    std::vector<uint16_t> h0;
    DeviceBuffer          dx, dinj;
};
NormIn make_norm_in(Rng& r, uint32_t T) {
    NormIn q;
    q.x.resize(size_t(T) * kH);
    for (auto& v : q.x) v = static_cast<float>(r.gauss() * 1.5);
    q.x[0] = -0.0f;
    q.h0   = rand_bf16(r, size_t(T) * kHc * kH, 1.0);
    q.inj.resize(size_t(T) * kHc);
    for (auto& v : q.inj) v = static_cast<float>(0.1 + 1.8 * r.uni());
    q.dx   = dup(q.x);
    q.dinj = dup(q.inj);
    return q;
}

// Legacy 1wg channel indices per token for a non-shard call (the UNCHANGED blocks_per_token table).
uint32_t legacy_g(int mode, uint32_t T) {
    if (T == 0u || T > kp::kP2P1wgMaxTokens || mode == 0) return 0u;
    if (mode == 4) return T <= kp::kP2P1wg4MaxTokens ? 4u : 1u;
    return (mode == 2 && T <= kp::kP2P1wg2MaxTokens) ? 2u : 1u;
}

template <class T>
bool same_bytes(const std::vector<T>& a, const std::vector<T>& b) {
    return a.size() == b.size() && (a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(T)) == 0);
}

} // namespace p20_w4_test

[[maybe_unused]] void test_p20_w4_p2p_df_gpu() {
    namespace kp = ::magneto::k_p2p;
    namespace pt = p20_w4_test;
    using pt::kH;
    using pt::kHc;
    std::printf("[p20-w4] P2P decode BF16 wire (DEC_WBF16_P20) + 1wg wide kernel (1WG_WIDE_P20) + 8K F32 route (8K_BULK_P20) + "
                "DFlash collect plan (DRAFT_OPT_P20)\n");
    pt::Guard guard;
    Rng       rng(20004);

    // ================================================================================================ KNOB: decode wire precedence
    {
        const int  le       = pt::env_decode_wire();
        const bool p20_env  = pt::env_on_unless_zero("MAGNETO_Q4_P2P_DEC_WBF16_P20");
        const char* pw      = std::getenv("MAGNETO_Q4_P2P_WIRE_BF16");
        const bool  pf_wire = pw == nullptr || pw[0] != '0';  // prefill wire knob, parsed exactly like the graph
        const uint32_t rec_ts[] = {1u, 2u, 7u, 8u, 15u, 16u, 256u};
        bool       ok       = true;
        // returns the expected recurrent wire for (legacy override, p20 override)
        const auto expect_rec = [&](int lov, int pov) {
            const int legacy = lov >= 0 ? lov : le;
            if (legacy >= 0) return legacy != 0;
            return pov >= 0 ? pov != 0 : p20_env;
        };
        for (const int lov : {-1, 0, 1}) {
            for (const int pov : {-1, 0, 1}) {
                ::magneto::qwen4::qwen4_p2p_set_decode_wire_bf16_override_for_test(lov);
                ::magneto::qwen4::qwen4_p2p_set_dec_wbf16_p20_override_for_test(pov);
                const bool want = expect_rec(lov, pov);
                for (const uint32_t T : rec_ts) {
                    ok = ok && ::magneto::qwen4::qwen4_p2p_reduce_wire_bf16_for_test(true, T, kH) == want;
                    ok = ok && !::magneto::qwen4::qwen4_p2p_reduce_wire_bf16_for_test(true, T, kH + 4u);  // hidden % 8 != 0
                }
                // non-recurrent steps never depend on either decode knob
                for (const uint32_t T : {1u, 16u, 17u, 63u}) ok = ok && !::magneto::qwen4::qwen4_p2p_reduce_wire_bf16_for_test(false, T, kH);
                for (const uint32_t T : {64u, 2048u, 8192u}) {
                    ok = ok && ::magneto::qwen4::qwen4_p2p_reduce_wire_bf16_for_test(false, T, kH) == pf_wire;
                }
                // routing flag: follows the P20 knob only (legacy knob irrelevant), never set for prefill
                const bool p20_on = pov >= 0 ? pov != 0 : p20_env;
                ok = ok && ::magneto::qwen4::qwen4_p2p_hc_write_recurrent_flag_for_test(true) == p20_on &&
                     !::magneto::qwen4::qwen4_p2p_hc_write_recurrent_flag_for_test(false);
            }
        }
        // the documented headline cases (with the legacy knob forced "unset" via override -1 only when its env is unset)
        if (le < 0) {
            ::magneto::qwen4::qwen4_p2p_set_decode_wire_bf16_override_for_test(-1);
            ::magneto::qwen4::qwen4_p2p_set_dec_wbf16_p20_override_for_test(1);
            ok = ok && ::magneto::qwen4::qwen4_p2p_reduce_wire_bf16_for_test(true, 1u, kH);   // decode T = 1
            ok = ok && ::magneto::qwen4::qwen4_p2p_reduce_wire_bf16_for_test(true, 16u, kH);  // DFlash2 verify T = 16
            ::magneto::qwen4::qwen4_p2p_set_dec_wbf16_p20_override_for_test(0);
            ok = ok && !::magneto::qwen4::qwen4_p2p_reduce_wire_bf16_for_test(true, 1u, kH);  // exact pre-P20 default
        }
        ::magneto::qwen4::qwen4_p2p_set_decode_wire_bf16_override_for_test(-1);
        ::magneto::qwen4::qwen4_p2p_set_dec_wbf16_p20_override_for_test(-1);
        CHECK(ok);
        std::printf("  knob  DEC_WBF16_P20 precedence (legacy env %d, p20 env %d): %s\n", le, p20_env ? 1 : 0, ok ? "PASS" : "FAIL");
    }

    // ================================================================================================ DFLASH: collect sync plan
    {
        bool ok = true;
        ::magneto::qwen4::qwen4_dflash_set_draft_opt_p20_override_for_test(1);
        ok = ok && ::magneto::qwen4::qwen4_dflash_draft_opt_p20_enabled_for_test() &&
             ::magneto::qwen4::qwen4_dflash_collect_sync_streams_p20(1u) == 1u &&
             ::magneto::qwen4::qwen4_dflash_collect_sync_streams_p20(2u) == 1u;
        ::magneto::qwen4::qwen4_dflash_set_draft_opt_p20_override_for_test(0);
        ok = ok && !::magneto::qwen4::qwen4_dflash_draft_opt_p20_enabled_for_test() &&
             ::magneto::qwen4::qwen4_dflash_collect_sync_streams_p20(1u) == 1u &&
             ::magneto::qwen4::qwen4_dflash_collect_sync_streams_p20(2u) == 2u;
        ::magneto::qwen4::qwen4_dflash_set_draft_opt_p20_override_for_test(-1);
        const bool env_on = pt::env_on_unless_zero("MAGNETO_Q4_DFLASH_DRAFT_OPT_P20");
        ok = ok && ::magneto::qwen4::qwen4_dflash_draft_opt_p20_enabled_for_test() == env_on &&
             ::magneto::qwen4::qwen4_dflash_collect_sync_streams_p20(2u) == (env_on ? 1u : 2u);
        CHECK(ok);
        std::printf("  dflash DRAFT_OPT_P20 collect plan (TP=1 / TP=2, on / off / env): %s\n", ok ? "PASS" : "FAIL");
    }

    const auto err_clean = [&](kp::P2PAllReduceState& st, const char* tag) {
        uint32_t e = 0xFFFFFFFFu;
        CHECK_OK(kp::p2p_allreduce_read_error(*gpu.st, st, &e));
        if (e != 0u) std::fprintf(stderr, "p2p error word %u after %s\n", e, tag);
        CHECK(e == 0u);
    };
    const auto make_state = [&](uint64_t max_bytes, uint32_t nb, kp::P2PAllReduceState* st) {
        CHECK_OK(kp::p2p_allreduce_create(*gpu.dev, 0, max_bytes, nb, st));
        st->spin_limit = 4000000u;
        CHECK_OK(kp::p2p_allreduce_connect_loopback(*st));
        CHECK_OK(kp::p2p_allreduce_reset(*gpu.st, *st, *gpu.st, *st));
    };

    // ================================================================================================ ROUTE + 8K (T = 2048, H = 2048)
    {
        constexpr uint32_t kT = 2048u;  // the default q4 prefill chunk; slot = T * H * 4 = 16 MiB (== max_tokens * H * 4 in the graph)
        kp::p2p_set_bulk_opt_override_for_test(0);
        kp::p2p_set_sdma_bulk_p17_override_for_test(0);
        kp::p2p_set_vec8_chunk_override_for_test(0);
        kp::p2p_set_prefill_mode_override_for_test(3);  // bulk buffers are allocated only while the requested prefill mode >= 2
        kp::P2PAllReduceState sBulk;
        make_state(uint64_t(kT) * kH * 4u, 64u, &sBulk);
        kp::p2p_set_prefill_mode_override_for_test(0);  // ... so this one is created WITHOUT them (== a failed bulk allocation)
        kp::P2PAllReduceState sNo;
        make_state(uint64_t(kT) * kH * 4u, 64u, &sNo);
        kp::p2p_set_prefill_mode_override_for_test(3);
        CHECK(sBulk.bulk_connected && sBulk.bulk_capable());
        CHECK(!sNo.bulk_connected && !sNo.bulk_capable());

        using R          = kp::P2PHcWriteRoute;
        const auto route = [&](kp::P2PAllReduceState& st, uint32_t T, uint32_t hidden, bool wire, bool rec) {
            kp::P2PAllReduceHcWriteArgs a;
            a.num_tokens = T;
            a.hidden     = hidden;
            a.hc         = kHc;
            a.round_bf16 = false;
            a.wire_bf16  = wire;
            a.recurrent  = rec;
            return kp::p2p_hc_write_route(*gpu.st, st, a);
        };
        const auto knobs = [&](int k8, int p19, int chunk) {
            kp::p2p_set_8k_bulk_p20_override_for_test(k8);
            kp::p2p_set_bulk_attn_p19_override_for_test(p19);
            kp::p2p_set_vec8_chunk_override_for_test(chunk);
        };
        bool rok = true;
        // F32 wire
        knobs(1, 1, 0);
        rok = rok && route(sBulk, kT, kH, false, false) == R::BulkF32;
        rok = rok && route(sNo, kT, kH, false, false) == R::Vec8Chunked;            // [P20] 8K fallback
        rok = rok && route(sNo, kp::kP2PBulkF32MinTokens, kH, false, false) == R::Vec8Chunked;
        rok = rok && route(sNo, kp::kP2PBulkF32MinTokens - 1u, kH, false, false) == R::Vec8;  // below the threshold
        rok = rok && route(sNo, kT, kH + 4u, false, false) == R::Scalar;            // hidden % 8 != 0 (no vec8 at all)
        rok = rok && route(sNo, 0u, kH, false, false) == R::None;
        knobs(0, 1, 0);
        rok = rok && route(sBulk, kT, kH, false, false) == R::BulkF32;              // P19 route unaffected by the 8K knob
        rok = rok && route(sNo, kT, kH, false, false) == R::Vec8;                   // exact pre-P20
        knobs(1, 0, 0);
        rok = rok && route(sBulk, kT, kH, false, false) == R::Vec8;                 // explicit P19 opt-out keeps the reference
        rok = rok && route(sNo, kT, kH, false, false) == R::Vec8;
        knobs(0, 1, 1);
        rok = rok && route(sNo, kT, kH, false, false) == R::Vec8Chunked;            // [P18-W4] knob alone
        knobs(1, 1, 0);
        // BF16 wire: prefill modes for eager non-recurrent calls only
        for (const uint32_t T : {256u, kT}) {
            rok = rok && route(sBulk, T, kH, true, false) == R::BulkI8;
            rok = rok && route(sBulk, T, kH, true, true) == R::Wbf16;               // [P20] recurrent never takes a prefill mode
            rok = rok && route(sNo, T, kH, true, false) == R::Wbf16Chunked;         // no bulk channel: mode 3 -> 1
            rok = rok && route(sNo, T, kH, true, true) == R::Wbf16;
        }
        rok = rok && route(sBulk, 255u, kH, true, false) == R::Wbf16;
        // captured: no prefill mode, no copy engine, no chunked fallback -> eager == captured for recurrent calls
        {
            auto                          scratch = dalloc(256u);
            std::unique_ptr<HipGraphExec> gexec;
            CHECK_OK(gpu.st->begin_capture());
            const R c_f32_no   = route(sNo, kT, kH, false, false);
            const R c_f32_bulk = route(sBulk, kT, kH, false, false);
            const R c_wb_nr    = route(sBulk, kT, kH, true, false);
            const R c_wb_rec   = route(sBulk, kT, kH, true, true);
            CHECK_OK(gpu.st->memset_async(scratch.view(), 0u, 256u));
            CHECK_OK(gpu.st->end_capture(&gexec));
            rok = rok && c_f32_no == R::Vec8 && c_f32_bulk == R::Vec8 && c_wb_nr == R::Wbf16 && c_wb_rec == R::Wbf16;
            rok = rok && c_wb_rec == route(sBulk, kT, kH, true, true);              // recurrent: captured == eager
        }
        knobs(-1, -1, 0);
        CHECK(rok);
        std::printf("  route T=%u: F32 bulk / 8K chunked fallback / vec8 / scalar, BF16 INT8 vs recurrent wbf16, eager vs captured: %s\n",
                    kT, rok ? "PASS" : "FAIL");

        // ---- launches (loopback) ----
        const auto seq0       = [&](kp::P2PAllReduceState& st) { return dl<uint64_t>(st.ctrl.view(0, 8u), 1)[0]; };
        const auto chunk_flag = [&](kp::P2PAllReduceState& st) {  // block 0, last chunk word of flag bank 2
            return dl<uint64_t>(st.flags.view(kp::kP2PChunkFlagsOffsetU64 * 8u + (kp::kP2PChunks - 1u) * kp::kP2PFlagStrideU64 * 8u, 8u),
                                1)[0];
        };
        const auto bulk_ctr = [&](kp::P2PAllReduceState& st) { return dl<uint64_t>(st.ctrl.view(kp::kP2PCtrlBulkOffset, 8u), 1)[0]; };
        pt::NormIn q  = pt::make_norm_in(rng, kT);
        const auto hcw = [&](kp::P2PAllReduceState& st, const DeviceBuffer& dh, uint32_t T, bool rnd, bool wire, bool rec) {
            kp::P2PAllReduceHcWriteArgs a;
            a.input      = q.dx.view();
            a.h          = dh.view();
            a.inj        = q.dinj.view();
            a.num_tokens = T;
            a.hidden     = kH;
            a.hc         = kHc;
            a.round_bf16 = rnd;
            a.wire_bf16  = wire;
            a.recurrent  = rec;
            return kp::launch_p2p_allreduce_hc_write(*gpu.st, st, a);
        };
        const size_t nh = size_t(kT) * kHc * kH;
        for (const bool rnd : {false, true}) {
            const std::vector<uint16_t> ref = pt::host_h(q.x, q.h0, q.inj, kT, rnd, false);
            // bulk-less state: 8K ON (chunked) vs OFF (vec8)
            CHECK_OK(kp::p2p_allreduce_reset(*gpu.st, sNo, *gpu.st, sNo));
            auto d_on = dup(q.h0), d_off = dup(q.h0);
            knobs(1, 1, 0);
            CHECK_OK(hcw(sNo, d_on, kT, rnd, false, false));
            sync();
            const uint64_t s_on = seq0(sNo), c_on = chunk_flag(sNo);
            knobs(0, 1, 0);
            CHECK_OK(hcw(sNo, d_off, kT, rnd, false, false));
            sync();
            const uint64_t s_off = seq0(sNo), c_off = chunk_flag(sNo);
            // slot_bytes safety: T = 2049 F32 (> 16 MiB slot) is rejected before anything is enqueued
            knobs(1, 1, 0);
            CHECK(!hcw(sNo, d_off, kT + 1u, rnd, false, false).ok());
            knobs(-1, -1, 0);
            sync();
            CHECK(seq0(sNo) == 2u);
            CHECK(s_on == 1u && c_on == 1u);    // chunked: ONE main-channel epoch, chunk-flag bank posted with that epoch
            CHECK(s_off == 2u && c_off == 1u);  // vec8: one more epoch, chunk bank untouched
            err_clean(sNo, "p20 8K sNo");
            const auto g_on = dl<uint16_t>(d_on.view(), nh), g_off = dl<uint16_t>(d_off.view(), nh);
            const bool ok_ref = pt::same_bytes(g_on, ref), ok_eq = pt::same_bytes(g_on, g_off);
            CHECK(ok_ref);
            CHECK(ok_eq);
            // bulk state: the P19 bulk F32 route (unchanged) == host reference
            CHECK_OK(kp::p2p_allreduce_reset(*gpu.st, sBulk, *gpu.st, sBulk));
            auto d_b = dup(q.h0);
            knobs(1, 1, 0);
            CHECK_OK(hcw(sBulk, d_b, kT, rnd, false, false));
            knobs(-1, -1, 0);
            sync();
            CHECK(bulk_ctr(sBulk) == 1u && seq0(sBulk) == 0u);
            err_clean(sBulk, "p20 8K sBulk f32");
            const bool ok_b = pt::same_bytes(dl<uint16_t>(d_b.view(), nh), ref);
            CHECK(ok_b);
            std::printf("  8K T=%u %-5s F32: chunked (8K ON) == vec8 (8K OFF) %s, == host ref %s, bulk F32 == host ref %s, slot guard OK\n",
                        kT, rnd ? "round" : "exact", ok_eq ? "BITEXACT" : "MISMATCH", ok_ref ? "BITEXACT" : "MISMATCH",
                        ok_b ? "BITEXACT" : "MISMATCH");
        }
        // BF16 wire T = 2048 on the bulk state: eager non-recurrent = INT8 wire (lossy, bounded); recurrent = exact wbf16.
        {
            const bool rnd = true;
            CHECK_OK(kp::p2p_allreduce_reset(*gpu.st, sBulk, *gpu.st, sBulk));
            auto d_i8 = dup(q.h0), d_rec = dup(q.h0);
            CHECK_OK(hcw(sBulk, d_i8, kT, rnd, true, false));
            CHECK_OK(hcw(sBulk, d_rec, kT, rnd, true, true));
            sync();
            err_clean(sBulk, "p20 8K sBulk bf16");
            CHECK(bulk_ctr(sBulk) == 1u && seq0(sBulk) == 1u);  // INT8 call on the bulk channel, recurrent call on the main channel
            const auto   g_i8  = dl<uint16_t>(d_i8.view(), nh);
            const auto   g_rec = dl<uint16_t>(d_rec.view(), nh);
            const auto   ref_f = pt::host_h(q.x, q.h0, q.inj, kT, rnd, false);  // exact F32-wire reference
            const auto   ref_w = pt::host_h(q.x, q.h0, q.inj, kT, rnd, true);   // BF16-wire reference
            size_t       nonfinite = 0;
            double       num = 0.0, den = 0.0;
            for (size_t i = 0; i < nh; ++i) {
                const float gv = b2f(g_i8[i]);
                if (!std::isfinite(gv)) ++nonfinite;
                const double dg = double(gv) - double(b2f(q.h0[i]));
                const double dr = double(b2f(ref_f[i])) - double(b2f(q.h0[i]));
                num += (dg - dr) * (dg - dr);
                den += dr * dr;
            }
            const double rel  = den > 0.0 ? std::sqrt(num / den) : 0.0;
            const bool   ok_w = pt::same_bytes(g_rec, ref_w);
            CHECK(nonfinite == 0u);
            CHECK(rel <= 3e-2);
            CHECK(ok_w);
            std::printf("  8K T=%u BF16 wire: eager INT8 nonfinite=%zu rel-L2(dh)=%.3e (<= 3e-2), recurrent wbf16 == host ref %s\n", kT,
                        nonfinite, rel, ok_w ? "BITEXACT" : "MISMATCH");
        }
        kp::p2p_set_prefill_mode_override_for_test(-1);
        kp::p2p_set_bulk_opt_override_for_test(-1);
        kp::p2p_set_sdma_bulk_p17_override_for_test(-1);
        kp::p2p_set_vec8_chunk_override_for_test(-1);
    }

    // ================================================================================================ WIDE (1wg, decode-sized state)
    kp::P2PAllReduceState sD;  // decode-sized, ONE 512-thread main-channel block (`ar_tiny_` shape)
    make_state(uint64_t(32) * kH * 4u, 1u, &sD);
    const auto nw  = rand_bf16(rng, size_t(kHc) * kH, 0.3);
    auto       dnw = dup(nw);
    constexpr float kEps = 1e-6f;
    // One fused launch on explicit views: mode = 1wg override (0 = multi-block), shard / wide / prefetch overrides.
    const auto norm_call = [&](kp::P2PAllReduceState& st, int mode, int shard, int wide, int pre, uint32_t T, bool rnd, bool wire,
                               const DeviceView& x, const DeviceView& h, const DeviceView& inj, const DeviceView& hn) {
        kp::p2p_set_1wg_override_for_test(mode);
        kp::p2p_set_1wg_shard_override_for_test(shard);
        kp::p2p_set_1wg_wide_p20_override_for_test(wide);
        kp::p2p_set_1wg_prefetch_override_for_test(pre);
        kp::P2PHcWriteNormArgs a;
        a.input      = x;
        a.h          = h;
        a.inj        = inj;
        a.norm_w     = dnw.view();
        a.hn         = hn;
        a.num_tokens = T;
        a.eps        = kEps;
        a.round_bf16 = rnd;
        a.wire_bf16  = wire;
        return kp::launch_p2p_allreduce_hc_write_norm(*gpu.st, st, a);
    };
    const auto reset_knobs = [&]() {
        kp::p2p_set_1wg_override_for_test(-1);
        kp::p2p_set_1wg_shard_override_for_test(-1);
        kp::p2p_set_1wg_wide_p20_override_for_test(-1);
        kp::p2p_set_1wg_prefetch_override_for_test(-1);
    };
    const auto seq_line = [&](kp::P2PAllReduceState& st, uint64_t off) {
        return dl<uint64_t>(st.ctrl.view(off, kp::kP2P1wgMaxIndices * 8u), kp::kP2P1wgMaxIndices);
    };

    // ---- dispatch predicate table (legacy tables unchanged) ----
    {
        bool ok = true;
        kp::p2p_set_1wg_shard_override_for_test(0);
        for (const int wide : {1, 0}) {
            kp::p2p_set_1wg_wide_p20_override_for_test(wide);
            for (const int mode : {0, 1, 2, 4}) {
                kp::p2p_set_1wg_override_for_test(mode);
                for (uint32_t T = 0; T <= 17u; ++T) {
                    const uint32_t g = pt::legacy_g(mode, T);
                    ok = ok && kp::p2p_hc_write_norm_1wg_blocks_per_token(T) == g &&
                         kp::p2p_hc_write_norm_1wg_effective_blocks_per_token(T) == g && kp::p2p_hc_write_norm_uses_1wg(T) == (g != 0u) &&
                         kp::p2p_hc_write_norm_uses_1wg_wide(sD, T) == (wide != 0 && (g == 1u || g == 2u));
                }
            }
        }
        kp::p2p_set_1wg_wide_p20_override_for_test(1);
        kp::p2p_set_1wg_override_for_test(2);
        kp::p2p_set_1wg_shard_override_for_test(1);  // shard calls keep their kernel
        for (uint32_t T = 1; T <= 16u; ++T) ok = ok && !kp::p2p_hc_write_norm_uses_1wg_wide(sD, T);
        reset_knobs();
        ok = ok && kp::p2p_1wg_wide_p20() == pt::env_on_unless_zero("MAGNETO_Q4_P2P_1WG_WIDE_P20");
        ok = ok && kp::p2p_8k_bulk_p20() == pt::env_on_unless_zero("MAGNETO_Q4_P2P_8K_BULK_P20");
        CHECK(ok);
        std::printf("  wide  dispatch predicate table (blocks_per_token / effective / uses_1wg unchanged): %s\n", ok ? "PASS" : "FAIL");
    }

    // ---- parity: wide ON == legacy OFF == multi-block == host; hn accuracy; seq1wg accounting ----
    {
        CHECK_OK(kp::p2p_allreduce_reset(*gpu.st, sD, *gpu.st, sD));
        std::vector<uint64_t> leg(kp::kP2P1wgMaxIndices, 0u);
        size_t                n_all = 0, n_ok = 0;
        double                max_rel = 0.0;
        int                   pre_flip = 0;
        for (const uint32_t T : {1u, 2u, 3u, 4u, 5u, 8u, 13u, 16u}) {
            for (const int mode : {2, 1}) {
                for (const bool wire : {false, true}) {
                    for (const bool rnd : {false, true}) {
                        const pt::NormIn q = pt::make_norm_in(rng, T);
                        auto h_on = dup(q.h0), h_off = dup(q.h0), h_mb = dup(q.h0);
                        auto n_on = dalloc(size_t(T) * kHc * kH * 4u), n_off = dalloc(size_t(T) * kHc * kH * 4u),
                             n_mb = dalloc(size_t(T) * kHc * kH * 4u);
                        const int pre = (pre_flip++ & 1);
                        CHECK_OK(norm_call(sD, mode, 0, 1, pre, T, rnd, wire, q.dx.view(), h_on.view(), q.dinj.view(), n_on.view()));
                        CHECK_OK(norm_call(sD, mode, 0, 0, pre, T, rnd, wire, q.dx.view(), h_off.view(), q.dinj.view(), n_off.view()));
                        CHECK_OK(norm_call(sD, 0, 0, 1, pre, T, rnd, wire, q.dx.view(), h_mb.view(), q.dinj.view(), n_mb.view()));
                        reset_knobs();
                        const uint32_t g = pt::legacy_g(mode, T);
                        for (uint32_t i = 0; i < T * g; ++i) leg[i] += 2u;  // wide ON + legacy OFF: same indices each
                        sync();
                        const size_t nh  = size_t(T) * kHc * kH;
                        const auto   a_h = dl<uint16_t>(h_on.view(), nh), b_h = dl<uint16_t>(h_off.view(), nh),
                                   c_h = dl<uint16_t>(h_mb.view(), nh);
                        const auto a_n = dl<float>(n_on.view(), nh), b_n = dl<float>(n_off.view(), nh), c_n = dl<float>(n_mb.view(), nh);
                        const auto ref = pt::host_h(q.x, q.h0, q.inj, T, rnd, wire);
                        const bool ok  = pt::same_bytes(a_h, ref) && pt::same_bytes(a_h, b_h) && pt::same_bytes(a_h, c_h) &&
                                        pt::same_bytes(a_n, b_n) && pt::same_bytes(a_n, c_n) && pt::hn_close(a_h, a_n, nw, T, kEps, &max_rel);
                        CHECK(ok);
                        if (!ok) {
                            std::fprintf(stderr, "  [FAIL] p20 wide T=%u mode=%d wire=%d rnd=%d pre=%d: h==ref %d, h on==off %d, hn on==off %d, "
                                                 "hn on==mb %d\n",
                                         T, mode, int(wire), int(rnd), pre, int(pt::same_bytes(a_h, ref)), int(pt::same_bytes(a_h, b_h)),
                                         int(pt::same_bytes(a_n, b_n)), int(pt::same_bytes(a_n, c_n)));
                        }
                        ++n_all;
                        n_ok += ok ? 1u : 0u;
                    }
                }
            }
        }
        err_clean(sD, "p20 wide parity");
        const auto sq = seq_line(sD, kp::kP2PCtrlSeq1wgOffset);
        CHECK(sq == leg);
        std::printf("  wide  ON == legacy 1wg == multi-block (h, hn) == host h', hn max rel %.2e vs double ref: %zu / %zu BITEXACT, "
                    "seq1wg accounting %s\n",
                    max_rel, n_ok, n_all, sq == leg ? "== legacy" : "MISMATCH");
    }

    // ---- rows_exact: one T-token wide call == T single-token wide calls ----
    {
        size_t n_all = 0, n_ok = 0;
        for (const uint32_t T : {4u, 8u, 16u}) {
            for (const bool wire : {false, true}) {
                for (const bool rnd : {false, true}) {
                    const pt::NormIn q  = pt::make_norm_in(rng, T);
                    const size_t     nh = size_t(T) * kHc * kH;
                    auto             hT = dup(q.h0), h1 = dup(q.h0);
                    auto             nT = dalloc(nh * 4u), n1 = dalloc(nh * 4u);
                    CHECK_OK(norm_call(sD, 2, 0, 1, 0, T, rnd, wire, q.dx.view(), hT.view(), q.dinj.view(), nT.view()));
                    for (uint32_t t = 0; t < T; ++t) {
                        const uint64_t xb = uint64_t(kH) * 4u, hb = uint64_t(kHc) * kH * 2u, ib = uint64_t(kHc) * 4u,
                                       nb = uint64_t(kHc) * kH * 4u;
                        CHECK_OK(norm_call(sD, 2, 0, 1, 0, 1u, rnd, wire, q.dx.view().slice(t * xb, xb), h1.view().slice(t * hb, hb),
                                           q.dinj.view().slice(t * ib, ib), n1.view().slice(t * nb, nb)));
                    }
                    reset_knobs();
                    sync();
                    const bool ok = pt::same_bytes(dl<uint16_t>(hT.view(), nh), dl<uint16_t>(h1.view(), nh)) &&
                                    pt::same_bytes(dl<float>(nT.view(), nh), dl<float>(n1.view(), nh));
                    CHECK(ok);
                    if (!ok) std::fprintf(stderr, "  [FAIL] p20 wide rows_exact T=%u wire=%d rnd=%d\n", T, int(wire), int(rnd));
                    ++n_all;
                    n_ok += ok ? 1u : 0u;
                }
            }
        }
        err_clean(sD, "p20 wide rows_exact");
        std::printf("  rows  wide T = 4 / 8 / 16 in one call == T x (T = 1) calls (h, hn): %zu / %zu BITEXACT\n", n_ok, n_all);
    }

    // ---- MIX: wide / legacy / mode 4 / shard / multi-block interleaved on one live state, no reset ----
    {
        CHECK_OK(kp::p2p_allreduce_reset(*gpu.st, sD, *gpu.st, sD));
        struct Call {
            int      mode, shard, wide;
            uint32_t T;
        };
        const std::vector<Call> calls = {{2, 0, 1, 1}, {2, 0, 0, 3},  {4, 0, 1, 4}, {2, 1, 1, 4}, {1, 0, 1, 8}, {2, 0, 1, 4},
                                         {0, 0, 1, 5}, {2, 0, 0, 16}, {4, 0, 1, 9}, {2, 1, 1, 2}, {2, 0, 1, 16}, {1, 0, 0, 2},
                                         {2, 0, 1, 2}, {2, 1, 0, 7}};
        std::vector<uint64_t>   leg(kp::kP2P1wgMaxIndices, 0u), shd(kp::kP2P1wgMaxIndices, 0u);
        bool                    ok = true;
        for (const bool wire : {true, false}) {
            const bool rnd = wire;  // MoE-like (BF16 wire + round) and mixer-like (F32 wire, exact) sequences
            struct Run {
                pt::NormIn   q;
                DeviceBuffer dh, dhn, rh, rhn;
            };
            std::vector<Run> runs(calls.size());
            for (size_t i = 0; i < calls.size(); ++i) {
                runs[i].q   = pt::make_norm_in(rng, calls[i].T);
                runs[i].dh  = dup(runs[i].q.h0);
                runs[i].rh  = dup(runs[i].q.h0);
                runs[i].dhn = dalloc(size_t(calls[i].T) * kHc * kH * 4u);
                runs[i].rhn = dalloc(size_t(calls[i].T) * kHc * kH * 4u);
            }
            for (size_t i = 0; i < calls.size(); ++i) {
                const Call& c = calls[i];
                CHECK_OK(norm_call(sD, c.mode, c.shard, c.wide, 0, c.T, rnd, wire, runs[i].q.dx.view(), runs[i].dh.view(),
                                   runs[i].q.dinj.view(), runs[i].dhn.view()));
                if (c.mode == 2 && c.shard != 0) {
                    for (uint32_t t = 0; t < c.T; ++t) {
                        ++shd[2u * t];
                        ++shd[2u * t + 1u];
                    }
                } else {
                    const uint32_t g = pt::legacy_g(c.mode, c.T);
                    for (uint32_t i2 = 0; i2 < c.T * g; ++i2) ++leg[i2];
                }
            }
            for (size_t i = 0; i < calls.size(); ++i) {  // multi-block references (main channel)
                CHECK_OK(norm_call(sD, 0, 0, 0, 0, calls[i].T, rnd, wire, runs[i].q.dx.view(), runs[i].rh.view(), runs[i].q.dinj.view(),
                                   runs[i].rhn.view()));
            }
            reset_knobs();
            sync();
            for (size_t i = 0; i < calls.size(); ++i) {
                const uint32_t T  = calls[i].T;
                const size_t   nh = size_t(T) * kHc * kH;
                const auto     hg = dl<uint16_t>(runs[i].dh.view(), nh);
                const bool     ci = pt::same_bytes(hg, pt::host_h(runs[i].q.x, runs[i].q.h0, runs[i].q.inj, T, rnd, wire)) &&
                                pt::same_bytes(hg, dl<uint16_t>(runs[i].rh.view(), nh)) &&
                                pt::same_bytes(dl<float>(runs[i].dhn.view(), nh), dl<float>(runs[i].rhn.view(), nh));
                if (!ci) std::fprintf(stderr, "  [FAIL] p20 mix call %zu (mode %d shard %d wide %d T %u wire %d)\n", i, calls[i].mode,
                                      calls[i].shard, calls[i].wide, T, int(wire));
                ok = ok && ci;
            }
        }
        err_clean(sD, "p20 wide mix");
        CHECK(ok);
        const bool seq_ok = seq_line(sD, kp::kP2PCtrlSeq1wgOffset) == leg && seq_line(sD, kp::kP2PCtrlSeq1wgShardOffset) == shd;
        CHECK(seq_ok);
        std::printf("  mix   wide / legacy / mode 4 / shard / multi-block interleaved, no reset: calls %s, seq lines %s\n",
                    ok ? "BITEXACT" : "MISMATCH", seq_ok ? "== expected" : "MISMATCH");
    }

    // ---- GRAPH: capture [wide T = 4 mixer F32 + wide T = 1 MoE BF16 round], replay x4 vs eager wide and eager legacy ----
    {
        CHECK_OK(kp::p2p_allreduce_reset(*gpu.st, sD, *gpu.st, sD));
        const uint32_t T1 = 4u, T2 = 1u;
        pt::NormIn     qa = pt::make_norm_in(rng, T1), qb = pt::make_norm_in(rng, T2);
        const size_t   na = size_t(T1) * kHc * kH, nb = size_t(T2) * kHc * kH;
        auto ga_h = dup(qa.h0), ga_n = dalloc(na * 4u), gb_h = dup(qb.h0), gb_n = dalloc(nb * 4u);  // graph buffers
        auto ea_h = dup(qa.h0), ea_n = dalloc(na * 4u), eb_h = dup(qb.h0), eb_n = dalloc(nb * 4u);  // eager wide
        auto la_h = dup(qa.h0), la_n = dalloc(na * 4u), lb_h = dup(qb.h0), lb_n = dalloc(nb * 4u);  // eager legacy
        // scratch for interleaved eager calls (T = 8 legacy mode 1, T = 3 wide)
        pt::NormIn sc = pt::make_norm_in(rng, 8u);
        auto       sc_h = dup(sc.h0), sc_n = dalloc(size_t(8) * kHc * kH * 4u);

        std::unique_ptr<HipGraphExec> exec;
        CHECK_OK(gpu.st->begin_capture());
        CHECK_OK(norm_call(sD, 2, 0, 1, 0, T1, false, false, qa.dx.view(), ga_h.view(), qa.dinj.view(), ga_n.view()));
        CHECK_OK(norm_call(sD, 2, 0, 1, 0, T2, true, true, qb.dx.view(), gb_h.view(), qb.dinj.view(), gb_n.view()));
        CHECK_OK(gpu.st->end_capture(&exec));
        reset_knobs();
        CHECK(exec != nullptr && exec->valid());
        if (exec != nullptr && exec->valid()) {
            bool ok = true;
            for (int rep = 0; rep < 4; ++rep) {
                for (auto& v : qa.x) v = static_cast<float>(rng.gauss() * 1.5);
                for (auto& v : qb.x) v = static_cast<float>(rng.gauss() * 1.5);
                upload_bytes(qa.dx.view(), qa.x.data(), qa.x.size() * 4u);
                upload_bytes(qb.dx.view(), qb.x.data(), qb.x.size() * 4u);
                for (DeviceBuffer* b : {&ga_h, &ea_h, &la_h}) upload_bytes(b->view(), qa.h0.data(), qa.h0.size() * 2u);
                for (DeviceBuffer* b : {&gb_h, &eb_h, &lb_h}) upload_bytes(b->view(), qb.h0.data(), qb.h0.size() * 2u);
                CHECK_OK(gpu.st->launch_graph(*exec));
                if ((rep & 1) == 0) {
                    CHECK_OK(norm_call(sD, 1, 0, 0, 0, 8u, false, false, sc.dx.view(), sc_h.view(), sc.dinj.view(), sc_n.view()));
                }
                CHECK_OK(norm_call(sD, 2, 0, 1, 0, 3u, true, true, sc.dx.view(), sc_h.view(), sc.dinj.view(), sc_n.view()));
                CHECK_OK(norm_call(sD, 2, 0, 1, 0, T1, false, false, qa.dx.view(), ea_h.view(), qa.dinj.view(), ea_n.view()));
                CHECK_OK(norm_call(sD, 2, 0, 1, 0, T2, true, true, qb.dx.view(), eb_h.view(), qb.dinj.view(), eb_n.view()));
                CHECK_OK(norm_call(sD, 2, 0, 0, 0, T1, false, false, qa.dx.view(), la_h.view(), qa.dinj.view(), la_n.view()));
                CHECK_OK(norm_call(sD, 2, 0, 0, 0, T2, true, true, qb.dx.view(), lb_h.view(), qb.dinj.view(), lb_n.view()));
                reset_knobs();
                sync();
                const auto gah = dl<uint16_t>(ga_h.view(), na), gbh = dl<uint16_t>(gb_h.view(), nb);
                const auto gan = dl<float>(ga_n.view(), na), gbn = dl<float>(gb_n.view(), nb);
                ok = ok && pt::same_bytes(gah, pt::host_h(qa.x, qa.h0, qa.inj, T1, false, false)) &&
                     pt::same_bytes(gbh, pt::host_h(qb.x, qb.h0, qb.inj, T2, true, true)) &&
                     pt::same_bytes(gah, dl<uint16_t>(ea_h.view(), na)) && pt::same_bytes(gah, dl<uint16_t>(la_h.view(), na)) &&
                     pt::same_bytes(gbh, dl<uint16_t>(eb_h.view(), nb)) && pt::same_bytes(gbh, dl<uint16_t>(lb_h.view(), nb)) &&
                     pt::same_bytes(gan, dl<float>(ea_n.view(), na)) && pt::same_bytes(gan, dl<float>(la_n.view(), na)) &&
                     pt::same_bytes(gbn, dl<float>(eb_n.view(), nb)) && pt::same_bytes(gbn, dl<float>(lb_n.view(), nb));
            }
            CHECK(ok);
            std::printf("  graph wide pair replay x4 (+ eager legacy / wide interleave) == eager wide == eager legacy == host: %s\n",
                        ok ? "BITEXACT" : "MISMATCH");
        }
        err_clean(sD, "p20 wide graph");
    }
    reset_knobs();
}
