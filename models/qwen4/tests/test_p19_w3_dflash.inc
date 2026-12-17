// models/qwen4/tests/test_p19_w3_dflash.inc -- [p19-w3] chained DFlash2 (R = 16 verify horizon on block_size = 8 drafters),
// hybrid tail extension, fused ingest RoPE / ring write.
//
// TWO sections, selected by the including TU. Not a standalone TU and it #includes nothing.
//
// (1) CPU SECTION (default; no /dev/kfd, no HIP). Uses only what `test_qwen4_cpu.cpp` already provides at file scope: CHECK,
//     `using namespace magneto::qwen4`, "../src/qwen4_dflash.hpp" (qwen4_dflash_effective_max_k, qwen4_dflash_chain2_*_ref,
//     Qwen4DFlashDrafter), "../src/qwen4_verify_util.hpp" (qwen4_hybrid_extend_tail, qwen4_hybrid_ext_tail_key), <array>,
//     <cstdio>, <cstdint>. Wire it up in `test_qwen4_cpu.cpp` (coordinator):
//
//         #include "test_p19_w3_dflash.inc"     // file scope, next to `test_p18_w3_dflash.inc`
//         ...
//         test_p19_w3_dflash_cpu();             // CPU: effective_max_k, chain2 prep / merge reference, ring bounds, hybrid ext
//
// (2) GPU SECTION (`#define MAGNETO_P19W3_DFLASH_GPU_SECTION 1` before the include; GPU TU only, label `gpu`). Helpers used:
//     CHECK, CHECK_OK, gpu.st, sync, dalloc, dup, dl, upload_bytes, f2b, k_dflash::hip_launch_dflash_qk_rope_write_ring,
//     k_dflash::DFlashStepParamsDev:
//
//         #define MAGNETO_P19W3_DFLASH_GPU_SECTION 1
//         #include "test_p19_w3_dflash.inc"     // in test_qwen4_kernels_gpu.cpp, next to test_p18_w3_dflash.inc
//         #undef MAGNETO_P19W3_DFLASH_GPU_SECTION
//         ...
//         test_p19_w3_dflash_gpu();             // GPU: chain2 prep / merge kernels vs the host reference, fused ingest RoPE 0-bit
//
// Not covered here (needs the real drafter + target on tatooine): Round 1 of a chained proposal == the plain k = 7 proposal bit
// for bit, graph == eager for the chain key, and the T = 0 parity / HipGraph hit-rate gates (`spec=off == spec=dflash`,
// c = 1 / 4, MAGNETO_Q4_DF_CHAIN2_P19 = 0 / 1, MAGNETO_Q4_DF_FUSE_P19 = 0 / 1) with the engine sizing spec_k_ from
// `Qwen4DFlashDrafter::effective_max_k`.
//
// Asserts (CPU):
//   MAXK.    effective_max_k: B - 1 single-round, 2 (B - 1) chained, capped at 15; B < 2 => 0. B = 8: 7 / 14.
//   PREP.    run_r2 only for nk1 == B - 1 with every id in-vocab and (unless ignore_eos) no stop id; anchor2 = ids1[B - 2] then,
//            else mask; anchor_pos2 = anchor_pos + B - 1 always.
//   MERGE.   !run_r2 leaves [nk | ids] untouched; run_r2 appends min(nk2, k - k1) Round-2 ids after the k1 Round-1 ids.
//   RING.    for B = 8 and every anchor_pos (incl. the 2112-slot wrap) the chained span fits the ring without aliasing, every
//            speculative row is >= anchor_pos, and Round 2 attends to Round 1's rows [anchor_pos, anchor_pos2).
//   EXT.     hybrid tail extension: neural prefix verbatim, count <= min(cap, 15), ext only after all nd neural ids, no-op for
//            nd == 0 / nd >= cap / disabled / null / empty ext; tail key = last 1..4 tokens of [anchor, neural..].

#if !defined(MAGNETO_P19W3_DFLASH_GPU_SECTION)  // ===================== CPU SECTION =====================

static_assert(qwen4_dflash_effective_max_k(8u, false) == 7u);
static_assert(qwen4_dflash_effective_max_k(8u, true) == 14u);
static_assert(qwen4_dflash_effective_max_k(16u, true) == 15u);   // capped at kQ4MaxSpecRows
static_assert(qwen4_dflash_effective_max_k(16u, false) == 15u);
static_assert(qwen4_dflash_effective_max_k(2u, true) == 2u);
static_assert(qwen4_dflash_effective_max_k(1u, true) == 0u);
static_assert(qwen4_dflash_effective_max_k(0u, false) == 0u);
static_assert(!qwen4_hybrid_ext_parse_env(nullptr) && !qwen4_hybrid_ext_parse_env("") && qwen4_hybrid_ext_parse_env("1") &&
              !qwen4_hybrid_ext_parse_env("0"));

[[maybe_unused]] static void test_p19_w3_dflash_cpu() {
    std::printf("[p19-w3] chained DFlash2 / hybrid tail extension (CPU)\n");

    // ---- MAXK ----
    for (uint32_t B = 0u; B <= 17u; ++B) {
        const uint32_t one = qwen4_dflash_effective_max_k(B, false);
        const uint32_t two = qwen4_dflash_effective_max_k(B, true);
        CHECK(one <= kQ4MaxSpecRows && two <= kQ4MaxSpecRows && two >= one);
        CHECK(B < 2u ? (one == 0u && two == 0u) : (one == std::min<uint32_t>(B - 1u, 15u)));
        if (B >= 2u) CHECK(two == std::min<uint32_t>(2u * (B - 1u), 15u));
        CHECK(two <= kMaxDraftTokens && two <= kQ4DfGateMaxM);
    }
    // env knob + test override (the default build reads MAGNETO_Q4_DF_CHAIN2_P19 once; the override wins)
    qwen4_dflash_set_chain2_p19_override_for_test(0);
    CHECK(!Qwen4DFlashDrafter::chain2_enabled_p19() && Qwen4DFlashDrafter::effective_max_k(8u) == 7u);
    CHECK(!chain2_enabled_p19() && effective_max_k(8u) == 7u);  // namespace-scope engine spellings
    qwen4_dflash_set_chain2_p19_override_for_test(1);
    CHECK(Qwen4DFlashDrafter::chain2_enabled_p19() && Qwen4DFlashDrafter::effective_max_k(8u) == 14u);
    CHECK(chain2_enabled_p19() && effective_max_k(8u) == 14u && effective_max_k(1u) == 0u);
    qwen4_dflash_set_chain2_p19_override_for_test(-1);
    // verify depth buckets stay inside the verify window for the chained depth (14 + anchor = 15 rows <= 16)
    for (uint32_t m = 0u; m <= 15u; ++m) CHECK(qwen4_dflash_bucket_verify_k(m, 14u) <= 14u);

    // ---- PREP ----
    constexpr uint32_t B = 8u, k1 = B - 1u, V = 248320u;
    constexpr int32_t  kMask = 248077;
    const int32_t      stops[3] = {kTokImEnd, kTokImEnd, kTokEndOfText};
    {
        const int32_t ids[k1] = {10, 11, 12, 13, 14, 15, 16};
        auto          p       = qwen4_dflash_chain2_prep_ref(k1, ids, B, 100u, kMask, V, false, stops, 3u);
        CHECK(p.run_r2 && p.anchor2 == 16 && p.anchor_pos2 == 107u);
        p = qwen4_dflash_chain2_prep_ref(k1 - 1u, ids, B, 100u, kMask, V, false, stops, 3u);  // short Round 1
        CHECK(!p.run_r2 && p.anchor2 == kMask && p.anchor_pos2 == 107u);
        p = qwen4_dflash_chain2_prep_ref(0u, ids, B, 0u, kMask, V, false, stops, 3u);
        CHECK(!p.run_r2 && p.anchor2 == kMask && p.anchor_pos2 == 7u);
        p = qwen4_dflash_chain2_prep_ref(99u, ids, B, 0u, kMask, V, false, stops, 3u);  // garbage nk word
        CHECK(!p.run_r2 && p.anchor2 == kMask);
        p = qwen4_dflash_chain2_prep_ref(k1, nullptr, B, 0u, kMask, V, false, stops, 3u);
        CHECK(!p.run_r2 && p.anchor2 == kMask);
        p = qwen4_dflash_chain2_prep_ref(1u, ids, 1u, 5u, kMask, V, false, stops, 3u);  // B = 1: never chains
        CHECK(!p.run_r2 && p.anchor_pos2 == 5u);
    }
    for (uint32_t at = 0u; at < k1; ++at) {  // a stop id anywhere blocks Round 2 unless ignore_eos
        for (const int32_t stop : {kTokImEnd, kTokEndOfText}) {
            int32_t ids[k1] = {1, 2, 3, 4, 5, 6, 7};
            ids[at]         = stop;
            auto p          = qwen4_dflash_chain2_prep_ref(k1, ids, B, 40u, kMask, V, false, stops, 3u);
            CHECK(!p.run_r2 && p.anchor2 == kMask);
            p = qwen4_dflash_chain2_prep_ref(k1, ids, B, 40u, kMask, V, true, stops, 3u);
            CHECK(p.run_r2 && p.anchor2 == ids[k1 - 1u] && p.anchor_pos2 == 47u);
        }
        int32_t bad[k1] = {1, 2, 3, 4, 5, 6, 7};  // out-of-vocab ids block Round 2 even with ignore_eos
        bad[at]         = (at & 1u) ? -1 : int32_t(V);
        CHECK(!qwen4_dflash_chain2_prep_ref(k1, bad, B, 0u, kMask, V, true, stops, 3u).run_r2);
    }
    {
        const int32_t ids[k1] = {1, 2, 3, 4, 5, 6, 7};
        CHECK(qwen4_dflash_chain2_prep_ref(k1, ids, B, 0u, kMask, V, false, nullptr, 0u).run_r2);  // no stop list
        static_assert([] {
            const int32_t s[1] = {9};
            const int32_t x[3] = {1, 2, 3};
            return qwen4_dflash_chain2_prep_ref(3u, x, 4u, 10u, 0, 100u, false, s, 1u).anchor2 == 3;
        }());
    }

    // ---- MERGE ----
    {
        int32_t        ids1[16] = {1, 2, 3, 4, 5, 6, 7, -5, -5, -5, -5, -5, -5, -5, -5, -5};
        const int32_t  ids2[16] = {21, 22, 23, 24, 25, 26, 27, 0, 0, 0, 0, 0, 0, 0, 0, 0};
        uint32_t       nk       = 7u;
        int32_t        save[16];
        for (uint32_t i = 0u; i < 16u; ++i) save[i] = ids1[i];
        CHECK(qwen4_dflash_chain2_merge_ref(false, k1, 14u, &nk, ids1, 7u, ids2) == 7u);  // !run_r2: untouched
        for (uint32_t i = 0u; i < 16u; ++i) CHECK(ids1[i] == save[i]);
        for (uint32_t ktot = k1 + 1u; ktot <= 14u; ++ktot) {
            for (uint32_t nk2 = 0u; nk2 <= 8u; ++nk2) {
                int32_t  o[16];
                for (uint32_t i = 0u; i < 16u; ++i) o[i] = save[i];
                uint32_t n  = 7u;
                const uint32_t r  = qwen4_dflash_chain2_merge_ref(true, k1, ktot, &n, o, nk2, ids2);
                const uint32_t n2 = std::min(nk2, ktot - k1);
                CHECK(r == n && n == k1 + n2 && n <= ktot);
                for (uint32_t i = 0u; i < k1; ++i) CHECK(o[i] == save[i]);         // Round-1 prefix verbatim
                for (uint32_t i = 0u; i < n2; ++i) CHECK(o[k1 + i] == ids2[i]);   // then Round 2 in order
                for (uint32_t i = k1 + n2; i < 16u; ++i) CHECK(o[i] == save[i]);  // nothing past nk written
            }
        }
        uint32_t n = 7u;
        CHECK(qwen4_dflash_chain2_merge_ref(true, k1, k1, &n, ids1, 7u, ids2) == 7u);  // k_total <= k1: no Round 2
    }

    // ---- RING: chained span bounds for B = 8, window 2048, kKvRingCap = 2112 ----
    {
        constexpr uint32_t W = 2048u, R = Qwen4DFlashDrafter::kKvRingCap;
        static_assert(2u * B - 1u <= R - W, "chained speculative rows fit the ring slack");
        for (uint32_t P = 0u; P < 3u * R; P += (P < 2200u ? 1u : 37u)) {
            const uint32_t P2      = P + k1;
            const uint32_t win_lo2 = P2 > W - 1u ? P2 - (W - 1u) : 0u;
            const uint32_t hi      = P2 + B;  // Round 2 reads [win_lo2, hi) and writes [P2, hi)
            CHECK(hi - win_lo2 <= R);         // read span never aliases itself in the ring
            CHECK(P2 >= P && hi - 1u == P + 2u * B - 2u);
            CHECK(win_lo2 <= P);              // Round 2 sees Round 1's rows [P, P2) (same window, causal: kp <= q_pos)
            // the highest speculative row aliases a position below every later window (later anchors are >= P)
            const uint32_t top = P + 2u * B - 2u;
            if (top >= R) CHECK(top - R + W <= P);
        }
    }

    // ---- EXT: hybrid tail extension ----
    {
        const int32_t nd_ids[15] = {101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111, 112, 113, 114, 115};
        const int32_t ex_ids[20] = {201, 202, 203, 204, 205, 206, 207, 208, 209, 210,
                                    211, 212, 213, 214, 215, 216, 217, 218, 219, 220};
        for (uint32_t cap = 0u; cap <= 20u; ++cap) {
            const uint32_t capc = std::min<uint32_t>(cap, kQ4MaxSpecRows);
            for (uint32_t nd = 0u; nd <= 15u; ++nd) {
                for (uint32_t ne = 0u; ne <= 20u; ++ne) {
                    for (int en = 0; en <= 1; ++en) {
                        const auto r = qwen4_hybrid_extend_tail(nd_ids, nd, ex_ids, ne, cap, en != 0);
                        const uint32_t keep = std::min(nd, capc);
                        CHECK(r.count <= capc && r.count >= keep);
                        for (uint32_t i = 0u; i < keep; ++i) CHECK(r.ids[i] == nd_ids[i]);  // neural prefix verbatim
                        const bool can = en != 0 && nd > 0u && nd < capc && ne > 0u;
                        CHECK(r.extended == (can ? std::min(ne, capc - nd) : 0u));
                        CHECK(r.count == keep + r.extended);
                        for (uint32_t i = 0u; i < r.extended; ++i) CHECK(r.ids[nd + i] == ex_ids[i]);
                        for (uint32_t i = r.count; i < kQ4MaxSpecRows; ++i) CHECK(r.ids[i] == 0);
                    }
                }
            }
        }
        // null / empty ext and null neural
        auto r = qwen4_hybrid_extend_tail(nd_ids, 3u, nullptr, 9u, 15u);
        CHECK(r.count == 3u && r.extended == 0u);
        r = qwen4_hybrid_extend_tail(nullptr, 3u, ex_ids, 9u, 15u);
        CHECK(r.count == 0u && r.extended == 0u);  // no neural draft => nothing to extend (abstain path is merge_drafts')
        static_assert(qwen4_hybrid_extend_tail(nullptr, 0u, nullptr, 0u, 15u).count == 0u);
        static_assert([] {
            const int32_t a[2] = {1, 2};
            const int32_t b[3] = {7, 8, 9};
            const auto    x    = qwen4_hybrid_extend_tail(a, 2u, b, 3u, 4u);
            return x.count == 4u && x.extended == 2u && x.ids[0] == 1 && x.ids[1] == 2 && x.ids[2] == 7 && x.ids[3] == 8;
        }());

        // tail key = last min(want, nd + 1) tokens of [anchor, neural..], oldest first
        int32_t key[kQ4HybridExtMaxKey] = {};
        CHECK(qwen4_hybrid_ext_tail_key(55, nd_ids, 0u, 4u, key) == 1u && key[0] == 55);
        CHECK(qwen4_hybrid_ext_tail_key(55, nd_ids, 2u, 4u, key) == 3u && key[0] == 55 && key[1] == 101 && key[2] == 102);
        CHECK(qwen4_hybrid_ext_tail_key(55, nd_ids, 7u, 4u, key) == 4u && key[0] == 104 && key[3] == 107);
        CHECK(qwen4_hybrid_ext_tail_key(55, nd_ids, 7u, 9u, key) == 4u);   // clamped to kQ4HybridExtMaxKey
        CHECK(qwen4_hybrid_ext_tail_key(55, nd_ids, 7u, 0u, key) == 1u && key[0] == 107);  // clamped to >= 1
        CHECK(qwen4_hybrid_ext_tail_key(55, nd_ids, 7u, 2u, nullptr) == 0u);
        CHECK(qwen4_hybrid_ext_tail_key(55, nullptr, 7u, 4u, key) == 1u && key[0] == 55);
    }
}

#else  // ===================== GPU SECTION (MAGNETO_P19W3_DFLASH_GPU_SECTION) =====================

// Byte-compares the chain2 prep / merge kernels against the pure host references over a grid of Round-1 outcomes (full / short /
// stop at every position / out-of-vocab / ignore_eos) and Round-2 outcomes (nk2 = 0..8, k_total = 8..14), including the full
// Round-2 step block (params words copied, anchor_pos + 7, anchor_tok, ids [anchor2, mask x 7, 0 x 8]) and the probs lanes.
[[maybe_unused]] static void test_p19_w3_chain2_glue_gpu() {
    namespace kp = magneto::qwen4::k_dflash_p19;
    std::printf("[p19-w3] k_dflash_chain2_prep_p19 / k_dflash_chain2_merge_p19 vs host reference\n");
    void* const        hs = gpu.st->native_handle();
    constexpr uint32_t B = 8u, k1 = B - 1u, V = 248320u;
    constexpr int32_t  kMask = 248077, kEos = 248046;
    const int32_t      stops[3] = {kEos, kTokImEnd, kTokEndOfText};

    DeviceBuffer d_s1 = dalloc(kp::kStepBytesP19), d_s2 = dalloc(kp::kChain2StepBytes);
    DeviceBuffer d_o1 = dalloc(256u), d_o2 = dalloc(256u);
    uint32_t     x = 2024u;
    auto         rnd = [&]() { return x = x * 1664525u + 1013904223u; };
    bool         all_ok = true;
    for (uint32_t c = 0u; c < 96u; ++c) {
        // Round-1 step block (params with recognisable words, ids [anchor, mask x 7, 0 ..])
        uint32_t s1[32] = {};
        for (uint32_t w = 0u; w < 16u; ++w) s1[w] = 0xA0000000u + w * 17u + c;
        s1[0] = 1000u + c * 13u;  // anchor_pos
        s1[2] = 4242u;            // anchor_tok
        // Round-1 packed output
        uint8_t  o1[256] = {};
        int32_t  ids1[16];
        float    pr1[16];
        for (uint32_t i = 0u; i < 16u; ++i) {
            ids1[i] = int32_t(rnd() % V);
            pr1[i]  = 0.5f + float(i);
        }
        uint32_t nk1 = (c % 4u == 3u) ? (rnd() % k1) : k1;
        if (c % 7u == 5u) ids1[c % k1] = stops[c % 3u];
        if (c % 11u == 9u) ids1[c % k1] = (c & 1u) ? -3 : int32_t(V + 5u);
        if (c % 13u == 12u) nk1 = 0xFFFFFFFFu;
        const uint32_t ig = (c / 2u) % 2u;
        std::memcpy(o1, &nk1, 4u);
        std::memcpy(o1 + kp::kOutIdsOffP19, ids1, sizeof(ids1));
        std::memcpy(o1 + kp::kOutProbsOffP19, pr1, sizeof(pr1));
        upload_bytes(d_s1.view(), s1, kp::kStepBytesP19);
        upload_bytes(d_o1.view(), o1, sizeof(o1));
        CHECK_OK(gpu.st->memset_async(d_s2.view(), 0xCDu, kp::kChain2StepBytes));
        CHECK(kp::launch_dflash_chain2_prep_p19(hs, d_s1.dev_ptr(), d_o1.dev_ptr(), d_s2.dev_ptr(), B, kMask, V, ig, stops[0],
                                                stops[1], stops[2]) == 0);
        sync();
        const auto s2 = dl<uint32_t>(d_s2.view(), kp::kChain2StepBytes / 4u);
        const auto p  = qwen4_dflash_chain2_prep_ref(nk1, ids1, B, s1[0], kMask, V, ig != 0u, stops, 3u);
        bool       ok = s2[0] == p.anchor_pos2 && s2[2] == uint32_t(p.anchor2) && s2[32] == (p.run_r2 ? 1u : 0u);
        for (uint32_t w = 0u; w < 16u; ++w) {
            if (w != 0u && w != 2u) ok = ok && s2[w] == s1[w];
        }
        for (uint32_t i = 0u; i < 16u; ++i) {
            const int32_t want = i == 0u ? p.anchor2 : (i < B ? kMask : 0);
            ok                 = ok && int32_t(s2[16u + i]) == want;
        }
        // merge, for a few (k_total, nk2)
        const uint32_t ktot = k1 + 1u + (c % k1);  // 8..14
        const uint32_t nk2  = rnd() % 9u;           // 0..8 (> k2 exercises the clamp)
        uint8_t        o2[256] = {};
        int32_t        ids2[16];
        float          pr2[16];
        for (uint32_t i = 0u; i < 16u; ++i) {
            ids2[i] = int32_t(rnd() % V);
            pr2[i]  = 100.0f + float(i);
        }
        std::memcpy(o2, &nk2, 4u);
        std::memcpy(o2 + kp::kOutIdsOffP19, ids2, sizeof(ids2));
        std::memcpy(o2 + kp::kOutProbsOffP19, pr2, sizeof(pr2));
        upload_bytes(d_o2.view(), o2, sizeof(o2));
        CHECK(kp::launch_dflash_chain2_merge_p19(hs, d_s2.dev_ptr(), d_o1.dev_ptr(), d_o2.dev_ptr(), k1, ktot) == 0);
        sync();
        const auto got = dl<uint8_t>(d_o1.view(), sizeof(o1));
        uint8_t    want[256];
        std::memcpy(want, o1, sizeof(o1));
        if (p.run_r2) {  // reference merge on the packed bytes (ids AND probs lanes)
            uint32_t n = nk1;
            int32_t  wi[16];
            std::memcpy(wi, ids1, sizeof(wi));
            qwen4_dflash_chain2_merge_ref(true, k1, ktot, &n, wi, nk2, ids2);
            const uint32_t n2 = std::min(nk2, ktot - k1);
            float          wp[16];
            std::memcpy(wp, pr1, sizeof(wp));
            for (uint32_t i = 0u; i < n2; ++i) wp[k1 + i] = pr2[i];
            std::memcpy(want, &n, 4u);
            std::memcpy(want + kp::kOutIdsOffP19, wi, sizeof(wi));
            std::memcpy(want + kp::kOutProbsOffP19, wp, sizeof(wp));
        }
        ok = ok && std::memcmp(got.data(), want, sizeof(want)) == 0;
        CHECK(ok);
        all_ok = all_ok && ok;
    }
    // invalid arguments: no launch, hipErrorInvalidValue (non-zero)
    CHECK(kp::launch_dflash_chain2_prep_p19(hs, d_s1.dev_ptr(), d_o1.dev_ptr(), d_s2.dev_ptr(), 1u, kMask, V, 0u, 0, 0, 0) != 0);
    CHECK(kp::launch_dflash_chain2_prep_p19(hs, d_s1.dev_ptr(), d_o1.dev_ptr(), d_s2.dev_ptr(), B, int32_t(V), V, 0u, 0, 0, 0) != 0);
    CHECK(kp::launch_dflash_chain2_merge_p19(hs, d_s2.dev_ptr(), d_o1.dev_ptr(), d_o2.dev_ptr(), k1, k1) != 0);
    CHECK(kp::launch_dflash_chain2_merge_p19(hs, d_s2.dev_ptr(), d_o1.dev_ptr(), d_o2.dev_ptr(), k1, 17u) != 0);
    std::printf("  %s  96 Round-1 / Round-2 cases: step block, run_r2 flag, merged [nk | ids | probs] bytes\n",
                all_ok ? "ok  " : "FAIL");
}

// Fused ingest RoPE / ring write (MAGNETO_Q4_DF_FUSE_P19) vs 5 per-layer core k_dflash_qk_rope_write_ring launches (has_q =
// false): ring bytes 0-bit-diff for M in {1, 7, 64, 256}, host pos0 and device step params (pos0 from d_step_params), and pos0
// next to the ring wrap; plus the launch counter and the invalid-argument contract.
[[maybe_unused]] static void test_p19_w3_fuse_rope_gpu() {
    namespace kp = magneto::qwen4::k_dflash_p19;
    std::printf("[p19-w3] fused ingest K-norm + RoPE + ring write (5 layers, ONE launch) vs per-layer core launches\n");
    void* const        hs = gpu.st->native_handle();
    constexpr uint32_t L = 5u, kvh = 2u, hd = 128u, kvd = kvh * hd, ring = 2112u;
    constexpr float    eps = 1e-6f, theta = 1.0e7f;
    const uint64_t     plane = uint64_t(ring) * kvd * 2u;
    uint32_t           x = 77u;
    auto               rnd = [&]() { x = x * 1664525u + 1013904223u; return float(int32_t(x >> 8) % 20001 - 10000) / 2500.0f; };

    std::vector<DeviceBuffer> norms;
    for (uint32_t l = 0u; l < L; ++l) {
        std::vector<uint16_t> w(hd);
        for (auto& v : w) v = f2b(0.5f + 0.25f * rnd());
        norms.push_back(dup(w));
    }
    bool all_ok = true;
    for (const uint32_t M : {1u, 7u, 64u, 256u}) {
        for (const uint32_t pos0 : {0u, 1000u, ring - 3u, 5000u}) {
            for (int use_dsp = 0; use_dsp <= 1; ++use_dsp) {
                const uint64_t        slice = uint64_t(M) * 2u * kvd;
                std::vector<uint16_t> kv(slice * L);
                for (auto& v : kv) v = f2b(rnd());
                DeviceBuffer d_kv = dup(kv);
                DeviceBuffer ref  = dalloc(plane * 2u * L), fus = dalloc(plane * 2u * L);
                DeviceBuffer dsp  = dalloc(sizeof(k_dflash::DFlashStepParamsDev));
                k_dflash::DFlashStepParamsDev sp{};
                sp.anchor_pos = pos0;
                upload_bytes(dsp.view(), &sp, sizeof(sp));
                const void* dp = use_dsp ? dsp.dev_ptr() : nullptr;
                const uint32_t hp = use_dsp ? 123456u : pos0;  // the host pos0 must be ignored when dsp is given
                kp::KvRopeLayersP19 fl{};
                for (uint32_t l = 0u; l < L; ++l) {
                    uint8_t* r0 = static_cast<uint8_t*>(ref.dev_ptr()) + uint64_t(l) * 2u * plane;
                    k_dflash::hip_launch_dflash_qk_rope_write_ring(
                        hs, static_cast<const uint16_t*>(d_kv.dev_ptr()) + uint64_t(l) * slice, nullptr, norms[l].dev_ptr(),
                        nullptr, r0, r0 + plane, M, hp, 16u, kvh, hd, ring, /*has_q=*/false, eps, theta, dp);
                    uint8_t* f0  = static_cast<uint8_t*>(fus.dev_ptr()) + uint64_t(l) * 2u * plane;
                    fl.k_norm[l] = norms[l].dev_ptr();
                    fl.k_ring[l] = f0;
                    fl.v_ring[l] = f0 + plane;
                }
                const uint64_t before = q4_dflash_fuse_p19_launches_for_test();
                CHECK(kp::launch_dflash_kv_rope_ring_layers_p19(hs, d_kv.dev_ptr(), slice, fl, L, M, hp, kvh, hd, ring, eps,
                                                                theta, dp) == 0);
                sync();
                CHECK(q4_dflash_fuse_p19_launches_for_test() == before + 1u);
                const auto a  = dl<uint8_t>(ref.view(), size_t(plane * 2u * L));
                const auto b  = dl<uint8_t>(fus.view(), size_t(plane * 2u * L));
                const bool ok = a == b;
                CHECK(ok);
                all_ok = all_ok && ok;
            }
        }
    }
    kp::KvRopeLayersP19 empty{};
    CHECK(kp::launch_dflash_kv_rope_ring_layers_p19(hs, nullptr, 0u, empty, 0u, 0u, 0u, kvh, hd, ring, eps, theta, nullptr) == 0);
    DeviceBuffer tmp = dalloc(4096u);
    CHECK(kp::launch_dflash_kv_rope_ring_layers_p19(hs, tmp.dev_ptr(), 0u, empty, 1u, 1u, 0u, kvh, hd, ring, eps, theta,
                                                    nullptr) != 0);  // null layer pointers
    CHECK(kp::launch_dflash_kv_rope_ring_layers_p19(hs, tmp.dev_ptr(), 0u, empty, 9u, 1u, 0u, kvh, hd, ring, eps, theta,
                                                    nullptr) != 0);  // > kMaxLayersP19
    std::printf("  %s  M x pos0 x {host, device} pos0: 5-layer ring bytes 0-bit-diff, one counted launch each\n",
                all_ok ? "ok  " : "FAIL");
}

[[maybe_unused]] void test_p19_w3_dflash_gpu() {
    test_p19_w3_chain2_glue_gpu();
    test_p19_w3_fuse_rope_gpu();
}

#endif  // MAGNETO_P19W3_DFLASH_GPU_SECTION
