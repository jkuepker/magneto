// models/qwen4/tests/test_p19_w4_engine.inc -- [p19-w4] engine / graph host policy: tail suffix extension, chain2 spec_k policy,
// TP=2 prefill reduce routing, EXL3 routed-MoE zero-fill elision, P19 env-flag rule.
//
// CPU ONLY (no /dev/kfd, NO <hip/...>). Not a standalone TU and it #includes nothing: it uses what `test_qwen4_cpu.cpp` already provides
// at file scope (CHECK, `using namespace magneto::qwen4`, "../src/qwen4_graph.hpp", <array>, <span>, <vector>, <cstdint>, <cstdio>,
// <algorithm>). Every function under test lives in `qwen4_graph.hpp` ([P19-W4] block); `qwen4_graph.cpp` / `qwen4_engine.cpp` call
// exactly those functions, so this file pins the production logic (there is no second copy of it here, except the brute-force
// REFERENCE matcher below, which is deliberately written independently).
//
// Wire it up in `test_qwen4_cpu.cpp` (Coordinator), next to `test_p18_w4_p2p_ple.inc`:
//
//     #include "test_p19_w4_engine.inc"       // file scope
//     ...
//     test_p19_w4_engine_cpu();                // in main(), with the other CPU sections
//
// Asserts:
//   FLAG.    `qwen4_p19_flag_on`: unset / empty / anything but the exact "0" => on.
//   SPEC_K.  chain2 OFF == the legacy pre-P19 line `clamp(min(req, min(15, block_size - 1)), 1, cap)` for every (req, block_size);
//            chain2 ON: 1 <= k <= min(chain2_cap, 15), request 0 means "the whole cap", an explicit request is honoured.
//   TAIL.    `qwen4_p19_tail_ext`: continuation of the most recent >= 6-token tail match over hist ++ draft; never crosses / drafts a
//            stop token; window bound; match_len backwards extension; cap / avail limits; the split point between `hist` and `draft`
//            never changes the result; agrees with an independent brute-force reference on pseudo-random small-alphabet streams.
//   ROOM.    `qwen4_p19_tail_room`.
//   ROUTE.   `qwen4_p19_prefill_reduce_route`: the legacy predicate (+ first failing reason); WHT6 wins over bulk INT8; MoE needs the permit.
//   FILLS.   `qwen4_p19_exl3_moe_fills_output`: true exactly when the SIMT / WMMA launchers cannot silently no-op.

static_assert(qwen4_p19_flag_on(nullptr));
static_assert(qwen4_p19_flag_on(""));
static_assert(qwen4_p19_flag_on("1"));
static_assert(qwen4_p19_flag_on("abc"));
static_assert(qwen4_p19_flag_on("00"));
static_assert(!qwen4_p19_flag_on("0"));
static_assert(qwen4_p19_dflash_spec_k(0u, 8u, false, 0u) == 7u);   // default request, 8-wide block => 7 drafts
static_assert(qwen4_p19_dflash_spec_k(0u, 8u, true, 15u) == 15u);  // chain2 default = the whole cap
static_assert(qwen4_p19_tail_room(0u, 15u) == 0u);
static_assert(qwen4_p19_tail_room(15u, 15u) == 0u);
static_assert(qwen4_p19_tail_room(7u, 15u) == 8u);

namespace p19w4_detail {

// The legacy `Qwen4Engine::init` line, verbatim.
inline uint32_t legacy_spec_k(uint32_t max_draft_k, uint32_t block_size) {
    const uint32_t cap = std::min<uint32_t>(kQ4MaxSpecRows, block_size - 1u);
    const uint32_t req = max_draft_k == 0u ? 7u : max_draft_k;
    return std::clamp<uint32_t>(std::min(req, cap), 1u, cap);
}

// Independent brute-force reference of the tail matcher over a flat sequence V.
inline uint32_t ref_tail(const std::vector<int32_t>& V, uint32_t cap, const std::vector<int32_t>& stop, size_t window,
                         int32_t* out, uint32_t* match_len) {
    const auto is_stop = [&](int32_t t) { return std::find(stop.begin(), stop.end(), t) != stop.end(); };
    const size_t N = V.size();
    *match_len     = 0u;
    if (cap == 0u || N < 7u) return 0u;
    for (size_t i = N - 6u; i < N; ++i) {
        if (is_stop(V[i])) return 0u;
    }
    for (size_t e = N - 2u; e >= 5u; --e) {
        if (window != 0u && N > window + 6u && e < N - 1u - window) break;
        bool eq = true;
        for (size_t j = 0; j < 6u; ++j) eq = eq && V[e - j] == V[N - 1u - j];
        if (!eq) continue;
        size_t L = 6u;
        while (L < 64u && L <= e && V[e - L] == V[N - 1u - L] && !is_stop(V[e - L])) ++L;
        const size_t avail = N - 1u - e;
        const size_t n     = std::min<size_t>({size_t(cap), size_t(16u), avail, L});
        uint32_t     w     = 0u;
        for (; w < n; ++w) {
            if (is_stop(V[e + 1u + w])) break;
            out[w] = V[e + 1u + w];
        }
        *match_len = uint32_t(L);
        return w;
    }
    return 0u;
}

}  // namespace p19w4_detail

[[maybe_unused]] static void test_p19_w4_engine_cpu() {
    std::printf("[p19-w4] engine / graph host policy (CPU)\n");
    const std::array<int32_t, 2> stop_arr{99, 98};
    const std::span<const int32_t> stops(stop_arr.data(), stop_arr.size());

    // ---- SPEC_K ----
    for (uint32_t bs = 2u; bs <= 24u; ++bs) {
        for (uint32_t req = 0u; req <= 20u; ++req) {
            CHECK(qwen4_p19_dflash_spec_k(req, bs, false, 0u) == p19w4_detail::legacy_spec_k(req, bs));
            CHECK(qwen4_p19_dflash_spec_k(req, bs, false, 15u) == p19w4_detail::legacy_spec_k(req, bs));  // cap ignored when off
            for (uint32_t c2 = 0u; c2 <= 40u; c2 += 5u) {
                const uint32_t k = qwen4_p19_dflash_spec_k(req, bs, true, c2);
                const uint32_t hw = std::min<uint32_t>(kQ4MaxSpecRows, kQ4GraphMaxRows - 1u);
                CHECK(k >= 1u && k <= hw);
                CHECK(k <= std::max<uint32_t>(std::min<uint32_t>(c2, hw), std::min<uint32_t>(bs - 1u, hw)));
                CHECK(k >= std::min<uint32_t>(p19w4_detail::legacy_spec_k(req, bs), 1u));
                if (req != 0u) CHECK(k <= req || k == 1u);                 // an explicit request is never exceeded
                if (req == 0u) CHECK(k == std::max<uint32_t>(std::min<uint32_t>(c2, hw), std::min<uint32_t>(bs - 1u, hw)));
            }
        }
    }
    CHECK(qwen4_p19_dflash_spec_k(0u, 8u, true, 11u) == 11u);
    CHECK(qwen4_p19_dflash_spec_k(9u, 8u, true, 11u) == 9u);
    CHECK(qwen4_p19_dflash_spec_k(99u, 8u, true, 99u) == 15u);
    CHECK(qwen4_p19_dflash_spec_k(0u, 8u, true, 0u) == 7u);  // chain2 without a cap degrades to the single block

    // ---- TAIL ----
    {
        // V = 10..19 | 50 51 | 10 11 12 [13 14 15 = draft]: the 6-token tail 10..15 occurred at indices 0..5.
        std::vector<int32_t> hist{10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 50, 51, 10, 11, 12};
        const std::vector<int32_t> draft{13, 14, 15};
        std::array<int32_t, 16>    out{};
        uint32_t                   ml = 0u;
        uint32_t n = qwen4_p19_tail_ext(hist, draft, 4u, stops, out.data(), 0u, &ml);
        CHECK(n == 4u && ml == 6u);
        CHECK(out[0] == 16 && out[1] == 17 && out[2] == 18 && out[3] == 19);
        n = qwen4_p19_tail_ext(hist, draft, 99u, stops, out.data(), 0u, &ml);  // bounded by match_len (6) / kQ4P19TailMaxOut
        CHECK(n == 6u);
        CHECK(qwen4_p19_tail_ext(hist, draft, 0u, stops, out.data()) == 0u);   // cap 0
        CHECK(qwen4_p19_tail_ext(hist, draft, 4u, stops, nullptr) == 0u);      // null out
        // window: the occurrence ends at index 5 of N = 18: it is inside a window of 17 (e >= N - 1 - 17 = 0), outside 11.
        CHECK(qwen4_p19_tail_ext(hist, draft, 4u, stops, out.data(), 17u) == 4u);
        CHECK(qwen4_p19_tail_ext(hist, draft, 4u, stops, out.data(), 11u) == 0u);
        // split independence: the same flat sequence as (hist, draft) with any split point.
        std::vector<int32_t> flat = hist;
        flat.insert(flat.end(), draft.begin(), draft.end());
        for (size_t split = 7u; split <= flat.size(); ++split) {
            std::array<int32_t, 16> o2{};
            const std::span<const int32_t> h2(flat.data(), split);
            const std::span<const int32_t> d2(flat.data() + split, flat.size() - split);
            CHECK(qwen4_p19_tail_ext(h2, d2, 4u, stops, o2.data()) == 4u);
            CHECK(o2[0] == 16 && o2[3] == 19);
        }
        // too short / no match
        CHECK(qwen4_p19_tail_ext(std::span<const int32_t>(hist.data(), 3u), std::span<const int32_t>(), 4u, stops, out.data()) == 0u);
        const std::vector<int32_t> nomatch{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12};
        CHECK(qwen4_p19_tail_ext(nomatch, std::span<const int32_t>(), 4u, stops, out.data()) == 0u);
    }
    {
        // stop token in the continuation: cut BEFORE it; right after the match => 0.
        std::vector<int32_t> hist{10, 11, 12, 13, 14, 15, 16, 99, 18, 50, 10, 11, 12, 13, 14};
        const std::vector<int32_t> draft{15};
        std::array<int32_t, 16>    out{};
        CHECK(qwen4_p19_tail_ext(hist, draft, 4u, stops, out.data()) == 1u && out[0] == 16);
        hist[6] = 98;  // stop directly after the matched suffix
        hist[7] = 17;
        CHECK(qwen4_p19_tail_ext(hist, draft, 4u, stops, out.data()) == 0u);
        // a stop token INSIDE the 6-token tail (here: the draft) never matches
        hist = {10, 11, 12, 13, 14, 15, 16, 17, 50, 10, 11, 12, 13, 14};
        const std::vector<int32_t> draft_stop{99};
        CHECK(qwen4_p19_tail_ext(hist, draft_stop, 4u, stops, out.data()) == 0u);
        // a stop token inside the earlier occurrence cannot match either (the tail equals it only if it contains the stop)
        hist = {10, 11, 99, 13, 14, 15, 16, 17, 50, 10, 11, 99, 13, 14};
        const std::vector<int32_t> draft_ok{15};
        CHECK(qwen4_p19_tail_ext(hist, draft_ok, 4u, stops, out.data()) == 0u);  // the tail (10 11 99 13 14 15) holds a stop
    }
    {
        // the MOST RECENT occurrence decides (continuations differ).
        const std::vector<int32_t> hist{1, 2, 3, 4, 5, 6, 70, 71, 72, 9, 1, 2, 3, 4, 5, 6, 80, 81, 82, 9, 1, 2, 3, 4, 5};
        const std::vector<int32_t> draft{6};
        std::array<int32_t, 16>    out{};
        CHECK(qwen4_p19_tail_ext(hist, draft, 3u, stops, out.data()) == 3u);
        CHECK(out[0] == 80 && out[1] == 81 && out[2] == 82);
    }
    {
        // self-overlapping (periodic) stream: avail limits the continuation to what really exists in V.
        const std::vector<int32_t> hist{1, 2, 3, 1, 2, 3, 1, 2, 3, 1, 2};
        const std::vector<int32_t> draft{3};
        std::array<int32_t, 16>    out{};
        uint32_t                   ml = 0u;
        const uint32_t             n  = qwen4_p19_tail_ext(hist, draft, 15u, stops, out.data(), 0u, &ml);
        CHECK(n >= 1u && n <= 15u);
        CHECK(out[0] == 1);
        CHECK(ml >= kQ4P19TailMinMatch);
    }
    {
        // pseudo-random small-alphabet streams: production == independent brute force, for every hist / draft split.
        uint64_t rng = 0x9E3779B97F4A7C15ull;
        const auto next = [&rng]() {
            rng = rng * 6364136223846793005ull + 1442695040888963407ull;
            return uint32_t(rng >> 33);
        };
        const std::vector<int32_t> stop_v{99, 98};
        for (int iter = 0; iter < 400; ++iter) {
            const uint32_t       alpha = 2u + (next() % 3u);  // 2..4 symbols: matches are frequent
            const size_t         len   = 8u + (next() % 90u);
            std::vector<int32_t> V(len);
            for (int32_t& t : V) t = int32_t(next() % alpha);
            if ((next() % 7u) == 0u) V[next() % len] = 99;  // occasional stop token
            const uint32_t cap = 1u + (next() % 15u);
            const size_t   win = (next() % 3u == 0u) ? size_t(4u + next() % 40u) : 0u;
            std::array<int32_t, 16> want{}, got{};
            uint32_t                wml = 0u, gml = 0u;
            const uint32_t          wn = p19w4_detail::ref_tail(V, cap, stop_v, win, want.data(), &wml);
            const size_t            split = 1u + (next() % (len - 1u));
            const uint32_t          gn =
                qwen4_p19_tail_ext(std::span<const int32_t>(V.data(), split), std::span<const int32_t>(V.data() + split, len - split),
                                   cap, std::span<const int32_t>(stop_v.data(), stop_v.size()), got.data(), win, &gml);
            CHECK(gn == wn);
            CHECK(gml == wml);
            for (uint32_t i = 0; i < wn && i < gn; ++i) CHECK(got[i] == want[i]);
        }
    }

    // ---- ROUTE ----
    {
        Qwen4P19ReduceIn in;
        in.tp2 = true; in.w14 = true; in.class_f = true; in.T = 8192u; in.hidden = 2048u; in.read_max = 16u;
        in.bulk_i8 = true;
        auto d = qwen4_p19_prefill_reduce_route(in);
        CHECK(d.route == Qwen4P19ReduceRoute::BulkI8 && d.why == Qwen4P19RouteWhy::Routed);
        in.wht6 = true;  // WHT6 wins over the INT8 bulk wire
        d = qwen4_p19_prefill_reduce_route(in);
        CHECK(d.route == Qwen4P19ReduceRoute::Wht6 && d.why == Qwen4P19RouteWhy::Routed);
        in.wht6 = false; in.bulk_i8 = false;  // the attn-reduce fall-through of the 8K profile: P2P predicates reject
        d = qwen4_p19_prefill_reduce_route(in);
        CHECK(d.route == Qwen4P19ReduceRoute::HcWrite && d.why == Qwen4P19RouteWhy::P2pUnsupported);
        in.bulk_i8 = true;
        {
            Qwen4P19ReduceIn x = in; x.tp2 = false;
            CHECK(qwen4_p19_prefill_reduce_route(x).why == Qwen4P19RouteWhy::NotTp2);
            x = in; x.recurrent = true;
            CHECK(qwen4_p19_prefill_reduce_route(x).why == Qwen4P19RouteWhy::Recurrent);
            x = in; x.d_exact = true;
            CHECK(qwen4_p19_prefill_reduce_route(x).why == Qwen4P19RouteWhy::DenseExact);
            x = in; x.T = 16u;  // T <= read_max
            CHECK(qwen4_p19_prefill_reduce_route(x).why == Qwen4P19RouteWhy::TokenRange);
            x = in; x.T = 65536u;
            CHECK(qwen4_p19_prefill_reduce_route(x).why == Qwen4P19RouteWhy::TokenRange);
            x = in; x.T = 17u;
            CHECK(qwen4_p19_prefill_reduce_route(x).route == Qwen4P19ReduceRoute::BulkI8);
            x = in; x.T = 65535u;
            CHECK(qwen4_p19_prefill_reduce_route(x).route == Qwen4P19ReduceRoute::BulkI8);
            x = in; x.hidden = 2052u;
            CHECK(qwen4_p19_prefill_reduce_route(x).why == Qwen4P19RouteWhy::HiddenAlign);
            x = in; x.w14 = false;
            CHECK(qwen4_p19_prefill_reduce_route(x).why == Qwen4P19RouteWhy::W14Off);
            x = in; x.class_f = false;
            CHECK(qwen4_p19_prefill_reduce_route(x).why == Qwen4P19RouteWhy::NoClassF);
            // MoE reduce: the permit is required (the consumer is the next layer's collapse); the attn reduce never needs it.
            x = in; x.need_permit = true; x.have_permit = false;
            CHECK(qwen4_p19_prefill_reduce_route(x).route == Qwen4P19ReduceRoute::HcWrite);
            CHECK(qwen4_p19_prefill_reduce_route(x).why == Qwen4P19RouteWhy::NoPermit);
            x.have_permit = true;
            CHECK(qwen4_p19_prefill_reduce_route(x).route == Qwen4P19ReduceRoute::BulkI8);
        }
        // every reason has a distinct, non-empty name and fits the once-log bitmask (3 phases x kQ4P19RouteWhyCount <= 32 bits)
        static_assert(3u * kQ4P19RouteWhyCount <= 32u);
        for (uint32_t i = 0u; i < kQ4P19RouteWhyCount; ++i) {
            const char* a = qwen4_p19_route_why_name(Qwen4P19RouteWhy(i));
            CHECK(a != nullptr && a[0] != '\0' && a[0] != '?');
            for (uint32_t j = i + 1u; j < kQ4P19RouteWhyCount; ++j) {
                CHECK(std::string(a) != std::string(qwen4_p19_route_why_name(Qwen4P19RouteWhy(j))));
            }
        }
    }

    // ---- FILLS ----
    {
        // Qwen4 shape: K = N = 2048, I = 128 (x TP-local), 4-bit gate/up/down, mul1 (2) or mul24 (3).
        CHECK(qwen4_p19_exl3_moe_fills_output(4u, 4u, 4u, 2u, 2u, 2u, 2048u, 512u, 2048u, 8192u, 8u));
        CHECK(qwen4_p19_exl3_moe_fills_output(5u, 5u, 4u, 3u, 3u, 3u, 2048u, 512u, 2048u, 1u, 8u));
        CHECK(qwen4_p19_exl3_moe_fills_output(4u, 5u, 5u, 2u, 2u, 2u, 2048u, 512u, 2048u, 64u, 8u));   // legacy mixed (4, 5)
        CHECK(qwen4_p19_exl3_moe_fills_output(5u, 4u, 6u, 2u, 2u, 2u, 2048u, 512u, 2048u, 64u, 8u));
        CHECK(!qwen4_p19_exl3_moe_fills_output(4u, 6u, 4u, 2u, 2u, 2u, 2048u, 512u, 2048u, 64u, 8u));  // mixed (4, 6) unsupported
        CHECK(!qwen4_p19_exl3_moe_fills_output(8u, 8u, 4u, 2u, 2u, 2u, 2048u, 512u, 2048u, 64u, 8u));  // 8-bit never in the MoE
        CHECK(!qwen4_p19_exl3_moe_fills_output(4u, 4u, 8u, 2u, 2u, 2u, 2048u, 512u, 2048u, 64u, 8u));
        CHECK(!qwen4_p19_exl3_moe_fills_output(4u, 4u, 4u, 2u, 3u, 2u, 2048u, 512u, 2048u, 64u, 8u));  // gate / up codebooks differ
        CHECK(!qwen4_p19_exl3_moe_fills_output(4u, 4u, 4u, 1u, 1u, 1u, 2048u, 512u, 2048u, 64u, 8u));  // unknown codebook
        CHECK(!qwen4_p19_exl3_moe_fills_output(4u, 4u, 4u, 2u, 2u, 4u, 2048u, 512u, 2048u, 64u, 8u));
        CHECK(!qwen4_p19_exl3_moe_fills_output(4u, 4u, 4u, 2u, 2u, 2u, 2000u, 512u, 2048u, 64u, 8u));  // K % 128
        CHECK(!qwen4_p19_exl3_moe_fills_output(4u, 4u, 4u, 2u, 2u, 2u, 2048u, 500u, 2048u, 64u, 8u));  // I % 128
        CHECK(!qwen4_p19_exl3_moe_fills_output(4u, 4u, 4u, 2u, 2u, 2u, 2048u, 512u, 2040u, 64u, 8u));  // N % 128
        CHECK(!qwen4_p19_exl3_moe_fills_output(4u, 4u, 4u, 2u, 2u, 2u, 2048u, 512u, 2048u, 0u, 8u));   // T == 0
        CHECK(!qwen4_p19_exl3_moe_fills_output(4u, 4u, 4u, 2u, 2u, 2u, 2048u, 512u, 2048u, 64u, 0u));   // topk == 0
        CHECK(!qwen4_p19_exl3_moe_fills_output(4u, 4u, 4u, 2u, 2u, 2u, 0u, 512u, 2048u, 64u, 8u));
    }
}
