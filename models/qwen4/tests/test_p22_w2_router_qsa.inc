// models/qwen4/tests/test_p22_w2_router_qsa.inc -- [P22-W2] MAGNETO_Q4_ROUTER_DEDUP_FUSE_P22 (router + top-k + W4A8 MoE dedup
// bucketing in ONE launch) and MAGNETO_Q4_GQA_DECODE_FUSE_P22 (QSA score + select, GQA split-K + combine, each in ONE launch) tests.
//
// Included inside the anonymous namespace of test_qwen4_kernels_gpu.cpp (after test_p21_*.inc). It uses the harness helpers `gpu`,
// `dalloc`, `dup`, `dl`, `upload_bytes`, `sync`, `CHECK`, `CHECK_OK`, `Rng`, `rand_bf16`, `f2b`, `make_batch`, `kSelStride`.
// Entry point: `void test_p22_w2_router_qsa_gpu();`. Self-contained (no helper from another .inc; every name is p22w2_-prefixed);
// every override it touches is restored to -1 on exit (RAII guard, also on early returns); launch counters are read as deltas.
//
// INTEGRATION (main(), coordinator):
//   * MAGNETO_Q4_GQA_DECODE_FUSE_P22 is default-ON inside the existing GQA / QSA entry points. It is 0-bit-diff, but to keep pre-P22
//     suites on their legacy dispatch add `qwen4_gqa_set_decode_fuse_p22_override_for_test(0);` next to the [P21] pins at start-up and
//     `qwen4_gqa_set_decode_fuse_p22_override_for_test(-1);` immediately before `test_p22_w2_router_qsa_gpu();` (call it LAST).
//   * MAGNETO_Q4_ROUTER_DEDUP_FUSE_P22 only acts through the new launch_q4_router_topk_dedup_p22: no pin needed.
//
// Router (E = 256, K = 2048, w15 router workspace zeroed ONCE, W4A8 MoE workspace image = done[256] zero + a byte pattern elsewhere):
//   R1. knob (-1 / 0 / 1, default on); W4MoeWs offsets (counts 1024, off 1051648, toff 1052928, sorted 1054208 at E = 256, N = 2048).
//   R2. fused == explicit P20 (launch_q4_router_topk_p20) bit for bit (logits, ids, weights) AND the WHOLE MoE workspace image ==
//       the host emulation of k_exl3_w4a8_moe_dedup_small applied to the pre-image with P20's ids (counts[0..1], off, toff, sorted
//       written; done[256], cursor, acc_i64, the guard tail and every other byte untouched): m = 2, 3, 4, 5, 7, 8, 12, 16 x tile 4 / 8
//       / 16 x {uniform, skewed (all tokens -> the same 8 tied experts), all-zero rows (ids 0..7), mixed}; topk 1 / 3 / 6, renorm off.
//       Router done[0..16] == 0 after every launch (self-reset); out_dedup_done == true; fused counter +1 per launch.
//   R3. rows_exact: fused m = 16 rows == P20 m = 1 on each token alone == fused m = 12 rows.
//   R4. fallbacks (out_dedup_done == false, counter unchanged, router outputs == P20, MoE image byte-identical to the pre-image):
//       knob 0, m = 1, null MoE view, workspace 4 B short, misaligned MoE view, tile 0 / 3 / 32, moe.n 0 / 100, out_dedup_done
//       nullptr; m = 17 -> InvalidArgument (no launch, flag false).
//   R5. HipGraph: fused capture ONCE (counter +1), 12 replays with fresh x (uniform / skewed / zero) written in place and the MoE
//       pre-image restored: replay == eager P20 + host dedup, router done[] == 0, counter unchanged by replays.
// GQA split-K + combine (Class X: launch_gqa_dense_attn_gate / launch_gqa_paged_attn_gate with rows_exact):
//   A1. knob -1 / 0 / 1; fused (k_gqa_attn_split<kMode, true>, no combine) == unfused bit for bit over T = 1, 2, 4, 8, 16 (+ T = 17:
//       not fused, counter 0), positions 0 .. 8192 (1 .. 9 splits, 2049 .. 2052 boundary), exact [0, pos] lists, strided sparse
//       lists, empty lists, slot -1 / pos -1 rows; (nq, nkv) = (8, 1), (16, 2), (8, 2); BF16 and FP8 E4M3 KV; split-K workspace
//       filled with 0xDEADBEEF before EVERY run (the counters must not live in scratch).
//   A2. rows_exact: fused T = 16 rows == each row alone (T = 1, fused).
//   A3. HipGraph: fused dense entry captured once at T = 4, 12 replays moving tok_pos across 1-split / multi-split and <= 2050 /
//       > 2050 with fresh q, dirty workspace == eager unfused, counter +1 at capture only.
// QSA score + select (launch_qsa_score_select_p18; QSA_7B_OPT pinned on):
//   Q1. fused (k_qsa_score_select_fused_p22) == score_opt + select_opt bit for bit: scores (NaN-prefilled), sel (garbage-prefilled),
//       sel_count; positions 0, 1, 63, 64, 2049 .. 2052, 3000, 4095, 4096, 8192, 16383, 16387 (n_c > 4096: global-key and binary
//       search paths), 20000, 20479; random keys with duplicated groups (ties) and an all-zero-key slot (all ties); host bounds
//       20480 / 4096 / 2100 (gx = 240 / 64 / 33) and 2000 (no score launch -> not fused); T = 1, 2, 3, 4, 8, 15, 16 (W12 pinned off:
//       fused; W12 pinned on: the WMMA score keeps running, not fused, still equal).
//   Q2. rows_exact: fused T = 16 rows == each row alone.
//   Q3. HipGraph: fused capture ONCE at T = 4, 12 replays with new tok_pos / tok_slot (dense <-> sparse, n_c > 4096) and new iq rows
//       == eager unfused, counter +1 at capture only.

} // namespace

#include "../kernels/qwen4_router.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

namespace magneto::qwen4 {
// [P22-W2] GQA / QSA decode fusion hooks (qwen4_gqa_qsa.hip; declared in qwen4_gqa_internal.hpp).
void     qwen4_gqa_set_decode_fuse_p22_override_for_test(int mode);
bool     q4_gqa_decode_fuse_p22_enabled() noexcept;
uint64_t qwen4_gqa_decode_fuse_p22_qsa_launches_for_test() noexcept;
uint64_t qwen4_gqa_decode_fuse_p22_attn_launches_for_test() noexcept;
void     qwen4_gqa_reset_decode_fuse_p22_launches_for_test() noexcept;
// Pre-P22 hooks used here (duplicate declarations of hooks declared elsewhere are legal and match).
void     qwen4_router_set_no_split_p20_override_for_test(int mode);
Status   launch_q4_router_topk_p20(HipStream& stream, const DeviceView& x, const DeviceView& w, const DeviceView& lg,
                                   const DeviceView& ids, const DeviceView& wts, const DeviceView& wmma_ws, uint32_t m,
                                   uint32_t n, uint32_t k, uint32_t topk, bool renorm);
void     qsa_set_7b_opt_override_for_test(int mode);
void     qsa_set_w12_override_for_test(int mode);
} // namespace magneto::qwen4

namespace {

// Every override this file touches back to -1 (env / default).
[[maybe_unused]] void p22w2_reset_all() {
    qwen4_router_set_dedup_fuse_p22_override_for_test(-1);
    qwen4_gqa_set_decode_fuse_p22_override_for_test(-1);
    qsa_set_7b_opt_override_for_test(-1);
    qsa_set_w12_override_for_test(-1);
}

struct P22w2Guard {
    P22w2Guard()                             = default;
    P22w2Guard(const P22w2Guard&)            = delete;
    P22w2Guard& operator=(const P22w2Guard&) = delete;
    ~P22w2Guard() { p22w2_reset_all(); }
};

// Quiet bitwise compare (one CHECK; prints the first differing byte on failure only).
[[maybe_unused]] bool p22w2_same(const std::string& what, const void* a, const void* b, size_t bytes) {
    const bool ok = (bytes == 0u) || std::memcmp(a, b, bytes) == 0;
    CHECK(ok);
    if (!ok) {
        const auto* pa = static_cast<const uint8_t*>(a);
        const auto* pb = static_cast<const uint8_t*>(b);
        size_t      i  = 0;
        while (i < bytes && pa[i] == pb[i]) ++i;
        std::fprintf(stderr, "  p22w2 MISMATCH [%s]: first diff at byte %zu of %zu (0x%02x vs 0x%02x)\n", what.c_str(), i, bytes,
                     static_cast<unsigned>(pa[i]), static_cast<unsigned>(pb[i]));
    }
    return ok;
}

template <class V>
bool p22w2_same_vec(const std::string& what, const V& a, const V& b) {
    if (a.size() != b.size()) {
        CHECK(a.size() == b.size());
        std::fprintf(stderr, "  p22w2 SIZE MISMATCH [%s]: %zu vs %zu\n", what.c_str(), a.size(), b.size());
        return false;
    }
    return p22w2_same(what, a.data(), b.data(), a.size() * sizeof(a[0]));
}

// =====================================================================================================================
// Router + dedup
// =====================================================================================================================

// Host emulation of k_exl3_w4a8_moe_dedup_small (128 threads, one per pair slot, P <= 128) applied to a byte image of the W4A8 MoE
// workspace: exactly the words the kernel stores (sorted[pos], off[u], toff[u], counts[0], counts[1]).
[[maybe_unused]] void p22w2_dedup_ref(std::vector<uint8_t>& img, const Q4RouterDedupP22Layout& L, const int32_t* ids, uint32_t P,
                                      uint32_t E, uint32_t tile) {
    constexpr uint32_t kP = kQ4RouterDedupP22MaxP;
    int32_t            s_id[kP];
    uint32_t           s_lead[kP], pos_t[kP], rank_t[kP], cnt_t[kP];
    for (uint32_t t = 0u; t < kP; ++t) {
        int32_t eid = -1;
        if (t < P) {
            const int32_t v = ids[t];
            eid             = (v >= 0 && static_cast<uint32_t>(v) < E) ? v : -1;
        }
        s_id[t]   = eid;
        s_lead[t] = 0u;
        pos_t[t] = rank_t[t] = cnt_t[t] = 0u;
    }
    const auto put = [&](uint64_t off, uint32_t v) { std::memcpy(img.data() + off, &v, 4u); };
    for (uint32_t t = 0u; t < kP; ++t) {  // phase 1: grouped position, sorted[], tile leaders
        const int32_t eid = s_id[t];
        if (eid < 0) continue;
        uint32_t pos = 0u, rank = 0u, cnt = 0u;
        for (uint32_t q = 0u; q < P; ++q) {
            const int32_t o = s_id[q];
            pos += (o >= 0 && o < eid) ? 1u : 0u;
            rank += (o == eid && q < t) ? 1u : 0u;
            cnt += (o == eid) ? 1u : 0u;
        }
        pos += rank;
        put(L.sorted + 4u * uint64_t(pos), t);
        if ((rank % tile) == 0u) s_lead[pos] = 1u;
        pos_t[t]  = pos;
        rank_t[t] = rank;
        cnt_t[t]  = cnt;
    }
    for (uint32_t t = 0u; t < kP; ++t) {  // phase 2: tile records
        if (s_id[t] < 0 || (rank_t[t] % tile) != 0u) continue;
        uint32_t u = 0u;
        for (uint32_t q = 0u; q < pos_t[t]; ++q) u += s_lead[q];
        const uint32_t rem = cnt_t[t] - rank_t[t];
        put(L.off + 4u * uint64_t(u), static_cast<uint32_t>(s_id[t]));
        put(L.toff + 4u * uint64_t(u), pos_t[t] | (std::min(rem, tile) << 16));
    }
    uint32_t total = 0u, n_valid = 0u;
    for (uint32_t q = 0u; q < kP; ++q) {
        total += s_lead[q];
        n_valid += (s_id[q] >= 0) ? 1u : 0u;
    }
    put(L.counts, total);
    put(L.counts + 4u, n_valid);
}

struct P22w2Rt {
    std::vector<float>   lg;
    std::vector<int32_t> ids;
    std::vector<float>   wts;
    std::vector<uint8_t> moe;  // MoE workspace image after the launch
    bool                 ok   = false;
    bool                 done = false;
    uint64_t             fused = 0;  // fused-launch counter delta
};

[[maybe_unused]] void p22w2_test_router() {
    std::printf("[p22-w2] ROUTER_DEDUP_FUSE_P22 (k_q4_router_topk_dedup_p22 = P20 + dedup_small in the 16th arriver): == P20 + "
                "dedup_small bit for bit, rows_exact, fallbacks, HipGraph\n");
    P22w2Guard guard;
    p22w2_reset_all();

    // ---- R1. knob + layout ----
    qwen4_router_set_dedup_fuse_p22_override_for_test(0);
    CHECK(!q4_router_dedup_fuse_p22_enabled());
    qwen4_router_set_dedup_fuse_p22_override_for_test(1);
    CHECK(q4_router_dedup_fuse_p22_enabled());
    qwen4_router_set_dedup_fuse_p22_override_for_test(-1);
    if (std::getenv("MAGNETO_Q4_ROUTER_DEDUP_FUSE_P22") == nullptr) CHECK(q4_router_dedup_fuse_p22_enabled());

    constexpr uint32_t E = 256u, K = 2048u, kMax = 16u, kTopk = 8u;
    const Q4RouterDedupP22Layout L = q4_router_dedup_p22_layout(E, K, kQ4RouterDedupP22MaxP);  // N = hidden = 2048
    CHECK(L.counts == 1024u && L.off == 1051648u && L.toff == 1052928u && L.sorted == 1054208u && L.end == 1054208u + 512u);
    CHECK(q4_router_dedup_p22_tile_ok(4u) && q4_router_dedup_p22_tile_ok(8u) && q4_router_dedup_p22_tile_ok(16u) &&
          !q4_router_dedup_p22_tile_ok(0u) && !q4_router_dedup_p22_tile_ok(3u) && !q4_router_dedup_p22_tile_ok(32u));

    const uint64_t       moe_bytes = q4_align256(L.end) + 4096u;  // + an untouched guard tail
    std::vector<uint8_t> img0(moe_bytes);
    for (size_t i = 0; i < img0.size(); ++i) img0[i] = (i < 1024u) ? uint8_t(0u) : uint8_t((i * 131u + 7u) & 0xFFu);
    auto           dmoe      = dalloc(moe_bytes, false);
    const uint64_t rws_bytes = q4_router_wmma_fused_w15_ws_bytes();
    const uint64_t done_off  = 65536u;
    CHECK(rws_bytes == done_off + 17u * 4u);
    auto rws = dalloc(rws_bytes);  // zeroed ONCE: every launch below relies on the self-reset contract

    Rng  rg(0x22B2D3D0ULL);
    auto dw = dup(rand_bf16(rg, size_t(E) * K, 0.02));
    // Skewed weights: 8 hot experts with IDENTICAL rows (a constant-1.0 x row gives them identical dominant logits: tie order).
    std::vector<uint16_t> wsk     = rand_bf16(rg, size_t(E) * K, 0.02);
    const uint32_t        hot[8] = {5u, 17u, 33u, 64u, 99u, 128u, 200u, 255u};
    for (const uint32_t e : hot) {
        for (size_t i = 0; i < K; ++i) wsk[size_t(e) * K + i] = f2b(0.01f);
    }
    auto dwsk = dup(wsk);

    const size_t          rows = kMax + 1u;  // 17 rows (m = 17 argument check)
    std::vector<uint16_t> xr   = rand_bf16(rg, rows * K, 1.0);
    std::vector<uint16_t> xs(rows * K, f2b(1.0f));
    std::vector<uint16_t> xz(rows * K, uint16_t(0u));
    std::vector<uint16_t> xm = xr;
    for (size_t t = 0; t < rows; ++t) {
        for (size_t i = 0; i < K; ++i) {
            if (t % 2u == 1u) xm[t * K + i] = f2b(1.0f);
            if (t == 3u || t == 11u) xm[t * K + i] = 0u;
        }
    }
    auto dxr = dup(xr), dxs = dup(xs), dxz = dup(xz), dxm = dup(xm);
    sync();

    const auto router_done_zero = [&](const std::string& what) {
        const auto d = dl<uint32_t>(rws.view(done_off, 17u * 4u), 17u);
        const bool z = std::all_of(d.begin(), d.end(), [](uint32_t v) { return v == 0u; });
        if (!z) std::fprintf(stderr, "  p22w2 router: w15 done[] not self-reset after %s\n", what.c_str());
        CHECK(z);
    };

    // fused == false: explicit unfused P20 (the baseline); true: launch_q4_router_topk_dedup_p22 with the knob forced to `knob`.
    const auto run = [&](const DeviceView& wv, const DeviceView& xv, uint32_t m, uint32_t topk, bool renorm, bool fused,
                         const Q4RouterDedupP22Moe& moe, int knob, bool pass_flag, const std::string& what) {
        P22w2Rt o;
        auto    dlg = dalloc(rows * E * 4u, false), di = dalloc(rows * kTopk * 4u, false), dwt = dalloc(rows * kTopk * 4u, false);
        CHECK_OK(gpu.st->memset_async(dlg.view(), 0xA5, dlg.size()));
        CHECK_OK(gpu.st->memset_async(di.view(), 0xA5, di.size()));
        CHECK_OK(gpu.st->memset_async(dwt.view(), 0xA5, dwt.size()));
        upload_bytes(dmoe.view(), img0.data(), img0.size());
        const uint64_t c0 = q4_router_dedup_fuse_p22_launches_for_test();
        Status         st;
        if (!fused) {
            st = launch_q4_router_topk_p20(*gpu.st, xv, wv, dlg.view(), di.view(), dwt.view(), rws.view(), m, E, K, topk, renorm);
        } else {
            bool flag = true;  // must be cleared by the launcher on every non-fused outcome
            qwen4_router_set_dedup_fuse_p22_override_for_test(knob);
            st = launch_q4_router_topk_dedup_p22(*gpu.st, xv, wv, dlg.view(), di.view(), dwt.view(), rws.view(), m, E, K, topk,
                                                 renorm, moe, pass_flag ? &flag : nullptr);
            qwen4_router_set_dedup_fuse_p22_override_for_test(-1);
            o.done = pass_flag && flag;
        }
        o.ok    = st.ok();
        o.fused = q4_router_dedup_fuse_p22_launches_for_test() - c0;
        sync();
        router_done_zero(what);
        if (o.ok) {
            o.lg  = dl<float>(dlg.view(), size_t(m) * E);
            o.ids = dl<int32_t>(di.view(), size_t(m) * topk);
            o.wts = dl<float>(dwt.view(), size_t(m) * topk);
        }
        o.moe = dl<uint8_t>(dmoe.view(), moe_bytes);
        return o;
    };
    const auto xrows = [&](const DeviceBuffer& dx, uint32_t t0, uint32_t m) {
        return dx.view(uint64_t(t0) * K * 2u, uint64_t(m) * K * 2u);
    };
    const auto same_router = [&](const std::string& tag, const P22w2Rt& a, size_t a0, const P22w2Rt& b, size_t b0, size_t n,
                                 uint32_t topk) {
        CHECK(a.ok && b.ok && a.lg.size() >= (a0 + n) * E && b.lg.size() >= (b0 + n) * E);
        if (!(a.ok && b.ok && a.lg.size() >= (a0 + n) * E && b.lg.size() >= (b0 + n) * E)) return;
        p22w2_same("logits" + tag, &a.lg[a0 * E], &b.lg[b0 * E], n * E * 4u);
        p22w2_same("ids" + tag, &a.ids[a0 * topk], &b.ids[b0 * topk], n * topk * 4u);
        p22w2_same("weights" + tag, &a.wts[a0 * topk], &b.wts[b0 * topk], n * topk * 4u);
    };

    struct Dist {
        const char*         name;
        const DeviceBuffer* x;
        const DeviceBuffer* w;
        bool                same8;  // every token selects the same 8 experts
    };
    const Dist dists[] = {{"uniform", &dxr, &dw, false},
                          {"skewed-8hot-ties", &dxs, &dwsk, true},
                          {"all-zero-rows", &dxz, &dw, true},
                          {"mixed", &dxm, &dwsk, false}};

    // ---- R2. fused == P20 + dedup_small (whole MoE workspace image) ----
    size_t n_cases = 0;
    for (const Dist& d : dists) {
        for (const uint32_t m : {2u, 3u, 4u, 5u, 7u, 8u, 12u, 16u}) {
            const std::string tg   = std::string(" ") + d.name + " m=" + std::to_string(m);
            const P22w2Rt     base = run(d.w->view(), xrows(*d.x, 0u, m), m, kTopk, true, false, Q4RouterDedupP22Moe{}, -1, true,
                                         "P20" + tg);
            CHECK(base.ok && p22w2_same_vec("P20 leaves the MoE ws untouched" + tg, base.moe, img0));
            for (const uint32_t tile : {4u, 8u, 16u}) {
                const std::string   tt = tg + " tile=" + std::to_string(tile);
                Q4RouterDedupP22Moe moe;
                moe.ws   = dmoe.view();
                moe.n    = K;
                moe.tile = tile;
                const P22w2Rt f = run(d.w->view(), xrows(*d.x, 0u, m), m, kTopk, true, true, moe, 1, true, "fused" + tt);
                CHECK(f.ok && f.done && f.fused == 1u);
                same_router(" fused vs P20" + tt, f, 0u, base, 0u, m, kTopk);
                std::vector<uint8_t> ref = img0;
                if (base.ok) p22w2_dedup_ref(ref, L, base.ids.data(), m * kTopk, E, tile);
                p22w2_same_vec("MoE ws image vs dedup_small" + tt, f.moe, ref);
                if (d.same8 && f.moe.size() == moe_bytes) {
                    uint32_t U = 0u, nv = 0u;
                    std::memcpy(&U, f.moe.data() + L.counts, 4u);
                    std::memcpy(&nv, f.moe.data() + L.counts + 4u, 4u);
                    CHECK(U == 8u * ((m + tile - 1u) / tile) && nv == m * kTopk);
                }
                ++n_cases;
            }
        }
    }
    // topk = 1 / 3 / 6 (P not a multiple of 8), renorm off
    for (const uint32_t topk : {1u, 3u, 6u}) {
        for (const uint32_t m : {3u, 16u}) {
            const std::string tg   = " topk=" + std::to_string(topk) + " m=" + std::to_string(m) + " no-renorm";
            const P22w2Rt     base = run(dw.view(), xrows(dxm, 0u, m), m, topk, false, false, Q4RouterDedupP22Moe{}, -1, true,
                                         "P20" + tg);
            Q4RouterDedupP22Moe moe;
            moe.ws   = dmoe.view();
            moe.n    = K;
            moe.tile = 4u;
            const P22w2Rt f = run(dw.view(), xrows(dxm, 0u, m), m, topk, false, true, moe, 1, true, "fused" + tg);
            CHECK(f.ok && f.done && f.fused == 1u);
            same_router(" fused vs P20" + tg, f, 0u, base, 0u, m, topk);
            std::vector<uint8_t> ref = img0;
            if (base.ok) p22w2_dedup_ref(ref, L, base.ids.data(), m * topk, E, 4u);
            p22w2_same_vec("MoE ws image vs dedup_small" + tg, f.moe, ref);
            ++n_cases;
        }
    }
    std::printf("  info fused router + dedup vs P20 + dedup_small: %zu cases compared bit for bit (failures reported above)\n",
                n_cases);

    // ---- R3. rows_exact ----
    {
        Q4RouterDedupP22Moe moe;
        moe.ws   = dmoe.view();
        moe.n    = K;
        moe.tile = 8u;
        for (const Dist* d : {&dists[0], &dists[3]}) {
            const std::string tg  = std::string(" rows_exact ") + d->name;
            const P22w2Rt     f16 = run(d->w->view(), xrows(*d->x, 0u, kMax), kMax, kTopk, true, true, moe, 1, true, "fused16" + tg);
            const P22w2Rt     f12 = run(d->w->view(), xrows(*d->x, 0u, 12u), 12u, kTopk, true, true, moe, 1, true, "fused12" + tg);
            CHECK(f16.done && f12.done);
            same_router(tg + " fused m=12 vs fused m=16", f12, 0u, f16, 0u, 12u, kTopk);
            for (uint32_t t = 0u; t < kMax; ++t) {
                const P22w2Rt solo = run(d->w->view(), xrows(*d->x, t, 1u), 1u, kTopk, true, false, Q4RouterDedupP22Moe{}, -1, true,
                                         "P20 solo" + tg);
                same_router(tg + " token " + std::to_string(t) + " fused m=16 vs P20 alone", f16, t, solo, 0u, 1u, kTopk);
            }
        }
    }

    // ---- R4. fallbacks: flag false, counter unchanged, outputs == P20, MoE image untouched ----
    {
        constexpr uint32_t m    = 8u;
        const P22w2Rt      base = run(dw.view(), xrows(dxr, 0u, m), m, kTopk, true, false, Q4RouterDedupP22Moe{}, -1, true, "P20 fb");
        Q4RouterDedupP22Moe good;
        good.ws   = dmoe.view();
        good.n    = K;
        good.tile = 4u;
        const auto fb = [&](const std::string& what, const Q4RouterDedupP22Moe& moe, int knob, bool pass_flag, uint32_t mm) {
            const P22w2Rt f = run(dw.view(), xrows(dxr, 0u, mm), mm, kTopk, true, true, moe, knob, pass_flag, "fallback " + what);
            CHECK(f.ok && !f.done && f.fused == 0u);
            if (mm == m) same_router(" fallback " + what + " vs P20", f, 0u, base, 0u, m, kTopk);
            p22w2_same_vec("fallback " + what + ": MoE ws untouched", f.moe, img0);
        };
        fb("knob 0", good, 0, true, m);
        {
            const P22w2Rt solo = run(dw.view(), xrows(dxr, 0u, 1u), 1u, kTopk, true, false, Q4RouterDedupP22Moe{}, -1, true, "P20 m=1");
            const P22w2Rt f1   = run(dw.view(), xrows(dxr, 0u, 1u), 1u, kTopk, true, true, good, 1, true, "fallback m=1");
            CHECK(f1.ok && !f1.done && f1.fused == 0u);
            same_router(" fallback m=1 vs P20", f1, 0u, solo, 0u, 1u, kTopk);
            p22w2_same_vec("fallback m=1: MoE ws untouched", f1.moe, img0);
        }
        Q4RouterDedupP22Moe bad = good;
        bad.ws                  = DeviceView{};
        fb("null MoE ws", bad, 1, true, m);
        bad    = good;
        bad.ws = dmoe.view(0u, L.sorted + 4u * m * kTopk - 4u);
        fb("MoE ws 4 B short", bad, 1, true, m);
        bad    = good;
        bad.ws = dmoe.view(2u, moe_bytes - 2u);
        fb("misaligned MoE ws", bad, 1, true, m);
        for (const uint32_t tile : {0u, 3u, 32u}) {
            bad      = good;
            bad.tile = tile;
            fb("tile " + std::to_string(tile), bad, 1, true, m);
        }
        for (const uint32_t n : {0u, 100u}) {
            bad   = good;
            bad.n = n;
            fb("moe.n " + std::to_string(n), bad, 1, true, m);
        }
        fb("out_dedup_done nullptr", good, 1, false, m);
        // m = 17: InvalidArgument from the shared router validation (no launch, flag false, counter unchanged, ws untouched)
        const P22w2Rt f17 = run(dw.view(), xrows(dxr, 0u, 17u), 17u, kTopk, true, true, good, 1, true, "m=17");
        CHECK(!f17.ok && !f17.done && f17.fused == 0u);
        p22w2_same_vec("m=17: MoE ws untouched", f17.moe, img0);
    }

    // ---- R5. HipGraph: capture once, replay with fresh x in place ----
    {
        constexpr uint32_t M    = 8u;
        constexpr uint32_t tile = 4u;
        auto gx = dalloc(size_t(M) * K * 2u, false), gl = dalloc(size_t(M) * E * 4u), gi = dalloc(size_t(M) * kTopk * 4u),
             gw = dalloc(size_t(M) * kTopk * 4u);
        upload_bytes(gx.view(), xr.data(), size_t(M) * K * 2u);
        upload_bytes(dmoe.view(), img0.data(), img0.size());
        Q4RouterDedupP22Moe moe;
        moe.ws   = dmoe.view();
        moe.n    = K;
        moe.tile = tile;
        std::unique_ptr<HipGraphExec> exec;
        bool                          flag = false;
        qwen4_router_set_dedup_fuse_p22_override_for_test(1);
        const uint64_t c0 = q4_router_dedup_fuse_p22_launches_for_test();
        CHECK_OK(gpu.st->begin_capture());
        CHECK_OK(launch_q4_router_topk_dedup_p22(*gpu.st, gx.view(), dwsk.view(), gl.view(), gi.view(), gw.view(), rws.view(), M, E,
                                                 K, kTopk, true, moe, &flag));
        CHECK_OK(gpu.st->end_capture(&exec));
        qwen4_router_set_dedup_fuse_p22_override_for_test(-1);
        CHECK(flag);
        CHECK(q4_router_dedup_fuse_p22_launches_for_test() == c0 + 1u);
        CHECK(exec != nullptr && exec->valid());
        if (exec != nullptr && exec->valid()) {
            for (int rep = 0; rep < 12; ++rep) {
                const std::vector<uint16_t>& src = (rep % 3 == 0) ? xr : ((rep % 3 == 1) ? xs : xm);
                std::vector<uint16_t>        nx(src.begin(), src.begin() + std::ptrdiff_t(size_t(M) * K));
                if (rep % 3 == 0) nx = rand_bf16(rg, size_t(M) * K, 1.0);
                upload_bytes(gx.view(), nx.data(), nx.size() * 2u);
                upload_bytes(dmoe.view(), img0.data(), img0.size());
                CHECK_OK(gpu.st->memset_async(gl.view(), 0xA5, gl.size()));
                CHECK_OK(gpu.st->memset_async(gi.view(), 0xA5, gi.size()));
                sync();
                CHECK_OK(gpu.st->launch_graph(*exec));
                sync();
                const std::string tg = " graph replay " + std::to_string(rep);
                router_done_zero(tg);
                P22w2Rt g;
                g.ok                 = true;
                g.lg                 = dl<float>(gl.view(), size_t(M) * E);
                g.ids                = dl<int32_t>(gi.view(), size_t(M) * kTopk);
                g.wts                = dl<float>(gw.view(), size_t(M) * kTopk);
                const auto     moe_g = dl<uint8_t>(dmoe.view(), moe_bytes);
                auto           ex    = dup(nx);
                const P22w2Rt  e     = run(dwsk.view(), ex.view(), M, kTopk, true, false, Q4RouterDedupP22Moe{}, -1, true, "eager" + tg);
                same_router(tg + " vs eager P20", g, 0u, e, 0u, M, kTopk);
                std::vector<uint8_t> ref = img0;
                if (e.ok) p22w2_dedup_ref(ref, L, e.ids.data(), M * kTopk, E, tile);
                p22w2_same_vec("MoE ws image" + tg, moe_g, ref);
            }
        }
        CHECK(q4_router_dedup_fuse_p22_launches_for_test() == c0 + 1u);  // replays never count
    }
}

// =====================================================================================================================
// GQA split-K + combine
// =====================================================================================================================
struct P22w2Kv {
    DeviceBuffer k, v, pt, ks, vs;
    PagedKvView  view;
};

// slots x max_pages pages of 256 tokens (reversed page table), random BF16 (fp8 == false) or OCP E4M3 codes (never 0x7F / 0xFF)
// with random positive per-(page, row, kv head) F32 scales (fp8 == true).
[[maybe_unused]] P22w2Kv p22w2_make_kv(Rng& rg, uint32_t slots, uint32_t max_pages, uint32_t nkv, bool fp8) {
    P22w2Kv              kv;
    const uint32_t       pt_tok = 256u, phys = slots * max_pages;
    const uint64_t       elems  = uint64_t(pt_tok) * nkv * 256u;  // per page
    std::vector<int32_t> pt(phys);
    for (uint32_t i = 0u; i < phys; ++i) pt[i] = static_cast<int32_t>(phys - 1u - i);
    if (!fp8) {
        kv.k                      = dup(rand_bf16(rg, size_t(phys * elems), 1.0));
        kv.v                      = dup(rand_bf16(rg, size_t(phys * elems), 1.0));
        kv.view.page_stride_bytes = elems * 2u;
    } else {
        std::vector<uint8_t> kb(size_t(phys * elems)), vb(size_t(phys * elems));
        for (auto& b : kb) b = static_cast<uint8_t>(rg.below(0x7Fu) | (rg.below(2u) << 7));
        for (auto& b : vb) b = static_cast<uint8_t>(rg.below(0x7Fu) | (rg.below(2u) << 7));
        kv.k                      = dup(kb);
        kv.v                      = dup(vb);
        kv.view.page_stride_bytes = elems;
        kv.view.kv_fp8            = true;
        const uint64_t     sstride = q4_align256(uint64_t(pt_tok) * nkv * 4u);
        std::vector<float> ks(size_t(phys * sstride / 4u)), vs(size_t(phys * sstride / 4u));
        for (auto& s : ks) s = static_cast<float>(0.002 + 0.01 * rg.uni());
        for (auto& s : vs) s = static_cast<float>(0.002 + 0.01 * rg.uni());
        kv.ks                           = dup(ks);
        kv.vs                           = dup(vs);
        kv.view.k_scales                = kv.ks.view();
        kv.view.v_scales                = kv.vs.view();
        kv.view.scale_page_stride_bytes = sstride;
    }
    kv.pt              = dup(pt);
    kv.view.k          = kv.k.view();
    kv.view.v          = kv.v.view();
    kv.view.page_tokens = pt_tok;
    kv.view.page_table = kv.pt.view();
    kv.view.max_pages  = max_pages;
    return kv;
}

struct P22w2AttnCase {
    std::vector<int32_t> pos, slot, cnt, sel;  // sel: [T][kSelStride] ascending lists (tail = garbage, never read)
};

// Per-row lists: exact [0, pos] (dense-prefix fast path), strided sparse subsets of [0, pos] (<= 2051 entries, 1 .. 9 splits) and
// a few empty lists; slot / pos < 0 rows keep count 0.
[[maybe_unused]] P22w2AttnCase p22w2_attn_case(const std::vector<int32_t>& pos, const std::vector<int32_t>& slot, uint32_t variant) {
    P22w2AttnCase c;
    c.pos            = pos;
    c.slot           = slot;
    const size_t T   = pos.size();
    c.cnt.assign(T, 0);
    c.sel.assign(T * kSelStride, -7);
    for (size_t t = 0; t < T; ++t) {
        if (slot[t] < 0 || pos[t] < 0) continue;
        const uint64_t L = uint64_t(pos[t]) + 1u;
        uint64_t       n = 0;
        if (L <= kSelStride && ((t + variant) % 3u) != 0u) {
            n = L;
        } else {
            n = std::min<uint64_t>(L, kSelStride - ((t * 37u + variant) % 300u));
        }
        if ((t + variant) % 11u == 5u) n = 0;
        for (uint64_t i = 0; i < n; ++i) c.sel[t * kSelStride + size_t(i)] = static_cast<int32_t>(i * L / n);
        c.cnt[t] = static_cast<int32_t>(n);
    }
    return c;
}

[[maybe_unused]] void p22w2_test_attn() {
    std::printf("[p22-w2] GQA_DECODE_FUSE_P22 (k_gqa_attn_split<kMode, true>: split + combine in ONE launch): == unfused bit for bit, "
                "rows_exact, dirty workspace, HipGraph\n");
    P22w2Guard guard;
    p22w2_reset_all();

    qwen4_gqa_set_decode_fuse_p22_override_for_test(0);
    CHECK(!q4_gqa_decode_fuse_p22_enabled());
    qwen4_gqa_set_decode_fuse_p22_override_for_test(1);
    CHECK(q4_gqa_decode_fuse_p22_enabled());
    qwen4_gqa_set_decode_fuse_p22_override_for_test(-1);
    if (std::getenv("MAGNETO_Q4_GQA_DECODE_FUSE_P22") == nullptr) CHECK(q4_gqa_decode_fuse_p22_enabled());

    constexpr uint32_t kSlots = 2u, kPages = 33u;  // 8448 tokens per slot
    Rng                rg(0x22A77E11ULL);
    const P22w2Kv      kv1  = p22w2_make_kv(rg, kSlots, kPages, 1u, false);
    const P22w2Kv      kv2  = p22w2_make_kv(rg, kSlots, kPages, 2u, false);
    const P22w2Kv      kv1f = p22w2_make_kv(rg, kSlots, kPages, 1u, true);
    sync();

    const std::vector<int32_t> pool = {0, 1, 63, 255, 256, 257, 511, 1024, 2049, 2050, 2051, 2052, 3000, 4096, 6143, 8192};
    const auto rows_of_t = [&](uint32_t T, uint32_t seed, std::vector<int32_t>& pos, std::vector<int32_t>& slot) {
        pos.assign(T, 0);
        slot.assign(T, 0);
        for (uint32_t t = 0u; t < T; ++t) {
            pos[t]  = pool[(t * 7u + T + seed) % pool.size()];
            slot[t] = static_cast<int32_t>(t % kSlots);
        }
        if (T >= 3u) slot[1] = -1;
        if (T >= 5u) pos[3] = -1;
    };

    // kind 0 = dense entry, 1 = paged entry with explicit lists; both rows_exact (Class X). knob forced; the split-K workspace is
    // filled with 0xDEADBEEF words first (dirty scratch) unless `clean`.
    const auto run_attn = [&](const GqaDims& gd, const P22w2Kv& kv, const P22w2AttnCase& c, const DeviceView& qv,
                              const DeviceView& gv, int kind, int knob, bool clean, uint64_t* fused_delta) {
        const uint32_t T  = static_cast<uint32_t>(c.pos.size());
        auto           b  = make_batch({0, static_cast<int32_t>(T)}, {-1}, std::vector<int32_t>(T, -1), c.pos, c.slot);
        auto           ds = dup(c.sel);
        auto           dc = dup(c.cnt);
        const uint64_t ob = uint64_t(T) * gd.num_q_heads * 256u * 2u;
        auto           out = dalloc(ob, false);
        const uint64_t wb  = gqa_attn_workspace_bytes(T, gd);
        auto           ws  = dalloc(wb, false);
        CHECK_OK(gpu.st->memset_async(out.view(), 0xA5, ob));
        if (clean) {
            CHECK_OK(gpu.st->memset_async(ws.view(), 0u, wb));
        } else {
            const std::vector<uint32_t> dead(size_t(wb / 4u), 0xDEADBEEFu);
            upload_bytes(ws.view(), dead.data(), dead.size() * 4u);
        }
        qwen4_gqa_set_decode_fuse_p22_override_for_test(knob);
        const uint64_t c0 = qwen4_gqa_decode_fuse_p22_attn_launches_for_test();
        if (kind == 0) {
            CHECK_OK(launch_gqa_dense_attn_gate(*gpu.st, b.b, gd, qv, gv, kv.view, out.view(), ws.view(), true));
        } else {
            CHECK_OK(launch_gqa_paged_attn_gate(*gpu.st, b.b, gd, qv, gv, kv.view, ds.view(), dc.view(),
                                                static_cast<uint32_t>(kSelStride), out.view(), ws.view(), true));
        }
        if (fused_delta != nullptr) *fused_delta = qwen4_gqa_decode_fuse_p22_attn_launches_for_test() - c0;
        qwen4_gqa_set_decode_fuse_p22_override_for_test(-1);
        sync();
        return dl<uint16_t>(out.view(), size_t(ob / 2u));
    };

    struct Geo {
        uint32_t       nq, nkv;
        const P22w2Kv* kv;
        const char*    name;
    };
    const Geo geos[] = {{8u, 1u, &kv1, "8/1 bf16"}, {16u, 2u, &kv2, "16/2 bf16"}, {8u, 2u, &kv2, "8/2 bf16"}, {8u, 1u, &kv1f, "8/1 fp8"}};
    size_t     n_cases = 0;

    // ---- A1. fused == unfused (dirty workspace on every run) ----
    for (const Geo& g : geos) {
        GqaDims gd;
        gd.num_q_heads  = g.nq;
        gd.num_kv_heads = g.nkv;
        auto dq = dup(rand_bf16(rg, size_t(17u) * g.nq * 256u, 1.3)), dg = dup(rand_bf16(rg, size_t(17u) * g.nq * 256u, 1.5));
        for (const uint32_t T : {1u, 2u, 4u, 8u, 16u, 17u}) {
            std::vector<int32_t> pos, slot;
            rows_of_t(T, g.nq + g.nkv, pos, slot);
            const P22w2AttnCase c  = p22w2_attn_case(pos, slot, T);
            const uint64_t      qb = uint64_t(T) * g.nq * 256u * 2u;
            for (const int kind : {0, 1}) {
                const std::string tg = std::string(" ") + g.name + " T=" + std::to_string(T) + (kind == 0 ? " dense" : " paged");
                uint64_t          d0 = 0, d1 = 0;
                const auto        u  = run_attn(gd, *g.kv, c, dq.view(0u, qb), dg.view(0u, qb), kind, 0, false, &d0);
                const auto        f  = run_attn(gd, *g.kv, c, dq.view(0u, qb), dg.view(0u, qb), kind, 1, false, &d1);
                const auto        fc = run_attn(gd, *g.kv, c, dq.view(0u, qb), dg.view(0u, qb), kind, 1, true, nullptr);
                CHECK(d0 == 0u && d1 == (T <= 16u ? 1u : 0u));
                p22w2_same_vec("attn fused vs unfused" + tg, f, u);
                p22w2_same_vec("attn fused dirty vs clean workspace" + tg, f, fc);
                ++n_cases;
            }
        }
    }
    std::printf("  info GQA split+combine fused vs unfused: %zu cases compared bit for bit (failures reported above)\n", n_cases);

    // ---- A2. rows_exact: fused T = 16 rows == each row alone (fused T = 1) ----
    {
        GqaDims gd;
        gd.num_q_heads  = 16u;
        gd.num_kv_heads = 2u;
        constexpr uint32_t T = 16u;
        const uint64_t     rb = uint64_t(gd.num_q_heads) * 256u * 2u;  // bytes per token row
        auto dq = dup(rand_bf16(rg, size_t(T) * gd.num_q_heads * 256u, 1.3)), dg = dup(rand_bf16(rg, size_t(T) * gd.num_q_heads * 256u, 1.5));
        std::vector<int32_t> pos, slot;
        rows_of_t(T, 5u, pos, slot);
        const P22w2AttnCase c = p22w2_attn_case(pos, slot, 4u);
        for (const int kind : {0, 1}) {
            const auto full = run_attn(gd, kv2, c, dq.view(0u, T * rb), dg.view(0u, T * rb), kind, 1, false, nullptr);
            for (uint32_t t = 0u; t < T; ++t) {
                P22w2AttnCase one;
                one.pos  = {c.pos[t]};
                one.slot = {c.slot[t]};
                one.cnt  = {c.cnt[t]};
                one.sel.assign(c.sel.begin() + std::ptrdiff_t(size_t(t) * kSelStride),
                               c.sel.begin() + std::ptrdiff_t(size_t(t + 1u) * kSelStride));
                const auto solo = run_attn(gd, kv2, one, dq.view(t * rb, rb), dg.view(t * rb, rb), kind, 1, false, nullptr);
                const size_t n  = size_t(rb / 2u);
                CHECK(full.size() == size_t(T) * n && solo.size() == n);
                if (full.size() == size_t(T) * n && solo.size() == n) {
                    p22w2_same("attn rows_exact" + std::string(kind == 0 ? " dense" : " paged") + " row " + std::to_string(t),
                               &full[size_t(t) * n], solo.data(), n * 2u);
                }
            }
        }
    }

    // ---- A3. HipGraph: fused dense entry captured once at T = 4; replays move tok_pos across the split / QSA boundaries ----
    {
        GqaDims            gd;  // 8 / 1
        constexpr uint32_t T  = 4u;
        const uint64_t     qb = uint64_t(T) * gd.num_q_heads * 256u * 2u;
        auto               dq = dup(rand_bf16(rg, size_t(qb / 2u), 1.3)), dg = dup(rand_bf16(rg, size_t(qb / 2u), 1.5));
        std::vector<int32_t> pos0 = {0, 100, 2050, 8192}, slot0 = {0, 1, 0, 1};
        auto               bg  = make_batch({0, int32_t(T)}, {-1}, std::vector<int32_t>(T, -1), pos0, slot0);
        auto               out = dalloc(qb, false);
        const uint64_t     wb  = gqa_attn_workspace_bytes(T, gd);
        auto               ws  = dalloc(wb, false);
        std::unique_ptr<HipGraphExec> exec;
        qwen4_gqa_set_decode_fuse_p22_override_for_test(1);
        const uint64_t c0 = qwen4_gqa_decode_fuse_p22_attn_launches_for_test();
        CHECK_OK(gpu.st->begin_capture());
        CHECK_OK(launch_gqa_dense_attn_gate(*gpu.st, bg.b, gd, dq.view(), dg.view(), kv1.view, out.view(), ws.view(), true));
        CHECK_OK(gpu.st->end_capture(&exec));
        qwen4_gqa_set_decode_fuse_p22_override_for_test(-1);
        CHECK(qwen4_gqa_decode_fuse_p22_attn_launches_for_test() == c0 + 1u);
        CHECK(exec != nullptr && exec->valid());
        const int32_t sched[12][4] = {{0, 1, 2, 3},         {255, 256, 257, 511},   {2049, 2050, 2051, 2052},
                                      {8192, 0, 4096, 300}, {1024, 2304, 2305, 64}, {6143, 6144, 255, 8191},
                                      {-1, 5, 2051, 256},   {3, 8000, 2050, 2051},  {511, 512, 513, 7000},
                                      {100, 200, 300, 400}, {8192, 8191, 8190, 1},  {2051, 0, 2052, 256}};
        if (exec != nullptr && exec->valid()) {
            for (int rep = 0; rep < 12; ++rep) {
                std::vector<int32_t> pos(sched[rep], sched[rep] + 4), slot = {rep % 2, 1 - rep % 2, (rep / 3) % 2 == 0 ? 0 : -1, 1};
                const auto           nq = rand_bf16(rg, size_t(qb / 2u), 1.3);
                upload_bytes(bg.pos.view(), pos.data(), pos.size() * 4u);
                upload_bytes(bg.slot.view(), slot.data(), slot.size() * 4u);
                upload_bytes(dq.view(), nq.data(), qb);
                const std::vector<uint32_t> dead(size_t(wb / 4u), 0xDEADBEEFu ^ uint32_t(rep));
                upload_bytes(ws.view(), dead.data(), dead.size() * 4u);
                CHECK_OK(gpu.st->memset_async(out.view(), 0xA5, qb));
                sync();
                CHECK_OK(gpu.st->launch_graph(*exec));
                sync();
                const auto          got = dl<uint16_t>(out.view(), size_t(qb / 2u));
                const P22w2AttnCase c   = p22w2_attn_case(pos, slot, 0u);
                const auto          ref = run_attn(gd, kv1, c, dq.view(), dg.view(), 0, 0, false, nullptr);
                p22w2_same_vec("attn graph replay " + std::to_string(rep) + " vs eager unfused", got, ref);
            }
        }
        CHECK(qwen4_gqa_decode_fuse_p22_attn_launches_for_test() == c0 + 1u);  // replays never count
    }
}

// =====================================================================================================================
// QSA score + select
// =====================================================================================================================
struct P22w2QsaOut {
    std::vector<float>   scores;
    std::vector<int32_t> sel, cnt;
    uint64_t             fused = 0;
};

[[maybe_unused]] void p22w2_test_qsa() {
    std::printf("[p22-w2] GQA_DECODE_FUSE_P22 (k_qsa_score_select_fused_p22: score_opt + select_opt in ONE launch): == unfused bit for "
                "bit, ties, n_c > 4096, rows_exact, HipGraph\n");
    P22w2Guard guard;
    p22w2_reset_all();

    constexpr uint32_t kMaxCtx = 20480u, kMaxG = kMaxCtx / 4u, kSlots = 2u, kMaxT = 16u;
    Rng                rg(0x22C5A1E7ULL);
    // ik_groups: slot 0 random with duplicated groups (score ties), slot 1 all zero (every score 0: all ties).
    std::vector<uint16_t> grp(size_t(kSlots) * kMaxG * 128u, uint16_t(0u));
    {
        const auto rnd = rand_bf16(rg, size_t(kMaxG) * 128u, 1.0);
        for (size_t g = 0; g < kMaxG; ++g) {
            const size_t src = (g % 16u >= 12u) ? (g - 1u) : g;  // groups 12..15 of every 16 duplicate their predecessor
            for (size_t d = 0; d < 128u; ++d) grp[g * 128u + d] = (src == g) ? rnd[g * 128u + d] : grp[src * 128u + d];
        }
    }
    auto       dgrp  = dup(grp);
    auto       dpend = dalloc(size_t(kSlots) * 16u * 256u);
    QsaBuffers bufs;
    bufs.ik_pending = SlotStateView{dpend.view(), 16u * 256u};
    bufs.ik_groups  = SlotStateView{dgrp.view(), uint64_t(kMaxG) * 256u};
    bufs.max_groups = kMaxG;
    const auto iq_h = rand_bf16(rg, size_t(kMaxT) * 4u * 128u, 1.0);
    auto       diq  = dup(iq_h);
    sync();

    const auto run_qsa = [&](const std::vector<int32_t>& pos, const std::vector<int32_t>& slot, const DeviceView& iqv,
                             uint32_t max_ctx, int knob, int w12) {
        P22w2QsaOut    o;
        const uint32_t T = static_cast<uint32_t>(pos.size());
        auto           b = make_batch({0, static_cast<int32_t>(T)}, {-1}, std::vector<int32_t>(T, -1), pos, slot);
        auto dsc = dalloc(size_t(T) * kMaxG * 4u, false), dsel = dalloc(size_t(T) * kSelStride * 4u, false),
             dcnt = dalloc(size_t(T) * 4u, false);
        CHECK_OK(gpu.st->memset_async(dsc.view(), 0xFF, dsc.size()));  // NaN scores: must never be read
        CHECK_OK(gpu.st->memset_async(dsel.view(), 0x5A, dsel.size()));
        CHECK_OK(gpu.st->memset_async(dcnt.view(), 0x5A, dcnt.size()));
        qwen4_gqa_set_decode_fuse_p22_override_for_test(knob);
        qsa_set_7b_opt_override_for_test(1);
        qsa_set_w12_override_for_test(w12);
        const uint64_t c0 = qwen4_gqa_decode_fuse_p22_qsa_launches_for_test();
        CHECK_OK(launch_qsa_score_select_p18(*gpu.st, b.b, bufs, iqv, dsc.view(), dsel.view(), dcnt.view(), max_ctx, false));
        o.fused = qwen4_gqa_decode_fuse_p22_qsa_launches_for_test() - c0;
        qwen4_gqa_set_decode_fuse_p22_override_for_test(-1);
        qsa_set_7b_opt_override_for_test(-1);
        qsa_set_w12_override_for_test(-1);
        sync();
        o.scores = dl<float>(dsc.view(), size_t(T) * kMaxG);
        o.sel    = dl<int32_t>(dsel.view(), size_t(T) * kSelStride);
        o.cnt    = dl<int32_t>(dcnt.view(), size_t(T));
        return o;
    };
    const auto same_qsa = [&](const std::string& tg, const P22w2QsaOut& a, const P22w2QsaOut& b) {
        p22w2_same_vec("qsa scores" + tg, a.scores, b.scores);
        p22w2_same_vec("qsa sel" + tg, a.sel, b.sel);
        p22w2_same_vec("qsa sel_count" + tg, a.cnt, b.cnt);
    };

    const std::vector<int32_t> pool = {0,    1,    63,   64,   2049, 2050,  2051,  2052,
                                       3000, 4095, 4096, 8192, 16383, 16387, 20000, 20479};
    const auto rows_for = [&](uint32_t T, uint32_t max_ctx, uint32_t seed, std::vector<int32_t>& pos, std::vector<int32_t>& slot) {
        std::vector<int32_t> ok;
        for (const int32_t p : pool) {
            if (uint32_t(p) < max_ctx) ok.push_back(p);
        }
        pos.assign(T, 0);
        slot.assign(T, 0);
        for (uint32_t t = 0u; t < T; ++t) {
            pos[t]  = ok[(t * 5u + seed) % ok.size()];
            slot[t] = static_cast<int32_t>((t / 2u) % kSlots);
        }
        if (T >= 4u) slot[2] = -1;
    };

    // ---- Q1. fused == unfused ----
    size_t n_cases = 0;
    for (const uint32_t max_ctx : {20480u, 4096u, 2100u, 2000u}) {
        const bool scored = max_ctx > kQ4QsaMaxSelected;
        for (const uint32_t T : {1u, 2u, 3u, 4u, 8u, 15u, 16u}) {
            for (const int w12 : {0, 1}) {
                if (T < 16u && w12 == 1) continue;  // W12 only matters at T >= 16
                std::vector<int32_t> pos, slot;
                rows_for(T, max_ctx, T + max_ctx / 1000u, pos, slot);
                const DeviceView  iqv  = diq.view(0u, uint64_t(T) * 4u * 128u * 2u);
                const std::string tg   = " ctx=" + std::to_string(max_ctx) + " T=" + std::to_string(T) + " w12=" + std::to_string(w12);
                const P22w2QsaOut u    = run_qsa(pos, slot, iqv, max_ctx, 0, w12);
                const P22w2QsaOut f    = run_qsa(pos, slot, iqv, max_ctx, 1, w12);
                const bool        want = scored && !(T >= 16u && w12 == 1);
                CHECK(u.fused == 0u && f.fused == (want ? 1u : 0u));
                same_qsa(" fused vs unfused" + tg, f, u);
                ++n_cases;
            }
        }
    }
    std::printf("  info QSA score+select fused vs unfused: %zu cases compared bit for bit (failures reported above)\n", n_cases);

    // ---- Q2. rows_exact: fused T = 16 (W12 off) rows == each row alone ----
    {
        constexpr uint32_t   T = 16u;
        std::vector<int32_t> pos, slot;
        rows_for(T, kMaxCtx, 3u, pos, slot);
        const P22w2QsaOut full = run_qsa(pos, slot, diq.view(0u, uint64_t(T) * 1024u), kMaxCtx, 1, 0);
        CHECK(full.fused == 1u);
        for (uint32_t t = 0u; t < T; ++t) {
            const P22w2QsaOut solo = run_qsa({pos[t]}, {slot[t]}, diq.view(uint64_t(t) * 1024u, 1024u), kMaxCtx, 1, 0);
            const std::string tg   = " row " + std::to_string(t);
            p22w2_same("qsa rows_exact sel" + tg, &full.sel[size_t(t) * kSelStride], solo.sel.data(), kSelStride * 4u);
            p22w2_same("qsa rows_exact sel_count" + tg, &full.cnt[t], solo.cnt.data(), 4u);
            p22w2_same("qsa rows_exact scores" + tg, &full.scores[size_t(t) * kMaxG], solo.scores.data(), size_t(kMaxG) * 4u);
        }
    }

    // ---- Q3. HipGraph: fused capture once at T = 4, replays with new tok_pos / tok_slot / iq ----
    {
        constexpr uint32_t   T     = 4u;
        std::vector<int32_t> pos0  = {2051, 100, 16387, 4096}, slot0 = {0, 1, 1, 0};
        auto                 bg    = make_batch({0, int32_t(T)}, {-1}, std::vector<int32_t>(T, -1), pos0, slot0);
        auto                 giq   = dup(std::vector<uint16_t>(iq_h.begin(), iq_h.begin() + std::ptrdiff_t(size_t(T) * 512u)));
        auto                 gsc   = dalloc(size_t(T) * kMaxG * 4u, false), gsel = dalloc(size_t(T) * kSelStride * 4u, false),
             gcnt = dalloc(size_t(T) * 4u, false);
        std::unique_ptr<HipGraphExec> exec;
        qwen4_gqa_set_decode_fuse_p22_override_for_test(1);
        qsa_set_7b_opt_override_for_test(1);
        const uint64_t c0 = qwen4_gqa_decode_fuse_p22_qsa_launches_for_test();
        CHECK_OK(gpu.st->begin_capture());
        CHECK_OK(launch_qsa_score_select_p18(*gpu.st, bg.b, bufs, giq.view(), gsc.view(), gsel.view(), gcnt.view(), kMaxCtx, false));
        CHECK_OK(gpu.st->end_capture(&exec));
        qwen4_gqa_set_decode_fuse_p22_override_for_test(-1);
        qsa_set_7b_opt_override_for_test(-1);
        CHECK(qwen4_gqa_decode_fuse_p22_qsa_launches_for_test() == c0 + 1u);
        CHECK(exec != nullptr && exec->valid());
        const int32_t sched[12][4] = {{0, 2050, 2051, 2052},     {20479, 16383, 16387, 1},  {4096, 4095, 3000, 64},
                                      {2049, 20000, 63, 8192},  {1, 2, 3, 4},              {16387, 16387, 16387, 16387},
                                      {-1, 2051, 20479, 0},      {8192, 8191, 8193, 8194},  {2050, 2050, 2051, 2051},
                                      {12000, 600, 19999, 2100}, {64, 65, 66, 67},          {20479, 20478, 20477, 20476}};
        if (exec != nullptr && exec->valid()) {
            for (int rep = 0; rep < 12; ++rep) {
                std::vector<int32_t> pos(sched[rep], sched[rep] + 4);
                std::vector<int32_t> slot = {rep % 2, 1 - rep % 2, (rep % 3 == 0) ? -1 : 1, 0};
                const auto           niq  = rand_bf16(rg, size_t(T) * 512u, 1.0);
                upload_bytes(bg.pos.view(), pos.data(), pos.size() * 4u);
                upload_bytes(bg.slot.view(), slot.data(), slot.size() * 4u);
                upload_bytes(giq.view(), niq.data(), niq.size() * 2u);
                CHECK_OK(gpu.st->memset_async(gsc.view(), 0xFF, gsc.size()));
                CHECK_OK(gpu.st->memset_async(gsel.view(), 0x5A, gsel.size()));
                CHECK_OK(gpu.st->memset_async(gcnt.view(), 0x5A, gcnt.size()));
                sync();
                CHECK_OK(gpu.st->launch_graph(*exec));
                sync();
                P22w2QsaOut g;
                g.scores           = dl<float>(gsc.view(), size_t(T) * kMaxG);
                g.sel              = dl<int32_t>(gsel.view(), size_t(T) * kSelStride);
                g.cnt              = dl<int32_t>(gcnt.view(), size_t(T));
                const P22w2QsaOut e = run_qsa(pos, slot, giq.view(), kMaxCtx, 0, -1);
                same_qsa(" graph replay " + std::to_string(rep) + " vs eager unfused", g, e);
            }
        }
        CHECK(qwen4_gqa_decode_fuse_p22_qsa_launches_for_test() == c0 + 1u);  // replays never count
    }
}

[[maybe_unused]] void test_p22_w2_router_qsa_gpu() {
    p22w2_test_router();
    p22w2_test_attn();
    p22w2_test_qsa();
}
