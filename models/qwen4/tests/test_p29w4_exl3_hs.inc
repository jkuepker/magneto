// models/qwen4/tests/test_p29w4_exl3_hs.inc -- Phase 29 Wave 4 [P29-W4] (GPU): EXL3 HeadScreen DFlash2 top-16 selection + the > 4-target
// `launch_exl3_w4a8_dense_multi` groups.
//   3A 2-bit top-16 defaults: `exl3_hs_top16_2bit_for_vocab` threshold 100000 (the TP = 2 124,160-row shard is now ON) and the 2-bit
//      rescore width `exl3_hs_top16_rescore2()` 64 ([P29-W5]; 96 in P29-W4, 240 before) when `MAGNETO_EXL3_HS_TOP16_2BIT_RESCORE` is unset.
//   3B `MAGNETO_EXL3_HS_TOP16_FUSE_P29W4` (default 1): `k_exl3_hs_top16_pick_p29w4` + `k_exl3_hs_top16_sort_compact_p29w4` /
//      `k_exl3_hs_top16_sort_p29w4` vs the legacy `k_exl3_hs_top16_pick` + `k_exl3_hs_top16_sort` + `k_exl3_hs_top16_dedup_compact`.
//   3C `launch_exl3_w4a8_dense_multi` with count 5 / 6 (> 4: groups of <= 4) takes the P29W3 ordered-ticket launch per >= 2-target group.
//
// NOT a standalone TU. Wiring (the coordinator applies it; this file is never compiled on its own):
//   models/qwen4/tests/test_qwen4_kernels_gpu.cpp
//     (1) #include "test_p29w4_exl3_hs.inc"      // INSIDE the anonymous namespace, after #include "test_p29w3_exl3_w4a8.inc". Like
//                                               // test_p29w3_exl3_w4a8.inc it closes / reopens that namespace around its own includes
//                                               // ("exl3_head_screen.hpp", "exl3_w4a8_launchers.hpp", both #pragma once).
//     (2) CHECK(qwen4_p29w4_exl3_hs_gpu_test()); // main(), last (after CHECK(qwen4_p29w3_exl3_w4a8_gpu_test())); counts its own CHECKs
//   Pre-P29W4 suites that pin the OLD 2-bit defaults must be updated (or pin `exl3_hs_set_mode_override_for_test` /
//   `exl3_hs_set_top16_rescore2_override_for_test(240)` themselves): test_p15_w3.inc (`exl3_hs_top16_2bit_for_vocab(124160) == false`,
//   `exl3_hs_top16_2bit_for_vocab(199999) == false` with the env unset) now expects the 100000 threshold.
// Harness used: CHECK, CHECK_OK, gpu, sync, dalloc, dup, dl, upload_bytes, Rng (u64 / uni / gauss / below), rand_bf16, f2b, HipGraphExec,
// g_failures. Every helper lives in `p29w4t`; every override this file touches is restored at the end (also on a failing CHECK: RAII guard).
//
// (P29W4-0) Knobs: FUSE_P29W4 override / getter round trips (0 / 1 / 5 -> 1, negative -> -1), env default 1 when unset, rescore2 override
//           (64 / 96 / 240 / 300 -> 240 / 10 -> 64 / 0 -> env), `exl3_hs_top16_rescore2() == 64` and the 2-bit vocab policy
//           (124160 / 248320 / 100000 on, 99999 off) with the env unset, counter reset.
// (P29W4-1) Selection parity on crafted approximate scores (`exl3_hs_top16_select_for_test`, legacy vs P29W4 on two 0xA5-poisoned
//           workspaces): V in {256, 4096, 32768, 131072} x 6 score patterns (distinct gaussian, 8-level ties, +-0 / 1.0 ties, NaN payloads /
//           +-inf / -0 sprinkled, all-NaN (sentinel-only pool), mostly -inf) x M in {1, 2, 4, 8, 16} x n_resc in {64, 96, 240}, dedup on;
//           plus M in {2, 4, 16} with the dedup rescore OFF (sort-only P29W4 kernel for M >= 2). Bitwise: per-row cand words [0, 512)
//           (ids, pick score bits, the untouched poison in between), `dd_cur[0 .. 1]`, `tasks` / `offs`; `items` per task range as a
//           multiset (their order inside a range is LDS-atomic order in BOTH kernels). P29W4 counter +1 (pick) +1 (sort / sort_compact,
//           whenever n_resc < 240 or the worklist is built), legacy +0. Invalid arguments return -1 and launch nothing.
// (P29W4-2) End to end `launch_exl3_hs_top16_wmma` (V = 32768, K = 2048, KB 6, mul1 / mul24): M in {1, 2, 4, 8, 16} x 4-bit (n_resc 64)
//           and 2-bit x n_resc {64, 96, 240}; x rows include an all-zero row (all-tie approximate scores), a row with a NaN element, a
//           duplicated row and a constant row. FUSE 1 vs 0: `[M, 16]` ids / values BITWISE equal, FUSE 1 deterministic, counter deltas.
// (P29W4-3) HipGraph: FUSE 1 captured once (2-bit, n_resc 96, M = 4: counter +2 at capture, +0 on replay), 2 replays with new x == eager
//           FUSE 0.
// (P29W4-4) 3C: count 5 / 6 `launch_exl3_w4a8_dense_multi` (K = 2048, uniform KB 4 and mixed 4 / 6 / 6 / 4 / 5 / 6, M in {2, 8, 16}, F32 /
//           BF16 targets): every output BITWISE == `launch_exl3_w4a8_dense` on that target alone; `kMultiFqP29W3` +1 (count 5: group 4 + a
//           single) / +2 (count 6: 4 + 2); with the P29W3 knob 0 the P21 groups run (+0) and the outputs are still bitwise equal.

} // namespace
#include "exl3_head_screen.hpp"
#include "exl3_w4a8_launchers.hpp"
namespace {
namespace p29w4t {

namespace mk = ::magneto::kernels;
using K15    = mk::Exl3W4A8P15Kernel;

constexpr uint32_t kMaxM   = 16u;
constexpr uint32_t kPool   = 240u;
constexpr uint32_t kRowWds = 512u;  // cand words compared per row: ids [0, 240), poison [240, 256), bits [256, 496), poison

inline void reset_hooks() {
    mk::exl3_hs_set_top16_fuse_p29w4_override_for_test(-1);
    mk::exl3_hs_set_top16_rescore2_override_for_test(0);
    mk::exl3_hs_set_top16_dedup_override_for_test(-1);
    mk::exl3_hs_set_mode_override_for_test(-1, -1);
    mk::exl3_w4a8_set_multi_fq_p29w3_override_for_test(-1);
    mk::exl3_w4a8_set_multi_mixed_p21_override_for_test(-1);
    mk::exl3_w4a8_set_atomic_sk_override_for_test(-1);
    mk::exl3_w4a8_set_multi_override_for_test(-1);
    mk::exl3_w4a8_set_bm16_pf_override_for_test(-1);
}

struct HookGuard {
    ~HookGuard() { reset_hooks(); }
};

inline bool env_unset(const char* n) {
    const char* e = std::getenv(n);
    return e == nullptr || e[0] == '\0';
}
inline void*    st() { return gpu.st->native_handle(); }
inline uint64_t fcnt() { return mk::exl3_hs_top16_fuse_p29w4_launch_count_for_test(); }
inline uint32_t fbits(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4u);
    return u;
}
inline size_t ndiff_u32(const std::vector<uint32_t>& a, const std::vector<uint32_t>& b) {
    if (a.size() != b.size()) return a.size() + b.size() + 1u;
    size_t d = 0u;
    for (size_t i = 0u; i < a.size(); ++i) d += (a[i] != b[i]) ? 1u : 0u;
    return d;
}

struct Tally {
    size_t d_cand = 0u, d_work = 0u, d_items = 0u, d_out = 0u, d_graph = 0u, cnt_bad = 0u, ret_bad = 0u, det_bad = 0u, cases = 0u;
};

// =============================================================================================================================
// (P29W4-0) knobs
// =============================================================================================================================
inline void knob_tests() {
    size_t bad = 0u;
    for (const int v : {0, 1, 5}) {
        mk::exl3_hs_set_top16_fuse_p29w4_override_for_test(v);
        bad += (mk::exl3_hs_get_top16_fuse_p29w4_override_for_test() == (v != 0 ? 1 : 0)) ? 0u : 1u;
        bad += (mk::exl3_hs_top16_fuse_p29w4_active() == (v != 0)) ? 0u : 1u;
    }
    mk::exl3_hs_set_top16_fuse_p29w4_override_for_test(-7);
    bad += (mk::exl3_hs_get_top16_fuse_p29w4_override_for_test() == -1) ? 0u : 1u;
    if (env_unset("MAGNETO_EXL3_HS_TOP16_FUSE_P29W4")) bad += mk::exl3_hs_top16_fuse_p29w4_active() ? 1u : 0u;  // pruned default 0

    const struct {
        int      in;
        uint32_t want;
    } rs[] = {{64, 64u}, {96, 96u}, {240, 240u}, {300, 240u}, {10, 64u}, {65, 65u}};
    for (const auto& c : rs) {
        mk::exl3_hs_set_top16_rescore2_override_for_test(c.in);
        bad += (mk::exl3_hs_top16_rescore2() == c.want) ? 0u : 1u;
    }
    mk::exl3_hs_set_top16_rescore2_override_for_test(0);
    const bool rs_env_unset = env_unset("MAGNETO_EXL3_HS_TOP16_2BIT_RESCORE");
    if (rs_env_unset) bad += (mk::exl3_hs_top16_rescore2() == 64u) ? 0u : 1u;  // [P29-W5] default 64 (was 96)

    mk::exl3_hs_set_mode_override_for_test(-1, -1);
    const bool tb_env_unset = env_unset("MAGNETO_EXL3_HS_TOP16_2BIT");
    if (tb_env_unset) {
        bad += mk::exl3_hs_top16_2bit_for_vocab(124160u) ? 0u : 1u;  // TP = 2 shard: now ON
        bad += mk::exl3_hs_top16_2bit_for_vocab(248320u) ? 0u : 1u;
        bad += mk::exl3_hs_top16_2bit_for_vocab(100000u) ? 0u : 1u;  // exactly on the threshold
        bad += mk::exl3_hs_top16_2bit_for_vocab(99999u) ? 1u : 0u;
    }
    mk::exl3_hs_set_mode_override_for_test(0, -1);
    bad += mk::exl3_hs_top16_2bit_for_vocab(124160u) ? 1u : 0u;  // override still wins
    mk::exl3_hs_set_mode_override_for_test(1, -1);
    bad += mk::exl3_hs_top16_2bit_for_vocab(4096u) ? 0u : 1u;
    mk::exl3_hs_set_mode_override_for_test(-1, -1);

    mk::exl3_hs_reset_top16_fuse_p29w4_launch_count_for_test();
    bad += (fcnt() == 0u) ? 0u : 1u;
    reset_hooks();
    CHECK(bad == 0u);
    std::printf("  %s p29w4 knobs: FUSE override round trips / env default 1 (env %s), rescore2 clamp + default 64 (env %s), 2-bit vocab "
                ">= 100000 (env %s), counter reset (bad=%zu)\n",
                bad == 0u ? "ok  " : "FAIL", env_unset("MAGNETO_EXL3_HS_TOP16_FUSE_P29W4") ? "unset" : "set", rs_env_unset ? "unset" : "set",
                tb_env_unset ? "unset" : "set", bad);
}

// =============================================================================================================================
// (P29W4-1) selection parity on crafted approximate scores
// =============================================================================================================================
// [kMaxM][V] FP32 bit patterns (V % 128 == 0 -> Vp == V).
inline std::vector<uint32_t> make_scores(Rng& r, uint32_t V, uint32_t pat) {
    std::vector<uint32_t> u(size_t(kMaxM) * V);
    for (size_t i = 0u; i < u.size(); ++i) {
        uint32_t b = 0u;
        switch (pat) {
            case 0: b = fbits(static_cast<float>(r.gauss())); break;                                   // distinct
            case 1: b = fbits(0.5f * static_cast<float>(static_cast<int>(r.below(8u)) - 3)); break;   // 8 levels: ties everywhere
            case 2: {                                                                                // +-0 / 1.0 ties
                const uint32_t k = r.below(64u);
                b = (k == 0u) ? fbits(1.0f) : ((k < 32u) ? 0x00000000u : 0x80000000u);
                break;
            }
            case 3: {  // NaN payloads (both signs) / +-inf / -0 sprinkled into gaussian scores
                const uint32_t k = r.below(100u);
                if (k < 4u)       b = 0x7FC00000u | static_cast<uint32_t>(r.u64() & 0x3FFFFFu);
                else if (k < 6u)  b = 0xFFC00001u;
                else if (k < 7u)  b = 0x7F800001u;  // signalling-NaN pattern
                else if (k < 9u)  b = 0x7F800000u;
                else if (k < 11u) b = 0xFF800000u;
                else if (k < 13u) b = 0x80000000u;
                else              b = fbits(static_cast<float>(r.gauss()));
                break;
            }
            case 4: b = (r.below(2u) == 0u) ? 0x7FC00000u : 0xFFFFFFFFu; break;  // all NaN: sentinel-only pool
            default: {                                                           // mostly -inf, sparse ascending-by-id values
                const uint32_t col = static_cast<uint32_t>(i % V);
                b = (r.below(16u) == 0u) ? fbits(static_cast<float>(col)) : 0xFF800000u;
                break;
            }
        }
        u[i] = b;
    }
    return u;
}

struct SelOut {
    int                   ret = -1;
    std::vector<uint32_t> cand, cur, tasks, offs, items;
    bool                  sane = true;  // queue length / offs within bounds (items downloaded)
};

inline SelOut run_select(const DeviceBuffer& ws, const mk::Exl3HsTop16WsOffsets& o, uint32_t V, uint32_t M, uint32_t n_resc, int fuse) {
    // Poison every region in front of `u_buf` (cand_ids, worklist, cursor); `u_buf` keeps the uploaded scores.
    CHECK_OK(gpu.st->memset_async(ws.view(0u, o.u_buf), 0xA5, o.u_buf));
    SelOut s;
    s.ret = mk::exl3_hs_top16_select_for_test(st(), ws.dev_ptr(), V, M, n_resc, fuse);
    sync();
    s.cand.resize(size_t(M) * kRowWds);
    for (uint32_t m = 0u; m < M; ++m) {
        const auto row = dl<uint32_t>(ws.view(o.cand_ids + uint64_t(m) * o.cand_stride * 4u, uint64_t(kRowWds) * 4u), kRowWds);
        std::copy(row.begin(), row.end(), s.cand.begin() + static_cast<std::ptrdiff_t>(m) * kRowWds);
    }
    s.cur = dl<uint32_t>(ws.view(o.dd_cur, 8u), 2u);
    if (s.ret == 1) {
        const uint32_t nu = s.cur[1];
        if (nu > M * n_resc || nu > (V >> 7)) {
            s.sane = false;
            return s;
        }
        if (nu == 0u) return s;  // empty worklist (e.g. a sentinel-only pool): nothing more to download
        s.tasks        = dl<uint32_t>(ws.view(o.tasks, uint64_t(nu) * 4u), nu);
        s.offs         = dl<uint32_t>(ws.view(o.offs, uint64_t(nu) * 4u), nu);
        uint64_t total = 0u;
        for (const uint32_t w : s.offs) total = std::max<uint64_t>(total, uint64_t(w >> 16) + (w & 0xFFFFu));
        if (total > uint64_t(M) * n_resc) {
            s.sane = false;
            return s;
        }
        s.items = dl<uint32_t>(ws.view(o.items, total * 4u), size_t(total));
    }
    return s;
}

// Items of every task range, each range sorted (their order inside a range is LDS-atomic order in both kernels).
inline std::vector<uint32_t> canon_items(const SelOut& s) {
    std::vector<uint32_t> out;
    for (const uint32_t w : s.offs) {
        const uint32_t beg = w >> 16, cnt = w & 0xFFFFu;
        std::vector<uint32_t> seg(s.items.begin() + beg, s.items.begin() + beg + cnt);
        std::sort(seg.begin(), seg.end());
        out.insert(out.end(), seg.begin(), seg.end());
    }
    return out;
}

inline void select_case(const DeviceBuffer& ws_r, const DeviceBuffer& ws_p, uint32_t V, uint32_t M, uint32_t n_resc, bool dedup,
                        const char* pat_name, Tally& t) {
    const auto o = mk::exl3_hs_top16_ws_offsets_for_test(V, M);
    mk::exl3_hs_set_top16_dedup_override_for_test(dedup ? 1 : 0);
    const uint64_t c0  = fcnt();
    const SelOut   ref = run_select(ws_r, o, V, M, n_resc, 0);
    const uint64_t c1  = fcnt();
    const SelOut   got = run_select(ws_p, o, V, M, n_resc, 1);
    const uint64_t c2  = fcnt();

    const int    want_ret = (dedup && M >= 2u) ? 1 : 0;
    const bool   rb       = ref.ret != want_ret || got.ret != want_ret || !ref.sane || !got.sane;
    const bool   second   = (want_ret == 1) || (n_resc < kPool);
    const bool   cb       = (c1 != c0) || (c2 != c1 + 1u + (second ? 1u : 0u));
    const size_t dc       = ndiff_u32(got.cand, ref.cand);
    size_t       dw = 0u, di = 0u;
    if (want_ret == 1 && ref.sane && got.sane) {
        dw = ndiff_u32(got.cur, ref.cur) + ndiff_u32(got.tasks, ref.tasks) + ndiff_u32(got.offs, ref.offs);
        if (dw == 0u) di = ndiff_u32(canon_items(got), canon_items(ref));
        // The worklist must cover every in-range candidate slot exactly once.
        size_t want_items = 0u;
        for (uint32_t m = 0u; m < M; ++m) {
            for (uint32_t c = 0u; c < n_resc; ++c) want_items += (ref.cand[size_t(m) * kRowWds + c] < V) ? 1u : 0u;
        }
        di += (got.items.size() == want_items) ? 0u : 1u;
    } else if (want_ret == 0) {
        dw = ndiff_u32(got.cur, ref.cur);  // untouched poison on both
    }
    if (dc != 0u || dw != 0u || di != 0u || rb || cb) {
        std::fprintf(stderr,
                     "  FAIL p29w4 select V=%u M=%u n_resc=%u dedup=%d pattern=%s: diff cand=%zu work=%zu items=%zu ret=%d/%d (want %d) "
                     "sane=%d/%d counter delta legacy=%llu fused=%llu\n",
                     V, M, n_resc, dedup ? 1 : 0, pat_name, dc, dw, di, ref.ret, got.ret, want_ret, ref.sane ? 1 : 0, got.sane ? 1 : 0,
                     static_cast<unsigned long long>(c1 - c0), static_cast<unsigned long long>(c2 - c1));
    }
    t.d_cand += dc;
    t.d_work += dw;
    t.d_items += di;
    t.ret_bad += rb ? 1u : 0u;
    t.cnt_bad += cb ? 1u : 0u;
    ++t.cases;
}

inline void select_sweep(Rng& r, Tally& t) {
    static const char* const kPat[6] = {"gauss", "8-level ties", "+-0/1.0 ties", "NaN/inf/-0", "all NaN", "mostly -inf"};
    for (const uint32_t V : {256u, 4096u, 32768u, 131072u}) {
        const uint64_t ws_b = mk::exl3_hs_workspace_bytes(kMaxM, V);
        DeviceBuffer   ws_r = dalloc(ws_b, false), ws_p = dalloc(ws_b, false);
        const auto     o    = mk::exl3_hs_top16_ws_offsets_for_test(V, kMaxM);
        CHECK(o.Vp == V && o.pool == kPool && o.cand_stride >= kRowWds && o.u_buf + uint64_t(kMaxM) * V * 4u <= ws_b);
        for (uint32_t pat = 0u; pat < 6u; ++pat) {
            const auto u = make_scores(r, V, pat);
            upload_bytes(ws_r.view(o.u_buf, u.size() * 4u), u.data(), u.size() * 4u);
            upload_bytes(ws_p.view(o.u_buf, u.size() * 4u), u.data(), u.size() * 4u);
            for (const uint32_t M : {1u, 2u, 4u, 8u, 16u}) {
                for (const uint32_t n_resc : {64u, 96u, 240u}) select_case(ws_r, ws_p, V, M, n_resc, true, kPat[pat], t);
            }
            // Dedup rescore OFF: the sort-only P29W4 kernel for M >= 2 (and no worklist at all).
            for (const uint32_t M : {2u, 4u, 16u}) {
                for (const uint32_t n_resc : {64u, 96u, 240u}) select_case(ws_r, ws_p, V, M, n_resc, false, kPat[pat], t);
            }
        }
    }
    mk::exl3_hs_set_top16_dedup_override_for_test(-1);

    // Invalid arguments: -1, nothing launched (counter +0).
    {
        DeviceBuffer   ws = dalloc(mk::exl3_hs_workspace_bytes(kMaxM, 4096u), false);
        const uint64_t c0 = fcnt();
        size_t         bad = 0u;
        bad += (mk::exl3_hs_top16_select_for_test(st(), nullptr, 4096u, 4u, 64u, 1) == -1) ? 0u : 1u;
        bad += (mk::exl3_hs_top16_select_for_test(st(), ws.dev_ptr(), 4096u, 0u, 64u, 1) == -1) ? 0u : 1u;
        bad += (mk::exl3_hs_top16_select_for_test(st(), ws.dev_ptr(), 4096u, 17u, 64u, 1) == -1) ? 0u : 1u;
        bad += (mk::exl3_hs_top16_select_for_test(st(), ws.dev_ptr(), 4000u, 4u, 64u, 1) == -1) ? 0u : 1u;
        bad += (mk::exl3_hs_top16_select_for_test(st(), ws.dev_ptr(), 4096u, 4u, 0u, 1) == -1) ? 0u : 1u;
        bad += (mk::exl3_hs_top16_select_for_test(st(), ws.dev_ptr(), 4096u, 4u, 241u, 1) == -1) ? 0u : 1u;
        sync();
        bad += (fcnt() == c0) ? 0u : 1u;
        if (bad != 0u) std::fprintf(stderr, "  FAIL p29w4 select invalid-argument rejection: bad=%zu\n", bad);
        t.ret_bad += bad;
        t.cases += 6u;
    }
}

// =============================================================================================================================
// (P29W4-2 / 3) end to end `launch_exl3_hs_top16_wmma`
// =============================================================================================================================
inline std::vector<uint16_t> trellis(Rng& r, uint32_t K, uint32_t N, uint32_t kb) {
    std::vector<uint16_t> v(size_t(K / 16u) * (N / 16u) * 16u * kb);
    for (auto& w : v) w = static_cast<uint16_t>(r.u64() >> 48);
    return v;
}

// FP16 RNE encoder for test data (|v| within the normal range).
inline uint16_t f2h(float v) {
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

inline std::vector<uint16_t> f16_scales(Rng& r, size_t n, double lo, double hi) {
    std::vector<uint16_t> v(n);
    for (auto& x : v) {
        const double mag = lo + (hi - lo) * r.uni();
        x                = f2h(static_cast<float>((r.u64() & 1u) ? mag : -mag));
    }
    return v;
}

struct Hs {
    uint32_t           V = 0u, K = 0u;
    DeviceBuffer       tr, su, sv, q4, gs, beta, srow, wl2, q2, beta2;
    mk::Exl3LinearView w{};
};

inline void make_hs(Rng& r, Hs& h, uint32_t V, uint32_t K, uint32_t kb, bool mul24, DeviceBuffer& chunk, uint32_t chunk_n) {
    h.V  = V;
    h.K  = K;
    h.tr = dup(trellis(r, K, V, kb));
    h.su = dup(f16_scales(r, K, 1.0, 1.0));  // +-1 signs
    h.sv = dup(f16_scales(r, V, 0.04, 0.08));
    h.w  = mk::Exl3LinearView{};
    h.w.trellis_i16 = h.tr.dev_ptr();
    h.w.suh_f16     = h.su.dev_ptr();
    h.w.svh_f16     = h.sv.dev_ptr();
    h.w.K           = K;
    h.w.N           = V;
    h.w.k_bits      = kb;
    h.w.codebook    = mul24 ? 3u : 2u;
    const auto sz4  = mk::exl3_hs_table_sizes(V, K);
    const auto sz2  = mk::exl3_hs2_table_sizes(V, K);
    h.q4    = dalloc(sz4.q4_bytes);
    h.gs    = dalloc(sz4.gscale_bytes);
    h.beta  = dalloc(sz4.beta_bytes);
    h.srow  = dalloc(sz4.srow_bytes);
    h.wl2   = dalloc(sz4.wl2_bytes);
    h.q2    = dalloc(sz2.q2_bytes);
    h.beta2 = dalloc(sz2.beta_bytes);
    mk::launch_exl3_hs_build(st(), h.w, chunk.dev_ptr(), chunk_n, h.q4.dev_ptr(), h.gs.dev_ptr(), h.beta.dev_ptr(), h.srow.dev_ptr(),
                             h.wl2.dev_ptr(), h.q2.dev_ptr(), h.beta2.dev_ptr());
    sync();
}

struct Top16 {
    std::vector<uint32_t> ids, vals;
};

inline void issue_top16(const Hs& h, const DeviceBuffer& x, uint32_t M, bool two_bit, const DeviceBuffer& ws, const DeviceBuffer& xrot,
                        const DeviceBuffer& ids, const DeviceBuffer& vals) {
    mk::launch_exl3_hs_top16_wmma(st(), x.dev_ptr(), h.w, h.q4.dev_ptr(), h.gs.dev_ptr(), h.srow.dev_ptr(), ws.dev_ptr(), xrot.dev_ptr(),
                                  ids.dev_ptr(), vals.dev_ptr(), M, two_bit ? h.q2.dev_ptr() : nullptr);
}

// One eager call with the given knob state; `n_resc2` = the forced 2-bit width (0 = env/default).
inline Top16 run_top16(const Hs& h, const DeviceBuffer& x, uint32_t M, bool two_bit, uint32_t n_resc2, int fuse, const DeviceBuffer& ws,
                       const DeviceBuffer& xrot, const DeviceBuffer& ids, const DeviceBuffer& vals) {
    mk::exl3_hs_set_mode_override_for_test(two_bit ? 1 : 0, -1);
    mk::exl3_hs_set_top16_rescore2_override_for_test(static_cast<int>(n_resc2));
    mk::exl3_hs_set_top16_fuse_p29w4_override_for_test(fuse);
    mk::exl3_hs_set_top16_dedup_override_for_test(1);
    CHECK_OK(gpu.st->memset_async(ids.view(), 0xFF, uint64_t(M) * 16u * 4u));
    CHECK_OK(gpu.st->memset_async(vals.view(), 0xFF, uint64_t(M) * 16u * 4u));
    issue_top16(h, x, M, two_bit, ws, xrot, ids, vals);
    sync();
    Top16 o;
    o.ids  = dl<uint32_t>(ids.view(), size_t(M) * 16u);
    o.vals = dl<uint32_t>(vals.view(), size_t(M) * 16u);
    return o;
}

// x rows: 1 = all zero (all-tie approximate scores), 2 = one NaN element, 5 = copy of row 0, 9 = constant 1.0.
inline std::vector<uint16_t> make_x(Rng& r, uint32_t K, double scale) {
    std::vector<uint16_t> x = rand_bf16(r, size_t(kMaxM) * K, scale);
    for (uint32_t k = 0u; k < K; ++k) {
        x[size_t(1) * K + k] = 0u;
        x[size_t(5) * K + k] = x[k];
        x[size_t(9) * K + k] = f2b(1.0f);
    }
    x[size_t(2) * K + 77u] = 0x7FC1u;
    return x;
}

inline void e2e_sweep(Rng& r, Tally& t) {
    constexpr uint32_t V = 32768u, K = 2048u, chunk_n = 2048u;
    DeviceBuffer       chunk = dalloc(uint64_t(K) * chunk_n * 2u);
    DeviceBuffer       ws    = dalloc(mk::exl3_hs_workspace_bytes(kMaxM, V));
    DeviceBuffer       xrot  = dalloc(uint64_t(kMaxM) * K * 2u);
    DeviceBuffer       ids   = dalloc(uint64_t(kMaxM) * 16u * 4u);
    DeviceBuffer       vals  = dalloc(uint64_t(kMaxM) * 16u * 4u);
    DeviceBuffer       x     = dup(make_x(r, K, 1.0));
    for (const bool mul24 : {false, true}) {
        Hs h;
        make_hs(r, h, V, K, 6u, mul24, chunk, chunk_n);
        CHECK(mk::exl3_hs_view_supported(h.w) && mk::exl3_hs_top16_supported(kMaxM, V, K));
        for (const bool two_bit : {false, true}) {
            const std::vector<uint32_t> widths = two_bit ? std::vector<uint32_t>{64u, 96u, 240u} : std::vector<uint32_t>{64u};
            for (const uint32_t nr : widths) {
                for (const uint32_t M : {1u, 2u, 4u, 8u, 16u}) {
                    const Top16    ref = run_top16(h, x, M, two_bit, two_bit ? nr : 0u, 0, ws, xrot, ids, vals);
                    const uint64_t c0  = fcnt();
                    const Top16    got = run_top16(h, x, M, two_bit, two_bit ? nr : 0u, 1, ws, xrot, ids, vals);
                    const uint64_t c1  = fcnt();
                    const Top16    got2 = run_top16(h, x, M, two_bit, two_bit ? nr : 0u, 1, ws, xrot, ids, vals);
                    const size_t   d    = ndiff_u32(got.ids, ref.ids) + ndiff_u32(got.vals, ref.vals);
                    const size_t   dd   = ndiff_u32(got.ids, got2.ids) + ndiff_u32(got.vals, got2.vals);
                    const bool     second = (M >= 2u) || (nr < kPool);
                    const bool     cb     = c1 != c0 + 1u + (second ? 1u : 0u);
                    // Finite rows (all but the NaN row 2) must return 16 valid ids with finite values.
                    size_t invalid = 0u;
                    for (uint32_t m = 0u; m < M; ++m) {
                        if (m == 2u) continue;
                        for (uint32_t j = 0u; j < 16u; ++j) {
                            float fv;
                            std::memcpy(&fv, &got.vals[size_t(m) * 16u + j], 4u);
                            invalid += (got.ids[size_t(m) * 16u + j] < V && std::isfinite(fv)) ? 0u : 1u;
                        }
                    }
                    if (d != 0u || dd != 0u || cb || invalid != 0u) {
                        std::fprintf(stderr,
                                     "  FAIL p29w4 top16 e2e mul24=%d %s n_resc=%u M=%u: diff=%zu nondet=%zu invalid=%zu counter delta=%llu\n",
                                     mul24 ? 1 : 0, two_bit ? "2-bit" : "4-bit", nr, M, d, dd, invalid,
                                     static_cast<unsigned long long>(c1 - c0));
                    }
                    t.d_out += d + invalid;
                    t.det_bad += dd;
                    t.cnt_bad += cb ? 1u : 0u;
                    ++t.cases;
                }
            }
        }

        // Default 2-bit width (override 0) == 64 ([P29-W5], was 96) when the env is unset: same output as the forced 64.
        if (mul24 && env_unset("MAGNETO_EXL3_HS_TOP16_2BIT_RESCORE")) {
            const Top16  a = run_top16(h, x, 8u, true, 0u, 1, ws, xrot, ids, vals);
            const Top16  b = run_top16(h, x, 8u, true, 64u, 0, ws, xrot, ids, vals);
            const size_t d = ndiff_u32(a.ids, b.ids) + ndiff_u32(a.vals, b.vals);
            if (d != 0u) std::fprintf(stderr, "  FAIL p29w4 top16 default rescore2 (64) vs forced 64: diff=%zu\n", d);
            t.d_out += d;
            ++t.cases;
        }

        // (P29W4-3) HipGraph: FUSE 1 captured once (2-bit, n_resc 96, M = 4).
        if (mul24) {
            constexpr uint32_t kM = 4u;
            mk::exl3_hs_set_mode_override_for_test(1, -1);
            mk::exl3_hs_set_top16_rescore2_override_for_test(96);
            mk::exl3_hs_set_top16_fuse_p29w4_override_for_test(1);
            mk::exl3_hs_set_top16_dedup_override_for_test(1);
            sync();
            const uint64_t                c0 = fcnt();
            std::unique_ptr<HipGraphExec> exec;
            CHECK_OK(gpu.st->begin_capture());
            issue_top16(h, x, kM, true, ws, xrot, ids, vals);
            CHECK_OK(gpu.st->end_capture(&exec));
            const uint64_t c1 = fcnt();
            CHECK(exec != nullptr && exec->valid());
            if (c1 != c0 + 2u) {
                std::fprintf(stderr, "  FAIL p29w4 top16 graph capture: counter delta %llu (want 2)\n", static_cast<unsigned long long>(c1 - c0));
                ++t.cnt_bad;
            }
            if (exec != nullptr && exec->valid()) {
                for (int rep = 0; rep < 2; ++rep) {
                    const auto nx = make_x(r, K, 0.5 + rep);
                    upload_bytes(x.view(0u, nx.size() * 2u), nx.data(), nx.size() * 2u);
                    CHECK_OK(gpu.st->memset_async(ids.view(), 0xFF, uint64_t(kM) * 16u * 4u));
                    CHECK_OK(gpu.st->memset_async(vals.view(), 0xFF, uint64_t(kM) * 16u * 4u));
                    CHECK_OK(gpu.st->launch_graph(*exec));
                    sync();
                    const auto   gi  = dl<uint32_t>(ids.view(), kM * 16u);
                    const auto   gv  = dl<uint32_t>(vals.view(), kM * 16u);
                    const uint64_t c2 = fcnt();
                    const Top16  ref = run_top16(h, x, kM, true, 96u, 0, ws, xrot, ids, vals);
                    const size_t d   = ndiff_u32(gi, ref.ids) + ndiff_u32(gv, ref.vals);
                    if (d != 0u) std::fprintf(stderr, "  FAIL p29w4 top16 graph replay %d vs eager FUSE 0: diff=%zu\n", rep, d);
                    t.d_graph += d;
                    t.cnt_bad += (c2 == c1) ? 0u : 1u;  // replays never touch the host counter
                    ++t.cases;
                }
            }
            reset_hooks();
        }
    }
    reset_hooks();
}

// =============================================================================================================================
// (P29W4-4) 3C: count 5 / 6 dense_multi
// =============================================================================================================================
constexpr uint32_t kTgtN[6] = {1024u, 512u, 2048u, 256u, 768u, 384u};
constexpr uint32_t kMinM    = 2u;

struct Lin {
    DeviceBuffer       tr, su, sv;
    mk::Exl3LinearView w{};
};

inline void make_lin(Rng& r, Lin& l, uint32_t K, uint32_t N, uint32_t kb) {
    l.tr            = dup(trellis(r, K, N, kb));
    l.su            = dup(f16_scales(r, K, 0.5, 1.5));
    l.sv            = dup(f16_scales(r, N, 0.05, 0.18));
    l.w             = mk::Exl3LinearView{};
    l.w.trellis_i16 = l.tr.dev_ptr();
    l.w.suh_f16     = l.su.dev_ptr();
    l.w.svh_f16     = l.sv.dev_ptr();
    l.w.K           = K;
    l.w.N           = N;
    l.w.k_bits      = kb;
    l.w.codebook    = 3u;
}

inline void pin_w4(int fq) {
    mk::exl3_w4a8_set_multi_fq_p29w3_override_for_test(fq);
    mk::exl3_w4a8_set_multi_mixed_p21_override_for_test(1);
    mk::exl3_w4a8_set_atomic_sk_override_for_test(2);
    mk::exl3_w4a8_set_multi_override_for_test(1);
    mk::exl3_w4a8_set_bm16_pf_override_for_test(4);
}

inline void multi_sweep(Rng& r, Tally& t) {
    constexpr uint32_t K = 2048u;
    const uint32_t     kb_sets[2][6] = {{4u, 4u, 4u, 4u, 4u, 4u}, {4u, 6u, 6u, 4u, 5u, 6u}};
    const char* const  tags[2]       = {"kb4", "mixed 4/6/6/4/5/6"};
    DeviceBuffer       x             = dup(rand_bf16(r, size_t(kMaxM) * K, 0.85));
    DeviceBuffer       y_r[6], y_p[6], ws_r[6];
    for (uint32_t i = 0u; i < 6u; ++i) {
        y_r[i]  = dalloc(uint64_t(kMaxM) * kTgtN[i] * 4u, false);
        y_p[i]  = dalloc(uint64_t(kMaxM) * kTgtN[i] * 4u, false);
        ws_r[i] = dalloc(mk::exl3_w4a8_dense_ws_bytes(kMaxM, K, kTgtN[i]));
    }
    DeviceBuffer ws_p = dalloc(mk::exl3_w4a8_dense_ws_bytes(kMaxM, K, 2048u));
    for (uint32_t s = 0u; s < 2u; ++s) {
        Lin lin[6];
        for (uint32_t i = 0u; i < 6u; ++i) make_lin(r, lin[i], K, kTgtN[i], kb_sets[s][i]);
        for (const uint32_t count : {5u, 6u}) {
            for (const uint32_t M : {2u, 8u, 16u}) {
                const uint32_t f32_mask = (M & 2u) ? 0x15u : 0x2Au;
                // Per-target references (`launch_exl3_w4a8_dense` alone, same knob pins).
                pin_w4(1);
                std::vector<std::vector<uint32_t>> ref(count);
                for (uint32_t i = 0u; i < count; ++i) {
                    const bool f32 = ((f32_mask >> i) & 1u) != 0u;
                    CHECK_OK(gpu.st->memset_async(y_r[i].view(), 0xA5, y_r[i].size()));
                    mk::launch_exl3_w4a8_dense(st(), x.dev_ptr(), lin[i].w, y_r[i].dev_ptr(), ws_r[i].dev_ptr(), M, f32, kMinM, false);
                    const uint64_t nb = uint64_t(M) * kTgtN[i] * (f32 ? 4u : 2u);
                    ref[i]            = dl<uint32_t>(y_r[i].view(0u, nb), size_t(nb / 4u));
                }
                for (const int fq : {1, 0}) {
                    pin_w4(fq);
                    CHECK_OK(gpu.st->memset_async(ws_p.view(), 0xA5, ws_p.size()));
                    mk::Exl3W4A8MultiTarget tg[6];
                    for (uint32_t i = 0u; i < count; ++i) {
                        CHECK_OK(gpu.st->memset_async(y_p[i].view(), 0xA5, y_p[i].size()));
                        tg[i].w          = lin[i].w;
                        tg[i].y_out      = y_p[i].dev_ptr();
                        tg[i].out_is_f32 = ((f32_mask >> i) & 1u) != 0u;
                    }
                    sync();
                    const uint64_t c0 = mk::exl3_w4a8_p15_launch_count_for_test(K15::kMultiFqP29W3);
                    mk::launch_exl3_w4a8_dense_multi(st(), x.dev_ptr(), tg, count, ws_p.dev_ptr(), M, kMinM, false);
                    sync();
                    const uint64_t c1 = mk::exl3_w4a8_p15_launch_count_for_test(K15::kMultiFqP29W3);
                    size_t         d  = 0u;
                    for (uint32_t i = 0u; i < count; ++i) {
                        const bool     f32 = ((f32_mask >> i) & 1u) != 0u;
                        const uint64_t nb  = uint64_t(M) * kTgtN[i] * (f32 ? 4u : 2u);
                        d += ndiff_u32(dl<uint32_t>(y_p[i].view(0u, nb), size_t(nb / 4u)), ref[i]);
                    }
                    const uint64_t want = (fq != 0) ? ((count == 5u) ? 1u : 2u) : 0u;
                    const bool     cb   = (c1 - c0) != want;
                    if (d != 0u || cb) {
                        std::fprintf(stderr, "  FAIL p29w4 dense_multi %s count=%u M=%u fq=%d: diff=%zu kMultiFqP29W3 delta=%llu (want %llu)\n",
                                     tags[s], count, M, fq, d, static_cast<unsigned long long>(c1 - c0),
                                     static_cast<unsigned long long>(want));
                    }
                    t.d_out += d;
                    t.cnt_bad += cb ? 1u : 0u;
                    ++t.cases;
                }
            }
        }
    }
    reset_hooks();
}

inline bool run() {
    std::printf("[P29-W4] EXL3 HS top-16 2-bit defaults + FUSE_P29W4 pick / sort / dedup compaction + count > 4 dense_multi P29W3 groups...\n");
    const int f0 = g_failures;
    HookGuard guard;
    Rng       r(2904u);
    knob_tests();

    Tally a;
    select_sweep(r, a);
    CHECK(a.d_cand == 0u);
    CHECK(a.d_work == 0u);
    CHECK(a.d_items == 0u);
    CHECK(a.ret_bad == 0u);
    CHECK(a.cnt_bad == 0u);
    std::printf("  %s p29w4 selection P29W4 vs legacy (V 256..131072 x 6 patterns x M 1..16 x n_resc 64/96/240, dedup on/off): diff cand=%zu "
                "worklist=%zu items=%zu ret_bad=%zu cnt_bad=%zu (%zu cases)\n",
                (a.d_cand + a.d_work + a.d_items + a.ret_bad + a.cnt_bad) == 0u ? "ok  " : "FAIL", a.d_cand, a.d_work, a.d_items,
                a.ret_bad, a.cnt_bad, a.cases);

    Tally b;
    e2e_sweep(r, b);
    CHECK(b.d_out == 0u);
    CHECK(b.det_bad == 0u);
    CHECK(b.cnt_bad == 0u);
    CHECK(b.d_graph == 0u);
    std::printf("  %s p29w4 top16 e2e FUSE 1 vs 0 (mul1/mul24 x 4-bit + 2-bit n_resc 64/96/240 x M 1..16, zero / NaN / dup / const rows, "
                "graph): diff=%zu nondet=%zu cnt_bad=%zu graph=%zu (%zu cases)\n",
                (b.d_out + b.det_bad + b.cnt_bad + b.d_graph) == 0u ? "ok  " : "FAIL", b.d_out, b.det_bad, b.cnt_bad, b.d_graph, b.cases);

    Tally c;
    multi_sweep(r, c);
    CHECK(c.d_out == 0u);
    CHECK(c.cnt_bad == 0u);
    std::printf("  %s p29w4 dense_multi count 5/6 (kb4 + mixed, M 2/8/16, P29W3 groups on/off) vs per-target dense: diff=%zu cnt_bad=%zu "
                "(%zu cases)\n",
                (c.d_out + c.cnt_bad) == 0u ? "ok  " : "FAIL", c.d_out, c.cnt_bad, c.cases);
    return g_failures == f0;
}

} // namespace p29w4t

[[maybe_unused]] bool qwen4_p29w4_exl3_hs_gpu_test() { return p29w4t::run(); }
