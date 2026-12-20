// models/qwen4/tests/test_p29w2_df_head.inc -- [P29W2] MAGNETO_Q4_DF_HEAD_GREEDY_P29W2 (fused DFlash greedy head: TP=1 finalize,
// TP=2 argmax push / merge, fused wait + merge_top16) property tests (gfx1201).
//
// NOT a standalone TU. Included INSIDE the anonymous namespace of `test_qwen4_kernels_gpu.cpp` (right after `test_p29_dflash_p2p.inc`,
// before the closing `} // namespace`), like every other .inc there. Wire it up (coordinator), 2 lines:
//
//     #include "test_p29w2_df_head.inc"                  // after test_p29_dflash_p2p.inc
//     CHECK(qwen4_p29w2_df_head_gpu_test());             // in main(), after CHECK(qwen4_p29_dflash_p2p_gpu_test());
//
// Asserts:
//   KNOBS.    parse() table (static_assert + runtime), override round trips {-1, 0, 1, 2, 7, -5}, enabled() == mode() > 0, policy
//             `qwen4_df_head_variant_p29w2` invariants over every ctx combination (never above the requested mode, mode 0 == legacy).
//   INVALID.  M == 0 / 17 / k == 17 / null pointers on all 4 launchers: rc != 0 and NO launch counted.
//   TP1.      launch_dflash_greedy_finalize_p29w2 == hip_launch_dflash_cand_select (rank 0, temp 0, no cut) 0-bit-diff on out_k, ids,
//             probs (all 16 slots incl. the 0x5A poison tail), M x ignore_eos x multiplier x softcap x EOS pattern.
//   TP2.      push_argmax + merge_argmax on single-GPU loopback and (when 2 GPUs with P2P are visible) real dual-GPU ranks, vs a
//             host-computed winner (rank 0 wins exact cross-rank ties, lower global id) fed to cand_select; non-finite fallback id 0;
//             bounded-spin timeout (ctrl[2] & 1); 100-replay paired HipGraphs without ctrl reset (ctrl_push[0] == 100,
//             ctrl_wait[1] == 100, ctrl_wait[2] == 0).
//   WAITMERGE. launch_dflash_p2p_wait_merge_top16_p29w2 == wait_flag + merge_top16 0-bit-diff (k, n_remote, multiplier, ties,
//             NaN / Inf), counter, 20-replay HipGraph.

} // namespace

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <memory>
#include <vector>

#include "../kernels/qwen4_dflash_q8.hpp"

namespace {
namespace p29w2_df_head_test {

namespace mq = ::magneto::qwen4;
namespace am = ::magneto::qwen4::k_dflash_p29w2;
namespace p2 = ::magneto::qwen4::k_dflash_p2p;
namespace kd = ::magneto::k_dflash;

constexpr uint32_t kVocab = 248320u;
constexpr int32_t  kOff1  = 124160;
constexpr uint64_t kSpin  = 40000000ull;

static_assert(mq::qwen4_df_head_greedy_p29w2_parse("0") == 0 && mq::qwen4_df_head_greedy_p29w2_parse("1") == 1 &&
                  mq::qwen4_df_head_greedy_p29w2_parse("2") == 2,
              "P29W2 knob: exact '0' / '1' / '2'");
static_assert(mq::kQ4DfHeadLegacyP29W2 == 0u && mq::kQ4DfHeadHoistP29W2 == 1u && mq::kQ4DfHeadGreedyP29W2 == 2u,
              "P29W2 variant ids");
static_assert(am::kAmMaxRows == 16u && am::kAmPayloadBytes == 2u * am::kAmSlotBytes && am::kAmSlotBytes == 8u * am::kAmMaxRows &&
                  am::kTop16 == 16u,
              "P29W2 argmax wire layout: 2 slots x (16 rows x {id, val})");
static_assert(mq::qwen4_df_head_variant_p29w2(0, mq::Qwen4DfHeadCtxP29W2{}) == mq::kQ4DfHeadLegacyP29W2, "mode 0 is always legacy");

struct Guard {
    Guard() {
        mq::qwen4_set_df_head_greedy_p29w2_override_for_test(-1);
        mq::qwen4_reset_df_head_greedy_p29w2_launches_for_test();
    }
    ~Guard() {
        mq::qwen4_set_df_head_greedy_p29w2_override_for_test(-1);
        mq::qwen4_reset_df_head_greedy_p29w2_launches_for_test();
    }
};

struct Xs {
    uint64_t s;
    explicit Xs(uint64_t seed) : s(seed * 0x9E3779B97F4A7C15ull + 0x1234567ull) {
        if (s == 0) s = 1;
    }
    uint32_t u32() {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        return uint32_t(s >> 32);
    }
    float uni(float lo, float hi) { return lo + (hi - lo) * (float(u32() >> 8) * (1.0f / 16777216.0f)); }
};

// ------------------------------------------------------------------------------------------------------------- rank helpers
struct Rank {
    HipDevice* dev = nullptr;
    HipStream* st  = nullptr;
    void*      hs() const { return st->native_handle(); }
};

bool ralloc(const Rank& r, uint64_t bytes, bool fine, int fill, DeviceBuffer* out) {
    if (bytes < 256u) bytes = 256u;
    CHECK_OK(r.dev->set_current());
    Status s = fine ? r.dev->alloc_finegrained(bytes, out) : r.dev->alloc_device(bytes, out);
    if (!s.ok() && fine) s = r.dev->alloc_device(bytes, out);
    CHECK_OK(s);
    if (!out->valid()) return false;
    CHECK_OK(r.st->memset_async(out->view(), uint8_t(fill), bytes));
    CHECK_OK(r.st->synchronize());
    return true;
}

void rfill(const Rank& r, const DeviceBuffer& b, int fill) {
    CHECK_OK(r.dev->set_current());
    CHECK_OK(r.st->memset_async(b.view(), uint8_t(fill), b.size()));
    CHECK_OK(r.st->synchronize());
}

void rup(const Rank& r, const DeviceBuffer& b, const void* src, uint64_t bytes) {
    CHECK_OK(r.dev->set_current());
    CHECK_OK(r.st->upload_sync(src, b.view(0, bytes), bytes));
}

void rdl(const Rank& r, const DeviceBuffer& b, void* dst, uint64_t bytes) {
    CHECK_OK(r.dev->set_current());
    CHECK_OK(r.st->download_sync(b.view(0, bytes), dst, bytes));
}

struct SelOut {
    uint32_t k = 0;
    int32_t  ids[16];
    uint32_t pb[16];
    SelOut() {
        std::memset(ids, 0, sizeof(ids));
        std::memset(pb, 0, sizeof(pb));
    }
};

bool same_sel(const SelOut& a, const SelOut& b) {
    return a.k == b.k && std::memcmp(a.ids, b.ids, sizeof(a.ids)) == 0 && std::memcmp(a.pb, b.pb, sizeof(a.pb)) == 0;
}

bool tail_poisoned(const SelOut& o) {
    for (uint32_t s = (o.k > 16u ? 16u : o.k); s < 16u; ++s)
        if (o.ids[s] != 0x5A5A5A5A || o.pb[s] != 0x5A5A5A5Au) return false;
    return true;
}

struct OutBufs {
    DeviceBuffer k, ids, pr;
    bool         init(const Rank& r) {
        return ralloc(r, 256, false, 0x5A, &k) && ralloc(r, 256, false, 0x5A, &ids) && ralloc(r, 256, false, 0x5A, &pr);
    }
    void poison(const Rank& r) {
        rfill(r, k, 0x5A);
        rfill(r, ids, 0x5A);
        rfill(r, pr, 0x5A);
    }
    SelOut read(const Rank& r) {
        SelOut o;
        rdl(r, k, &o.k, 4);
        rdl(r, ids, o.ids, 64);
        rdl(r, pr, o.pb, 64);
        return o;
    }
};

// Reference: hip_launch_dflash_cand_select (rank 0 => pure base-logit greedy) on a [M, 16] candidate table whose col 0 is {g[s], base[s]}.
SelOut ref_select(const std::vector<int32_t>& g, const std::vector<float>& base, uint32_t M, int32_t eos, uint32_t ign, float softcap) {
    const Rank        r{gpu.dev.get(), gpu.st};
    std::vector<int32_t> cid(size_t(M) * 16u);
    std::vector<float>   cb(size_t(M) * 16u);
    for (uint32_t s = 0; s < M; ++s)
        for (uint32_t c = 0; c < 16u; ++c) {
            cid[size_t(s) * 16u + c] = c == 0 ? g[s] : int32_t(230000u + c);
            cb[size_t(s) * 16u + c]  = c == 0 ? base[s] : base[s] - 1.0f * float(c);
        }
    DeviceBuffer dci, dcb, anc;
    OutBufs      o;
    SelOut       out;
    if (!ralloc(r, cid.size() * 4u, false, 0, &dci) || !ralloc(r, cb.size() * 4u, false, 0, &dcb) || !ralloc(r, 256, false, 0, &anc) ||
        !o.init(r)) {
        CHECK(false);
        return out;
    }
    rup(r, dci, cid.data(), cid.size() * 4u);
    rup(r, dcb, cb.data(), cb.size() * 4u);
    kd::DFlashSelectorLaunchArgs a;
    a.cand_ids        = dci.dev_ptr();
    a.cand_base       = dcb.dev_ptr();
    a.anchor_ids      = anc.dev_ptr();
    a.out_ids         = o.ids.dev_ptr();
    a.out_probs       = o.pr.dev_ptr();
    a.out_k           = o.k.dev_ptr();
    a.K_draft         = M;
    a.top_k           = 16u;
    a.rank            = 0u;
    a.batch_count     = 1u;
    a.out_stride      = 16u;
    a.eos_token_id    = eos;
    a.ignore_eos_mask = ign;
    a.min_draft_k     = 1u;
    a.softcap         = softcap;
    a.step_tau        = 0.0f;
    a.cum_cut         = 0.0f;
    kd::hip_launch_dflash_cand_select(r.hs(), a);
    CHECK_OK(r.st->synchronize());
    return o.read(r);
}

// ------------------------------------------------------------------------------------------------------------------ KNOBS
bool knob_test() {
    const int f0 = g_failures;
    // parse
    const int dflt = mq::qwen4_df_head_greedy_p29w2_parse(nullptr);
    CHECK(dflt >= 0 && dflt <= 2);
    CHECK(mq::qwen4_df_head_greedy_p29w2_parse("") == dflt);
    CHECK(mq::qwen4_df_head_greedy_p29w2_parse("0") == 0);
    CHECK(mq::qwen4_df_head_greedy_p29w2_parse("1") == 1);
    CHECK(mq::qwen4_df_head_greedy_p29w2_parse("2") == 2);
    for (const char* bad : {"3", "-1", "01"}) {
        const int v = mq::qwen4_df_head_greedy_p29w2_parse(bad);
        CHECK(v >= 0 && v <= 2);
    }
    CHECK(mq::qwen4_df_head_greedy_p29w2_parse("3") == dflt);
    CHECK(mq::qwen4_df_head_greedy_p29w2_parse("-1") == dflt);

    // override round trips
    mq::qwen4_set_df_head_greedy_p29w2_override_for_test(-1);
    const int def = mq::qwen4_df_head_greedy_p29w2_mode();
    CHECK(def >= 0 && def <= 2);
    CHECK(mq::qwen4_df_head_greedy_p29w2_enabled() == (def > 0));
    for (int v : {-1, 0, 1, 2, 7, -5}) {
        mq::qwen4_set_df_head_greedy_p29w2_override_for_test(v);
        const int expect = (v >= 0 && v <= 2) ? v : def;
        CHECK(mq::qwen4_df_head_greedy_p29w2_mode() == expect);
        CHECK(mq::qwen4_df_head_greedy_p29w2_enabled() == (expect > 0));
    }
    mq::qwen4_set_df_head_greedy_p29w2_override_for_test(-1);

    // policy invariants over every ctx combination
    for (int mode = 0; mode <= 2; ++mode) {
        for (uint32_t bits = 0; bits < 256u; ++bits) {
            mq::Qwen4DfHeadCtxP29W2 c;
            c.single_round  = (bits & 1u) != 0;
            c.cut_q         = (bits & 2u) ? 3u : 0u;
            c.step_tau      = (bits & 4u) ? 0.5f : 0.0f;
            c.tree_tab      = (bits & 8u) != 0;
            c.selector_rank = (bits & 16u) ? 256u : 0u;
            c.softcap       = (bits & 32u) ? 30.0f : 0.0f;
            c.argmax_ready  = (bits & 64u) != 0;
            c.tp_ready      = (bits & 128u) != 0;
            const uint32_t v = mq::qwen4_df_head_variant_p29w2(mode, c);
            CHECK(v <= mq::kQ4DfHeadGreedyP29W2);
            CHECK(v == mq::qwen4_df_head_variant_p29w2(mode, c));
            if (mode == 0) CHECK(v == mq::kQ4DfHeadLegacyP29W2);
            if (mode == 1 && (c.selector_rank != 0u || c.softcap > 0.0f)) CHECK(v == mq::kQ4DfHeadHoistP29W2);
            if (mode > 0 && (!c.single_round || c.cut_q != 0u || c.step_tau > 0.0f || c.tree_tab || !c.argmax_ready || !c.tp_ready)) {
                CHECK(v == mq::kQ4DfHeadHoistP29W2);
            }
        }
    }
    std::printf("  [p29w2] knobs (parse, override round trips, policy invariants): %s\n", g_failures == f0 ? "PASS" : "FAIL");
    return g_failures == f0;
}

// -------------------------------------------------------------------------------------------------------- INVALID ARGUMENTS
uint64_t all_launches() {
    return mq::qwen4_df_head_greedy_p29w2_launches_for_test() + mq::qwen4_df_p2p_wait_merge_p29w2_launches_for_test();
}

bool invalid_test() {
    const int f0 = g_failures;
    const Rank r{gpu.dev.get(), gpu.st};
    DeviceBuffer b[8];
    for (auto& x : b) CHECK(ralloc(r, 1024, true, 0, &x));
    void* const p  = b[0].dev_ptr();
    void* const q  = b[1].dev_ptr();
    void* const o0 = b[2].dev_ptr();
    void* const o1 = b[3].dev_ptr();
    void* const o2 = b[4].dev_ptr();
    void* const c0 = b[5].dev_ptr();
    void* const c1 = b[6].dev_ptr();
    void* const rv = b[7].dev_ptr();
    void* const hs = r.hs();
    mq::qwen4_reset_df_head_greedy_p29w2_launches_for_test();
    const auto fin = [&](uint32_t M, const void* ids, const void* vals, void* ok, void* oi, void* op) {
        return am::launch_dflash_greedy_finalize_p29w2(hs, ids, vals, 0, 1.0f, 0.0f, kVocab, 100, 0u, M, ok, oi, op);
    };
    CHECK(fin(0u, p, q, o0, o1, o2) != 0);
    CHECK(fin(17u, p, q, o0, o1, o2) != 0);
    CHECK(fin(4u, nullptr, q, o0, o1, o2) != 0);
    CHECK(fin(4u, p, nullptr, o0, o1, o2) != 0);
    CHECK(fin(4u, p, q, nullptr, o1, o2) != 0);
    CHECK(fin(4u, p, q, o0, nullptr, o2) != 0);
    CHECK(fin(4u, p, q, o0, o1, nullptr) != 0);
    const auto push = [&](uint32_t M, const void* ids, const void* vals, void* peer, void* ctrl) {
        return am::launch_dflash_p2p_push_argmax_p29w2(hs, ids, vals, M, peer, ctrl);
    };
    CHECK(push(0u, p, q, rv, c0) != 0);
    CHECK(push(17u, p, q, rv, c0) != 0);
    CHECK(push(4u, nullptr, q, rv, c0) != 0);
    CHECK(push(4u, p, nullptr, rv, c0) != 0);
    CHECK(push(4u, p, q, nullptr, c0) != 0);
    CHECK(push(4u, p, q, rv, nullptr) != 0);
    const auto mrg = [&](uint32_t M, const void* ids, const void* vals, const void* recv, void* ctrl, void* ok, void* oi, void* op) {
        return am::launch_dflash_p2p_merge_argmax_p29w2(hs, ids, vals, 0, recv, kOff1, ctrl, 64u, 0u, 1.0f, 0.0f, kVocab, 100, 0u, M, ok,
                                                        oi, op);
    };
    CHECK(mrg(0u, p, q, rv, c1, o0, o1, o2) != 0);
    CHECK(mrg(17u, p, q, rv, c1, o0, o1, o2) != 0);
    CHECK(mrg(4u, nullptr, q, rv, c1, o0, o1, o2) != 0);
    CHECK(mrg(4u, p, nullptr, rv, c1, o0, o1, o2) != 0);
    CHECK(mrg(4u, p, q, nullptr, c1, o0, o1, o2) != 0);
    CHECK(mrg(4u, p, q, rv, nullptr, o0, o1, o2) != 0);
    CHECK(mrg(4u, p, q, rv, c1, nullptr, o1, o2) != 0);
    CHECK(mrg(4u, p, q, rv, c1, o0, nullptr, o2) != 0);
    CHECK(mrg(4u, p, q, rv, c1, o0, o1, nullptr) != 0);
    const auto wm_full = [&](uint32_t k, uint32_t nr, const void* flag, void* ctrl, void* oi, void* ov, const void* i0,
                             const void* v0, const void* i1, const void* v1) {
        return am::launch_dflash_p2p_wait_merge_top16_p29w2(hs, flag, ctrl, 64u, 0u, i0, v0, 0, i1, v1, kOff1, nr, 1.0f, oi, ov, k);
    };
    const auto wm = [&](uint32_t k, uint32_t nr, const void* flag, void* ctrl, void* oi, void* ov) {
        return wm_full(k, nr, flag, ctrl, oi, ov, p, q, p, q);
    };
    CHECK(wm(17u, 16u, rv, c1, o0, o1) != 0);
    CHECK(wm(4u, 17u, rv, c1, o0, o1) != 0);
    CHECK(wm(4u, 16u, nullptr, c1, o0, o1) != 0);
    CHECK(wm(4u, 16u, rv, nullptr, o0, o1) != 0);
    CHECK(wm(4u, 16u, rv, c1, nullptr, o1) != 0);
    CHECK(wm(4u, 16u, rv, c1, o0, nullptr) != 0);
    CHECK(wm_full(4u, 16u, rv, c1, o0, o1, nullptr, q, p, q) != 0);
    CHECK(wm_full(4u, 16u, rv, c1, o0, o1, p, nullptr, p, q) != 0);
    CHECK(wm_full(4u, 16u, rv, c1, o0, o1, p, q, nullptr, q) != 0);
    CHECK(wm_full(4u, 16u, rv, c1, o0, o1, p, q, p, nullptr) != 0);
    CHECK(wm_full(4u, 0u, rv, c1, o0, o1, nullptr, q, nullptr, nullptr) != 0);
    CHECK_OK(r.st->synchronize());
    CHECK(all_launches() == 0u);
    std::printf("  [p29w2] invalid arguments (M 0 / 17, k 17, nullptr; rc != 0, 0 launches): %s\n", g_failures == f0 ? "PASS" : "FAIL");
    return g_failures == f0;
}

// ------------------------------------------------------------------------------------------------------------------- TP = 1
constexpr int32_t kEos1 = 200000;

bool tp1_test() {
    const int f0 = g_failures;
    const Rank r{gpu.dev.get(), gpu.st};
    DeviceBuffer d_ids, d_vals;
    OutBufs      o;
    CHECK(ralloc(r, 256, false, 0, &d_ids) && ralloc(r, 256, false, 0, &d_vals) && o.init(r));
    uint64_t seed = 1;
    uint64_t ncase = 0, nbad = 0;
    for (uint32_t M : {1u, 4u, 7u, 8u, 16u}) {
        for (uint32_t ign : {0u, 1u})
            for (float mult : {1.0f, 0.5f})
                for (float softcap : {0.0f, 30.0f})
                    for (int variant = 0; variant < 8; ++variant) {
                        Xs                   rng(seed++);
                        const int32_t        off = (variant % 3 == 1) ? 4096 : 0;
                        std::vector<int32_t> ids(16, 0), g(M);
                        std::vector<float>   vals(16, 0.0f), base(M);
                        const bool           neg = variant >= 6;
                        for (uint32_t s = 0; s < M; ++s) {
                            ids[s]  = int32_t(100u + (rng.u32() % 4000u));
                            vals[s] = neg ? rng.uni(-12.0f, -0.5f) : rng.uni(0.5f, 8.0f);
                        }
                        const auto eos_at = [&](uint32_t s) { ids[s] = kEos1 - off; };
                        switch (variant) {
                        case 1: eos_at(0); break;
                        case 2: eos_at(M > 1 ? 1u : 0u); break;
                        case 3:
                        case 7: eos_at(M / 2u); break;
                        case 4: eos_at(M - 1u); break;
                        case 5:
                            for (uint32_t s = 0; s < M; ++s) eos_at(s);
                            break;
                        default: break;
                        }
                        for (uint32_t s = 0; s < M; ++s) {
                            g[s]    = ids[s] + off;
                            base[s] = vals[s] * mult;
                        }
                        rup(r, d_ids, ids.data(), 64);
                        rup(r, d_vals, vals.data(), 64);
                        o.poison(r);
                        const uint64_t l0 = mq::qwen4_df_head_greedy_p29w2_launches_for_test();
                        const int32_t  rc = am::launch_dflash_greedy_finalize_p29w2(r.hs(), d_ids.dev_ptr(), d_vals.dev_ptr(), off, mult, softcap,
                                                                                  kVocab, kEos1, ign, M, o.k.dev_ptr(), o.ids.dev_ptr(),
                                                                                  o.pr.dev_ptr());
                        CHECK_OK(r.st->synchronize());
                        const SelOut got = o.read(r);
                        const SelOut ref = ref_select(g, base, M, kEos1, ign, softcap);
                        ++ncase;
                        bool ok = rc == 0 && mq::qwen4_df_head_greedy_p29w2_launches_for_test() == l0 + 1u && same_sel(got, ref) &&
                                  tail_poisoned(got) && tail_poisoned(ref) && got.k >= 1u && got.k <= M;
                        if (variant == 1 && ign == 0u) ok = ok && got.k == 1u;
                        if (variant == 5 && ign == 0u) ok = ok && got.k == 1u;
                        if (variant == 0 || variant == 6) ok = ok && got.k == M;
                        if (!ok) {
                            ++nbad;
                            std::fprintf(stderr, "  FAIL p29w2 TP1 M=%u ign=%u mult=%g cap=%g variant=%d: rc=%d k=%u/%u\n", M, ign, double(mult),
                                         double(softcap), variant, int(rc), got.k, ref.k);
                        }
                        CHECK(ok);
                    }
    }
    std::printf("  [p29w2] TP=1 finalize == cand_select (%llu cases, 0-bit-diff incl. 0x5A tail): %s\n", static_cast<unsigned long long>(ncase),
                nbad == 0 && g_failures == f0 ? "PASS" : "FAIL");
    return g_failures == f0;
}

// ------------------------------------------------------------------------------------------------------------------- TP = 2
// dual == false: loopback on one GPU: data[0] is the LOCAL list, data[1] is pushed into recv[0] (so local and remote differ).
// dual == true : rank i holds data[i], pushes into the peer's recv, merges its own recv.
struct Rig {
    bool         dual = false;
    Rank         r[2];
    DeviceBuffer ids[2], vals[2], recv[2], cp[2], cw[2];
    OutBufs      out[2];
    std::unique_ptr<HipGraphExec> gx[2];

    uint32_t n() const { return dual ? 2u : 1u; }

    bool init(const Rank& a, const Rank& b, bool dual_) {
        dual = dual_;
        r[0] = a;
        r[1] = dual_ ? b : a;
        bool ok = true;
        for (uint32_t i = 0; i < 2u; ++i) ok = ok && ralloc(r[i], 256, false, 0, &ids[i]) && ralloc(r[i], 256, false, 0, &vals[i]);
        for (uint32_t i = 0; i < n(); ++i)
            ok = ok && ralloc(r[i], am::kAmFlagBytes + am::kAmPayloadBytes, true, 0, &recv[i]) && ralloc(r[i], 256, false, 0, &cp[i]) &&
                 ralloc(r[i], 256, false, 0, &cw[i]) && out[i].init(r[i]);
        return ok;
    }
    void reset() {
        for (uint32_t i = 0; i < n(); ++i) {
            rfill(r[i], recv[i], 0);
            rfill(r[i], cp[i], 0);
            rfill(r[i], cw[i], 0);
            out[i].poison(r[i]);
        }
    }
    void upload(const std::vector<int32_t> (&vi)[2], const std::vector<float> (&vv)[2]) {
        for (uint32_t i = 0; i < 2u; ++i) {
            rup(r[i], ids[i], vi[i].data(), 64);
            rup(r[i], vals[i], vv[i].data(), 64);
        }
    }
    int32_t push(uint32_t p, uint32_t M) {
        const uint32_t s = dual ? p : 1u;
        CHECK_OK(r[p].dev->set_current());
        return am::launch_dflash_p2p_push_argmax_p29w2(r[p].hs(), ids[s].dev_ptr(), vals[s].dev_ptr(), M,
                                                       dual ? recv[1u - p].dev_ptr() : recv[0].dev_ptr(), cp[p].dev_ptr());
    }
    int32_t merge(uint32_t m, uint32_t M, uint64_t spin, float mult, float softcap, int32_t eos, uint32_t ign) {
        const int32_t off[2] = {0, kOff1};
        CHECK_OK(r[m].dev->set_current());
        return am::launch_dflash_p2p_merge_argmax_p29w2(r[m].hs(), ids[m].dev_ptr(), vals[m].dev_ptr(), off[m], recv[m].dev_ptr(), off[1u - m],
                                                        cw[m].dev_ptr(), spin, 0u, mult, softcap, kVocab, eos, ign, M, out[m].k.dev_ptr(),
                                                        out[m].ids.dev_ptr(), out[m].pr.dev_ptr());
    }
    void sync() {
        for (uint32_t i = 0; i < n(); ++i) {
            CHECK_OK(r[i].dev->set_current());
            CHECK_OK(r[i].st->synchronize());
        }
        CHECK_OK(gpu.dev->set_current());
    }
    bool run_eager(uint32_t M, uint64_t spin, float mult, float softcap, int32_t eos, uint32_t ign) {
        bool ok = true;
        for (uint32_t p = 0; p < n(); ++p) ok = ok && push(p, M) == 0;
        for (uint32_t m = 0; m < n(); ++m) ok = ok && merge(m, M, spin, mult, softcap, eos, ign) == 0;
        sync();
        return ok;
    }
    bool capture(uint32_t M, float mult, float softcap, int32_t eos, uint32_t ign) {
        bool ok = true;
        for (uint32_t i = 0; i < n(); ++i) {
            CHECK_OK(r[i].dev->set_current());
            CHECK_OK(r[i].st->begin_capture());
            ok = ok && push(i, M) == 0;
            ok = ok && merge(i, M, kSpin, mult, softcap, eos, ign) == 0;
            CHECK_OK(r[i].st->end_capture(&gx[i]));
            ok = ok && gx[i] != nullptr && gx[i]->valid();
        }
        CHECK_OK(gpu.dev->set_current());
        return ok;
    }
    SelOut read(uint32_t m) { return out[m].read(r[m]); }
    void   read_ctrl(uint32_t i, uint64_t (&pc)[3], uint64_t (&wc)[3]) {
        rdl(r[i], cp[i], pc, 24);
        rdl(r[i], cw[i], wc, 24);
    }
};

struct Tp2Data {
    std::vector<int32_t> ids[2];
    std::vector<float>   vals[2];
    std::vector<int32_t> g;     // global winner id per row
    std::vector<float>   v;     // winner value per row (before multiplier)
    int32_t              eos = 100;
};

// scn 0: rank 0 wins every row, 1: rank 1 wins, 2: exact cross-rank tie (rank 0 / lower global id wins), 3: mixed.
Tp2Data make_tp2(uint32_t M, int scn, int eos_pos, uint64_t seed) {
    Xs      rng(seed);
    Tp2Data d;
    d.eos = scn == 1 ? kOff1 + 100 : 100;
    for (auto& x : d.ids) x.assign(16, 0);
    for (auto& x : d.vals) x.assign(16, 0.0f);
    d.g.assign(M, 0);
    d.v.assign(M, 0.0f);
    for (uint32_t s = 0; s < M; ++s) {
        d.ids[0][s] = int32_t(1000u + rng.u32() % 50000u);
        d.ids[1][s] = int32_t(1000u + rng.u32() % 50000u);
        float v0 = 0.0f, v1 = 0.0f;
        switch (scn) {
        case 0: v0 = rng.uni(5.0f, 9.0f); v1 = v0 - 1.0f - rng.uni(0.0f, 2.0f); break;
        case 1: v1 = rng.uni(5.0f, 9.0f); v0 = v1 - 1.0f - rng.uni(0.0f, 2.0f); break;
        case 2: v0 = rng.uni(-8.0f, 8.0f); v1 = v0; break;
        default: v0 = rng.uni(-8.0f, 8.0f); v1 = rng.uni(-8.0f, 8.0f); break;
        }
        if (int32_t(s) == eos_pos) {
            // force the EOS row onto the side that owns the EOS global id
            if (scn == 1) {
                d.ids[1][s] = d.eos - kOff1;
                v1          = std::max(v1, v0 + 1.0f);
            } else {
                d.ids[0][s] = d.eos;
                v0          = std::max(v0, v1);
            }
        }
        d.vals[0][s] = v0;
        d.vals[1][s] = v1;
        if (v0 >= v1) {
            d.g[s] = d.ids[0][s];
            d.v[s] = v0;
        } else {
            d.g[s] = d.ids[1][s] + kOff1;
            d.v[s] = v1;
        }
    }
    return d;
}

bool tp2_sweep(Rig& rig, const char* tag) {
    const int f0 = g_failures;
    uint64_t  ncase = 0, nbad = 0, seed = 7001;
    for (uint32_t M : {1u, 5u, 8u, 16u})
        for (int scn = 0; scn < 4; ++scn)
            for (float mult : {1.0f, 0.5f})
                for (float softcap : {0.0f, 30.0f})
                    for (uint32_t ign : {0u, 1u})
                        for (int eos_pos : {-1, 0, 2, int(M) - 1}) {
                            if (eos_pos >= int(M)) continue;
                            const Tp2Data d = make_tp2(M, scn, eos_pos, seed++);
                            std::vector<float> base(M);
                            for (uint32_t s = 0; s < M; ++s) base[s] = d.v[s] * mult;
                            const SelOut ref = ref_select(d.g, base, M, d.eos, ign, softcap);
                            rig.reset();
                            rig.upload(d.ids, d.vals);
                            const uint64_t l0 = mq::qwen4_df_head_greedy_p29w2_launches_for_test();
                            const bool     rc = rig.run_eager(M, kSpin, mult, softcap, d.eos, ign);
                            bool           ok = rc && mq::qwen4_df_head_greedy_p29w2_launches_for_test() == l0 + rig.n();
                            for (uint32_t m = 0; m < rig.n(); ++m) {
                                const SelOut got = rig.read(m);
                                ok               = ok && same_sel(got, ref) && tail_poisoned(got);
                                if (scn == 2)
                                    for (uint32_t s = 0; s < got.k && s < 16u; ++s) ok = ok && got.ids[s] == d.g[s];
                                uint64_t pc[3] = {}, wc[3] = {};
                                rig.read_ctrl(m, pc, wc);
                                ok = ok && pc[0] == 1u && wc[1] == 1u && (wc[2] & 1u) == 0u;
                            }
                            ++ncase;
                            if (!ok) {
                                ++nbad;
                                std::fprintf(stderr, "  FAIL p29w2 TP2 [%s] M=%u scn=%d mult=%g cap=%g ign=%u eos_pos=%d\n", tag, M, scn,
                                             double(mult), double(softcap), ign, eos_pos);
                            }
                            CHECK(ok);
                        }
    std::printf("  [p29w2] TP=2 push/merge argmax [%s] == host winner -> cand_select (%llu cases, ties -> rank 0): %s\n", tag,
                static_cast<unsigned long long>(ncase), nbad == 0 && g_failures == f0 ? "PASS" : "FAIL");
    return g_failures == f0;
}

bool tp2_edge(Rig& rig, const char* tag) {
    const int f0 = g_failures;
    // TP=2 non-finite logits floor to kMergeFloor (-3e38f) via merge_sanitize: valid id 1234 ties and rank 0 wins (id 1234);
    // truly invalid candidates (out-of-vocab id -1 / kVocab) trigger the no-valid-candidate fallback => id 0.
    for (int kind = 0; kind < 3; ++kind) {
        std::vector<int32_t> ids[2];
        std::vector<float>   vals[2];
        for (int i = 0; i < 2; ++i) {
            ids[i].assign(16, kind == 2 ? (i == 0 ? -1 : int32_t(kVocab)) : 1234);
            vals[i].assign(16, kind == 0 ? std::numeric_limits<float>::quiet_NaN()
                                         : (kind == 1 ? (i == 0 ? std::numeric_limits<float>::infinity()
                                                                : -std::numeric_limits<float>::infinity())
                                                      : 1.0f));
        }
        rig.reset();
        rig.upload(ids, vals);
        CHECK(rig.run_eager(4u, kSpin, 1.0f, 0.0f, 100, 0u));
        const int32_t expect_id = (kind == 2) ? 0 : 1234;
        for (uint32_t m = 0; m < rig.n(); ++m) {
            const SelOut got = rig.read(m);
            CHECK(got.k >= 1u && got.k <= 4u);
            for (uint32_t s = 0; s < got.k; ++s) CHECK(got.ids[s] == expect_id);
        }
    }
    // bounded-spin timeout: no push at all
    {
        rig.reset();
        std::vector<int32_t> ids[2] = {std::vector<int32_t>(16, 5), std::vector<int32_t>(16, 6)};
        std::vector<float>   vals[2] = {std::vector<float>(16, 1.0f), std::vector<float>(16, 2.0f)};
        rig.upload(ids, vals);
        CHECK(rig.merge(0u, 4u, 64u, 1.0f, 0.0f, 100, 0u) == 0);
        rig.sync();
        uint64_t pc[3] = {}, wc[3] = {};
        rig.read_ctrl(0u, pc, wc);
        CHECK((wc[2] & 1u) == 1u);
    }
    std::printf("  [p29w2] TP=2 [%s] non-finite fallback (id 0) + bounded-spin timeout: %s\n", tag, g_failures == f0 ? "PASS" : "FAIL");
    return g_failures == f0;
}

bool tp2_graph(Rig& rig, const char* tag) {
    const int f0 = g_failures;
    constexpr uint32_t M = 8u;
    const float        mult = 0.5f, softcap = 30.0f;
    const Tp2Data      d = make_tp2(M, 3, 2, 99u);
    std::vector<float> base(M);
    for (uint32_t s = 0; s < M; ++s) base[s] = d.v[s] * mult;
    const SelOut ref = ref_select(d.g, base, M, d.eos, 0u, softcap);
    rig.reset();
    rig.upload(d.ids, d.vals);
    const uint64_t l0 = mq::qwen4_df_head_greedy_p29w2_launches_for_test();
    CHECK(rig.capture(M, mult, softcap, d.eos, 0u));
    CHECK(mq::qwen4_df_head_greedy_p29w2_launches_for_test() == l0 + rig.n());
    constexpr uint32_t kReplays = 100u;
    for (uint32_t it = 0; it < kReplays; ++it)
        for (uint32_t i = 0; i < rig.n(); ++i) {
            CHECK_OK(rig.r[i].dev->set_current());
            CHECK_OK(rig.r[i].st->launch_graph(*rig.gx[i]));
        }
    rig.sync();
    for (uint32_t m = 0; m < rig.n(); ++m) {
        const SelOut got = rig.read(m);
        CHECK(same_sel(got, ref));
        uint64_t pc[3] = {}, wc[3] = {};
        rig.read_ctrl(m, pc, wc);
        CHECK(pc[0] == kReplays);
        CHECK(wc[1] == kReplays);
        CHECK(wc[2] == 0u);
    }
    // graph replays must not add launches (counted at capture only)
    CHECK(mq::qwen4_df_head_greedy_p29w2_launches_for_test() == l0 + rig.n());
    for (uint32_t i = 0; i < rig.n(); ++i) rig.gx[i].reset();
    std::printf("  [p29w2] TP=2 [%s] 100-replay HipGraph (no ctrl reset; ctrl_push[0]/ctrl_wait[1] == 100, ctrl_wait[2] == 0): %s\n", tag,
                g_failures == f0 ? "PASS" : "FAIL");
    return g_failures == f0;
}

// ---------------------------------------------------------------------------------------------------- fused wait + merge_top16
constexpr uint32_t kWmCapElems = 16u * 16u;
constexpr uint64_t kWmCapBytes = uint64_t(kWmCapElems) * 4u;

struct WmBufs {
    DeviceBuffer flag, lid, lval, rid, rval, cp, cr, cf, rid_o, rval_o, fid_o, fval_o, sid, sval;
    bool         init(const Rank& r) {
        return ralloc(r, p2::kFlagBytes, true, 0, &flag) && ralloc(r, kWmCapBytes, false, 0, &lid) &&
               ralloc(r, kWmCapBytes, false, 0, &lval) && ralloc(r, kWmCapBytes, false, 0, &sid) &&
               ralloc(r, kWmCapBytes, false, 0, &sval) && ralloc(r, kWmCapBytes, true, 0, &rid) &&
               ralloc(r, kWmCapBytes, true, 0, &rval) && ralloc(r, 256, false, 0, &cp) &&
               ralloc(r, 256, false, 0, &cr) && ralloc(r, 256, false, 0, &cf) &&
               ralloc(r, kWmCapBytes, false, 0x5A, &rid_o) && ralloc(r, kWmCapBytes, false, 0x5A, &rval_o) &&
               ralloc(r, kWmCapBytes, false, 0x5A, &fid_o) && ralloc(r, kWmCapBytes, false, 0x5A, &fval_o);
    }
    void reset(const Rank& r) {
        for (DeviceBuffer* b : {&flag, &cp, &cr, &cf, &rid, &rval}) rfill(r, *b, 0);
        for (DeviceBuffer* b : {&rid_o, &rval_o, &fid_o, &fval_o}) rfill(r, *b, 0x5A);
    }
};

struct WmData {
    std::vector<int32_t> lid, rid;
    std::vector<float>   lval, rval;
};

WmData make_wm(uint32_t rows, int scn, uint64_t seed) {
    Xs       rng(seed);
    WmData   d;
    uint32_t n = rows * 16u;
    d.lid.resize(n);
    d.rid.resize(n);
    d.lval.resize(n);
    d.rval.resize(n);
    for (uint32_t row = 0u; row < rows; ++row) {
        const uint32_t base = row * 16u;
        float          a = 12.0f + float(row) * 0.1f, b = 12.0f + float(row) * 0.1f;
        for (uint32_t i = 0; i < 16u; ++i) {
            a -= rng.uni(0.05f, 0.7f);
            b -= rng.uni(0.05f, 0.7f);
            d.lval[base + i] = a;
            d.rval[base + i] = scn == 1 ? a : b; // cross-rank ties
            d.lid[base + i]  = int32_t(100u + i * 7u + rng.u32() % 5u);
            d.rid[base + i]  = int32_t(300u + i * 11u + rng.u32() % 5u);
        }
        if (scn == 2) {
            d.lval[base + 0]  = std::numeric_limits<float>::infinity();
            d.lval[base + 3]  = std::numeric_limits<float>::quiet_NaN();
            d.rval[base + 1]  = -std::numeric_limits<float>::infinity();
            d.rval[base + 2]  = std::numeric_limits<float>::quiet_NaN();
            d.rval[base + 15] = std::numeric_limits<float>::infinity();
        }
    }
    return d;
}

struct WmOut {
    int32_t  ids[kWmCapElems];
    uint32_t vb[kWmCapElems];
    WmOut() {
        std::memset(ids, 0, sizeof(ids));
        std::memset(vb, 0, sizeof(vb));
    }
};

bool same_wm(const WmOut& a, const WmOut& b) { return std::memcmp(&a, &b, sizeof(WmOut)) == 0; }

int32_t fused_launch(void* hs, const WmBufs& b, uint32_t k, uint32_t nr, float mult, void* oi, void* ov, void* ctrl) {
    return am::launch_dflash_p2p_wait_merge_top16_p29w2(hs, b.flag.dev_ptr(), ctrl, kSpin, 0u, b.lid.dev_ptr(), b.lval.dev_ptr(), 0, b.rid.dev_ptr(),
                                                        b.rval.dev_ptr(), kOff1, nr, mult, oi, ov, k);
}

bool wm_test() {
    const int f0 = g_failures;
    const Rank r{gpu.dev.get(), gpu.st};
    void* const hs = r.hs();
    WmBufs     b;
    CHECK(b.init(r));
    uint64_t ncase = 0, nbad = 0, seed = 5001;
    for (uint32_t k : {0u, 1u, 4u, 7u, 8u, 16u})
        for (uint32_t nr : {0u, 16u})
            for (float mult : {1.0f, 0.5f})
                for (int scn = 0; scn < 3; ++scn) {
                    const uint32_t up_rows  = k == 0u ? 1u : k;
                    const uint64_t up_bytes = uint64_t(up_rows) * 64u;
                    const WmData   d        = make_wm(up_rows, scn, seed++);
                    b.reset(r);
                    rup(r, b.lid, d.lid.data(), up_bytes);
                    rup(r, b.lval, d.lval.data(), up_bytes);
                    rup(r, b.sid, d.rid.data(), up_bytes);
                    rup(r, b.sval, d.rval.data(), up_bytes);
                    const uint64_t l0 = mq::qwen4_df_p2p_wait_merge_p29w2_launches_for_test();
                    if (k == 0u) {
                        // degenerate k: just require a consistent rc / counter contract
                        const int32_t rc = am::launch_dflash_p2p_wait_merge_top16_p29w2(hs, b.flag.dev_ptr(), b.cf.dev_ptr(), 64u, 0u, b.lid.dev_ptr(),
                                                                                       b.lval.dev_ptr(), 0, b.rid.dev_ptr(), b.rval.dev_ptr(), kOff1,
                                                                                       nr, mult, b.fid_o.dev_ptr(), b.fval_o.dev_ptr(), 0u);
                        CHECK_OK(r.st->synchronize());
                        CHECK(mq::qwen4_df_p2p_wait_merge_p29w2_launches_for_test() == l0 + (rc == 0 ? 1u : 0u));
                        continue;
                    }
                    // the "peer" pushes its list (sid/sval) into the landing buffers (rid/rval) and posts the flag
                    bool ok = p2::launch_dflash_p2p_push_top16(hs, b.sid.dev_ptr(), b.sval.dev_ptr(), b.rid.dev_ptr(), b.rval.dev_ptr(), k,
                                                               b.flag.dev_ptr(), b.cp.dev_ptr()) == 0;
                    // legacy: wait_flag + merge_top16
                    ok = ok && p2::launch_dflash_p2p_wait_flag(hs, b.flag.dev_ptr(), b.cr.dev_ptr(), kSpin, 0u) == 0;
                    ok = ok && p2::launch_dflash_p2p_merge_top16(hs, b.lid.dev_ptr(), b.lval.dev_ptr(), 0, b.rid.dev_ptr(), b.rval.dev_ptr(), kOff1,
                                                                 nr, mult, b.rid_o.dev_ptr(), b.rval_o.dev_ptr(), k) == 0;
                    // fused
                    ok = ok && fused_launch(hs, b, k, nr, mult, b.fid_o.dev_ptr(), b.fval_o.dev_ptr(), b.cf.dev_ptr()) == 0;
                    CHECK_OK(r.st->synchronize());
                    WmOut ro, fo;
                    rdl(r, b.rid_o, ro.ids, kWmCapBytes);
                    rdl(r, b.rval_o, ro.vb, kWmCapBytes);
                    rdl(r, b.fid_o, fo.ids, kWmCapBytes);
                    rdl(r, b.fval_o, fo.vb, kWmCapBytes);
                    ok = ok && same_wm(ro, fo) && mq::qwen4_df_p2p_wait_merge_p29w2_launches_for_test() == l0 + 1u;
                    // k rows written, the 0x5A poison tail untouched in both
                    for (uint32_t i = k * 16u; i < kWmCapElems; ++i) ok = ok && fo.ids[i] == 0x5A5A5A5A && ro.ids[i] == 0x5A5A5A5A;
                    ++ncase;
                    if (!ok) {
                        ++nbad;
                        std::fprintf(stderr, "  FAIL p29w2 wait_merge k=%u n_remote=%u mult=%g scn=%d\n", k, nr, double(mult), scn);
                    }
                    CHECK(ok);

                    // 20-replay HipGraph (push + fused wait/merge) on a fresh state == the eager legacy result
                    if (k == 7u || k == 16u) {
                        b.reset(r);
                        rfill(r, b.fid_o, 0x5A);
                        rfill(r, b.fval_o, 0x5A);
                        const uint64_t g0 = mq::qwen4_df_p2p_wait_merge_p29w2_launches_for_test();
                        std::unique_ptr<HipGraphExec> gx;
                        CHECK_OK(r.st->begin_capture());
                        bool gok = p2::launch_dflash_p2p_push_top16(hs, b.sid.dev_ptr(), b.sval.dev_ptr(), b.rid.dev_ptr(), b.rval.dev_ptr(), k,
                                                                    b.flag.dev_ptr(), b.cp.dev_ptr()) == 0;
                        gok = gok && fused_launch(hs, b, k, nr, mult, b.fid_o.dev_ptr(), b.fval_o.dev_ptr(), b.cf.dev_ptr()) == 0;
                        CHECK_OK(r.st->end_capture(&gx));
                        gok = gok && gx != nullptr && gx->valid() && mq::qwen4_df_p2p_wait_merge_p29w2_launches_for_test() == g0 + 1u;
                        for (uint32_t it = 0; it < 20u && gok; ++it) CHECK_OK(r.st->launch_graph(*gx));
                        CHECK_OK(r.st->synchronize());
                        WmOut go;
                        rdl(r, b.fid_o, go.ids, kWmCapBytes);
                        rdl(r, b.fval_o, go.vb, kWmCapBytes);
                        gok = gok && same_wm(go, ro);
                        if (!gok) {
                            ++nbad;
                            std::fprintf(stderr, "  FAIL p29w2 wait_merge graph k=%u n_remote=%u mult=%g scn=%d\n", k, nr, double(mult), scn);
                        }
                        CHECK(gok);
                    }
                }
    std::printf("  [p29w2] fused wait+merge_top16 == wait_flag + merge_top16 (%llu cases + 20-replay HipGraph, ties / NaN / Inf): %s\n",
                static_cast<unsigned long long>(ncase), nbad == 0 && g_failures == f0 ? "PASS" : "FAIL");
    return g_failures == f0;
}

// ----------------------------------------------------------------------------------------------------------------- entry point
bool run_all() {
    Guard      guard;
    const int  f0 = g_failures;
    std::printf("[p29w2] DFlash fused greedy head (TP=1 finalize, TP=2 argmax push/merge, fused wait+merge_top16)\n");
    mq::qwen4_set_df_head_greedy_p29w2_override_for_test(2);
    knob_test();
    mq::qwen4_set_df_head_greedy_p29w2_override_for_test(2);
    invalid_test();
    tp1_test();
    wm_test();

    // single-GPU loopback
    {
        const Rank a{gpu.dev.get(), gpu.st};
        Rig        rig;
        if (rig.init(a, a, false)) {
            tp2_sweep(rig, "loopback");
            tp2_edge(rig, "loopback");
            tp2_graph(rig, "loopback");
        } else {
            CHECK(false);
        }
    }

    // real dual-GPU ranks
    {
        std::unique_ptr<HipDevice> dev1;
        const Status               cs = HipDevice::create(1, 16ULL << 20, &dev1);
        CHECK_OK(gpu.dev->set_current());
        if (!cs.ok() || dev1 == nullptr) {
            std::printf("  [p29w2] dual-GPU ranks: SKIPPED (< 2 HIP devices: %s)\n", cs.message.c_str());
        } else {
            const int32_t id0 = gpu.dev->caps().device_id;
            const int32_t id1 = dev1->caps().device_id;
            bool          c01 = false, c10 = false;
            CHECK_OK(gpu.dev->can_access_peer(id1, &c01));
            CHECK_OK(dev1->can_access_peer(id0, &c10));
            if (!c01 || !c10) {
                std::printf("  [p29w2] dual-GPU ranks: SKIPPED (P2P unavailable 0->1 %d, 1->0 %d)\n", int(c01), int(c10));
            } else {
                CHECK_OK(gpu.dev->enable_peer_access(id1));
                CHECK_OK(dev1->enable_peer_access(id0));
                CHECK_OK(gpu.dev->set_current());
                const Rank a{gpu.dev.get(), gpu.st};
                const Rank b{dev1.get(), &dev1->compute_stream()};
                Rig        rig;
                if (rig.init(a, b, true)) {
                    tp2_sweep(rig, "dual-GPU");
                    tp2_edge(rig, "dual-GPU");
                    tp2_graph(rig, "dual-GPU");
                } else {
                    CHECK(false);
                }
                CHECK_OK(b.dev->set_current());
                CHECK_OK(b.st->synchronize());
            }
        }
        CHECK_OK(gpu.dev->set_current());
    }
    sync();
    return g_failures == f0;
}

} // namespace p29w2_df_head_test

[[maybe_unused]] inline bool qwen4_p29w2_df_head_gpu_test() { return p29w2_df_head_test::run_all(); }
[[maybe_unused]] inline bool run_p29w2_df_head_tests() { return qwen4_p29w2_df_head_gpu_test(); }
