// Phase 29 Wave 2 — EXL3 head-screen cross-rank P2P seed exchange (Exl3HsP2PSeed) GPU tests.
//
// Coordinator wiring in models/qwen4/tests/test_qwen4_kernels_gpu.cpp:
//   #include "test_p29w2_hs_p2p_seed.inc"       // inside the anonymous namespace, after #include "test_p29_dflash_p2p.inc"
//   CHECK(qwen4_p29w2_hs_p2p_seed_gpu_test());  // in main(), after CHECK(qwen4_p29_dflash_p2p_gpu_test());

} // namespace
#include "exl3_head_screen.hpp"
namespace {
namespace p29w2_hs_test {

using namespace magneto::kernels;

constexpr uint32_t kV = 16384u, kK = 1024u, kRows = kExl3HsMaxRows;
constexpr uint64_t kSeedOff = 214784ull; // HsWs::seed_bits byte offset (white-box)
int g_msgs = 0;

uint32_t fbits(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }
float bitsf(uint32_t u) { float f; std::memcpy(&f, &u, 4); return f; }

// ---------------------------------------------------------------- per-device I/O (works on any HipDevice / stream)
struct Ctx { HipDevice* dev = nullptr; HipStream* st = nullptr; };
bool cur(const Ctx& c) { return c.dev->set_current().ok(); }

DeviceBuffer alloc(const Ctx& c, uint64_t n, bool fine = false) {
    DeviceBuffer d;
    n = n ? n : 16ull;
    bool ok = fine && c.dev->alloc_finegrained(n, &d).ok();
    if (!ok) ok = c.dev->alloc_device(n, &d).ok();
    CHECK(ok);
    if (ok) {
        CHECK_OK(c.st->memset_async(d.view(), 0, n));
        CHECK_OK(c.st->synchronize());
    }
    return d;
}
void up(const Ctx& c, const DeviceView& dst, const void* src, uint64_t n) {
    PinnedBuffer pb;
    if (!c.dev->alloc_pinned(n, &pb).ok()) { CHECK(false); return; }
    std::memcpy(pb.host_ptr(), src, n);
    CHECK_OK(c.st->upload_async(pb.view(0, n), dst, n));
    CHECK_OK(c.st->synchronize());
}
template <class T> void upv(const Ctx& c, DeviceBuffer& d, const std::vector<T>& v) {
    const uint64_t bytes = v.size() * sizeof(T);
    up(c, d.view(0, bytes), v.data(), bytes);
}
template <class T> std::vector<T> down(const Ctx& c, const DeviceView& src, size_t n) {
    std::vector<T> out(n);
    const uint64_t bytes = n * sizeof(T);
    PinnedBuffer pb;
    if (!c.dev->alloc_pinned(bytes, &pb).ok()) { CHECK(false); return out; }
    CHECK_OK(c.st->download_async(src, pb.view(0, bytes), bytes));
    CHECK_OK(c.st->synchronize());
    std::memcpy(out.data(), pb.host_ptr(), bytes);
    return out;
}

// ---------------------------------------------------------------- weights / buffers
struct HostW { std::vector<uint8_t> tr; std::vector<uint16_t> suh, svh; uint32_t bits = 4u; uint8_t cb = 2u; };
struct DevW { DeviceBuffer tr, suh, svh, q4, gs, beta, srow, wl2, q2, beta2; Exl3LinearView w{}; };

std::vector<uint16_t> make_svh(Rng& r, bool peaked) { // peaked: |svh| = 8.0 on 24 distinct columns, else |svh| = 0.05
    std::vector<uint16_t> s(kV);
    for (auto& h : s) h = (r.u64() & 1u) ? uint16_t(0x2A66u) : uint16_t(0xAA66u);
    for (uint32_t j = 0u; peaked && j < 24u;) {
        const size_t col = size_t(r.u64() % kV);
        if ((s[col] & 0x7FFFu) == 0x4800u) continue;
        s[col] = (r.u64() & 1u) ? uint16_t(0x4800u) : uint16_t(0xC800u);
        ++j;
    }
    return s;
}
bool build(const Ctx& c, const HostW& h, DevW& d) {
    d.tr = alloc(c, h.tr.size());       upv(c, d.tr, h.tr);
    d.suh = alloc(c, h.suh.size() * 2u); upv(c, d.suh, h.suh);
    d.svh = alloc(c, h.svh.size() * 2u); upv(c, d.svh, h.svh);
    d.w = Exl3LinearView{d.tr.dev_ptr(), d.suh.dev_ptr(), d.svh.dev_ptr(), kK, kV, h.bits, h.cb};
    if (!exl3_hs_view_supported(d.w)) {
        std::fprintf(stderr, "[p29w2] view k_bits=%u cb=%u unsupported\n", h.bits, unsigned(h.cb));
        CHECK(false);
        return false;
    }
    const Exl3HsTableSizes  s  = exl3_hs_table_sizes(kV, kK);
    const Exl3Hs2TableSizes s2 = exl3_hs2_table_sizes(kV, kK);
    d.q4 = alloc(c, s.q4_bytes);     d.gs = alloc(c, s.gscale_bytes); d.beta = alloc(c, s.beta_bytes);
    d.srow = alloc(c, s.srow_bytes); d.wl2 = alloc(c, s.wl2_bytes);
    d.q2 = alloc(c, s2.q2_bytes);    d.beta2 = alloc(c, s2.beta_bytes);
    constexpr uint32_t chunk = 2048u;
    DeviceBuffer scratch = alloc(c, uint64_t(chunk) * kK * 2u);
    launch_exl3_hs_build(c.st->native_handle(), d.w, scratch.dev_ptr(), chunk, d.q4.dev_ptr(), d.gs.dev_ptr(), d.beta.dev_ptr(),
                         d.srow.dev_ptr(), d.wl2.dev_ptr(), d.q2.dev_ptr(), d.beta2.dev_ptr());
    CHECK_OK(c.st->synchronize());
    return true;
}
struct Set { uint32_t bits = 4u; HostW hp, hf; DevW P, F; bool ok = false; };
std::unique_ptr<Set> make_set(const Ctx& c, Rng& r, uint32_t bits) {
    auto s = std::make_unique<Set>();
    s->bits = bits;
    HostW& hp = s->hp;
    hp.bits = bits;
    hp.cb = (bits == 4u) ? uint8_t(2u) : uint8_t(3u); // k_bits=4 -> mul1, k_bits=6 -> EXL3-INT8 mul24
    hp.tr.resize(size_t(kK) * kV * bits / 8u);
    for (size_t i = 0; i < hp.tr.size(); i += 8u) {
        const uint64_t u = r.u64();
        std::memcpy(hp.tr.data() + i, &u, std::min<size_t>(8u, hp.tr.size() - i));
    }
    hp.suh.resize(kK);
    for (auto& h : hp.suh) h = (r.u64() & 1u) ? uint16_t(0x3C00u) : uint16_t(0xBC00u);
    s->hf = hp;
    hp.svh = make_svh(r, true);
    s->hf.svh = make_svh(r, false);
    s->ok = build(c, hp, s->P) && build(c, s->hf, s->F);
    return s;
}

struct RunBufs { DeviceBuffer ws, xrot, fb, ids, vals, y, x; };
RunBufs make_rb(const Ctx& c) {
    RunBufs r;
    r.ws = alloc(c, exl3_hs_workspace_bytes(kRows, kV)); r.xrot = alloc(c, uint64_t(kRows) * kK * 2u);
    r.fb = alloc(c, uint64_t(kRows) * kV * 4u);          r.ids = alloc(c, kRows * 64u); r.vals = alloc(c, kRows * 64u);
    r.y = alloc(c, uint64_t(kRows) * kV * 4u);           r.x = alloc(c, uint64_t(kRows) * kK * 2u);
    return r;
}
struct SeedBufs { DeviceBuffer seed, flag, seq; };
SeedBufs make_sb(const Ctx& c, bool fine) {
    SeedBufs s;
    s.seed = alloc(c, 2u * kRows * 4u, fine); s.flag = alloc(c, 16u, fine); s.seq = alloc(c, 8u, fine);
    return s;
}
// Stage slot 1 (the first active chunk uses seq = 1 -> slot 1): peer seed bits + flag value; resets seq_dev to 0.
void stage(const Ctx& c, SeedBufs& L, const std::vector<uint32_t>* peer, uint64_t flag1, uint32_t fill = 0u) {
    std::vector<uint32_t> s(2u * kRows, fill);
    if (peer) for (size_t m = 0; m < peer->size(); ++m) s[kRows + m] = (*peer)[m];
    upv(c, L.seed, s);
    upv(c, L.flag, std::vector<uint64_t>{0ull, flag1});
    upv(c, L.seq, std::vector<uint64_t>{0ull});
}
uint64_t seq_of(const Ctx& c, SeedBufs& L) { return down<uint64_t>(c, L.seq.view(0, 8u), 1u)[0]; }
Exl3HsP2PSeed wire(SeedBufs& L, SeedBufs& P, uint32_t rank, uint64_t spin = 0ull, uint32_t max_rows = kRows) {
    Exl3HsP2PSeed s;
    s.local_seed_buf = static_cast<uint32_t*>(L.seed.dev_ptr()); s.peer_seed_buf = static_cast<uint32_t*>(P.seed.dev_ptr());
    s.local_flag = static_cast<uint64_t*>(L.flag.dev_ptr());     s.peer_flag = static_cast<uint64_t*>(P.flag.dev_ptr());
    s.seq_dev = static_cast<uint64_t*>(L.seq.dev_ptr());
    s.rank = rank; s.max_rows = max_rows; s.spin_limit = spin;
    return s;
}

// ---------------------------------------------------------------- runs
struct Out { std::vector<int32_t> id; std::vector<uint32_t> vb, seed; uint64_t cand = 0ull, uniq = 0ull; };
void launch_hs(const Ctx& c, DevW& d, RunBufs& r, uint32_t M, const Exl3HsP2PSeed* p2p, bool clear_ws = true) {
    if (clear_ws) { CHECK_OK(c.st->memset_async(r.ws.view(), 0, r.ws.size())); }
    launch_exl3_hs_pipeline(c.st->native_handle(), r.x.dev_ptr(), d.w, d.q4.dev_ptr(), d.gs.dev_ptr(), d.beta.dev_ptr(),
                            d.srow.dev_ptr(), d.wl2.dev_ptr(), r.ws.dev_ptr(), r.xrot.dev_ptr(), r.ids.dev_ptr(),
                            r.vals.dev_ptr(), M, d.q2.dev_ptr(), d.beta2.dev_ptr(), r.fb.dev_ptr(), p2p);
}
Out collect(const Ctx& c, RunBufs& r, uint32_t M) {
    CHECK_OK(c.st->synchronize());
    Out o;
    o.id = down<int32_t>(c, r.ids.view(0, M * 4ull), M);
    o.vb = down<uint32_t>(c, r.vals.view(0, M * 4ull), M);
    o.seed = down<uint32_t>(c, r.ws.view(kSeedOff, M * 4ull), M);
    for (uint32_t m = 0; m < M; ++m) {
        Exl3HsRowStats s{};
        exl3_hs_read_row_stats(c.st->native_handle(), r.ws.dev_ptr(), kV, m, &s);
        o.cand += s.cand_cnt;
        o.uniq += s.uniq_blks;
    }
    return o;
}
Out run_hs(const Ctx& c, DevW& d, RunBufs& r, uint32_t M, const Exl3HsP2PSeed* p2p) {
    launch_hs(c, d, r, M, p2p);
    return collect(c, r, M);
}
Out dense(const Ctx& c, DevW& d, RunBufs& r, uint32_t M) {
    launch_exl3_gemv_mr(c.st->native_handle(), r.x.dev_ptr(), d.w, r.y.dev_ptr(), M, true, r.xrot.dev_ptr());
    CHECK_OK(c.st->synchronize());
    const auto y = down<float>(c, r.y.view(0, uint64_t(M) * kV * 4u), size_t(M) * kV);
    Out o;
    for (uint32_t m = 0; m < M; ++m) {
        int32_t best = 0;
        float   bv   = -std::numeric_limits<float>::infinity();
        for (uint32_t v = 0; v < kV; ++v)
            if (y[size_t(m) * kV + v] > bv) { bv = y[size_t(m) * kV + v]; best = int32_t(v); }
        o.id.push_back(best);
        o.vb.push_back(fbits(bv));
    }
    return o;
}
using Merged = std::vector<std::pair<int64_t, uint32_t>>; // TP=2 (global_id, val_bits): larger IEEE value, tie -> lower id
Merged merge(const Out& a, const Out& b) {
    Merged r;
    for (size_t m = 0; m < a.id.size() && m < b.id.size(); ++m) {
        const bool take_b = bitsf(b.vb[m]) > bitsf(a.vb[m]);
        r.emplace_back(take_b ? int64_t(b.id[m]) + kV : int64_t(a.id[m]), take_b ? b.vb[m] : a.vb[m]);
    }
    return r;
}
bool same_local(const Out& a, const Out& b) { return a.id == b.id && a.vb == b.vb; }
void expect(bool ok, const char* what, uint32_t bits, const char* scen, uint32_t M, const char* mode) {
    CHECK(ok);
    if (!ok && g_msgs++ < 32) std::fprintf(stderr, "[p29w2] FAIL %s bits=%u scen=%s M=%u mode=%s\n", what, bits, scen, M, mode);
}

struct Mode { const char* name; int mall, dedup, xrow, multi2; bool dd; };
constexpr Mode kModes[] = {
    {"mall_p28", 1, -1, -1, -1, false}, {"dedup_xrow1", 0, 1, 1, -1, true}, {"dedup_xrow0", 0, 1, 0, -1, true},
    {"nodedup", 0, 0, -1, -1, false},   {"multi2_refine4", -1, -1, -1, 1, false},
};
void apply(const Mode& m) {
    exl3_hs_set_mall_p28_override_for_test(m.mall);
    exl3_hs_set_dedup_override_for_test(m.dedup, 0);
    exl3_hs_set_w2_override_for_test(-1, m.xrow);
    exl3_hs_set_mode_override_for_test(-1, m.multi2);
}
void p2p_on(int v) { exl3_hs_set_p2p_seed_p29w2_override_for_test(v); }
struct OverrideGuard {
    OverrideGuard() = default;
    OverrideGuard(const OverrideGuard&) = delete;
    OverrideGuard& operator=(const OverrideGuard&) = delete;
    ~OverrideGuard() {
        p2p_on(-1);
        exl3_hs_set_mall_p28_override_for_test(-1);
        exl3_hs_set_dedup_override_for_test(-1, 0);
        exl3_hs_set_w2_override_for_test(-1, -1);
        exl3_hs_set_mode_override_for_test(-1, -1);
    }
};

// ---------------------------------------------------------------- (1) knobs & guards
void test_knobs(const Ctx& c, Set& s) {
    const int pairs[][2] = {{-1, -1}, {-5, -1}, {0, 0}, {1, 1}, {7, 1}};
    for (const auto& p : pairs) {
        p2p_on(p[0]);
        CHECK(exl3_hs_get_p2p_seed_p29w2_override_for_test() == p[1]);
    }
    p2p_on(-1);
    if (!std::getenv("MAGNETO_EXL3_HS_P2P_SEED_P29W2")) { CHECK(exl3_hs_p2p_seed_p29w2_active()); }
    p2p_on(0); CHECK(!exl3_hs_p2p_seed_p29w2_active());
    p2p_on(1); CHECK(exl3_hs_p2p_seed_p29w2_active());
    CHECK(exl3_hs_workspace_bytes(kRows, kV) >= kSeedOff + 256ull);

    SeedBufs L = make_sb(c, false), X = make_sb(c, false);
    const Exl3HsP2PSeed def{};
    CHECK(!def.valid());
    const Exl3HsP2PSeed good = wire(L, X, 0u);
    CHECK(good.valid());
    Exl3HsP2PSeed bad = good;
    bad.peer_flag = nullptr; CHECK(!bad.valid());
    bad = good;
    bad.max_rows = 0u; CHECK(!bad.valid());
    bad = good;
    bad.seq_dev = nullptr; CHECK(!bad.valid());
    exl3_hs_reset_p2p_seed_p29w2_launches_for_test();
    CHECK(exl3_hs_p2p_seed_p29w2_launches_for_test() == 0ull);
    if (!s.ok) return;

    RunBufs r = make_rb(c);
    constexpr uint32_t M = 8u;
    Rng rng(0x29B1ull);
    upv(c, r.x, rand_bf16(rng, size_t(M) * kK, 1.0));
    p2p_on(0);
    const Out base = run_hs(c, s.P, r, M, nullptr);
    const Exl3HsP2PSeed small = wire(L, X, 0u, 0ull, 4u); // M = 8 > max_rows = 4
    struct Case { const char* name; int ov; const Exl3HsP2PSeed* p; };
    const Case cases[] = {{"nullptr", 1, nullptr}, {"invalid", 1, &def}, {"override0", 0, &good}, {"M>max_rows", 1, &small}};
    for (const Case& k : cases) {
        stage(c, L, nullptr, 0ull);
        stage(c, X, nullptr, 0ull);
        p2p_on(k.ov);
        exl3_hs_reset_p2p_seed_p29w2_launches_for_test();
        const Out o = run_hs(c, s.P, r, M, k.p);
        expect(exl3_hs_p2p_seed_p29w2_launches_for_test() == 0ull, "noop-launches", 4u, k.name, M, "-");
        expect(same_local(o, base) && o.cand == base.cand, "noop-output", 4u, k.name, M, "-");
        expect(seq_of(c, L) == 0ull, "noop-seq", 4u, k.name, M, "-");
    }
}

// ---------------------------------------------------------------- (2) deterministic 2-rank sharded parity & pruning
void test_sharded(const Ctx& c, std::vector<std::unique_ptr<Set>>& sets) {
    Rng rng(0x29B2ull);
    RunBufs r0 = make_rb(c), r1 = make_rb(c);
    SeedBufs L0 = make_sb(c, false), L1 = make_sb(c, false), X = make_sb(c, false);
    bool wb_done = false;
    for (auto& sp : sets) {
        Set& s = *sp;
        if (!s.ok) continue;
        struct Scen { const char* name; DevW* w0; DevW* w1; int loser; };
        const Scen scens[] = {{"winner_r0", &s.P, &s.F, 1}, {"winner_r1", &s.F, &s.P, 0}, {"tie", &s.P, &s.P, -1}};
        for (const Scen& sc : scens) {
            for (uint32_t M : {1u, 4u, 8u, 16u}) {
                const auto x = rand_bf16(rng, size_t(M) * kK, 1.0);
                upv(c, r0.x, x);
                upv(c, r1.x, x);
                p2p_on(0);
                const Merged ref = merge(dense(c, *sc.w0, r0, M), dense(c, *sc.w1, r1, M));
                for (const Mode& md : kModes) {
                    apply(md);
                    p2p_on(0);
                    const Out b0 = run_hs(c, *sc.w0, r0, M, nullptr), b1 = run_hs(c, *sc.w1, r1, M, nullptr);
                    const Merged mb = merge(b0, b1);
                    expect(mb == ref, "base-vs-dense", s.bits, sc.name, M, md.name);
                    if (!wb_done) { // white-box: ws.seed_bits[m] is the exact local seed (finite, <= local row max)
                        wb_done = true;
                        for (uint32_t m = 0; m < M; ++m)
                            expect(std::isfinite(bitsf(b0.seed[m])) && bitsf(b0.seed[m]) <= bitsf(b0.vb[m]), "seed-offset", s.bits,
                                   sc.name, M, md.name);
                    }
                    p2p_on(1);
                    exl3_hs_reset_p2p_seed_p29w2_launches_for_test();
                    stage(c, L0, &b1.seed, 1ull);
                    stage(c, X, nullptr, 0ull);
                    const Exl3HsP2PSeed s0 = wire(L0, X, 0u);
                    const Out p0 = run_hs(c, *sc.w0, r0, M, &s0);
                    stage(c, L1, &b0.seed, 1ull);
                    stage(c, X, nullptr, 0ull);
                    const Exl3HsP2PSeed s1 = wire(L1, X, 1u);
                    const Out p1 = run_hs(c, *sc.w1, r1, M, &s1);
                    expect(exl3_hs_p2p_seed_p29w2_launches_for_test() == 2ull, "launches", s.bits, sc.name, M, md.name);
                    expect(seq_of(c, L0) == 1ull && seq_of(c, L1) == 1ull, "seq", s.bits, sc.name, M, md.name);
                    expect(merge(p0, p1) == mb, "merged-p2p-vs-base", s.bits, sc.name, M, md.name);
                    expect(merge(p0, p1) == ref, "merged-p2p-vs-dense", s.bits, sc.name, M, md.name);
                    if (sc.loser != 0) expect(same_local(p0, b0), "winner0-local", s.bits, sc.name, M, md.name);
                    if (sc.loser != 1) expect(same_local(p1, b1), "winner1-local", s.bits, sc.name, M, md.name);
                    if (sc.loser >= 0) {
                        const Out& lb = sc.loser ? b1 : b0;
                        const Out& lp = sc.loser ? p1 : p0;
                        expect(lb.cand > 0ull && lp.cand * 4ull <= lb.cand && lp.cand < lb.cand, "loser-cand-drop", s.bits, sc.name, M,
                               md.name);
                        if (md.dd) expect(lp.uniq < lb.uniq, "loser-uniq-drop", s.bits, sc.name, M, md.name);
                    }
                }
            }
        }
        // IEEE-754 float merge: a raw uint32 max would adopt a negative peer seed over a positive local seed (loosening the
        // threshold -> cand_cnt grows). When all local seeds are negative (< -2.0f), -1.25f must tighten (and -50.0f never).
        constexpr uint32_t M = 4u;
        apply(kModes[0]);
        p2p_on(0);
        upv(c, r0.x, rand_bf16(rng, size_t(M) * kK, 1.0));
        const Out base = run_hs(c, s.F, r0, M, nullptr);
        p2p_on(1);
        for (float inj : {-50.0f, -1.25f}) {
            const std::vector<uint32_t> peer(M, fbits(inj));
            stage(c, L0, &peer, 1ull);
            stage(c, X, nullptr, 0ull);
            const Exl3HsP2PSeed s0 = wire(L0, X, 0u);
            const Out p = run_hs(c, s.F, r0, M, &s0);
            bool tightens = false;
            for (uint32_t m = 0; m < M; ++m) tightens = tightens || bitsf(base.seed[m]) < inj;
            if (!tightens) {
                expect(same_local(p, base) && p.cand == base.cand, "neg-seed-ignored", s.bits, "inject", M, "mall_p28");
                continue;
            }
            expect(p.cand <= base.cand, "neg-seed-tightens", s.bits, "inject", M, "mall_p28");
            for (uint32_t m = 0; m < M; ++m)
                if (bitsf(base.vb[m]) >= inj)
                    expect(p.id[m] == base.id[m] && p.vb[m] == base.vb[m], "neg-seed-row", s.bits, "inject", M, "mall_p28");
        }
    }
}

// ---------------------------------------------------------------- (3) timeout / desync fallback + loopback graph
void test_fallback_and_graph(const Ctx& c, Set& s) {
    if (!s.ok) return;
    Rng rng(0x29B3ull);
    RunBufs r = make_rb(c);
    SeedBufs L = make_sb(c, false), X = make_sb(c, false);
    constexpr uint32_t M = 4u;
    apply(Mode{"default", -1, -1, -1, -1, false});
    upv(c, r.x, rand_bf16(rng, size_t(M) * kK, 1.0));
    p2p_on(0);
    const Out base = run_hs(c, s.P, r, M, nullptr);
    p2p_on(1);
    const uint32_t poison = fbits(1e30f);
    // (a) timeout: flag never set, spin_limit = 256 -> local fallback, seq still increments.
    stage(c, L, nullptr, 0ull, poison);
    stage(c, X, nullptr, 0ull);
    const Exl3HsP2PSeed st = wire(L, X, 0u, 256ull);
    Out o = run_hs(c, s.P, r, M, &st);
    expect(same_local(o, base) && o.cand == base.cand, "timeout-fallback", 4u, "timeout", M, "-");
    expect(seq_of(c, L) == 1ull, "timeout-seq", 4u, "timeout", M, "-");
    // (b) desynchronized future epoch: flag = expected_seq + 4 with poisoned seeds must be ignored.
    stage(c, L, nullptr, 1ull + 4ull, poison);
    stage(c, X, nullptr, 0ull);
    o = run_hs(c, s.P, r, M, &st);
    expect(same_local(o, base) && o.cand == base.cand, "future-epoch", 4u, "desync", M, "-");

    // (c) single-GPU loopback (peer == local), captured once, replayed 100x alternating activations.
    constexpr uint32_t MG = 8u;
    const auto xa = rand_bf16(rng, size_t(MG) * kK, 1.0), xb = rand_bf16(rng, size_t(MG) * kK, 1.0);
    p2p_on(0);
    upv(c, r.x, xa);
    const Out ea = run_hs(c, s.P, r, MG, nullptr);
    upv(c, r.x, xb);
    const Out eb = run_hs(c, s.P, r, MG, nullptr);
    p2p_on(1);
    stage(c, L, nullptr, 0ull);
    const Exl3HsP2PSeed sl = wire(L, L, 0u);
    exl3_hs_reset_p2p_seed_p29w2_launches_for_test();
    upv(c, r.x, xa);
    std::unique_ptr<HipGraphExec> g;
    CHECK_OK(c.st->begin_capture());
    launch_hs(c, s.P, r, MG, &sl, false);
    CHECK_OK(c.st->end_capture(&g));
    CHECK(exl3_hs_p2p_seed_p29w2_launches_for_test() == 1ull);
    if (!g) { CHECK(false); return; }
    int bad = 0;
    for (int i = 0; i < 100; ++i) {
        upv(c, r.x, (i & 1) ? xb : xa);
        CHECK_OK(c.st->launch_graph(*g));
        if (!same_local(collect(c, r, MG), (i & 1) ? eb : ea)) ++bad;
    }
    expect(bad == 0, "loopback-graph-output", 4u, "loopback", MG, "graph");
    expect(exl3_hs_p2p_seed_p29w2_launches_for_test() == 1ull, "loopback-graph-launches", 4u, "loopback", MG, "graph");
    expect(seq_of(c, L) == 100ull, "loopback-graph-seq", 4u, "loopback", MG, "graph");
}

// ---------------------------------------------------------------- (4) live concurrent two-rank P2P
void test_live_1gpu(const Ctx& c, Set& s) {
    if (!s.ok) return;
    const Ctx c2{c.dev, &c.dev->transfer_stream()};
    if (c2.st == c.st) { std::printf("[p29w2] WARN: no second stream; skipping 1-GPU 2-stream check\n"); return; }
    Rng rng(0x29B4ull);
    RunBufs r0 = make_rb(c), r1 = make_rb(c2);
    SeedBufs A = make_sb(c, true), B = make_sb(c, true);
    constexpr uint32_t M = 8u;
    const auto x = rand_bf16(rng, size_t(M) * kK, 1.0);
    upv(c, r0.x, x);
    upv(c2, r1.x, x);
    p2p_on(0);
    const Out b0 = run_hs(c, s.P, r0, M, nullptr), b1 = run_hs(c2, s.F, r1, M, nullptr);
    p2p_on(1);
    stage(c, A, nullptr, 0ull);
    stage(c, B, nullptr, 0ull);
    const Exl3HsP2PSeed s0 = wire(A, B, 0u, 1ull << 22), s1 = wire(B, A, 1u, 1ull << 22);
    launch_hs(c, s.P, r0, M, &s0);
    launch_hs(c2, s.F, r1, M, &s1);
    const Out p1 = collect(c2, r1, M), p0 = collect(c, r0, M);
    expect(merge(p0, p1) == merge(b0, b1), "1gpu-2stream-merged", 4u, "winner_r0", M, "live");
    expect(same_local(p0, b0), "1gpu-2stream-winner", 4u, "winner_r0", M, "live");
    expect(seq_of(c, A) == 1ull && seq_of(c, B) == 1ull, "1gpu-2stream-seq", 4u, "winner_r0", M, "live");
    if (b1.cand > 0ull && p1.cand * 4ull <= b1.cand) std::printf("[p29w2] 1-GPU 2-stream: concurrent seed exchange observed\n");
    else std::printf("[p29w2] WARN: 1-GPU streams serialized (timeout fallback, outputs still exact)\n");
}

void test_live_2gpu(const Ctx& c0, Set& s) {
    if (!s.ok) return;
    std::unique_ptr<HipDevice> dev1;
    const Status cs = HipDevice::create(1, 64ull << 20, &dev1);
    CHECK(cur(c0));
    if (!cs.ok() || dev1 == nullptr) {
        std::printf("[p29w2] dual-GPU: SKIPPED (< 2 HIP devices: %s)\n", cs.message.c_str());
        return;
    }
    const int32_t id0 = c0.dev->caps().device_id, id1 = dev1->caps().device_id;
    bool c01 = false, c10 = false;
    CHECK_OK(c0.dev->can_access_peer(id1, &c01));
    CHECK_OK(dev1->can_access_peer(id0, &c10));
    if (!c01 || !c10) {
        std::printf("[p29w2] dual-GPU: SKIPPED (P2P unavailable 0->1 %d, 1->0 %d)\n", int(c01), int(c10));
        CHECK(cur(c0));
        return;
    }
    CHECK_OK(c0.dev->enable_peer_access(id1));
    CHECK_OK(dev1->enable_peer_access(id0));
    const Ctx c1{dev1.get(), &dev1->compute_stream()};
    CHECK(cur(c1));
    DevW P1, F1;
    const bool built = build(c1, s.hp, P1) && build(c1, s.hf, F1);
    RunBufs r1 = make_rb(c1);
    SeedBufs B = make_sb(c1, true);
    CHECK(cur(c0));
    if (!built) return;
    RunBufs r0 = make_rb(c0);
    SeedBufs A = make_sb(c0, true);
    Rng rng(0x29B5ull);
    struct Scen { const char* name; DevW* w0; DevW* w1; int loser; };
    const Scen scens[] = {{"winner_r0", &s.P, &F1, 1}, {"winner_r1", &s.F, &P1, 0}, {"tie", &s.P, &P1, -1}};
    for (const Scen& sc : scens) {
        for (uint32_t M : {1u, 4u, 8u, 16u}) {
            const auto x = rand_bf16(rng, size_t(M) * kK, 1.0);
            upv(c0, r0.x, x);
            CHECK(cur(c1)); upv(c1, r1.x, x); CHECK(cur(c0));
            p2p_on(0);
            const Out b0 = run_hs(c0, *sc.w0, r0, M, nullptr);
            CHECK(cur(c1));
            const Out b1 = run_hs(c1, *sc.w1, r1, M, nullptr);
            CHECK(cur(c0));
            const Merged mb = merge(b0, b1);
            p2p_on(1);
            stage(c0, A, nullptr, 0ull);
            CHECK(cur(c1)); stage(c1, B, nullptr, 0ull); CHECK(cur(c0));
            const Exl3HsP2PSeed s0 = wire(A, B, 0u, 1ull << 24), s1 = wire(B, A, 1u, 1ull << 24);
            launch_hs(c0, *sc.w0, r0, M, &s0);
            CHECK(cur(c1));
            launch_hs(c1, *sc.w1, r1, M, &s1);
            const Out p1 = collect(c1, r1, M);
            CHECK(cur(c0));
            const Out p0 = collect(c0, r0, M);
            expect(merge(p0, p1) == mb, "2gpu-merged", 4u, sc.name, M, "eager");
            if (sc.loser >= 0) {
                const Out& lb = sc.loser ? b1 : b0;
                const Out& lp = sc.loser ? p1 : p0;
                expect(lb.cand > 0ull && lp.cand * 4ull <= lb.cand, "2gpu-loser-cand-drop", 4u, sc.name, M, "eager");
            }
        }
    }
    // Paired single-device graphs (M = 8, winner_r0), replayed 100x back-to-back without resetting seq/flags.
    constexpr uint32_t M = 8u;
    const auto x = rand_bf16(rng, size_t(M) * kK, 1.0);
    p2p_on(0);
    upv(c0, r0.x, x);
    const Out b0 = run_hs(c0, s.P, r0, M, nullptr);
    CHECK(cur(c1));
    upv(c1, r1.x, x);
    const Out b1 = run_hs(c1, F1, r1, M, nullptr);
    stage(c1, B, nullptr, 0ull);
    CHECK(cur(c0));
    stage(c0, A, nullptr, 0ull);
    const Merged base_g = merge(b0, b1);
    p2p_on(1);
    exl3_hs_reset_p2p_seed_p29w2_launches_for_test();
    const Exl3HsP2PSeed s0 = wire(A, B, 0u, 1ull << 24), s1 = wire(B, A, 1u, 1ull << 24);
    std::unique_ptr<HipGraphExec> g0, g1;
    CHECK_OK(c0.st->begin_capture());
    launch_hs(c0, s.P, r0, M, &s0, false);
    CHECK_OK(c0.st->end_capture(&g0));
    CHECK(cur(c1));
    CHECK_OK(c1.st->begin_capture());
    launch_hs(c1, F1, r1, M, &s1, false);
    CHECK_OK(c1.st->end_capture(&g1));
    CHECK(cur(c0));
    CHECK(exl3_hs_p2p_seed_p29w2_launches_for_test() == 2ull);
    if (!g0 || !g1) { CHECK(false); return; }
    for (int i = 0; i < 100; ++i) {
        CHECK_OK(c0.st->launch_graph(*g0));
        CHECK_OK(c1.st->launch_graph(*g1));
    }
    CHECK(cur(c1));
    const Out p1 = collect(c1, r1, M);
    const uint64_t q1 = seq_of(c1, B);
    CHECK(cur(c0));
    const Out p0 = collect(c0, r0, M);
    const uint64_t q0 = seq_of(c0, A);
    expect(exl3_hs_p2p_seed_p29w2_launches_for_test() == 2ull, "2gpu-graph-launches", 4u, "winner_r0", M, "graph");
    expect(q0 == 100ull && q1 == 100ull, "2gpu-graph-seq", 4u, "winner_r0", M, "graph");
    expect(merge(p0, p1) == base_g, "2gpu-graph-merged", 4u, "winner_r0", M, "graph");
}

bool run_all() {
    const int f0 = g_failures;
    OverrideGuard guard;
    const Ctx c{gpu.dev.get(), gpu.st};
    Rng rng(0x29B0ull);
    std::vector<std::unique_ptr<Set>> sets;
    sets.push_back(make_set(c, rng, 4u)); // codebook 2 (mul1)
    sets.push_back(make_set(c, rng, 6u)); // codebook 3 (EXL3-INT8 mul24)
    test_knobs(c, *sets[0]);
    test_sharded(c, sets);
    test_fallback_and_graph(c, *sets[0]);
    test_live_1gpu(c, *sets[0]);
    test_live_2gpu(c, *sets[0]);
    CHECK(cur(c));
    std::printf("  [p29w2] EXL3 head-screen P2P seed exchange: %s\n", g_failures == f0 ? "PASS" : "FAIL");
    return g_failures == f0;
}

} // namespace p29w2_hs_test
bool qwen4_p29w2_hs_p2p_seed_gpu_test() { return p29w2_hs_test::run_all(); }
[[maybe_unused]] inline bool run_p29w2_hs_p2p_seed_tests() { return qwen4_p29w2_hs_p2p_seed_gpu_test(); }
