// models/nemochonk/tests/test_nc_w4_gemv_p2p.inc -- G0-N unit / property tests of the W4 decode GEMV
// (MAGNETO_NC_GEMV_W4, nemochonk_linear.hip) and the NemoChonk TP = 2 P2P collectives (nemochonk_p2p.{hpp,hip}).
//
// Wiring (test_nemochonk_kernels_gpu.cpp):
//   1. `#include "test_nc_w4_gemv_p2p.inc"` at FILE scope, right after the `} // namespace` that closes the test helpers
//      (i.e. just before `int main()`). This file includes its own headers first and then reopens the same unnamed
//      namespace, so Gpu / galloc / up_bf / up_f32 / up_i32 / up_u8 / dn_bf / dn_f32 / dn_i32 / dn_u8 / Rng / randn_bf /
//      randn_f32 / f2bf / bf2f / CHECK / ST / g_fail are visible. Never include it inside a namespace.
//   2. main(): cases[] += {"nc_w4_gemv_p2p", [&] { test_nc_w4_gemv_p2p(g0, g1p); }},
//
// Entry points (all `void`, failures via CHECK / ST):
//   test_nc_w4_gemv_p2p(Gpu& g0, Gpu* g1)        -- runs everything below (TP = 2 when g1 != nullptr, else loopback on g0)
//   test_nc_w4_gemv(Gpu& g)                       -- W4 vs "0": 0-bit-diff for M = 1..16 (FP8 / BF16 / mixed segments, every
//                                                    lanes-per-row class, multi-window LDS staging, N tails, F32 + ldc
//                                                    offsets, per-segment x / K, lm_head-sized FP8 at kRW = 1 / 2 / 4 / 8),
//                                                    plus rows_exact (row m of an M launch == row m of the M = 16 launch)
//   test_nc_p2p_wide_fused(NcTPair& P)            -- fused 1wg AllReduce + wide write + 0..2 reads (extra, chain_prev) vs
//                                                    launch_p2p_allreduce + launch_wide_residual_fused, 0-bit-diff per rank,
//                                                    rank0 == rank1; fallback shapes (T = 17, S = 2); arg errors enqueue nothing
//   test_nc_p2p_bulk_bf16(NcTPair& P)             -- bulk BF16 AllReduce vs launch_p2p_allreduce, 0-bit-diff, in place /
//                                                    out of place, side-stream / in-stream copy mixed across ranks,
//                                                    interleaved with a core INT8 bulk call (shared counter), fallback T < 256
//   test_nc_p2p_argmax(NcTPair& P)                -- 2-rank argmax exchange: larger value, ties -> lowest global id, NaN ->
//                                                    -inf, +-inf, rows 1 / 17 / 64, out aliasing ids, num_blocks 1 and 4,
//                                                    interleaved with main-channel AllReduces (parity lockstep)
// Every P2P call is enqueued rank 0 then rank 1 with NO host sync in between; spin_limit is bounded (a protocol bug times
// out and sets the error word, which is checked) instead of hanging the GPU.

#include "nemochonk_p2p.hpp"
#include "p2p_allreduce.hpp"

namespace {

// ============================================================================
// Shared helpers
// ============================================================================
uint64_t nc_t_bytes_diff(const std::vector<uint8_t>& a, const std::vector<uint8_t>& b) {
    if (a.size() != b.size()) return uint64_t(std::max(a.size(), b.size()));
    uint64_t n = 0;
    for (size_t i = 0; i < a.size(); ++i) n += a[i] != b[i];
    return n;
}

std::vector<uint8_t> nc_t_rand_fp8(Rng& r, size_t n) {
    std::vector<uint8_t> v(n);
    for (uint8_t& b : v) {
        b = uint8_t(r.next() >> 56);
        if ((b & 0x7Fu) == 0x7Fu) b ^= 1u;  // never the E4M3FN NaN codes 0x7F / 0xFF
    }
    return v;
}

// ============================================================================
// 1. W4 GEMV vs legacy
// ============================================================================
struct NcTSeg {
    uint32_t n       = 0;
    uint32_t k       = 0;      // 0 => the launch K
    uint32_t col_off = 0;      // output column offset inside a row of ldc
    uint32_t ldc_pad = 0;      // ldc = col_off + n + ldc_pad
    bool     fp8     = false;
    bool     out_f32 = false;
    bool     own_x   = false;  // per-segment activation [16, k]
};

void nc_t_gemv_case(Gpu& g, Rng& rng, const char* name, uint32_t K, const std::vector<NcTSeg>& spec, bool rw_sweep) {
    const uint32_t nseg = uint32_t(spec.size());
    std::vector<NcGemvSeg>  segs(nseg);
    std::vector<DeviceView> outs(nseg);
    std::vector<uint64_t>   out_bytes(nseg);
    std::vector<uint32_t>   ldcs(nseg);
    bool                    all_fp8 = true;
    uint64_t                total   = 0;
    const DeviceView        dx      = up_bf(g, randn_bf(rng, size_t(16) * K, 1.0));
    for (uint32_t s = 0; s < nseg; ++s) {
        const NcTSeg&  c  = spec[s];
        const uint32_t ks = c.k != 0u ? c.k : K;
        NcGemvSeg&     sg = segs[s];
        if (c.fp8) {
            sg.w     = up_u8(g, nc_t_rand_fp8(rng, size_t(c.n) * ks));
            std::vector<float> sc(c.n);
            for (float& v : sc) v = float(1e-3 * (0.25 + rng.uni()));
            sg.scale = up_f32(g, sc);
        } else {
            sg.w = up_bf(g, randn_bf(rng, size_t(c.n) * ks, 0.05));
        }
        const uint32_t ldc = c.col_off + c.n + c.ldc_pad;
        const uint64_t eb  = c.out_f32 ? 4u : 2u;
        ldcs[s]            = ldc;
        out_bytes[s]       = uint64_t(16) * ldc * eb;
        outs[s]            = galloc(g, out_bytes[s]);
        sg.out             = outs[s].slice(uint64_t(c.col_off) * eb, out_bytes[s] - uint64_t(c.col_off) * eb);
        sg.n               = c.n;
        sg.ldc             = ldc;
        sg.fp8             = c.fp8;
        sg.out_f32         = c.out_f32;
        if (c.own_x) sg.x = up_bf(g, randn_bf(rng, size_t(16) * ks, 1.0));
        sg.k = c.k;
        all_fp8 = all_fp8 && c.fp8;
        total += c.n;
    }
    auto run = [&](uint32_t M, std::vector<std::vector<uint8_t>>* res) {
        for (uint32_t s = 0; s < nseg; ++s) ST(g.st().memset_async(outs[s], 0u, out_bytes[s]));
        ST(launch_nc_gemv(g.st(), dx, M, K, segs.data(), nseg));
        res->resize(nseg);
        for (uint32_t s = 0; s < nseg; ++s) (*res)[s] = dn_u8(g, outs[s], out_bytes[s]);
    };
    std::vector<std::vector<uint8_t>> leg, w4, w16;
    uint64_t                          bad_w4 = 0, bad_rows = 0;
    for (uint32_t M = 16u; M >= 1u; --M) {
        nc_set_gemv_w4_override_for_test(0);
        run(M, &leg);
        nc_set_gemv_w4_override_for_test(1);
        run(M, &w4);
        if (leg.size() != nseg || w4.size() != nseg) return;  // an ST failed (already counted)
        for (uint32_t s = 0; s < nseg; ++s) {
            const uint64_t d = nc_t_bytes_diff(leg[s], w4[s]);
            if (d != 0u) {
                std::fprintf(stderr, "  [%s] M=%u seg %u: W4 vs legacy %llu byte diffs\n", name, M, s, (unsigned long long)d);
            }
            bad_w4 += d;
        }
        if (M == 16u) {
            w16 = w4;
            continue;
        }
        // rows_exact: rows m < M of this launch == rows m < M of the M = 16 launch (bytes of the whole row).
        for (uint32_t s = 0; s < nseg; ++s) {
            const uint64_t row_b = out_bytes[s] / 16u;
            for (uint64_t i = 0; i < uint64_t(M) * row_b; ++i) bad_rows += w4[s][i] != w16[s][i];
        }
    }
    CHECK(bad_w4 == 0u, "w4 gemv [%s]: %llu bytes differ from the legacy kernel (must be 0-bit-diff)", name,
          (unsigned long long)bad_w4);
    CHECK(bad_rows == 0u, "w4 gemv [%s]: rows_exact broken (%llu bytes differ vs the M = 16 launch)", name,
          (unsigned long long)bad_rows);

    if (rw_sweep) {
        // Every kRW (the knob is clamped per M bucket) is 0-bit-diff vs legacy at M = 1, 3 and 16.
        for (uint32_t M : {1u, 3u, 16u}) {
            nc_set_gemv_w4_override_for_test(0);
            nc_set_gemv_w4_rw_override_for_test(0);
            run(M, &leg);
            for (int rw : {1, 2, 4, 8}) {
                nc_set_gemv_w4_override_for_test(1);
                nc_set_gemv_w4_rw_override_for_test(rw);
                run(M, &w4);
                uint64_t d = 0;
                for (uint32_t s = 0; s < nseg && s < w4.size() && s < leg.size(); ++s) d += nc_t_bytes_diff(leg[s], w4[s]);
                CHECK(d == 0u, "w4 gemv [%s]: M=%u kRW knob %d (-> %u): %llu bytes differ from legacy", name, M, rw,
                      nc_gemv_w4_rows_per_lane(M, total, all_fp8), (unsigned long long)d);
            }
        }
        nc_set_gemv_w4_rw_override_for_test(-1);
    }
    nc_set_gemv_w4_override_for_test(-1);
}

void test_nc_w4_gemv(Gpu& g) {
    Rng rng(4401);
    // heuristic contract (documented in nemochonk_p2p.hpp): lm_head-sized all-FP8 M = 1 -> 8, M >= 8 caps at 2.
    nc_set_gemv_w4_rw_override_for_test(0);
    CHECK(nc_gemv_w4_rows_per_lane(1u, 65600u, true) == 8u, "w4 kRW(M=1, lm_head FP8) != 8");
    CHECK(nc_gemv_w4_rows_per_lane(1u, 65600u, false) == 4u, "w4 kRW(M=1, lm_head mixed) != 4");
    CHECK(nc_gemv_w4_rows_per_lane(16u, 65600u, true) == 2u, "w4 kRW(M=16) != 2");
    CHECK(nc_gemv_w4_rows_per_lane(1u, 100u, true) == 1u, "w4 kRW(M=1, 100 rows) != 1");
    nc_set_gemv_w4_rw_override_for_test(8);
    CHECK(nc_gemv_w4_rows_per_lane(4u, 100u, true) == 4u, "w4 kRW knob 8 at M=4 must clamp to 4");
    nc_set_gemv_w4_rw_override_for_test(-1);

    // (a) mixed segments: every lanes-per-row class (K = 1024 -> 16, own k = 256 -> 8, own k = 1536 -> 32), BF16 / FP8,
    //     BF16 / F32 outputs, ldc + column offsets, N tails.
    {
        std::vector<NcTSeg> sp(4);
        sp[0].n = 200, sp[0].fp8 = false;
        sp[1].n = 333, sp[1].fp8 = true, sp[1].out_f32 = true, sp[1].col_off = 16, sp[1].ldc_pad = 51;
        sp[2].n = 77, sp[2].fp8 = true, sp[2].own_x = true, sp[2].k = 256;
        sp[3].n = 50, sp[3].fp8 = false, sp[3].own_x = true, sp[3].k = 1536, sp[3].out_f32 = true, sp[3].col_off = 3;
        nc_t_gemv_case(g, rng, "mixed", 1024u, sp, true);
    }
    // (b) FP8-only flavour, K = 3072 (lpr 32; kM = 8 / 16 stage x in 2 / 3 LDS windows), kRW = 2 tier.
    {
        std::vector<NcTSeg> sp(2);
        sp[0].n = 2500, sp[0].fp8 = true;
        sp[1].n = 1100, sp[1].fp8 = true, sp[1].out_f32 = true;
        nc_t_gemv_case(g, rng, "fp8_k3072", 3072u, sp, false);
    }
    // (c) lm_head-sized FP8 (>= 65536 rows -> kRW = 8 at M = 1), F32 logits, plus the explicit kRW sweep.
    {
        std::vector<NcTSeg> sp(1);
        sp[0].n = 65600, sp[0].fp8 = true, sp[0].out_f32 = true;
        nc_t_gemv_case(g, rng, "lm_head_fp8", 512u, sp, true);
    }
    // (d) BF16-only, >= 16384 rows (kRW = 4 tier for M <= 4), K = 768 (lpr 16, 3 chunks per lane).
    {
        std::vector<NcTSeg> sp(1);
        sp[0].n = 16500, sp[0].fp8 = false;
        nc_t_gemv_case(g, rng, "bf16_big", 768u, sp, false);
    }
}

// ============================================================================
// 2. P2P pair (TP = 2 on two GPUs, else single-GPU loopback: the peer is the rank itself, out = x + x)
// ============================================================================
struct NcTPair {
    Gpu*                     g[2]  = {nullptr, nullptr};
    k_p2p::P2PAllReduceState st[2];
    uint32_t                 ranks = 0;  // 2 = TP = 2, 1 = loopback
    HipStream&               s(uint32_t r) { return g[r]->st(); }
};

// RAII: rank r's GPU is the current HIP device for the scope (allocations, uploads, launches, downloads, syncs of that
// rank), GPU 0 (P.g[0]) is current again on exit. Every per-rank loop body below opens one.
class NcTOn {
public:
    NcTOn(NcTPair& p, uint32_t r) : pair_(p) { (void)pair_.g[r]->dev->set_current(); }
    ~NcTOn() { (void)pair_.g[0]->dev->set_current(); }
    NcTOn(const NcTOn&)            = delete;
    NcTOn& operator=(const NcTOn&) = delete;

private:
    NcTPair& pair_;
};

bool nc_t_make_pair(Gpu& g0, Gpu* g1, uint64_t payload, uint32_t blocks, NcTPair& P) {
    auto fail = [](const char* what, const Status& st) {
        std::fprintf(stderr, "FAIL nc_t_make_pair: %s -> %s\n", what, st.message.c_str());
        ++g_fail;
        return false;
    };
    P.g[0] = &g0;
    if (g1 != nullptr) {
        P.g[1]            = g1;
        const int32_t id0 = g0.dev->caps().device_id, id1 = g1->dev->caps().device_id;
        if (id0 != id1) {
            if (Status s = g0.dev->set_current(); !s.ok()) return fail("set_current(0)", s);
            if (Status s = g0.dev->enable_peer_access(id1); !s.ok()) return fail("enable_peer_access(0 -> 1)", s);
            if (Status s = g1->dev->set_current(); !s.ok()) return fail("set_current(1)", s);
            if (Status s = g1->dev->enable_peer_access(id0); !s.ok()) return fail("enable_peer_access(1 -> 0)", s);
        }
        for (uint32_t r = 0; r < 2u; ++r) {
            (void)P.g[r]->dev->set_current();
            if (Status s = k_p2p::p2p_allreduce_create(*P.g[r]->dev, int32_t(r), payload, blocks, &P.st[r]); !s.ok()) {
                return fail("p2p_allreduce_create", s);
            }
            P.st[r].spin_limit = 1ull << 28;
        }
        (void)g0.dev->set_current();
        if (Status s = k_p2p::p2p_allreduce_connect(P.st[0], P.st[1]); !s.ok()) return fail("p2p_allreduce_connect", s);
        P.ranks = 2u;
    } else {
        if (Status s = k_p2p::p2p_allreduce_create(*g0.dev, 0, payload, blocks, &P.st[0]); !s.ok()) {
            return fail("p2p_allreduce_create(loopback)", s);
        }
        P.st[0].spin_limit = 1ull << 28;
        if (Status s = k_p2p::p2p_allreduce_connect_loopback(P.st[0]); !s.ok()) return fail("connect_loopback", s);
        P.ranks = 1u;
    }
    return true;
}

void nc_t_sync_check_err(NcTPair& P, const char* tag) {
    for (uint32_t r = 0; r < P.ranks; ++r) {
        const NcTOn on(P, r);
        ST(P.s(r).synchronize());
        uint32_t err = 0xFFFFFFFFu;
        ST(k_p2p::p2p_allreduce_read_error(P.s(r), P.st[r], &err));
        CHECK(err == 0u, "%s: rank %u P2P error word 0x%x (spin timeout = protocol desync)", tag, r, err);
    }
}

// One main-channel BF16 AllReduce of n elements (parity / lockstep probe between the calls under test).
void nc_t_main_allreduce(NcTPair& P, Rng& rng, uint64_t n) {
    std::array<DeviceView, 2> v{};
    for (uint32_t r = 0; r < P.ranks; ++r) {
        const NcTOn on(P, r);
        v[r] = up_bf(*P.g[r], randn_bf(rng, size_t(n), 1.0));
    }
    for (uint32_t r = 0; r < P.ranks; ++r) {
        const NcTOn             on(P, r);
        k_p2p::P2PAllReduceArgs a;
        a.input = v[r], a.output = v[r], a.num_elems = n;
        ST(k_p2p::launch_p2p_allreduce(P.s(r), P.st[r], a));
    }
}

// ============================================================================
// 2a. Fused wide residual
// ============================================================================
void nc_t_wide_case(NcTPair& P, Rng& rng, uint32_t T, uint32_t S, uint32_t nreads, bool extra, bool chain) {
    const uint32_t D   = 3072u;
    const size_t   tdn = size_t(T) * D;
    char           tag[128];
    std::snprintf(tag, sizeof(tag), "wide_fused T=%u S=%u reads=%u extra=%d chain=%d", T, S, nreads, int(extra), int(chain));
    const bool fused = nc_p2p_wide_fused_supported(P.st[0], T, S, D, nreads);
    CHECK(fused == (T >= 1u && T <= 16u && S == 3u), "%s: unexpected route decision (fused=%d)", tag, int(fused));

    // Replicated (identical on both ranks): streams, extra, logits, norm weights. Per rank: the update partial.
    const auto Sv = randn_bf(rng, tdn * S, 1.0), Ev = randn_bf(rng, tdn, 0.5);
    const auto wl = randn_f32(rng, S, 0.7), kl = randn_f32(rng, S, 0.7), r0l = randn_f32(rng, S, 0.7),
               r1l = randn_f32(rng, S, 0.7);
    const auto nw0 = randn_bf(rng, D, 0.1, 1.0), nw1 = randn_bf(rng, D, 0.1, 1.0);
    std::array<std::vector<float>, 2> U;
    for (uint32_t r = 0; r < P.ranks; ++r) U[r] = randn_bf(rng, tdn, 1.0);

    struct Bufs {
        DeviceView streams, upd, extra, wl, kl, rl0, rl1, nw0, nw1, out0, out1;
    };
    std::array<std::array<Bufs, 2>, 2> B{};  // [variant A = under test, B = reference][rank]
    for (uint32_t v = 0; v < 2u; ++v) {
        for (uint32_t r = 0; r < P.ranks; ++r) {
            const NcTOn on(P, r);
            Gpu&        g = *P.g[r];
            Bufs&       b = B[v][r];
            b.streams = up_bf(g, Sv), b.upd = up_bf(g, U[r]), b.extra = up_bf(g, Ev);
            b.wl = up_f32(g, wl), b.kl = up_f32(g, kl), b.rl0 = up_f32(g, r0l), b.rl1 = up_f32(g, r1l);
            b.nw0 = up_bf(g, nw0), b.nw1 = up_bf(g, nw1);
            b.out0 = galloc(g, tdn * 2u), b.out1 = galloc(g, tdn * 2u);
        }
    }
    auto mk = [&](Bufs& b, NcWideWrite& w, std::array<NcWideRead, 2>& rd) {
        w.update = b.upd, w.extra = extra ? b.extra : DeviceView{}, w.write_logit = b.wl, w.retention_logit = b.kl;
        w.max_forget = kNcMaxForget;
        rd[0].read_logit = b.rl0, rd[0].norm_w = b.nw0, rd[0].out = b.out0, rd[0].chain_prev = false;
        rd[1].read_logit = b.rl1, rd[1].norm_w = b.nw1, rd[1].out = b.out1, rd[1].chain_prev = chain;
    };
    // A: the call under test (rank 0 then rank 1, no sync).
    for (uint32_t r = 0; r < P.ranks; ++r) {
        const NcTOn               on(P, r);
        NcWideWrite               w;
        std::array<NcWideRead, 2> rd{};
        mk(B[0][r], w, rd);
        ST(launch_nc_p2p_allreduce_wide_fused(P.s(r), P.st[r], B[0][r].streams, w, rd.data(), nreads, T, S, D, kNcRmsEps));
    }
    // B: the 2-launch reference (main-channel in-place BF16 AllReduce, then the standalone fused wide pass).
    for (uint32_t r = 0; r < P.ranks; ++r) {
        const NcTOn             on(P, r);
        k_p2p::P2PAllReduceArgs a;
        a.input = B[1][r].upd, a.output = B[1][r].upd, a.num_elems = tdn;
        ST(k_p2p::launch_p2p_allreduce(P.s(r), P.st[r], a));
    }
    for (uint32_t r = 0; r < P.ranks; ++r) {
        const NcTOn               on(P, r);  // launch_wide_residual_fused does not switch devices itself
        NcWideWrite               w;
        std::array<NcWideRead, 2> rd{};
        mk(B[1][r], w, rd);
        ST(launch_wide_residual_fused(P.s(r), B[1][r].streams, &w, rd.data(), nreads, T, S, D, kNcRmsEps));
    }
    nc_t_sync_check_err(P, tag);

    std::array<std::array<std::vector<uint8_t>, 4>, 2> got{};  // rank -> {streams, upd, out0, out1} of variant A
    for (uint32_t r = 0; r < P.ranks; ++r) {
        const NcTOn      on(P, r);
        Gpu&             g     = *P.g[r];
        const DeviceView a4[4] = {B[0][r].streams, B[0][r].upd, B[0][r].out0, B[0][r].out1};
        const DeviceView b4[4] = {B[1][r].streams, B[1][r].upd, B[1][r].out0, B[1][r].out1};
        const uint64_t   nb[4] = {tdn * S * 2u, tdn * 2u, tdn * 2u, tdn * 2u};
        const char*      nm[4] = {"streams", "update", "out0", "out1"};
        for (uint32_t k = 0; k < 4u; ++k) {
            if (k >= 2u && k - 2u >= nreads) continue;
            got[r][k]            = dn_u8(g, a4[k], nb[k]);
            const auto     ref   = dn_u8(g, b4[k], nb[k]);
            const uint64_t d     = nc_t_bytes_diff(got[r][k], ref);
            CHECK(d == 0u, "%s: rank %u %s differs from the 2-launch reference in %llu bytes", tag, r, nm[k],
                  (unsigned long long)d);
        }
    }
    if (P.ranks == 2u) {
        for (uint32_t k = 0; k < 4u; ++k) {
            if (k >= 2u && k - 2u >= nreads) continue;
            CHECK(nc_t_bytes_diff(got[0][k], got[1][k]) == 0u, "%s: rank 0 / rank 1 output %u not bit-identical", tag, k);
        }
    }
}

void test_nc_p2p_wide_fused(NcTPair& P) {
    Rng rng(4402);
    // Fused route: varying T (per-index 1wg protocol, indices advance unevenly), all read counts, extra, chain_prev.
    nc_t_wide_case(P, rng, 1u, 3u, 1u, false, false);
    nc_t_wide_case(P, rng, 5u, 3u, 2u, true, false);
    nc_t_wide_case(P, rng, 16u, 3u, 2u, true, true);
    nc_t_wide_case(P, rng, 3u, 3u, 0u, true, false);
    nc_t_main_allreduce(P, rng, 777u);  // main-channel call interleaved (disjoint channel)
    nc_t_wide_case(P, rng, 7u, 3u, 2u, false, true);
    // Fallback route (main channel): T > 16 and S != 3.
    nc_t_wide_case(P, rng, 17u, 3u, 2u, true, true);
    nc_t_wide_case(P, rng, 4u, 2u, 1u, true, false);
    // Argument errors enqueue NOTHING (on both ranks), so the channel stays in sync for the next call.
    {
        const uint32_t T = 2u, S = 3u, D = 3072u;
        bool           all_err = true;
        for (uint32_t r = 0; r < P.ranks; ++r) {
            const NcTOn      on(P, r);
            Gpu&             g  = *P.g[r];
            const DeviceView st = galloc(g, size_t(T) * S * D * 2u), up = galloc(g, size_t(T) * D * 2u + 16u);
            const DeviceView lg = up_f32(g, std::vector<float>(S, 0.0f));
            NcWideWrite      w;
            w.update = up.slice(2u, size_t(T) * D * 2u);  // misaligned (2 B) -> InvalidArgument on the fused route
            w.write_logit = lg, w.retention_logit = lg;
            const Status s = launch_nc_p2p_allreduce_wide_fused(P.s(r), P.st[r], st, w, nullptr, 0u, T, S, D, kNcRmsEps);
            all_err = all_err && !s.ok() && s.code == ErrorCode::InvalidArgument;
        }
        CHECK(all_err, "wide_fused: a misaligned update must be rejected with InvalidArgument");
        nc_t_wide_case(P, rng, 2u, 3u, 1u, true, false);  // still in sync
    }
}

// ============================================================================
// 2b. Bulk BF16
// ============================================================================
void nc_t_bulk_case(NcTPair& P, Rng& rng, uint32_t T, uint32_t D, bool inplace, int no_pipe_rank) {
    const size_t ne = size_t(T) * D;
    char         tag[128];
    std::snprintf(tag, sizeof(tag), "bulk_bf16 T=%u D=%u inplace=%d no_pipe_rank=%d", T, D, int(inplace), no_pipe_rank);
    const bool bulk     = nc_p2p_bulk_bf16_supported(P.s(0), P.st[0], T, D);
    const bool want     = T >= 256u && P.st[0].bulk_connected;
    CHECK(bulk == want, "%s: unexpected route decision (bulk=%d, bulk_connected=%d)", tag, int(bulk),
          int(P.st[0].bulk_connected));
    std::array<std::vector<float>, 2>                X;
    std::array<std::array<DeviceView, 2>, 2>         in{}, out{};  // [A test / B ref][rank]
    for (uint32_t r = 0; r < P.ranks; ++r) {
        const NcTOn on(P, r);
        X[r] = randn_bf(rng, ne, 1.0);
        for (uint32_t v = 0; v < 2u; ++v) {
            in[v][r]  = up_bf(*P.g[r], X[r]);
            out[v][r] = (inplace && v == 0u) ? in[v][r] : galloc(*P.g[r], ne * 2u);
        }
    }
    std::array<bool, 2> saved{};
    if (no_pipe_rank >= 0 && uint32_t(no_pipe_rank) < P.ranks) {
        saved[0]                          = P.st[no_pipe_rank].pipe_connected;
        P.st[no_pipe_rank].pipe_connected = false;  // this rank copies in-stream; the peer may use its copy stream
    }
    for (uint32_t r = 0; r < P.ranks; ++r) {
        const NcTOn on(P, r);
        ST(launch_nc_p2p_allreduce_bulk_bf16(P.s(r), P.st[r], in[0][r], out[0][r], T, D));
    }
    if (no_pipe_rank >= 0 && uint32_t(no_pipe_rank) < P.ranks) P.st[no_pipe_rank].pipe_connected = saved[0];
    for (uint32_t r = 0; r < P.ranks; ++r) {
        const NcTOn             on(P, r);
        k_p2p::P2PAllReduceArgs a;
        a.input = in[1][r], a.output = out[1][r], a.num_elems = ne;
        ST(k_p2p::launch_p2p_allreduce(P.s(r), P.st[r], a));
    }
    nc_t_sync_check_err(P, tag);
    std::array<std::vector<uint8_t>, 2> got;
    for (uint32_t r = 0; r < P.ranks; ++r) {
        const NcTOn on(P, r);
        got[r]         = dn_u8(*P.g[r], out[0][r], ne * 2u);
        const auto ref = dn_u8(*P.g[r], out[1][r], ne * 2u);
        const auto d   = nc_t_bytes_diff(got[r], ref);
        CHECK(d == 0u, "%s: rank %u differs from launch_p2p_allreduce in %llu bytes", tag, r, (unsigned long long)d);
    }
    if (P.ranks == 2u) CHECK(nc_t_bytes_diff(got[0], got[1]) == 0u, "%s: rank 0 / rank 1 not bit-identical", tag);
}

// A core INT8 bulk call on the same state (it shares the bulk flag words + counter): checks only that the channel stays in
// sync (error word) and that both ranks agree; skipped when the core predicate rejects it on any rank.
void nc_t_core_bulk_i8(NcTPair& P, Rng& rng, uint32_t T, uint32_t D) {
    for (uint32_t r = 0; r < P.ranks; ++r) {
        const NcTOn on(P, r);
        if (!k_p2p::p2p_bulk_i8_out_supported(P.s(r), P.st[r], T, D, true)) {
            std::printf("  nc_t_core_bulk_i8: core INT8 bulk route not available, interleave probe skipped\n");
            return;
        }
    }
    const size_t                     ne = size_t(T) * D;
    std::array<DeviceView, 2>        y{};
    for (uint32_t r = 0; r < P.ranks; ++r) {
        const NcTOn      on(P, r);
        const DeviceView x = up_f32(*P.g[r], randn_f32(rng, ne, 1.0));
        y[r]               = galloc(*P.g[r], ne * 2u);
        k_p2p::P2PAllReduceBulkOutArgs a;
        a.input = x, a.y_out = y[r], a.num_tokens = T, a.hidden = D, a.round_bf16 = true;
        ST(k_p2p::launch_p2p_allreduce_bulk_i8_out(P.s(r), P.st[r], a));
    }
    nc_t_sync_check_err(P, "core bulk_i8_out interleave");
    if (P.ranks == 2u) {
        std::array<std::vector<uint8_t>, 2> yh;
        for (uint32_t r = 0; r < 2u; ++r) {
            const NcTOn on(P, r);
            yh[r] = dn_u8(*P.g[r], y[r], ne * 2u);
        }
        CHECK(nc_t_bytes_diff(yh[0], yh[1]) == 0u, "core bulk_i8_out interleave: ranks differ");
    }
}

void test_nc_p2p_bulk_bf16(NcTPair& P) {
    Rng rng(4403);
    if (!P.st[0].bulk_connected) {
        std::printf("  test_nc_p2p_bulk_bf16: state has no bulk channel (prefill mode < 2 at create?); fallback route only\n");
    }
    nc_t_bulk_case(P, rng, 256u, 3072u, false, -1);
    nc_t_bulk_case(P, rng, 300u, 3072u, true, -1);
    nc_t_main_allreduce(P, rng, 4096u);
    nc_t_bulk_case(P, rng, 256u, 3072u, true, int(P.ranks) - 1);  // rank 1 (or the loopback rank) copies in-stream
    nc_t_core_bulk_i8(P, rng, 256u, 3072u);
    nc_t_bulk_case(P, rng, 512u, 3072u, false, 0);
    nc_t_bulk_case(P, rng, 100u, 3072u, true, -1);  // fallback (T < 256): main channel
    nc_t_bulk_case(P, rng, 264u, 3072u, false, -1);
    // The state's own copy stream as the launch stream is an error (nothing enqueued) on every rank.
    if (P.st[0].copy_stream != nullptr && P.st[0].bulk_connected) {
        const NcTOn      on(P, 0u);
        const DeviceView x  = galloc(*P.g[0], size_t(256) * 3072u * 2u);
        const Status     st = launch_nc_p2p_allreduce_bulk_bf16(*P.st[0].copy_stream, P.st[0], x, x, 256u, 3072u);
        CHECK(!st.ok(), "bulk_bf16: launching on the state's copy stream must fail");
    }
    // Property/stress regression test: 32 interleaved iterations mixing bulk_bf16 (T=512), wide_fused (T=4),
    // main-channel launch_p2p_allreduce, and argmax_2rank (rows=4) with bounded spin_limit.
    {
        constexpr uint32_t kD   = 3072u;
        constexpr uint32_t kS   = 3u;
        constexpr uint32_t kTb  = 512u;
        constexpr uint32_t kTw  = 4u;
        constexpr uint32_t kAr  = 4u;
        constexpr uint32_t kVl  = 4096u;
        constexpr uint64_t kMn  = 4096u;
        const auto h_wl = randn_f32(rng, kS, 0.7);
        const auto h_kl = randn_f32(rng, kS, 0.7);
        const auto h_rl = randn_f32(rng, kS, 0.7);
        const auto h_nw = randn_bf(rng, kD, 0.1, 1.0);
        std::array<DeviceView, 2> d_b_in{}, d_b_out{}, d_st{}, d_up{}, d_wl{}, d_kl{}, d_rl{}, d_nw{}, d_ro{};
        std::array<DeviceView, 2> d_m{}, d_ai{}, d_av{}, d_ao{};
        for (uint32_t r = 0; r < P.ranks; ++r) {
            const NcTOn on(P, r);
            Gpu&        g = *P.g[r];
            d_b_in[r]  = galloc(g, size_t(kTb) * kD * 2u);
            d_b_out[r] = galloc(g, size_t(kTb) * kD * 2u);
            d_st[r]    = galloc(g, size_t(kTw) * kS * kD * 2u);
            d_up[r]    = galloc(g, size_t(kTw) * kD * 2u);
            d_wl[r]    = up_f32(g, h_wl);
            d_kl[r]    = up_f32(g, h_kl);
            d_rl[r]    = up_f32(g, h_rl);
            d_nw[r]    = up_bf(g, h_nw);
            d_ro[r]    = galloc(g, size_t(kTw) * kD * 2u);
            d_m[r]     = galloc(g, kMn * 2u);
            d_ai[r]    = galloc(g, size_t(kAr) * 4u);
            d_av[r]    = galloc(g, size_t(kAr) * 4u);
            d_ao[r]    = galloc(g, size_t(kAr) * 4u);
        }
        auto to_bf16 = [](const std::vector<float>& f) {
            std::vector<uint16_t> b(f.size());
            for (size_t i = 0; i < f.size(); ++i) b[i] = f2bf(f[i]);
            return b;
        };
        for (uint32_t it = 0; it < 32u; ++it) {
            const auto sv = to_bf16(randn_bf(rng, size_t(kTw) * kS * kD, 1.0));
            std::vector<int32_t> aid(kAr * P.ranks);
            std::vector<float>   av(kAr * P.ranks);
            for (uint32_t i = 0; i < kAr * P.ranks; ++i) {
                aid[i] = int32_t(rng.next() % kVl);
                av[i]  = randn_f32(rng, 1u, 3.0)[0];
            }
            for (uint32_t r = 0; r < P.ranks; ++r) {
                const NcTOn on(P, r);
                const auto  bin = to_bf16(randn_bf(rng, size_t(kTb) * kD, 1.0));
                const auto  upv = to_bf16(randn_bf(rng, size_t(kTw) * kD, 1.0));
                const auto  mv  = to_bf16(randn_bf(rng, kMn, 1.0));
                ST(P.s(r).upload_sync(bin.data(), d_b_in[r], size_t(kTb) * kD * 2u));
                ST(P.s(r).upload_sync(sv.data(), d_st[r], size_t(kTw) * kS * kD * 2u));
                ST(P.s(r).upload_sync(upv.data(), d_up[r], size_t(kTw) * kD * 2u));
                ST(P.s(r).upload_sync(mv.data(), d_m[r], kMn * 2u));
                ST(P.s(r).upload_sync(aid.data() + r * kAr, d_ai[r], size_t(kAr) * 4u));
                ST(P.s(r).upload_sync(av.data() + r * kAr, d_av[r], size_t(kAr) * 4u));
            }
            for (uint32_t r = 0; r < P.ranks; ++r) {
                const NcTOn on(P, r);
                ST(launch_nc_p2p_allreduce_bulk_bf16(P.s(r), P.st[r], d_b_in[r], d_b_out[r], kTb, kD));
            }
            for (uint32_t r = 0; r < P.ranks; ++r) {
                const NcTOn on(P, r);
                NcWideWrite w;
                w.update = d_up[r], w.write_logit = d_wl[r], w.retention_logit = d_kl[r], w.max_forget = kNcMaxForget;
                NcWideRead rd;
                rd.read_logit = d_rl[r], rd.norm_w = d_nw[r], rd.out = d_ro[r];
                ST(launch_nc_p2p_allreduce_wide_fused(P.s(r), P.st[r], d_st[r], w, &rd, 1u, kTw, kS, kD, kNcRmsEps));
            }
            for (uint32_t r = 0; r < P.ranks; ++r) {
                const NcTOn             on(P, r);
                k_p2p::P2PAllReduceArgs a;
                a.input = d_m[r], a.output = d_m[r], a.num_elems = kMn;
                ST(k_p2p::launch_p2p_allreduce(P.s(r), P.st[r], a));
            }
            for (uint32_t r = 0; r < P.ranks; ++r) {
                const NcTOn on(P, r);
                ST(launch_nc_p2p_argmax_2rank(P.s(r), P.st[r], d_ai[r], d_av[r], d_ao[r], kAr, kVl));
            }
            char tag[64];
            std::snprintf(tag, sizeof(tag), "p2p_interleave_32 it=%u", it);
            nc_t_sync_check_err(P, tag);
            if (P.ranks == 2u) {
                std::array<std::vector<uint8_t>, 2> hb, hw, hm, ha;
                for (uint32_t r = 0; r < 2u; ++r) {
                    const NcTOn on(P, r);
                    hb[r] = dn_u8(*P.g[r], d_b_out[r], size_t(kTb) * kD * 2u);
                    hw[r] = dn_u8(*P.g[r], d_ro[r], size_t(kTw) * kD * 2u);
                    hm[r] = dn_u8(*P.g[r], d_m[r], kMn * 2u);
                    ha[r] = dn_u8(*P.g[r], d_ao[r], size_t(kAr) * 4u);
                }
                CHECK(nc_t_bytes_diff(hb[0], hb[1]) == 0u, "%s: bulk_bf16 ranks differ", tag);
                CHECK(nc_t_bytes_diff(hw[0], hw[1]) == 0u, "%s: wide_fused ranks differ", tag);
                CHECK(nc_t_bytes_diff(hm[0], hm[1]) == 0u, "%s: main_allreduce ranks differ", tag);
                CHECK(nc_t_bytes_diff(ha[0], ha[1]) == 0u, "%s: argmax_2rank ranks differ", tag);
            }
        }
    }
}

// ============================================================================
// 2c. 2-rank argmax exchange
// ============================================================================
int32_t nc_t_argmax_ref(int32_t id0, float v0, int32_t id1, float v1, uint32_t vocab_local) {
    const float   ninf = -std::numeric_limits<float>::infinity();
    const float   a    = std::isnan(v0) ? ninf : v0;
    const float   c    = std::isnan(v1) ? ninf : v1;
    const int64_t g0   = id0;
    const int64_t g1   = int64_t(id1) + int64_t(vocab_local);
    return int32_t((c > a || (c == a && g1 < g0)) ? g1 : g0);
}

void nc_t_argmax_case(NcTPair& P, Rng& rng, uint32_t rows, uint32_t V, bool alias) {
    char tag[96];
    std::snprintf(tag, sizeof(tag), "argmax_2rank rows=%u V=%u alias=%d nb=%u", rows, V, int(alias), P.st[0].num_blocks);
    const float                          inf = std::numeric_limits<float>::infinity();
    const float                          nan = std::numeric_limits<float>::quiet_NaN();
    std::array<std::vector<int32_t>, 2>  ids;
    std::array<std::vector<float>, 2>    vals;
    for (uint32_t r = 0; r < 2u; ++r) {
        ids[r].resize(rows), vals[r].resize(rows);
        for (uint32_t i = 0; i < rows; ++i) ids[r][i] = int32_t(rng.next() % V);
    }
    for (uint32_t i = 0; i < rows; ++i) {
        float a = 0.0f, c = 0.0f;
        switch (i % 9u) {
            case 0: a = 1.0f, c = 2.0f; break;     // rank 1 wins
            case 1: a = 3.0f, c = 3.0f; break;     // tie -> rank 0 (lower global id)
            case 2: a = nan, c = -5.0f; break;     // NaN -> -inf: rank 1
            case 3: a = 4.0f, c = nan; break;      // rank 0
            case 4: a = nan, c = nan; break;       // both -inf: tie -> rank 0
            case 5: a = -inf, c = -inf; break;     // tie -> rank 0
            case 6: a = 7.0f, c = inf; break;      // rank 1
            case 7: a = inf, c = inf; break;       // tie -> rank 0
            default: a = float(rng.normal()), c = float(rng.normal()); break;
        }
        vals[0][i] = a, vals[1][i] = c;
    }
    std::array<DeviceView, 2> di{}, dv{}, dout{};
    for (uint32_t r = 0; r < P.ranks; ++r) {
        const NcTOn on(P, r);
        di[r]   = up_i32(*P.g[r], ids[r]);
        dv[r]   = up_f32(*P.g[r], vals[r]);
        dout[r] = alias ? di[r] : galloc(*P.g[r], size_t(rows) * 4u);
    }
    for (uint32_t r = 0; r < P.ranks; ++r) {
        const NcTOn on(P, r);
        ST(launch_nc_p2p_argmax_2rank(P.s(r), P.st[r], di[r], dv[r], dout[r], rows, V));
    }
    nc_t_sync_check_err(P, tag);
    std::array<std::vector<int32_t>, 2> got;
    for (uint32_t r = 0; r < P.ranks; ++r) {
        const NcTOn on(P, r);
        got[r]       = dn_i32(*P.g[r], dout[r], rows);
        uint64_t bad = 0;
        for (uint32_t i = 0; i < rows; ++i) {
            // loopback: the peer IS this rank, so the rank-1 pair equals the rank-0 pair
            const uint32_t pr   = P.ranks == 2u ? 1u : 0u;
            const int32_t  want = nc_t_argmax_ref(ids[0][i], vals[0][i], ids[pr][i], vals[pr][i], V);
            if (got[r][i] != want) {
                if (bad < 4u) std::fprintf(stderr, "  %s: rank %u row %u got %d want %d\n", tag, r, i, got[r][i], want);
                ++bad;
            }
        }
        CHECK(bad == 0u, "%s: rank %u %llu wrong rows", tag, r, (unsigned long long)bad);
    }
    if (P.ranks == 2u) CHECK(got[0] == got[1], "%s: rank 0 / rank 1 outputs differ", tag);
}

void test_nc_p2p_argmax(NcTPair& P) {
    Rng rng(4404);
    nc_t_argmax_case(P, rng, 64u, 65536u, false);
    nc_t_main_allreduce(P, rng, 3000u);  // main-channel call between exchanges (shared seq[] / parity)
    nc_t_argmax_case(P, rng, 1u, 65536u, true);
    nc_t_argmax_case(P, rng, 17u, 1000u, false);
    nc_t_main_allreduce(P, rng, 5u);
    nc_t_argmax_case(P, rng, 64u, 7u, true);
    nc_t_argmax_case(P, rng, 33u, 65536u, false);
    // rows > 64 is rejected on every rank without enqueuing; the next call is still in sync.
    bool all_err = true;
    for (uint32_t r = 0; r < P.ranks; ++r) {
        const NcTOn      on(P, r);
        const DeviceView v = galloc(*P.g[r], 65u * 4u);
        all_err = all_err && !launch_nc_p2p_argmax_2rank(P.s(r), P.st[r], v, v, v, 65u, 100u).ok();
    }
    CHECK(all_err, "argmax_2rank: rows = 65 must be rejected");
    nc_t_argmax_case(P, rng, 2u, 100u, false);
}

// ============================================================================
// Entry point
// ============================================================================
void test_nc_w4_gemv_p2p(Gpu& g0, Gpu* g1) {
    test_nc_w4_gemv(g0);
    std::printf("  nc_w4_gemv_p2p: P2P part on %s\n", g1 != nullptr ? "TP = 2 (two GPUs)" : "single-GPU loopback");
    {
        // Main state: 4 blocks, slot for a T = 512, D = 3072 BF16 payload (>= kP2PBulkMinSlotBytes -> bulk buffers).
        NcTPair P;
        if (nc_t_make_pair(g0, g1, uint64_t(512) * 3072u * 2u, 4u, P)) {
            test_nc_p2p_wide_fused(P);
            test_nc_p2p_bulk_bf16(P);
            test_nc_p2p_argmax(P);
            Rng rng(4405);
            nc_t_wide_case(P, rng, 4u, 3u, 2u, true, false);  // all three channels used on one live state, still in sync
            nc_t_bulk_case(P, rng, 256u, 3072u, false, -1);
            nc_t_argmax_case(P, rng, 8u, 4096u, false);
            for (uint32_t r = 0; r < P.ranks; ++r) {
                const NcTOn on(P, r);
                (void)P.s(r).synchronize();
            }
        }
    }
    {
        // Single-block state (512-thread main-channel blocks).
        NcTPair P;
        if (nc_t_make_pair(g0, g1, uint64_t(64) * 1024u, 1u, P)) {
            test_nc_p2p_argmax(P);
            Rng rng(4406);
            nc_t_wide_case(P, rng, 3u, 3u, 1u, false, false);
            for (uint32_t r = 0; r < P.ranks; ++r) {
                const NcTOn on(P, r);
                (void)P.s(r).synchronize();
            }
        }
    }
    (void)g0.dev->set_current();
}

} // namespace
