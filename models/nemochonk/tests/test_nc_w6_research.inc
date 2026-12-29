// models/nemochonk/tests/test_nc_w6_research.inc -- [NC-W6 Research & Inspiration Ports] GPU Kernel & Graph Tests:
//   Part A: Exact ReLU^2 Activation-Sparse Stage-2 W2 (`MAGNETO_NC_SPARSE_W2`, `nemochonk_dsa_moe.{hpp,hip}`)
//   Part B: HipGraph-Safe 0-Bit-Exact Speculative Prefix Early-Rejection `lm_head` (`MAGNETO_NC_EARLY_REJECT_LM`,
//           `launch_nc_lmhead_early_reject_seed`, `launch_nc_p2p_early_reject_2rank`, `NemoChonkGraph`)
//   Part C: Short-Chat Unpinned Prefix Snapshot Guard (`MAGNETO_NC_MIN_CACHE_TOKENS` / `min_unpinned_tokens`)
//
// Included at FILE scope in `test_nemochonk_kernels_gpu.cpp` (after `test_nc_w4_gemv_p2p.inc` so `NcTPair`, `NcTOn`,
// `nc_t_make_pair`, `nc_t_sync_check_err`, `nc_t_main_allreduce`, `Gpu`, `Rng`, `tiny_dims`, `make_tiny`,
// `add_tiny_mtp`, `shard`, `bind_uploaded`, etc. are all in scope).

#include "nemochonk_dsa_moe.hpp"
#include "nemochonk_linear.hpp"
#include "nemochonk_p2p.hpp"
#include "nemochonk_prefix_cache.hpp"
#include "nemochonk_spec_helpers.hpp"

namespace {

struct NcTSparseW2Guard {
    explicit NcTSparseW2Guard(int mode) { nc_set_sparse_w2_override_for_test(mode); }
    ~NcTSparseW2Guard() { nc_set_sparse_w2_override_for_test(-1); }
    NcTSparseW2Guard(const NcTSparseW2Guard&)            = delete;
    NcTSparseW2Guard& operator=(const NcTSparseW2Guard&) = delete;
};

struct NcTEarlyRejectGuard {
    explicit NcTEarlyRejectGuard(int mode) { nc_set_early_reject_lm_override_for_test(mode); }
    ~NcTEarlyRejectGuard() { nc_set_early_reject_lm_override_for_test(-1); }
    NcTEarlyRejectGuard(const NcTEarlyRejectGuard&)            = delete;
    NcTEarlyRejectGuard& operator=(const NcTEarlyRejectGuard&) = delete;
};

struct NcTGemvW4Guard {
    explicit NcTGemvW4Guard(int mode) { nc_set_gemv_w4_override_for_test(mode); }
    ~NcTGemvW4Guard() { nc_set_gemv_w4_override_for_test(-1); }
    NcTGemvW4Guard(const NcTGemvW4Guard&)            = delete;
    NcTGemvW4Guard& operator=(const NcTGemvW4Guard&) = delete;
};

// =====================================================================================================================
// Part A: Exact ReLU^2 Activation-Sparse Stage-2 W2 (`MAGNETO_NC_SPARSE_W2=1` vs `0`, 0-bit-diff)
// =====================================================================================================================
// `sp_mode`: 1 = 32-wide chunk skip, 2 = [NC-W7] chunk + 4-wide group skip; both must match dense bit for bit.
void test_nc_w6_sparse_w2(Gpu& g, int sp_mode) {
    Rng rng(0x53505732303236ull);

    struct Shape {
        uint32_t k_in;
        uint32_t n_inter;
        uint32_t E;
        uint32_t topk;
    };
    // Covers kLPR = 8 (256), 16 (768), 32 (2048, 4096) and all 4 32-chunk ballot masks m0..m3 (up to 128 chunks).
    const Shape shapes[] = {
        {256u, 256u, 16u, 4u},
        {768u, 2048u, 32u, 10u},
        {768u, 4096u, 16u, 8u},
    };
    const uint32_t T_cases[] = {1u, 2u, 4u, 8u, 16u, 33u};

    for (const Shape& sh : shapes) {
        const uint64_t w1_p_bytes = uint64_t(sh.E) * sh.n_inter * (sh.k_in / 2u);
        const uint64_t w1_s_bytes = uint64_t(sh.E) * sh.n_inter * (sh.k_in / 32u);
        const uint64_t w2_p_bytes = uint64_t(sh.E) * sh.k_in * (sh.n_inter / 2u);
        const uint64_t w2_s_bytes = uint64_t(sh.E) * sh.k_in * (sh.n_inter / 32u);

        std::vector<uint8_t> h_w1p(w1_p_bytes), h_w1s(w1_s_bytes), h_w2p(w2_p_bytes), h_w2s(w2_s_bytes);
        for (uint8_t& b : h_w1p) b = uint8_t(rng.next() & 0xFFu);
        for (uint8_t& b : h_w2p) b = uint8_t(rng.next() & 0xFFu);
        // Expert 0: force W1 negative on matching signs -> 100% +0.0f ReLU^2 intermediate for positive x;
        // Expert 1: sparse (~15% active rows); Expert 2+: normal random (~50% active), plus UE8M0 = 0 & 255 edge scales!
        for (size_t i = 0; i < h_w1s.size(); ++i) h_w1s[i] = uint8_t(120u + (rng.next() % 12u));
        for (size_t i = 0; i < h_w2s.size(); ++i) {
            const uint32_t r = uint32_t(rng.next() % 64u);
            h_w2s[i]         = (r == 0u) ? 0u : (r == 1u ? 255u : uint8_t(118u + (rng.next() % 14u)));
        }
        // Expert 0 all-zero W1 scale => W1 @ x == +0.0f everywhere => 100% +0.0f Stage-1 output (tests UE8M0=255 in W2!).
        const size_t e0_s1 = size_t(sh.n_inter) * (sh.k_in / 32u);
        std::fill_n(h_w1s.begin(), e0_s1, uint8_t(0u));
        // Expert 1: 85% of W1 rows zero-scaled => ~92% sparsity after ReLU^2, with chunk 0 producing -0.0f in W2!
        for (uint32_t row = 0; row < sh.n_inter; ++row) {
            if ((row / 32u) != 0u && (row % 7u) != 0u) {
                std::fill_n(h_w1s.begin() + e0_s1 + size_t(row) * (sh.k_in / 32u), sh.k_in / 32u, uint8_t(0u));
            }
        }
        // Force W2 expert 1 row 0 chunk 0 nibbles to 0x88 (-0.0f * pos = -0.0f!) followed by skipped +0.0f chunks!
        const size_t w2_row_p = sh.n_inter / 2u;
        std::fill_n(h_w2p.begin() + size_t(sh.k_in) * w2_row_p, 16u, uint8_t(0x88u));

        const DeviceView dw1p = up_u8(g, h_w1p);
        const DeviceView dw1s = up_u8(g, h_w1s);
        const DeviceView dw2p = up_u8(g, h_w2p);
        const DeviceView dw2s = up_u8(g, h_w2s);

        for (uint32_t T : T_cases) {
            const DeviceView dx = up_bf(g, randn_bf(rng, size_t(T) * sh.k_in, 1.0));
            std::vector<int32_t> h_ids(size_t(T) * sh.topk);
            std::vector<float>   h_wts(size_t(T) * sh.topk);
            for (uint32_t t = 0; t < T; ++t) {
                for (uint32_t k = 0; k < sh.topk; ++k) {
                    // Heavy collisions on experts 0, 1, 2, 3 to exercise TileM = 1..4 in small_dedup!
                    h_ids[size_t(t) * sh.topk + k] =
                        (k < 4u) ? int32_t(k % sh.E) : int32_t(rng.next() % sh.E);
                    h_wts[size_t(t) * sh.topk + k] = 0.1f * float(1u + (k % 5u));
                }
            }
            const DeviceView dids   = up_i32(g, h_ids);
            const DeviceView dwts   = up_f32(g, h_wts);
            const uint64_t   ws_b   = mxfp4_moe_workspace_bytes(T, sh.topk, sh.n_inter, sh.k_in);
            const uint64_t   out_b  = uint64_t(T) * sh.k_in * 2u;
            const DeviceView dws0   = galloc(g, ws_b);
            const DeviceView dws1   = galloc(g, ws_b);
            const DeviceView dout0  = galloc(g, out_b);
            const DeviceView dout1  = galloc(g, out_b);

            {
                const NcTSparseW2Guard g_off(0);
                ST(g.st().memset_async(dws0, 0xA5u, ws_b));
                ST(g.st().memset_async(dout0, 0x5Au, out_b));
                ST(launch_mxfp4_moe_forward(g.st(), dx, dw1p, dw1s, dw2p, dw2s, dids, dwts, dws0, dout0, T, sh.E,
                                            sh.topk, sh.k_in, sh.n_inter, 16.0f));
            }
            {
                const NcTSparseW2Guard g_on(sp_mode);
                ST(g.st().memset_async(dws1, 0x3Cu, ws_b));
                ST(g.st().memset_async(dout1, 0xC3u, out_b));
                ST(launch_mxfp4_moe_forward(g.st(), dx, dw1p, dw1s, dw2p, dw2s, dids, dwts, dws1, dout1, T, sh.E,
                                            sh.topk, sh.k_in, sh.n_inter, 16.0f));
            }
            const uint64_t part_off = uint64_t(T) * sh.topk * sh.n_inter * 4u;
            const uint64_t part_b   = uint64_t(T) * sh.topk * sh.k_in * 4u;
            const auto     p0       = dn_u8(g, dws0.slice(part_off, part_b), part_b);
            const auto     p1       = dn_u8(g, dws1.slice(part_off, part_b), part_b);
            const auto     o0       = dn_u8(g, dout0, out_b);
            const auto     o1       = dn_u8(g, dout1, out_b);
            CHECK(nc_t_bytes_diff(p0, p1) == 0u,
                  "Sparse-W2 forward stage-2 F32 partials diff (T=%u k=%u inter=%u)", T, sh.k_in, sh.n_inter);
            CHECK(nc_t_bytes_diff(o0, o1) == 0u,
                  "Sparse-W2 forward BF16 out diff (T=%u k=%u inter=%u)", T, sh.k_in, sh.n_inter);

            if (mxfp4_moe_small_dedup_supported(T, sh.E, sh.topk)) {
                const uint64_t   dd_b  = nc_mxfp4_moe_small_dedup_scratch_bytes(T, sh.topk);
                const DeviceView ddd   = galloc(g, dd_b);
                const DeviceView dws2  = galloc(g, ws_b);
                const DeviceView dout2 = galloc(g, out_b);
                const NcTSparseW2Guard g_on(sp_mode);
                ST(g.st().memset_async(dws2, 0x77u, ws_b));
                ST(g.st().memset_async(dout2, 0x88u, out_b));
                ST(launch_mxfp4_moe_small_dedup(g.st(), dx, dw1p, dw1s, dw2p, dw2s, dids, dwts, dws2, ddd, dout2, T,
                                                sh.E, sh.topk, sh.k_in, sh.n_inter, 16.0f));
                const auto p2 = dn_u8(g, dws2.slice(part_off, part_b), part_b);
                const auto o2 = dn_u8(g, dout2, out_b);
                CHECK(nc_t_bytes_diff(p0, p2) == 0u,
                      "Sparse-W2 small_dedup stage-2 F32 partials diff (T=%u k=%u inter=%u)", T, sh.k_in, sh.n_inter);
                CHECK(nc_t_bytes_diff(o0, o2) == 0u,
                      "Sparse-W2 small_dedup BF16 out diff (T=%u k=%u inter=%u)", T, sh.k_in, sh.n_inter);

                // HipGraph capture + replay with dynamically changing sparsity on T = 4.
                if (T == 4u && sh.k_in == 768u && sh.n_inter == 2048u) {
                    std::unique_ptr<HipGraphExec> exec;
                    ST(g.st().begin_capture());
                    ST(launch_mxfp4_moe_small_dedup(g.st(), dx, dw1p, dw1s, dw2p, dw2s, dids, dwts, dws2, ddd, dout2,
                                                    T, sh.E, sh.topk, sh.k_in, sh.n_inter, 16.0f));
                    ST(g.st().end_capture(&exec));
                    CHECK(exec && exec->valid(), "Sparse-W2 small_dedup HipGraph capture valid");
                    if (exec && exec->valid()) {
                        const auto x_new = randn_bf(rng, size_t(T) * sh.k_in, 1.5);
                        ST(g.st().upload_sync(x_new.data(), dx, x_new.size() * 2u));
                        ST(g.st().launch_graph(*exec));
                        const NcTSparseW2Guard g_off2(0);
                        ST(launch_mxfp4_moe_forward(g.st(), dx, dw1p, dw1s, dw2p, dw2s, dids, dwts, dws0, dout0, T,
                                                    sh.E, sh.topk, sh.k_in, sh.n_inter, 16.0f));
                        CHECK(nc_t_bytes_diff(dn_u8(g, dout0, out_b), dn_u8(g, dout2, out_b)) == 0u,
                              "Sparse-W2 HipGraph replay 0-bit parity vs eager dense");
                    }
                }
            }
        }
    }
}

// =====================================================================================================================
// Part B: Speculative Prefix Early-Rejection `lm_head` (kernel + TP=2 P2P + HipGraph + end-to-end NemoChonkGraph)
// =====================================================================================================================
void test_nc_w6_early_reject_kernels(Gpu& g0, Gpu* g1) {
    Rng rng(0x45524C4D32303236ull);

    // 1. Single-rank kernel parity across BF16 & FP8 lm_head, K in {256 (L=8), 768 (L=16), 3072 (L=32)}, GEMV W4=0/1.
    const uint32_t Ks[] = {256u, 768u, 3072u};
    for (uint32_t K : Ks) {
        for (bool fp8 : {false, true}) {
            const uint32_t V  = 1024u;
            const uint32_t R  = 4u;
            const auto     wb = randn_bf(rng, size_t(V) * K, 0.08);
            const DeviceView dw_bf = up_bf(g0, wb);
            DeviceView       dw    = dw_bf;
            DeviceView       dsc{};
            if (fp8) {
                dw  = galloc(g0, uint64_t(V) * K);
                dsc = galloc(g0, uint64_t(V) * 4u);
                ST(launch_nc_fp8_quantize_rows(g0.st(), dw_bf, dw, dsc, V, K));
            }
            const DeviceView dx      = up_bf(g0, randn_bf(rng, size_t(R) * K, 1.0));
            const DeviceView dlg_ref = galloc(g0, uint64_t(R) * V * 4u);
            const DeviceView did_ref = galloc(g0, uint64_t(R) * 4u);
            const DeviceView dvl_ref = galloc(g0, uint64_t(R) * 4u);

            NcGemvSeg seg{};
            seg.w       = dw;
            seg.scale   = dsc;
            seg.out     = dlg_ref;
            seg.n       = V;
            seg.fp8     = fp8;
            seg.out_f32 = true;
            ST(launch_nc_gemv(g0.st(), dx, R, K, &seg, 1u));
            ST(launch_nc_argmax_f32(g0.st(), dlg_ref, R, V, V, did_ref, dvl_ref));
            const auto ref_ids  = dn_i32(g0, did_ref, R);
            const auto ref_lg   = dn_f32(g0, dlg_ref, size_t(R) * V);

            // Pick a sub-optimal token per row (guaranteed != ref_ids[m]).
            std::array<int32_t, 3> loser{};
            for (uint32_t m = 0; m < 3u; ++m) {
                loser[m] = (ref_ids[m] + 17) % int32_t(V);
                if (ref_lg[size_t(m) * V + uint32_t(loser[m])] == ref_lg[size_t(m) * V + uint32_t(ref_ids[m])] &&
                    loser[m] < ref_ids[m]) {
                    loser[m] = ref_ids[m] + 1;
                }
            }

            // [NC-W7] One active row: the M = 1 branch of the M = 2 / 4 kernels is bit-identical and leaves rows >= 1 alone.
            {
                const NcTGemvW4Guard gw4(1);
                const DeviceView     done = up_i32(g0, std::vector<int32_t>{1});
                for (uint32_t M : {2u, 3u, 4u}) {
                    for (int rw : {1, 2, 4}) {
                        nc_set_gemv_w4_rw_override_for_test(rw);
                        const uint64_t   row_b = uint64_t(V) * 4u;
                        const DeviceView dlg   = galloc(g0, M * row_b);
                        ST(g0.st().memset_async(dlg, 0x5Au, M * row_b));
                        NcGemvSeg s1 = seg;
                        s1.out       = dlg;
                        ST(launch_nc_gemv(g0.st(), dx, M, K, &s1, 1u, done));
                        CHECK(nc_t_bytes_diff(dn_u8(g0, dlg_ref, row_b), dn_u8(g0, dlg, row_b)) == 0u,
                              "GEMV act_m=1 row 0 K=%u fp8=%d M=%u rw=%d", K, int(fp8), M, rw);
                        const auto rest = dn_u8(g0, dlg.slice(row_b, (M - 1u) * row_b), (M - 1u) * row_b);
                        CHECK(std::all_of(rest.begin(), rest.end(), [](uint8_t b) { return b == 0x5Au; }),
                              "GEMV act_m=1 wrote a skipped row K=%u fp8=%d M=%u rw=%d", K, int(fp8), M, rw);
                    }
                }
                nc_set_gemv_w4_rw_override_for_test(-1);
            }

            // Scenarios: 0 = all-accept, 1 = reject at 0 (winner in seeds), 2 = reject at 1, 3 = reject at 2,
            //            4 = reject at 1 by non-seed (conservative active_rows >= 2, greedy output still 0-bit exact!).
            for (int scen = 0; scen < 5; ++scen) {
                std::array<int32_t, 3> drafts = {ref_ids[0], ref_ids[1], ref_ids[2]};
                if (scen == 1) drafts[0] = loser[0];
                if (scen == 2 || scen == 4) drafts[1] = loser[1];
                if (scen == 3) drafts[2] = loser[2];

                std::vector<int32_t> seeds(kNcEarlyRejectMaxSeeds, -1);
                if (scen == 4) {
                    // Populate seeds WITHOUT ref_ids[1] (may still conservatively keep active_rows > 2).
                    uint32_t si = 0;
                    for (uint32_t v = 0; v < V && si < kNcEarlyRejectMaxSeeds; ++v) {
                        if (int32_t(v) == ref_ids[1]) continue;
                        seeds[si++] = int32_t(v);
                    }
                } else {
                    std::array<int32_t, 4> vtoks = {0, drafts[0], drafts[1], drafts[2]};
                    std::array<int32_t, 3> rec   = {ref_ids[0], ref_ids[1], ref_ids[2]};
                    (void)nc_populate_early_reject_seeds(vtoks, rec, V, seeds);
                }

                const DeviceView ddrafts = up_i32(g0, std::vector<int32_t>(drafts.begin(), drafts.end()));
                const DeviceView dseeds  = up_i32(g0, seeds);
                const DeviceView dsumm   = galloc(g0, kNcEarlyRejectSummaryBytes);
                const DeviceView dact    = galloc(g0, 16u);
                ST(launch_nc_lmhead_early_reject_seed(g0.st(), dx, R, K, dw, dsc, 0u, V, ddrafts, dseeds,
                                                      kNcEarlyRejectMaxSeeds, dsumm, dact));
                const auto act_vec = dn_i32(g0, dact, 1u);
                const uint32_t act = uint32_t(act_vec[0]);
                const uint32_t expected_exact =
                    (scen == 0) ? 4u : (scen == 1 ? 1u : (scen == 2 ? 2u : 3u));
                if (scen != 4) {
                    CHECK(act == expected_exact, "Early-Reject TP=1 K=%u fp8=%d scen=%d: act=%u != %u", K, int(fp8),
                          scen, act, expected_exact);
                } else {
                    CHECK(act >= 2u && act <= 4u, "Early-Reject TP=1 K=%u non-seed conservative act=%u", K, act);
                }

                for (int w4_mode : {0, 1}) {
                    const NcTGemvW4Guard gw4(w4_mode);
                    const DeviceView     dlg = galloc(g0, uint64_t(R) * V * 4u);
                    const DeviceView     did = galloc(g0, uint64_t(R) * 4u);
                    const DeviceView     dvl = galloc(g0, uint64_t(R) * 4u);
                    // Poison logits with finite junk so any unskipped dead row read by argmax would corrupt ids!
                    std::vector<float> poison(size_t(R) * V, 12345.0f);
                    ST(g0.st().upload_sync(poison.data(), dlg, poison.size() * 4u));
                    NcGemvSeg s2 = seg;
                    s2.out       = dlg;
                    ST(launch_nc_gemv(g0.st(), dx, R, K, &s2, 1u, dact));
                    ST(launch_nc_argmax_f32(g0.st(), dlg, R, V, V, did, dvl, dact));
                    const auto got_ids = dn_i32(g0, did, R);

                    uint32_t a_ref = 1u, a_got = 1u;
                    while (a_ref < R && drafts[a_ref - 1u] == ref_ids[a_ref - 1u]) ++a_ref;
                    while (a_got < R && drafts[a_got - 1u] == got_ids[a_got - 1u]) ++a_got;
                    CHECK(a_got == a_ref, "Early-Reject greedy accept count K=%u fp8=%d w4=%d scen=%d: %u != %u", K,
                          int(fp8), w4_mode, scen, a_got, a_ref);
                    for (uint32_t j = 0; j < a_ref; ++j) {
                        CHECK(got_ids[j] == ref_ids[j],
                              "Early-Reject greedy token[%u] K=%u fp8=%d w4=%d scen=%d: %d != %d", j, K, int(fp8),
                              w4_mode, scen, got_ids[j], ref_ids[j]);
                    }
                    // Verify active logits rows [0, act) are 0-bit identical to unclamped launch_nc_gemv!
                    const uint64_t act_bytes = uint64_t(act) * V * 4u;
                    CHECK(nc_t_bytes_diff(dn_u8(g0, dlg_ref, act_bytes), dn_u8(g0, dlg, act_bytes)) == 0u,
                          "Early-Reject active logits 0-bit parity K=%u fp8=%d w4=%d", K, int(fp8), w4_mode);
                }
            }
        }
    }

    // 2. P2P Early-Reject summary exchange (`launch_nc_p2p_early_reject_2rank`): TP = 2 when 2 GPUs exist, else
    //    single-GPU loopback, interleaved with main-channel AllReduces to verify parity/epoch lockstep!
    NcTPair P;
    if (nc_t_make_pair(g0, g1, 64ull << 10, 4u, P)) {
        auto pack_row = [](uint32_t bi, float bv, uint32_t di, float dv, uint32_t out[4]) {
            out[0] = bi;
            std::memcpy(&out[1], &bv, 4u);
            out[2] = di;
            std::memcpy(&out[3], &dv, 4u);
        };
        if (P.ranks == 2u) {
            // Cross-shard test: rank 0 owns [0, 128), rank 1 owns [128, 256).
            // m = 0: draft 200 on rank 1 (val 5.0), best seed on rank 0 is 10 (val 4.5), on rank 1 is 200 (val 5.0) -> ACCEPT!
            // m = 1: draft 180 on rank 1 (val 3.0), seed 12 on rank 0 ties with val 3.0 (12 < 180) -> REJECT at m = 1 => active = 2!
            // m = 2: draft 5 on rank 0 (val 1.0), seed 190 on rank 1 has val 9.0 -> (after m = 1).
            uint32_t h0[16]{}, h1[16]{};
            const float ninf = -std::numeric_limits<float>::infinity();
            pack_row(10u, 4.5f, 0xFFFFFFFFu, ninf, h0 + 0);
            pack_row(200u, 5.0f, 200u, 5.0f, h1 + 0);
            pack_row(12u, 3.0f, 0xFFFFFFFFu, ninf, h0 + 4);
            pack_row(180u, 3.0f, 180u, 3.0f, h1 + 4);
            pack_row(5u, 1.0f, 5u, 1.0f, h0 + 8);
            pack_row(190u, 9.0f, 0xFFFFFFFFu, ninf, h1 + 8);
            pack_row(0xFFFFFFFFu, ninf, 0xFFFFFFFFu, ninf, h0 + 12);
            pack_row(0xFFFFFFFFu, ninf, 0xFFFFFFFFu, ninf, h1 + 12);

            std::array<DeviceView, 2> ds{}, da{};
            for (uint32_t r = 0; r < 2u; ++r) {
                const NcTOn on(P, r);
                ds[r] = galloc(*P.g[r], 64u);
                da[r] = galloc(*P.g[r], 16u);
                ST(P.s(r).upload_sync(r == 0u ? h0 : h1, ds[r], 64u));
            }
            nc_t_main_allreduce(P, rng, 256u);
            for (uint32_t r = 0; r < 2u; ++r) {
                const NcTOn on(P, r);
                ST(launch_nc_p2p_early_reject_2rank(P.s(r), P.st[r], ds[r], da[r], 4u));
            }
            nc_t_main_allreduce(P, rng, 256u);
            nc_t_sync_check_err(P, "p2p_early_reject_tp2");
            for (uint32_t r = 0; r < 2u; ++r) {
                const NcTOn on(P, r);
                const auto  got = dn_i32(*P.g[r], da[r], 1u);
                CHECK(got[0] == 2, "TP=2 P2P Early-Reject cross-shard tie-break rank %u: got %d != 2", r, got[0]);
            }
        } else {
            // Single-GPU loopback: peer summary == local summary -> m=0 accepts, m=1 rejects -> active = 2.
            uint32_t    h0[16]{};
            const float ninf = -std::numeric_limits<float>::infinity();
            pack_row(10u, 5.0f, 10u, 5.0f, h0 + 0);
            pack_row(3u, 4.0f, 9u, 4.0f, h0 + 4);   // exact tie: seed 3 < draft 9 -> reject at m=1!
            pack_row(1u, 1.0f, 1u, 1.0f, h0 + 8);
            pack_row(0xFFFFFFFFu, ninf, 0xFFFFFFFFu, ninf, h0 + 12);
            const DeviceView ds = galloc(g0, 64u);
            const DeviceView da = galloc(g0, 16u);
            ST(g0.st().upload_sync(h0, ds, 64u));
            nc_t_main_allreduce(P, rng, 256u);
            ST(launch_nc_p2p_early_reject_2rank(P.s(0), P.st[0], ds, da, 4u));
            nc_t_main_allreduce(P, rng, 256u);
            nc_t_sync_check_err(P, "p2p_early_reject_loopback");
            const auto got = dn_i32(g0, da, 1u);
            CHECK(got[0] == 2, "Loopback P2P Early-Reject tie-break: got %d != 2", got[0]);
        }
    }

    // 3. End-to-end NemoChonkGraph (TP = 1 and TP = 2, HipGraphs ON) greedy MTP verify parity with Early-Reject ON vs OFF!
    const NemoChonkDims D0 = tiny_dims();
    HostModel           M  = make_tiny(D0, 131);
    add_tiny_mtp(M, D0, 137);
    std::vector<int32_t> prompt(18);
    for (int32_t& t : prompt) t = int32_t(3u + rng.next() % (D0.vocab_size - 3u));

    auto run_e2e = [&](std::vector<Gpu*> gpus) {
        const uint32_t                  tp = uint32_t(gpus.size());
        std::vector<NemoChonkRankViews> views(tp);
        std::vector<HipDevice*>         devs;
        for (uint32_t r = 0; r < tp; ++r) {
            devs.push_back(gpus[r]->dev.get());
            ST(bind_uploaded(*gpus[r], tp == 1u ? M : shard(M, D0, r), D0, tp, false, &views[r]));
        }
        NemoChonkGraphOptions o;
        o.tp = tp, o.max_slots = 2, o.max_model_len = 64, o.max_tokens = 32, o.logits_rows = 16, o.page_tokens = 16;
        o.num_kv_pages = 12, o.p2p_blocks = 4, o.p2p_spin_limit = tp == 2u ? (1ull << 28) : 0u;
        o.indexer_scores_bytes = uint64_t(8u) * o.max_model_len * 4u;
        o.moe_workspace_bytes  = mxfp4_moe_workspace_bytes(16u, D0.moe_topk, D0.expert_hidden_dim);
        o.mtp_depth            = 3;
        o.use_hip_graphs       = true;
        o.graph_warmup_steps   = 1;
        std::unique_ptr<NemoChonkGraph> graph;
        ST(NemoChonkGraph::create(o, D0, std::span<HipDevice* const>(devs.data(), devs.size()), std::move(views), {},
                                  &graph));
        if (!graph || !graph->mtp_enabled()) return;

        NemoChonkStatePool& pool = graph->state_pool();
        const uint32_t      N    = 14u;

        // Plain R = 1 greedy reference (Early-Reject N/A on R=1).
        std::vector<int32_t> ref;
        {
            uint32_t s = 0;
            ST(pool.acquire_any_slot(&s));
            NcSeqInput q{s, prompt, true, false, false};
            NcForwardRequest req{std::span<const NcSeqInput>(&q, 1u), true};
            NcForwardResult  res;
            std::vector<int32_t> g(1, 0);
            ST(graph->forward(req, &res));
            ST(graph->greedy(g));
            ref.push_back(g[0]);
            while (ref.size() < N) {
                q.tokens = std::span<const int32_t>(&ref.back(), 1u);
                ST(graph->forward(req, &res));
                ST(graph->greedy(g));
                ref.push_back(g[0]);
            }
            pool.free_slot(s);
        }

        // Run mixed oracle / reject-at-0 / reject-at-1 / reject-at-2 verify steps under Early-Reject OFF vs ON.
        for (int er_mode : {0, 1}) {
            const NcTEarlyRejectGuard ger(er_mode);
            const uint64_t            er_before = graph->metrics().early_reject_steps;
            uint32_t                  s         = 0;
            ST(pool.acquire_any_slot(&s));
            std::vector<int32_t> out;
            {
                NcSeqInput       q{s, prompt, true, false, false};
                NcForwardRequest req{std::span<const NcSeqInput>(&q, 1u), true};
                NcForwardResult  res;
                std::vector<int32_t> g(1, 0);
                ST(graph->forward(req, &res));
                ST(graph->greedy(g));
                out.push_back(g[0]);
            }
            uint32_t step_no = 0;
            while (out.size() < N) {
                const uint32_t         base = pool.seq_len(s);
                std::array<int32_t, 4> vin{};
                vin[0] = out.back();
                for (uint32_t k = 1; k <= 3u; ++k) {
                    const size_t ix = out.size() - 1u + k;
                    vin[k]          = ix < ref.size() ? ref[ix] : 0;
                }
                // Cycle corruption at depth 0, depth 1, depth 2, and all-accept so HipGraph replays see every case!
                const uint32_t pat = step_no++ % 4u;
                if (pat < 3u) vin[1u + pat] = (vin[1u + pat] + 7) % int32_t(D0.vocab_size);

                NcSeqInput       q{s, std::span<const int32_t>(vin.data(), 4u), true, true, true};
                NcForwardRequest req{std::span<const NcSeqInput>(&q, 1u), true};
                NcForwardResult  res;
                std::vector<int32_t> g(4u, 0);
                ST(graph->forward(req, &res));
                ST(graph->greedy(g));
                uint32_t a = 1u;
                while (a < 4u && vin[a] == g[a - 1u]) ++a;
                ST(graph->accept(s, base + a, a));
                for (uint32_t j = 0; j < a && out.size() < N; ++j) out.push_back(g[j]);

                // Also verify on-demand ensure_host_logits() / logits_row() works cleanly after Early-Reject!
                if (step_no == 2u) {
                    std::vector<float> full_row(D0.vocab_size, 0.0f);
                    ST(graph->logits_row(a - 1u, full_row));
                    const int32_t host_best =
                        int32_t(std::max_element(full_row.begin(), full_row.end()) - full_row.begin());
                    CHECK(host_best == g[a - 1u], "Early-Reject tp=%u on-demand logits_row argmax %d != %d", tp,
                          host_best, g[a - 1u]);
                }
            }
            out.resize(N);
            CHECK(out == ref, "Early-Reject tp=%u mode=%d: verify sequence differs from R=1 greedy reference", tp,
                  er_mode);
            if (er_mode == 1) {
                CHECK(graph->metrics().early_reject_steps > er_before,
                      "Early-Reject tp=%u mode=1: early_reject_steps did not advance", tp);
            }
            pool.free_slot(s);
        }
    };

    run_e2e({&g0});
    g0.keep.clear();
    if (g1 != nullptr && D0.validate(2).ok()) {
        run_e2e({&g0, g1});
        g0.keep.clear();
        g1->keep.clear();
    }
}

// =====================================================================================================================
// Part C: Short-Chat Unpinned Prefix Snapshot Guard (`min_unpinned_tokens` GPU capture test)
// =====================================================================================================================
void test_nc_w6_short_chat_guard(Gpu& g0) {
    const NemoChonkDims D0 = tiny_dims();
    HostModel           M  = make_tiny(D0, 149);
    NemoChonkRankViews  rv;
    ST(bind_uploaded(g0, M, D0, 1u, false, &rv));
    std::vector<NemoChonkRankViews> views;
    views.push_back(std::move(rv));
    HipDevice* dev_ptr = g0.dev.get();

    NemoChonkGraphOptions o;
    o.tp = 1, o.max_slots = 2, o.max_model_len = 128, o.max_tokens = 64, o.logits_rows = 8, o.page_tokens = 16;
    o.num_kv_pages = 16;
    o.indexer_scores_bytes = uint64_t(8u) * o.max_model_len * 4u;
    o.moe_workspace_bytes  = mxfp4_moe_workspace_bytes(16u, D0.moe_topk, D0.expert_hidden_dim);
    std::unique_ptr<NemoChonkGraph> graph;
    ST(NemoChonkGraph::create(o, D0, std::span<HipDevice* const>(&dev_ptr, 1u), std::move(views), {}, &graph));
    if (!graph) return;

    NcPrefixCacheConfig pc_cfg;
    pc_cfg.ram_max_bytes       = 16ull << 20;
    pc_cfg.stage_bytes         = 1ull << 20;
    pc_cfg.tp                  = 1u;
    pc_cfg.min_unpinned_tokens = 32u;
    pc_cfg.build_fp[0]         = 0x77u;
    std::unique_ptr<NemoChonkPrefixCache> pc;
    ST(NemoChonkPrefixCache::create(pc_cfg, std::span<HipDevice* const>(&dev_ptr, 1u), &pc));
    if (!pc) return;

    NemoChonkStatePool&  pool = graph->state_pool();
    uint32_t             slot = 0;
    ST(pool.acquire_any_slot(&slot));
    std::vector<int32_t> toks(40);
    for (uint32_t i = 0; i < 40u; ++i) toks[i] = int32_t(3u + (i % (D0.vocab_size - 3u)));

    // 1. Prefill 16 tokens (< min_unpinned_tokens = 32): unpinned capture MUST skip with 0 RAM bytes; pinned MUST save!
    {
        NcSeqInput       q{slot, std::span<const int32_t>(toks.data(), 16u), true, false, false};
        NcForwardRequest req{std::span<const NcSeqInput>(&q, 1u), true};
        NcForwardResult  res;
        ST(graph->forward(req, &res));
        const std::span<const int32_t> p16(toks.data(), 16u);
        ST(pc->capture(slot, p16, pool, 0u, /*pinned=*/false));
        CHECK(!pc->contains(p16) && pc->stats().short_skips == 1u && pc->stats().ram_bytes == 0u,
              "short_chat_guard: unpinned 16-token capture should be skipped");
        ST(pc->capture(slot, p16, pool, 0u, /*pinned=*/true));
        CHECK(pc->contains(p16) && pc->is_pinned(p16) && pc->stats().short_skips == 1u && pc->stats().ram_bytes > 0u,
              "short_chat_guard: pinned 16-token system checkpoint MUST be captured");
    }
    // 2. Extend by 16 more tokens to 32 (>= min_unpinned_tokens = 32): unpinned capture MUST store!
    {
        NcSeqInput       q{slot, std::span<const int32_t>(toks.data() + 16, 16u), true, false, false};
        NcForwardRequest req{std::span<const NcSeqInput>(&q, 1u), true};
        NcForwardResult  res;
        ST(graph->forward(req, &res));
        const std::span<const int32_t> p32(toks.data(), 32u);
        ST(pc->capture(slot, p32, pool, 0u, /*pinned=*/false));
        CHECK(pc->contains(p32) && !pc->is_pinned(p32) && pc->stats().short_skips == 1u,
              "short_chat_guard: unpinned 32-token capture at threshold MUST succeed");
    }
    pool.free_slot(slot);
}

void test_nc_w6_research(Gpu& g0, Gpu* g1) {
    for (int sp_mode : {1, 2}) test_nc_w6_sparse_w2(g0, sp_mode);
    g0.keep.clear();
    test_nc_w6_early_reject_kernels(g0, g1);
    g0.keep.clear();
    if (g1 != nullptr) g1->keep.clear();
    test_nc_w6_short_chat_guard(g0);
    g0.keep.clear();
}

} // namespace
