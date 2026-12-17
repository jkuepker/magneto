// models/qwen4/tests/test_p25_w1_tree.inc -- [P25-W1] Multi-branch speculative tree verify (`dflash-tree`, c = 1, T = 0).
//
// NOT a standalone TU. Included INSIDE the anonymous namespace of `test_qwen4_kernels_gpu.cpp`, AFTER the harness helpers
// (gpu, sync, dalloc, dup, dl, f2b, b2f, Rng, rand_bf16, uni_bf16, make_batch, make_kv, KvDev, CHECK, CHECK_OK, check_bits)
// and after `test_p24_w4_fitq.inc`.
//
// Coverage:
//   (1) host tree builder `qwen4_dflash_build_tree_p25` + walk / truncate / descriptor helpers (pure C++): the tree is a
//       strict superset of the candidate_selector greedy chain, no duplicate siblings, topological (0 <= parent[i] < i),
//       depth / mask consistent, every alternative a top-16 candidate of its parent's row, greedy walk win[j] >= j and
//       accepted_tree >= accepted_linear, q4_tree_fill_desc layout;
//   (2) GDN tree conv + recurrent step (`launch_gdn_tree_mt_step_p25`, plain a / b and the fused P18 a / b form when supported)
//       bit-exact vs sequential T = 1 decode of every node's root path (launch_gdn_fused_mt_step AND launch_gdn_fused_t1_step):
//       output row, conv record and FP32 state record, over random 16-node trees, TP = 1 and TP = 2 head counts;
//   (3) GQA + QSA tree step (`launch_gqa_tree_q_gate_rope_p25` + `launch_qsa_tree_index_select_p25` +
//       `launch_gqa_tree_attn_gate_p25`) bit-exact vs sequential T = 1 decode of every node's path (q, gate, K / V rows,
//       remapped selection, attention output) at a dense (pos0 = 62) and a sparse (pos0 = 2101 > 2051, QSA top-k with a group
//       completing inside the window from committed-ring + tree rows) context, both QSA score modes; then
//       `launch_gqa_compact_tree_kv_p25` on a branch winner and on the chain winner: KV rows [pos0, pos0 + L), the pending
//       ring and the compressed groups bit-identical to L sequential T = 1 steps along the winning path.
//
// INTEGRATION (coordinator, in `test_qwen4_kernels_gpu.cpp`):
//   1. `#include "test_p25_w1_tree.inc"` after `#include "test_p24_w4_fitq.inc"`.
//   2. `run_p25_w1_tree_tests();` at the end of `main()` (after `run_p24_w4_fitq_tests();`).
// Every helper lives in `p25_w1_tree_test`; the only override touched (qsa_set_7b_opt_override_for_test) is restored to -1.

} // namespace
#include "../kernels/qwen4_gdn.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace magneto::qwen4 {
void qsa_set_7b_opt_override_for_test(int mode);  // qwen4_gqa_qsa.hip (duplicate declaration, identical)
} // namespace magneto::qwen4

namespace {
namespace p25_w1_tree_test {

// ---------------------------------------------------------------------------------------------------------------------
// Small helpers
// ---------------------------------------------------------------------------------------------------------------------
template <class T>
bool same(const std::vector<T>& a, const std::vector<T>& b) {
    return a.size() == b.size() && (a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(T)) == 0);
}

// Random topological tree of n nodes (parent[0] = -1). `chain_bias` in [0, 1]: probability that node i extends node i - 1.
std::vector<int32_t> random_parents(Rng& r, uint32_t n, double chain_bias) {
    std::vector<int32_t> p(n, -1);
    for (uint32_t i = 1; i < n; ++i) p[i] = (r.uni() < chain_bias) ? int32_t(i - 1u) : int32_t(r.below(i));
    return p;
}

// Root -> node path (node indices) of `parent`.
std::vector<uint32_t> path_of(const std::vector<int32_t>& parent, uint32_t node) {
    std::vector<uint32_t> p;
    for (int32_t c = int32_t(node); c >= 0; c = parent[uint32_t(c)]) p.push_back(uint32_t(c));
    std::reverse(p.begin(), p.end());
    return p;
}

Qwen4TreeSpec spec_of(const std::vector<int32_t>& parent) {
    Qwen4TreeSpec s;
    s.num_nodes = uint32_t(parent.size());
    for (uint32_t i = 0; i < s.num_nodes; ++i) s.parent[i] = parent[i];
    (void)qwen4_tree_finalize(&s);
    return s;
}

// ---------------------------------------------------------------------------------------------------------------------
// (1) Host tree builder / walk / descriptor invariants
// ---------------------------------------------------------------------------------------------------------------------
void test_builder() {
    std::printf("[p25-w1] tree builder / walk / descriptor invariants (host)\n");
    Rng            rng(2501);
    const uint32_t vocab   = 5000u;
    uint32_t       n_trees = 0u, n_alts = 0u, n_branch_wins = 0u;
    bool           ok_valid = true, ok_chain = true, ok_sib = true, ok_alt = true, ok_walk = true, ok_desc = true;
    bool           ok_trunc = true, ok_cap = true;
    for (uint32_t it = 0; it < 600u; ++it) {
        const uint32_t n_chain = 1u + rng.below(15u);                 // 1 .. 15 chain drafts
        const uint32_t m_tree  = 8u + rng.below(9u);                  // 8 .. 16 nodes
        const uint32_t rows    = rng.below(n_chain + 2u);             // 0 .. n_chain + 1 table rows
        const float    softcap = (it % 3u == 0u) ? 30.0f : 0.0f;
        std::vector<int32_t> chain(n_chain);
        for (auto& c : chain) c = int32_t(rng.below(vocab));
        std::vector<int32_t> ids(size_t(kMaxDraftTokens) * kQ4DfTreeTopK, 0);
        std::vector<float>   lg(size_t(kMaxDraftTokens) * kQ4DfTreeTopK, 0.0f);
        for (uint32_t r = 0; r < rows; ++r) {
            for (uint32_t j = 0; j < kQ4DfTreeTopK; ++j) {
                const size_t k = size_t(r) * kQ4DfTreeTopK + j;
                // small id range => frequent duplicate ids inside a row; sometimes the chain token, invalid ids, NaN logits
                const uint32_t pick = rng.below(20u);
                ids[k] = pick == 0u ? (r < n_chain ? chain[r] : 7)
                         : pick == 1u ? -3
                         : pick == 2u ? int32_t(vocab + 11u)
                                      : int32_t(rng.below(40u));
                lg[k] = (pick == 3u) ? std::nanf("") : float(8.0 - 0.5 * double(j) + rng.sym(0.25));
            }
        }
        Qwen4DfTreeBuild tb;
        if (!qwen4_dflash_build_tree_p25(7, chain.data(), n_chain, ids.data(), lg.data(), rows, m_tree, softcap, vocab, &tb)) {
            ok_valid = false;
            continue;
        }
        ++n_trees;
        const Qwen4TreeSpec& t = tb.spec;
        ok_valid = ok_valid && qwen4_tree_valid(t);
        ok_cap   = ok_cap && t.num_nodes <= m_tree && tb.chain_len == std::min(n_chain, m_tree - 1u) &&
                 t.num_nodes == 1u + tb.chain_len + tb.alts && tb.tok[0] == 7;
        // strict superset of the greedy chain: nodes 1 .. chain_len are the chain, each child of the previous node
        for (uint32_t i = 1; i <= tb.chain_len; ++i) ok_chain = ok_chain && t.parent[i] == int32_t(i - 1u) && tb.tok[i] == chain[i - 1u];
        // alternatives: children of chain nodes, valid top-16 ids of the parent's row, never the chain child
        for (uint32_t i = 1u + tb.chain_len; i < t.num_nodes; ++i) {
            const int32_t p = t.parent[i];
            bool          in_row = false;
            if (p >= 0 && uint32_t(p) <= tb.chain_len && uint32_t(p) < rows) {
                for (uint32_t j = 0; j < kQ4DfTreeTopK; ++j) in_row = in_row || ids[size_t(p) * kQ4DfTreeTopK + j] == tb.tok[i];
            }
            ok_alt = ok_alt && in_row && tb.tok[i] >= 0 && uint32_t(tb.tok[i]) < vocab &&
                     !(uint32_t(p) < tb.chain_len && tb.tok[i] == chain[uint32_t(p)]);
        }
        n_alts += tb.alts;
        // no duplicate siblings anywhere
        for (uint32_t a = 1; a < t.num_nodes; ++a) {
            for (uint32_t b = a + 1u; b < t.num_nodes; ++b) {
                if (t.parent[a] == t.parent[b] && tb.tok[a] == tb.tok[b]) ok_sib = false;
            }
        }
        // greedy walk vs linear acceptance on random targets (biased to accept)
        for (uint32_t w = 0; w < 4u; ++w) {
            std::array<int32_t, kQ4TreeMaxNodes> target{};
            for (uint32_t i = 0; i < t.num_nodes; ++i) {
                std::vector<uint32_t> kids;
                for (uint32_t c = i + 1u; c < t.num_nodes; ++c) {
                    if (t.parent[c] == int32_t(i)) kids.push_back(c);
                }
                target[i] = (!kids.empty() && rng.uni() < 0.8) ? tb.tok[kids[rng.below(uint32_t(kids.size()))]]
                                                                : int32_t(vocab + 100u + i);
            }
            const Qwen4TreeWalk tw = qwen4_tree_greedy_walk(t, tb.tok.data(), target.data());
            uint32_t a_lin = 0u;
            while (a_lin < tb.chain_len && target[a_lin] == tb.tok[a_lin + 1u]) ++a_lin;
            ok_walk = ok_walk && tw.len >= 1u && tw.win[0] == 0u && tw.len - 1u >= a_lin;
            for (uint32_t j = 1; j < tw.len; ++j) {
                ok_walk = ok_walk && tw.win[j] >= j && tw.win[j] > tw.win[j - 1u] &&
                          t.parent[tw.win[j]] == int32_t(tw.win[j - 1u]) && tb.tok[tw.win[j]] == target[tw.win[j - 1u]];
            }
            ok_walk = ok_walk && tw.bonus == target[tw.win[tw.len - 1u]];
            // accepted exactly the linear prefix => contiguous (no compaction); the converse need not hold (the first
            // alternative may be the child of the last chain node at index chain_len + 1).
            ok_walk = ok_walk && (tw.len - 1u != a_lin || qwen4_tree_win_contiguous(tw.win.data(), tw.len));
            if (!qwen4_tree_win_contiguous(tw.win.data(), tw.len)) ++n_branch_wins;
        }
        // truncation keeps a valid tree; a node prefix up to the chain is the chain
        const Qwen4TreeSpec tr = qwen4_tree_truncate(t, 1u + tb.chain_len);
        ok_trunc = ok_trunc && qwen4_tree_valid(tr) && qwen4_tree_is_chain(tr);
        // device descriptor
        std::array<int32_t, kQ4TreeDescInts> d{};
        const uint32_t                        pos0 = 1000u + rng.below(3000u);
        if (!q4_tree_fill_desc(d.data(), pos0, t.num_nodes, t.parent.data())) {
            ok_desc = false;
        } else {
            ok_desc = ok_desc && d[kQ4TreeOffActive] == 1 && d[kQ4TreeOffPos0] == int32_t(pos0) &&
                      d[kQ4TreeOffNodes] == int32_t(t.num_nodes);
            for (uint32_t i = 0; i < t.num_nodes; ++i) {
                ok_desc = ok_desc && d[kQ4TreeOffParent + i] == t.parent[i] && d[kQ4TreeOffDepth + i] == int32_t(t.depth[i]) &&
                          uint32_t(d[kQ4TreeOffMask + i]) == t.mask[i] && d[kQ4TreeOffKvPos + i] == int32_t(pos0 + i) &&
                          d[kQ4TreeOffAttnPos + i] == kQ4TreeAttnPosList;
                std::array<uint32_t, kQ4TreeMaxNodes> pth{};
                const uint32_t                        np = qwen4_tree_path(t, i, pth.data());
                ok_desc = ok_desc && np == t.depth[i] + 1u && pth[np - 1u] == i;
                for (uint32_t k = 0; k < kQ4TreeMaxNodes; ++k) {
                    const int32_t want = k < np ? int32_t(pos0 + pth[k]) : -1;
                    ok_desc            = ok_desc && d[kQ4TreeOffPath + i * kQ4TreeMaxNodes + k] == want;
                }
            }
        }
    }
    // invalid inputs
    {
        Qwen4DfTreeBuild tb;
        const int32_t    c[2] = {1, 2};
        ok_valid = ok_valid && !qwen4_dflash_build_tree_p25(0, c, 2u, nullptr, nullptr, 0u, 0u, 0.0f, 10u, &tb) &&
                   !qwen4_dflash_build_tree_p25(0, c, 2u, nullptr, nullptr, 0u, 17u, 0.0f, 10u, &tb) &&
                   !qwen4_dflash_build_tree_p25(0, nullptr, 2u, nullptr, nullptr, 0u, 8u, 0.0f, 10u, &tb);
        // no table => the plain chain
        ok_valid = ok_valid && qwen4_dflash_build_tree_p25(0, c, 2u, nullptr, nullptr, 0u, 16u, 0.0f, 10u, &tb) &&
                   tb.alts == 0u && tb.spec.num_nodes == 3u && qwen4_tree_is_chain(tb.spec);
        std::array<int32_t, kQ4TreeDescInts> d{};
        const int32_t                        bad_par[3] = {-1, 2, 0};
        ok_desc = ok_desc && !q4_tree_fill_desc(d.data(), 5u, 3u, bad_par) && d[kQ4TreeOffActive] == 0;
    }
    CHECK(n_trees == 600u);
    CHECK(ok_valid);
    CHECK(ok_cap);
    CHECK(ok_chain);
    CHECK(ok_alt);
    CHECK(ok_sib);
    CHECK(ok_walk);
    CHECK(ok_trunc);
    CHECK(ok_desc);
    CHECK(n_alts > 0u && n_branch_wins > 0u);
    std::printf("  trees=%u alts=%u branch_wins=%u: valid=%d cap=%d chain=%d alt=%d siblings=%d walk=%d trunc=%d desc=%d\n",
                n_trees, n_alts, n_branch_wins, int(ok_valid), int(ok_cap), int(ok_chain), int(ok_alt), int(ok_sib),
                int(ok_walk), int(ok_trunc), int(ok_desc));
}

// ---------------------------------------------------------------------------------------------------------------------
// (2) GDN tree conv + recurrent step vs sequential T = 1 per path
// ---------------------------------------------------------------------------------------------------------------------
void test_gdn_tree(const GdnDims& d, bool fused_ab, uint64_t seed) {
    const uint32_t M  = kQ4TreeMaxNodes;
    const uint32_t C  = d.conv_channels();
    const uint32_t nv = d.num_v_heads;
    const uint32_t H  = 2048u;  // fused a / b contract
    const uint64_t conv_rec = q4_align256(uint64_t(kQ4GdnConvHistory) * C * 2u);
    const uint64_t st_rec   = uint64_t(nv) * 128u * 128u * 4u;
    // records: 0 = committed input, 1 .. 16 = tree rows, 17 = sequential fused_mt reference, 18 = sequential fused_t1 reference
    const uint32_t kRecs = 19u, kRefMt = 17u, kRefT1 = 18u;
    Rng            rng(seed);

    auto conv_state = dalloc(kRecs * conv_rec), state = dalloc(kRecs * st_rec);
    const SlotStateView cv{conv_state.view(), conv_rec}, sv{state.view(), st_rec};
    {
        const auto h0 = rand_bf16(rng, size_t(kQ4GdnConvHistory) * C, 0.8);
        upload_bytes(conv_state.view(0, conv_rec), h0.data(), h0.size() * 2u);
        std::vector<float> s0(size_t(nv) * 128u * 128u);
        for (auto& x : s0) x = float(rng.sym(0.05));
        upload_bytes(state.view(0, st_rec), s0.data(), st_rec);
    }
    const auto qkv  = rand_bf16(rng, size_t(M) * C, 0.9);
    const auto araw = rand_bf16(rng, size_t(M) * nv, 1.0), braw = rand_bf16(rng, size_t(M) * nv, 1.0);
    const auto cw   = rand_bf16(rng, size_t(C) * kQ4GdnConvK, 0.4);
    const auto alog = uni_bf16(rng, nv, -1.0, 0.5), dtb = uni_bf16(rng, nv, -0.5, 0.5);
    const auto xh   = rand_bf16(rng, size_t(M) * H, 0.5);
    const auto wa = rand_bf16(rng, size_t(nv) * H, 0.02), wb = rand_bf16(rng, size_t(nv) * H, 0.02);
    auto dqkv = dup(qkv), da = dup(araw), db = dup(braw), dcw = dup(cw), dal = dup(alog), ddt = dup(dtb);
    auto dx = dup(xh), dwa = dup(wa), dwb = dup(wb);
    const uint64_t orow = uint64_t(d.v_dim()) * 2u;
    auto           o_tree = dalloc(M * orow), o_mt = dalloc(orow), o_t1 = dalloc(orow), ab_tmp = dalloc(uint64_t(nv) * 2u * 2u);
    auto           ws = dalloc(gdn_conv_workspace_bytes(1u, d));

    std::vector<uint32_t> out_recs(M);
    for (uint32_t i = 0; i < M; ++i) out_recs[i] = 1u + i;

    const char* const tag = fused_ab ? "ab-fused" : "plain a/b";
    bool              all_ok = true;
    uint32_t          trees = 0u, nodes_checked = 0u;
    for (uint32_t ti = 0; ti < 4u; ++ti) {
        const std::vector<int32_t> par = random_parents(rng, M, ti == 0u ? 0.7 : (ti == 1u ? 0.0 : 0.4));
        std::array<int32_t, kQ4TreeDescInts> desc{};
        if (!q4_tree_fill_desc(desc.data(), 500u, M, par.data())) {
            CHECK(false);
            continue;
        }
        auto ddesc = dup(std::vector<int32_t>(desc.begin(), desc.end()));
        std::vector<int32_t> sout(M);
        for (uint32_t i = 0; i < M; ++i) sout[i] = int32_t(out_recs[i]);
        std::vector<int32_t> tpos(M);
        for (uint32_t i = 0; i < M; ++i) tpos[i] = desc[kQ4TreeOffDepth + i] + 500;
        BatchDev bt = make_batch({0, int32_t(M)}, {0}, sout, tpos, std::vector<int32_t>(M, 0));
        if (fused_ab) {
            if (!gdn_ab_mt_step_p18_supported(bt.b, d, dx.view(), dwa.view(), dwb.view(), H)) {
                std::printf("  skip GDN tree %s (P18 fused a/b unsupported here)\n", tag);
                return;
            }
            CHECK_OK(launch_gdn_tree_mt_step_p25(*gpu.st, bt.b, d, ddesc.view(), dqkv.view(), DeviceView{}, DeviceView{},
                                                 dx.view(), dwa.view(), dwb.view(), H, dcw.view(), dal.view(), ddt.view(),
                                                 cv, sv, o_tree.view()));
        } else {
            CHECK_OK(launch_gdn_tree_mt_step_p25(*gpu.st, bt.b, d, ddesc.view(), dqkv.view(), da.view(), db.view(),
                                                 DeviceView{}, DeviceView{}, DeviceView{}, H, dcw.view(), dal.view(),
                                                 ddt.view(), cv, sv, o_tree.view()));
        }
        sync();
        const auto otree = dl<uint16_t>(o_tree.view(), size_t(M) * d.v_dim());
        ++trees;
        for (uint32_t node = 0; node < M; ++node) {
            const std::vector<uint32_t> pth = path_of(par, node);
            for (uint32_t ref = 0; ref < 2u; ++ref) {
                const uint32_t rec = ref == 0u ? kRefMt : kRefT1;
                CHECK_OK(gpu.st->copy_d2d_async(conv_state.view(0, conv_rec), conv_state.view(uint64_t(rec) * conv_rec, conv_rec),
                                                conv_rec));
                CHECK_OK(gpu.st->copy_d2d_async(state.view(0, st_rec), state.view(uint64_t(rec) * st_rec, st_rec), st_rec));
                const DeviceBuffer& ob = ref == 0u ? o_mt : o_t1;
                for (uint32_t k = 0; k < pth.size(); ++k) {
                    const uint32_t j  = pth[k];
                    BatchDev       b1 = make_batch({0, 1}, {int32_t(rec)}, {int32_t(rec)}, {int32_t(500u + k)}, {0});
                    const DeviceView q1 = dqkv.view(uint64_t(j) * C * 2u, uint64_t(C) * 2u);
                    DeviceView       a1 = da.view(uint64_t(j) * nv * 2u, uint64_t(nv) * 2u);
                    DeviceView       b1v = db.view(uint64_t(j) * nv * 2u, uint64_t(nv) * 2u);
                    if (fused_ab) {
                        // the fused form's reference: the separate a / b projection of row j, then the same T = 1 step
                        a1  = ab_tmp.view(0, uint64_t(nv) * 2u);
                        b1v = ab_tmp.view(uint64_t(nv) * 2u, uint64_t(nv) * 2u);
                        CHECK_OK(launch_q4_gdn_ab_bf16(*gpu.st, dx.view(uint64_t(j) * H * 2u, uint64_t(H) * 2u), dwa.view(),
                                                       dwb.view(), a1, b1v, 1u, nv, H));
                    }
                    if (ref == 0u) {
                        CHECK_OK(launch_gdn_fused_mt_step(*gpu.st, b1.b, d, q1, a1, b1v, dcw.view(), dal.view(), ddt.view(),
                                                          cv, sv, ob.view(), ws.view()));
                    } else {
                        CHECK_OK(launch_gdn_fused_t1_step(*gpu.st, b1.b, d, q1, a1, b1v, dcw.view(), dal.view(), ddt.view(),
                                                          cv, sv, ob.view()));
                    }
                    sync();
                }
                const auto o_ref  = dl<uint16_t>(ob.view(), d.v_dim());
                const auto c_ref  = dl<uint16_t>(conv_state.view(uint64_t(rec) * conv_rec, conv_rec), size_t(kQ4GdnConvHistory) * C);
                const auto c_tree = dl<uint16_t>(conv_state.view(uint64_t(out_recs[node]) * conv_rec, conv_rec),
                                                 size_t(kQ4GdnConvHistory) * C);
                const auto s_ref  = dl<float>(state.view(uint64_t(rec) * st_rec, st_rec), size_t(nv) * 128u * 128u);
                const auto s_tree = dl<float>(state.view(uint64_t(out_recs[node]) * st_rec, st_rec), size_t(nv) * 128u * 128u);
                const bool o_ok = std::memcmp(o_ref.data(), otree.data() + size_t(node) * d.v_dim(), orow) == 0;
                const bool ok   = o_ok && same(c_ref, c_tree) && same(s_ref, s_tree);
                if (!ok && all_ok) {
                    std::fprintf(stderr, "  GDN tree %s nk=%u nv=%u tree %u node %u (depth %zu, ref %s): o=%d conv=%d S=%d\n", tag,
                                 d.num_k_heads, nv, ti, node, pth.size() - 1u, ref == 0u ? "fused_mt" : "fused_t1", int(o_ok),
                                 int(same(c_ref, c_tree)), int(same(s_ref, s_tree)));
                }
                all_ok = all_ok && ok;
            }
            ++nodes_checked;
        }
    }
    CHECK(all_ok);
    std::printf("  GDN tree step (%s, nk=%u nv=%u): %u trees x 16 nodes (%u) vs sequential T=1 (fused_mt + fused_t1) "
                "o / conv / S bit-exact: %s\n",
                tag, d.num_k_heads, nv, trees, nodes_checked, all_ok ? "PASS" : "FAIL");
}

// ---------------------------------------------------------------------------------------------------------------------
// (3) GQA + QSA tree step and post-commit compaction vs sequential T = 1 per path
// ---------------------------------------------------------------------------------------------------------------------
struct GqaEnv {
    GqaDims              gd{};
    QsaDims              qd{};
    uint32_t             max_pages  = 0;
    uint32_t             max_groups = 1024u;  // capacity 4096 tokens
    KvDev                kv;
    DeviceBuffer         ring, grp;
    QsaBuffers           bufs{};
    std::vector<uint16_t> k0, v0, ring0, grp0;  // committed snapshot

    void init(Rng& r, uint32_t pos0) {
        max_pages              = (pos0 + kQ4TreeMaxNodes + 255u) / 256u + 1u;
        const size_t kv_elems  = size_t(max_pages) * 256u * 256u;  // 1 slot, nkv = 1
        k0                     = rand_bf16(r, kv_elems, 1.0);
        v0                     = rand_bf16(r, kv_elems, 1.0);
        kv                     = make_kv(1u, max_pages, &k0, &v0, gd.num_kv_heads);
        ring0                  = rand_bf16(r, size_t(16u) * kQ4QsaHeadDim, 0.6);
        grp0                   = rand_bf16(r, size_t(max_groups) * kQ4QsaHeadDim, 0.6);
        ring                   = dup(ring0);
        grp                    = dup(grp0);
        bufs.ik_pending        = SlotStateView{ring.view(), uint64_t(16u) * kQ4QsaHeadDim * 2u};
        bufs.ik_groups         = SlotStateView{grp.view(), uint64_t(max_groups) * kQ4QsaHeadDim * 2u};
        bufs.max_groups        = max_groups;
    }
    void restore() {
        upload_bytes(kv.k.view(), k0.data(), k0.size() * 2u);
        upload_bytes(kv.v.view(), v0.data(), v0.size() * 2u);
        upload_bytes(ring.view(), ring0.data(), ring0.size() * 2u);
        upload_bytes(grp.view(), grp0.data(), grp0.size() * 2u);
    }
    // K / V row (256 BF16) of logical / physical position `pos`.
    std::vector<uint16_t> row(const DeviceBuffer& b, uint32_t pos) {
        const size_t i = kv_index(kv, 0u, pos, 0u, 0u);
        return dl<uint16_t>(b.view(uint64_t(i) * 2u, 512u), 256u);
    }
};

struct GqaIn {
    std::vector<uint16_t> qg, kr, vr, iqk, qw, kw, qln, kln;
    DeviceBuffer          dqg, dkr, dvr, diqk, dqw, dkw, dqln, dkln;
};

void test_gqa_tree(uint32_t pos0, int qsa_mode, uint64_t seed) {
    const uint32_t M = kQ4TreeMaxNodes;
    Rng            rng(seed);
    GqaEnv         env;
    env.init(rng, pos0);
    const GqaDims& gd = env.gd;
    const uint32_t nq = gd.num_q_heads, HD = kQ4GqaHeadDim;
    const uint32_t iqk_row = (kQ4QsaHeads + 1u) * kQ4QsaHeadDim;
    const uint32_t ctx     = env.max_groups * 4u;  // slot-capacity QSA grid (what the graph passes)
    qsa_set_7b_opt_override_for_test(qsa_mode);

    GqaIn in;
    in.qg  = rand_bf16(rng, size_t(M) * nq * 2u * HD, 1.0);
    in.kr  = rand_bf16(rng, size_t(M) * HD, 1.0);
    in.vr  = rand_bf16(rng, size_t(M) * HD, 1.0);
    in.iqk = rand_bf16(rng, size_t(M) * iqk_row, 1.0);
    in.qw  = uni_bf16(rng, HD, -0.3, 0.3);
    in.kw  = uni_bf16(rng, HD, -0.3, 0.3);
    in.qln = uni_bf16(rng, kQ4QsaHeadDim, -0.3, 0.3);
    in.kln = uni_bf16(rng, kQ4QsaHeadDim, -0.3, 0.3);
    in.dqg  = dup(in.qg);
    in.dkr  = dup(in.kr);
    in.dvr  = dup(in.vr);
    in.diqk = dup(in.iqk);
    in.dqw  = dup(in.qw);
    in.dkw  = dup(in.kw);
    in.dqln = dup(in.qln);
    in.dkln = dup(in.kln);

    const uint64_t qrow = uint64_t(nq) * HD * 2u;
    // tree buffers [M rows]
    auto q_t = dalloc(M * qrow), g_t = dalloc(M * qrow), o_t = dalloc(M * qrow), iq_t = dalloc(uint64_t(M) * 4u * 128u * 2u);
    auto ik_tree = dalloc(uint64_t(M) * 128u * 2u), sc_t = dalloc(uint64_t(M) * env.max_groups * 4u);
    auto sel_t = dalloc(uint64_t(M) * kQ4QsaMaxSelected * 4u), cnt_t = dalloc(uint64_t(M) * 4u);
    auto ws_t  = dalloc(gqa_attn_workspace_bytes(M, gd));
    // sequential buffers [1 row]
    auto q_s = dalloc(qrow), g_s = dalloc(qrow), o_s = dalloc(qrow), iq_s = dalloc(4u * 128u * 2u), ik_s = dalloc(128u * 2u);
    auto sc_s = dalloc(uint64_t(env.max_groups) * 4u), sel_s = dalloc(uint64_t(kQ4QsaMaxSelected) * 4u), cnt_s = dalloc(4u);
    auto ws_s = dalloc(gqa_attn_workspace_bytes(1u, gd));

    // One sequential T = 1 decode step of tree node j at logical position p.
    auto seq_step = [&](uint32_t j, uint32_t p) {
        BatchDev b1 = make_batch({0, 1}, {-1}, {-1}, {int32_t(p)}, {0});
        CHECK_OK(launch_gqa_split_q_gate_rope(*gpu.st, b1.b, gd, in.dqg.view(uint64_t(j) * nq * 2u * HD * 2u, uint64_t(nq) * 2u * HD * 2u),
                                              in.dkr.view(uint64_t(j) * HD * 2u, uint64_t(HD) * 2u),
                                              in.dvr.view(uint64_t(j) * HD * 2u, uint64_t(HD) * 2u), in.dqw.view(), in.dkw.view(),
                                              env.kv.view, q_s.view(), g_s.view(), kQ4RmsEps));
        CHECK_OK(launch_qsa_index_and_select(*gpu.st, b1.b, env.qd, in.diqk.view(uint64_t(j) * iqk_row * 2u, uint64_t(iqk_row) * 2u),
                                             in.dqln.view(), in.dkln.view(), env.bufs, iq_s.view(), ik_s.view(), sc_s.view(),
                                             sel_s.view(), cnt_s.view(), ctx, kQ4RmsEps));
        CHECK_OK(launch_gqa_paged_attn_gate(*gpu.st, b1.b, gd, q_s.view(), g_s.view(), env.kv.view, sel_s.view(), cnt_s.view(),
                                            kQ4QsaMaxSelected, o_s.view(), ws_s.view(), /*rows_exact=*/true));
        sync();
    };

    const char* const ctx_name = pos0 > kQ4QsaMaxSelected ? "sparse" : "dense";
    bool              all_ok = true, cmp_ok = true;
    uint32_t          trees = 0u, compactions = 0u;
    for (uint32_t ti = 0; ti < 2u; ++ti) {
        std::vector<int32_t> par = random_parents(rng, M, ti == 0u ? 0.6 : 0.3);
        const Qwen4TreeSpec  ts  = spec_of(par);
        std::array<int32_t, kQ4TreeDescInts> desc{};
        if (!q4_tree_fill_desc(desc.data(), pos0, M, par.data())) {
            CHECK(false);
            continue;
        }
        auto                 ddesc = dup(std::vector<int32_t>(desc.begin(), desc.end()));
        std::vector<int32_t> tpos(M);
        for (uint32_t i = 0; i < M; ++i) tpos[i] = int32_t(pos0 + ts.depth[i]);
        BatchDev bt = make_batch({0, int32_t(M)}, {-1}, std::vector<int32_t>(M, -1), tpos, std::vector<int32_t>(M, 0));

        // ---- tree forward on the committed snapshot ----
        env.restore();
        CHECK_OK(launch_gqa_tree_q_gate_rope_p25(*gpu.st, bt.b, gd, ddesc.view(), in.dqg.view(), in.dkr.view(), in.dvr.view(),
                                                 in.dqw.view(), in.dkw.view(), env.kv.view, q_t.view(), g_t.view(), kQ4RmsEps));
        CHECK_OK(launch_qsa_tree_index_select_p25(*gpu.st, bt.b, env.qd, ddesc.view(), in.diqk.view(), in.dqln.view(),
                                                  in.dkln.view(), env.bufs, iq_t.view(), ik_tree.view(), sc_t.view(),
                                                  sel_t.view(), cnt_t.view(), ctx, kQ4RmsEps));
        CHECK_OK(launch_gqa_tree_attn_gate_p25(*gpu.st, bt.b, gd, ddesc.view(), q_t.view(), g_t.view(), env.kv.view,
                                               sel_t.view(), cnt_t.view(), o_t.view(), ws_t.view()));
        sync();
        ++trees;
        const auto qt = dl<uint16_t>(q_t.view(), size_t(M) * nq * HD), gt = dl<uint16_t>(g_t.view(), size_t(M) * nq * HD);
        const auto ot = dl<uint16_t>(o_t.view(), size_t(M) * nq * HD);
        const auto selt = dl<int32_t>(sel_t.view(), size_t(M) * kQ4QsaMaxSelected), cntt = dl<int32_t>(cnt_t.view(), M);
        std::vector<std::vector<uint16_t>> kt(M), vt(M);
        for (uint32_t i = 0; i < M; ++i) {
            kt[i] = env.row(env.kv.k, pos0 + i);
            vt[i] = env.row(env.kv.v, pos0 + i);
        }
        const auto ring_tree = dl<uint16_t>(env.ring.view(), env.ring0.size());
        const auto grp_tree  = dl<uint16_t>(env.grp.view(), env.grp0.size());
        // the tree forward must not touch the committed QSA state
        const bool qsa_untouched = same(ring_tree, env.ring0) && same(grp_tree, env.grp0);
        CHECK(qsa_untouched);

        // ---- per node: sequential T = 1 along its root path ----
        for (uint32_t node = 0; node < M; ++node) {
            const std::vector<uint32_t> pth = path_of(par, node);
            env.restore();
            bool kv_ok = true;
            for (uint32_t k = 0; k < pth.size(); ++k) {
                seq_step(pth[k], pos0 + k);
                kv_ok = kv_ok && same(env.row(env.kv.k, pos0 + k), kt[pth[k]]) && same(env.row(env.kv.v, pos0 + k), vt[pth[k]]);
            }
            const auto qs = dl<uint16_t>(q_s.view(), size_t(nq) * HD), gs = dl<uint16_t>(g_s.view(), size_t(nq) * HD);
            const auto os = dl<uint16_t>(o_s.view(), size_t(nq) * HD);
            const auto ss = dl<int32_t>(sel_s.view(), kQ4QsaMaxSelected);
            const auto cs = dl<int32_t>(cnt_s.view(), 1u);
            const size_t off = size_t(node) * nq * HD, bytes = size_t(nq) * HD * 2u;
            const bool q_ok = std::memcmp(qs.data(), qt.data() + off, bytes) == 0 && std::memcmp(gs.data(), gt.data() + off, bytes) == 0;
            const bool o_ok = std::memcmp(os.data(), ot.data() + off, bytes) == 0;
            bool       s_ok = cs[0] == cntt[node];
            for (int32_t e = 0; s_ok && e < cs[0]; ++e) {
                const int32_t v    = ss[size_t(e)];
                const int32_t want = v >= int32_t(pos0) ? int32_t(pos0 + pth[size_t(v) - pos0]) : v;
                s_ok               = selt[size_t(node) * kQ4QsaMaxSelected + size_t(e)] == want;
            }
            const bool ok = q_ok && o_ok && s_ok && kv_ok;
            if (!ok && all_ok) {
                std::fprintf(stderr, "  GQA tree %s pos0=%u qsa_mode=%d tree %u node %u depth %zu: q/gate=%d kv=%d sel=%d out=%d\n",
                             ctx_name, pos0, qsa_mode, ti, node, pth.size() - 1u, int(q_ok), int(kv_ok), int(s_ok), int(o_ok));
            }
            all_ok = all_ok && ok;
        }

        // ---- post-commit compaction: a branch winner (deepest node off the chain prefix) and the chain winner ----
        uint32_t branch = 0u;
        for (uint32_t i = 1; i < M; ++i) {
            const std::vector<uint32_t> p = path_of(par, i);
            bool                        contiguous = true;
            for (uint32_t k = 0; k < p.size(); ++k) contiguous = contiguous && p[k] == k;
            if (!contiguous && (branch == 0u || p.size() > path_of(par, branch).size())) branch = i;
        }
        uint32_t chain_end = 0u;
        while (chain_end + 1u < M && par[chain_end + 1u] == int32_t(chain_end)) ++chain_end;
        for (uint32_t wsel = 0; wsel < 2u; ++wsel) {
            const uint32_t winner = wsel == 0u ? branch : chain_end;
            if (winner == 0u) continue;
            const std::vector<uint32_t> win = path_of(par, winner);
            const uint32_t              L   = uint32_t(win.size());
            const bool                  contiguous = qwen4_tree_win_contiguous(win.data(), L);
            // tree side: re-run the forward on the snapshot, then compact
            env.restore();
            CHECK_OK(launch_gqa_tree_q_gate_rope_p25(*gpu.st, bt.b, gd, ddesc.view(), in.dqg.view(), in.dkr.view(), in.dvr.view(),
                                                     in.dqw.view(), in.dkw.view(), env.kv.view, q_t.view(), g_t.view(), kQ4RmsEps));
            CHECK_OK(launch_qsa_tree_index_select_p25(*gpu.st, bt.b, env.qd, ddesc.view(), in.diqk.view(), in.dqln.view(),
                                                      in.dkln.view(), env.bufs, iq_t.view(), ik_tree.view(), sc_t.view(),
                                                      sel_t.view(), cnt_t.view(), ctx, kQ4RmsEps));
            Q4TreeCompactArgs a;
            a.num_layers         = 1u;
            a.layers[0].kv       = env.kv.view;
            a.layers[0].qsa      = env.bufs;
            a.layers[0].ik_tree  = ik_tree.view();
            a.nkv                = gd.num_kv_heads;
            a.slot               = 0;
            a.pos0               = pos0;
            a.num_kept           = L;
            for (uint32_t j = 0; j < kQ4TreeMaxNodes; ++j) a.win[j] = j < L ? int32_t(win[j]) : -1;
            a.move_kv    = !contiguous;
            a.replay_qsa = true;
            a.qsa_rot    = env.qd.rotary_dim;
            a.qsa_theta  = env.qd.rope_theta;
            CHECK_OK(launch_gqa_compact_tree_kv_p25(*gpu.st, a));
            sync();
            std::vector<std::vector<uint16_t>> kc(L), vc(L);
            for (uint32_t j = 0; j < L; ++j) {
                kc[j] = env.row(env.kv.k, pos0 + j);
                vc[j] = env.row(env.kv.v, pos0 + j);
            }
            const auto ring_c = dl<uint16_t>(env.ring.view(), env.ring0.size());
            const auto grp_c  = dl<uint16_t>(env.grp.view(), env.grp0.size());
            // reference: L sequential steps along the winning path
            env.restore();
            bool kv_ok = true;
            for (uint32_t k = 0; k < L; ++k) {
                seq_step(win[k], pos0 + k);
                kv_ok = kv_ok && same(env.row(env.kv.k, pos0 + k), kc[k]) && same(env.row(env.kv.v, pos0 + k), vc[k]);
            }
            const bool ring_ok = same(dl<uint16_t>(env.ring.view(), env.ring0.size()), ring_c);
            const bool grp_ok  = same(dl<uint16_t>(env.grp.view(), env.grp0.size()), grp_c);
            const bool ok      = kv_ok && ring_ok && grp_ok;
            if (!ok && cmp_ok) {
                std::fprintf(stderr, "  compact %s pos0=%u tree %u winner %u (L=%u, %s): kv=%d ring=%d groups=%d\n", ctx_name, pos0,
                             ti, winner, L, contiguous ? "chain" : "branch", int(kv_ok), int(ring_ok), int(grp_ok));
            }
            cmp_ok = cmp_ok && ok;
            ++compactions;
        }
    }
    qsa_set_7b_opt_override_for_test(-1);
    CHECK(all_ok);
    CHECK(cmp_ok);
    CHECK(compactions > 0u);
    std::printf("  GQA+QSA tree (%s pos0=%u, qsa_7b_opt=%d): %u trees x 16 nodes vs sequential T=1 (q/gate/KV/sel/out) %s; "
                "compaction x%u (KV rows + pending ring + groups) %s\n",
                ctx_name, pos0, qsa_mode, trees, all_ok ? "bit-exact" : "MISMATCH", compactions, cmp_ok ? "bit-exact" : "MISMATCH");
}

} // namespace p25_w1_tree_test

[[maybe_unused]] void run_p25_w1_tree_tests() {
    namespace pt = p25_w1_tree_test;
    std::printf("\n[P25-W1] dflash-tree: builder invariants, GDN tree step, GQA/QSA tree attention + compaction\n");
    pt::test_builder();
    {
        GdnDims d2{};  // TP = 2: nk = 8, nv = 16
        d2.num_k_heads = 8u;
        d2.num_v_heads = 16u;
        GdnDims d1{};  // TP = 1: nk = 16, nv = 32
        d1.num_k_heads = 16u;
        d1.num_v_heads = 32u;
        pt::test_gdn_tree(d2, false, 2511u);
        pt::test_gdn_tree(d1, false, 2512u);
        pt::test_gdn_tree(d2, true, 2513u);
    }
    pt::test_gqa_tree(62u, -1, 2521u);    // dense (every node L <= 2051), production QSA mode
    pt::test_gqa_tree(2101u, 1, 2522u);   // sparse, k_qsa_score_opt arithmetic
    pt::test_gqa_tree(2101u, 0, 2523u);   // sparse, k_qsa_score arithmetic
}
