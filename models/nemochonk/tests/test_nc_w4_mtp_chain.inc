// models/nemochonk/tests/test_nc_w4_mtp_chain.inc -- [nc-w4-mtp-chain] device-side MTP draft chaining:
//   (1) launch_nc_mtp_gather_h        vs a host gather (hn / hnext codes, out-of-range -> zero row, uint4 + scalar paths,
//                                     launcher validation);
//   (2) launch_nc_mtp_argmax_pack +   vs the host merge rule of mtp_forward (rank 0 first, strict >), depth 0 over an uneven
//       launch_nc_mtp_chain_advance   catch-up (n = [2, 1, 1]: cu-derived last rows), depth >= 1 in place, final depth
//                                     store-only, depth-0 descriptor-aliasing rejection;
//   (3) NemoChonkGraph::mtp_forward_chain(req, 3, out) vs mtp_forward + 2 chained mtp_forward calls: 100% bitwise draft
//       match over S = 1, 4 x n0 = 1..4 (ragged prompts 7..10 tokens: the chain crosses index_topk = 8, i.e. the
//       dense -> sparse DSA switch), the chain run twice (HipGraph warm-up / capture / replay), TP = 1 and TP = 2.
//
//   (4) [R2] verifies of R = 5..8 rows (one and two sequences) vs R = 1 decode, and replayed KV-only catch-ups: 0-bit;
//   (5) [R2] TP = 2 prefill with the MoE AllReduces on the auxiliary stream vs the serial order: 0-bit.
//
// Not a standalone TU and it #includes nothing. Included INSIDE the anonymous namespace of test_nemochonk_kernels_gpu.cpp
// (uses CHECK, ST, Gpu, Rng, galloc, up_bf / up_i32 / up_f32, dn_bf / dn_i32 / dn_f32, randn_bf, tiny_dims, make_tiny,
// add_tiny_mtp, bind_uploaded, shard, HostModel, mxfp4_moe_workspace_bytes). Wiring (coordinator, AFTER
// NemoChonkGraph::mtp_forward_chain is defined in nemochonk_graph.cpp):
//
//     #include "nemochonk_mtp_ops.hpp"          // file scope, next to #include "nemochonk_linear.hpp"
//     #include "test_nc_w4_mtp_chain.inc"      // inside the anonymous namespace, right after test_mtp()
//     {"nc_w4_mtp_chain", [&] { test_nc_w4_mtp_chain(g0, g1p); }},   // main(): after the "mtp" case

// Bitwise equality of two F32 vectors (BF16-widened values: equal bits <=> equal BF16 bits).
bool ncw4_bits_eq(const std::vector<float>& a, const std::vector<float>& b) {
    return a.size() == b.size() && (a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0);
}

// ---------------------------------------------------------------------------------------------------------------------
// (1) gather
// ---------------------------------------------------------------------------------------------------------------------
void ncw4_test_gather(Gpu& g) {
    Rng rng(0x57A1);
    for (uint32_t dim : {64u, 72u, 3u}) {   // 64 / 72: uint4 path; 3: scalar path
        const uint32_t           Hn = 9, Hx = 5, R = 8;
        const std::vector<float> hn = randn_bf(rng, size_t(Hn) * dim, 1.0);
        const std::vector<float> hx = randn_bf(rng, size_t(Hx) * dim, 1.0);
        // Mixed, non-contiguous, repeated and out-of-range codes.
        const std::vector<int32_t> code = {nc_mtp_src_hn(3),    nc_mtp_src_hnext(4), nc_mtp_src_hn(0),
                                           nc_mtp_src_hn(8),    nc_mtp_src_hnext(0), nc_mtp_src_hn(9),
                                           nc_mtp_src_hnext(5), nc_mtp_src_hn(3)};
        std::vector<float> ref(size_t(R) * dim, 0.0f);
        for (uint32_t t = 0; t < R; ++t) {
            const int32_t c = code[t];
            const float*  s = nullptr;
            if (c >= 0 && uint32_t(c) < Hn) s = hn.data() + size_t(c) * dim;
            if (c < 0 && uint32_t(-c - 1) < Hx) s = hx.data() + size_t(-c - 1) * dim;
            if (s != nullptr) std::copy(s, s + dim, ref.begin() + ptrdiff_t(size_t(t) * dim));
        }
        const DeviceView dhn = up_bf(g, hn), dhx = up_bf(g, hx), dc = up_i32(g, code);
        // Destination pre-filled with ones: the out-of-range rows must come back as ZERO rows.
        const DeviceView dd = up_bf(g, std::vector<float>(size_t(R) * dim, 1.0f));
        ST(launch_nc_mtp_gather_h(g.st(), dhn, Hn, dhx, Hx, dc, dd, R, dim));
        CHECK(ncw4_bits_eq(dn_bf(g, dd, size_t(R) * dim), ref), "gather dim=%u: mismatch vs host gather", dim);

        // 2 B-offset destination (forces the scalar path for every dim).
        const DeviceView big = galloc(g, uint64_t(R) * dim * 2u + 16u);
        const DeviceView off = big.slice(2u, uint64_t(R) * dim * 2u);
        ST(launch_nc_mtp_gather_h(g.st(), dhn, Hn, dhx, Hx, dc, off, R, dim));
        CHECK(ncw4_bits_eq(dn_bf(g, off, size_t(R) * dim), ref), "gather dim=%u (unaligned dst): mismatch", dim);

        // hnext absent: hnext codes become zero rows.
        std::vector<float> ref_hn = ref;
        for (uint32_t t = 0; t < R; ++t) {
            if (code[t] < 0) std::fill(ref_hn.begin() + ptrdiff_t(size_t(t) * dim), ref_hn.begin() + ptrdiff_t(size_t(t + 1u) * dim), 0.0f);
        }
        const DeviceView dd2 = up_bf(g, std::vector<float>(size_t(R) * dim, 1.0f));
        ST(launch_nc_mtp_gather_h(g.st(), dhn, Hn, DeviceView{}, 0u, dc, dd2, R, dim));
        CHECK(ncw4_bits_eq(dn_bf(g, dd2, size_t(R) * dim), ref_hn), "gather dim=%u (hn only): mismatch", dim);

        // Validation: overlapping dst, undersized dst / code, no sources, rows == 0 no-op.
        CHECK(!launch_nc_mtp_gather_h(g.st(), dhn, Hn, dhx, Hx, dc, dhn, R, dim).ok(), "gather: dst == hn accepted");
        CHECK(!launch_nc_mtp_gather_h(g.st(), dhn, Hn, dhx, Hx, dc, dd.slice(0, 2u), R, dim).ok(),
              "gather: undersized dst accepted");
        CHECK(!launch_nc_mtp_gather_h(g.st(), dhn, Hn, dhx, Hx, dc.slice(0, 4u), dd, R, dim).ok(),
              "gather: undersized code accepted");
        CHECK(!launch_nc_mtp_gather_h(g.st(), DeviceView{}, 0u, DeviceView{}, 0u, dc, dd, R, dim).ok(),
              "gather: no source accepted");
        CHECK(launch_nc_mtp_gather_h(g.st(), dhn, Hn, dhx, Hx, dc, dd, 0u, dim).ok(), "gather: rows == 0 not a no-op");
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// (2) argmax pack + chain advance
// ---------------------------------------------------------------------------------------------------------------------
void ncw4_test_advance(Gpu& g) {
    Rng            rng(0x57A2);
    const uint32_t dim = 40, S = 3, K = 3, T = 4;   // catch-up n = [2, 1, 1]
    const std::vector<int32_t> cu   = {0, 2, 3, 4};
    const std::vector<int32_t> pos  = {10, 11, 20, 30};
    const std::vector<uint32_t> last = {1u, 2u, 3u};
    const std::vector<float> hnext0 = randn_bf(rng, size_t(T) * dim, 1.0);
    const std::vector<float> hnext1 = randn_bf(rng, size_t(S) * dim, 1.0);

    const DeviceView d_cu = up_i32(g, cu), d_pos = up_i32(g, pos);
    const DeviceView d_hx0 = up_bf(g, hnext0), d_hx1 = up_bf(g, hnext1);
    const DeviceView d_hin = up_bf(g, std::vector<float>(size_t(S) * dim, 7.0f));
    const DeviceView d_out = up_i32(g, std::vector<int32_t>(size_t(K) * S, -1));
    const DeviceView d_ids = up_i32(g, std::vector<int32_t>(S, -1));
    const DeviceView d_pn  = up_i32(g, std::vector<int32_t>(S, -1));

    // ---- depth 0 (single-rank mode: gid = vocab_begin + am_ids) ----
    const DeviceView am0 = up_i32(g, {5, 6, 7});
    NcMtpChainArgs   a;
    a.am_ids       = am0;
    a.vocab_begin  = 100;
    a.out_drafts   = d_out;
    a.tok_ids_next = d_ids;
    a.tok_pos      = d_pos;
    a.tok_pos_next = d_pn;
    a.cu_seqlens   = d_cu;
    a.hnext        = d_hx0;
    a.hin          = d_hin;
    a.S = S, a.dim = dim, a.prev_rows = T, a.depth = 0, a.chain_depth = K;
    ST(launch_nc_mtp_chain_advance(g.st(), a));
    {
        const std::vector<int32_t> ids = dn_i32(g, d_ids, S), pn = dn_i32(g, d_pn, S), out = dn_i32(g, d_out, size_t(K) * S);
        std::vector<float>         ref(size_t(S) * dim);
        for (uint32_t i = 0; i < S; ++i) {
            CHECK(ids[i] == 105 + int32_t(i), "advance d0: tok_ids_next[%u] = %d", i, ids[i]);
            CHECK(out[i] == 105 + int32_t(i), "advance d0: out_drafts[%u] = %d", i, out[i]);
            CHECK(pn[i] == pos[last[i]] + 1, "advance d0: tok_pos_next[%u] = %d != %d", i, pn[i], pos[last[i]] + 1);
            std::copy(hnext0.begin() + ptrdiff_t(size_t(last[i]) * dim), hnext0.begin() + ptrdiff_t(size_t(last[i] + 1u) * dim),
                      ref.begin() + ptrdiff_t(size_t(i) * dim));
        }
        for (uint32_t k = S; k < K * S; ++k) CHECK(out[k] == -1, "advance d0: out_drafts[%u] written early", k);
        CHECK(ncw4_bits_eq(dn_bf(g, d_hin, size_t(S) * dim), ref), "advance d0: hin != hnext[cu - 1] rows");
    }

    // Depth 0 must reject a next-step descriptor aliasing the catch-up descriptor (the cross-block race).
    {
        NcMtpChainArgs bad_a = a;
        bad_a.tok_pos_next   = d_pos.slice(0, uint64_t(S) * 4u);
        CHECK(!launch_nc_mtp_chain_advance(g.st(), bad_a).ok(), "advance d0: tok_pos_next aliasing tok_pos accepted");
        bad_a              = a;
        bad_a.tok_ids_next = d_cu.slice(0, uint64_t(S) * 4u);
        CHECK(!launch_nc_mtp_chain_advance(g.st(), bad_a).ok(), "advance d0: tok_ids_next aliasing cu accepted");
        bad_a     = a;
        bad_a.hin = d_hx0.slice(0, uint64_t(S) * dim * 2u);
        CHECK(!launch_nc_mtp_chain_advance(g.st(), bad_a).ok(), "advance d0: hin aliasing hnext accepted");
        bad_a       = a;
        bad_a.depth = K;
        CHECK(!launch_nc_mtp_chain_advance(g.st(), bad_a).ok(), "advance: depth >= chain_depth accepted");
    }

    // ---- depth 1 (merge mode over 2 emulated ranks; in-place tok_pos_next += 1; hin = hnext rows 0..S-1) ----
    {
        const float ninf = -std::numeric_limits<float>::infinity();
        const DeviceView id_r0 = up_i32(g, {1, 2, 3}), id_r1 = up_i32(g, {5, 6, 7});
        const DeviceView vl_r0 = up_f32(g, {1.0f, 2.0f, ninf}), vl_r1 = up_f32(g, {0.5f, 2.0f, -1.0f});
        const DeviceView x0 = galloc(g, uint64_t(2u) * S * 8u), x1 = galloc(g, uint64_t(2u) * S * 8u);
        ST(launch_nc_mtp_argmax_pack(g.st(), id_r0, vl_r0, S, 0u, 2u, 0u, x0));
        ST(launch_nc_mtp_argmax_pack(g.st(), id_r1, vl_r1, S, 1u, 2u, 1000u, x1));
        const std::vector<float> h0 = dn_f32(g, x0, size_t(2u) * S * 2u), h1 = dn_f32(g, x1, size_t(2u) * S * 2u);
        // Pack layout: [rank][seq][val, id], the other rank's slab zero.
        CHECK(h0[0] == 1.0f && h0[1] == 1.0f && h0[2] == 2.0f && h0[3] == 2.0f && h0[4] == ninf && h0[5] == 3.0f,
              "argmax_pack rank 0: wrong own slab");
        CHECK(h1[6] == 0.5f && h1[7] == 1005.0f && h1[10] == -1.0f && h1[11] == 1007.0f, "argmax_pack rank 1: wrong own slab");
        bool zeros = true;
        for (uint32_t k = 0; k < S * 2u; ++k) zeros = zeros && h0[S * 2u + k] == 0.0f && h1[k] == 0.0f;
        CHECK(zeros, "argmax_pack: the other rank's slab is not zero");
        // Emulated F32 P2P AllReduce (x_rank0 + x_rank1; exact since one addend is always 0).
        std::vector<float> sum(h0.size());
        for (size_t k = 0; k < sum.size(); ++k) sum[k] = h0[k] + h1[k];
        const DeviceView xs = up_f32(g, sum);
        // Host merge rule (mtp_forward): rank 0 first, a later rank wins only on a strictly greater value.
        const std::vector<int32_t> want = {1, 2, 1007};

        NcMtpChainArgs b;
        b.xchg         = xs;
        b.n_ranks      = 2;
        b.out_drafts   = d_out;
        b.tok_ids_next = d_ids;
        b.tok_pos_next = d_pn;
        b.hnext        = d_hx1;
        b.hin          = d_hin;
        b.S = S, b.dim = dim, b.prev_rows = S, b.depth = 1, b.chain_depth = K;
        ST(launch_nc_mtp_chain_advance(g.st(), b));
        const std::vector<int32_t> ids = dn_i32(g, d_ids, S), pn = dn_i32(g, d_pn, S), out = dn_i32(g, d_out, size_t(K) * S);
        for (uint32_t i = 0; i < S; ++i) {
            CHECK(ids[i] == want[i], "advance d1 (merge): tok_ids_next[%u] = %d != %d", i, ids[i], want[i]);
            CHECK(out[S + i] == want[i], "advance d1 (merge): out_drafts[%u] = %d != %d", S + i, out[S + i], want[i]);
            CHECK(out[i] == 105 + int32_t(i), "advance d1: depth-0 drafts clobbered");
            CHECK(pn[i] == pos[last[i]] + 2, "advance d1: in-place tok_pos_next[%u] = %d", i, pn[i]);
        }
        CHECK(ncw4_bits_eq(dn_bf(g, d_hin, size_t(S) * dim), hnext1), "advance d1: hin != hnext rows 0..S-1");
    }

    // ---- final depth 2: store-only (every tok / h view invalid; nothing else may change) ----
    {
        const std::vector<int32_t> pn_before = dn_i32(g, d_pn, S), ids_before = dn_i32(g, d_ids, S);
        const DeviceView           am2       = up_i32(g, {11, 12, 13});
        NcMtpChainArgs             c;
        c.am_ids      = am2;
        c.vocab_begin = 0;
        c.out_drafts  = d_out;
        c.S = S, c.depth = K - 1u, c.chain_depth = K;
        ST(launch_nc_mtp_chain_advance(g.st(), c));
        const std::vector<int32_t> out = dn_i32(g, d_out, size_t(K) * S);
        for (uint32_t i = 0; i < S; ++i) CHECK(out[2u * S + i] == 11 + int32_t(i), "advance final: out_drafts[%u]", 2u * S + i);
        CHECK(dn_i32(g, d_pn, S) == pn_before && dn_i32(g, d_ids, S) == ids_before, "advance final: tok_* modified");
    }

    // ---- depth 0 with an out-of-range cu entry: zero row + position 0, never an out-of-bounds read ----
    {
        const DeviceView cu_bad = up_i32(g, {0, 99});
        const DeviceView hin1   = up_bf(g, std::vector<float>(dim, 3.0f));
        const DeviceView ids1 = galloc(g, 4u), pn1 = up_i32(g, {-5}), out1 = galloc(g, uint64_t(K) * 4u);
        NcMtpChainArgs   e;
        e.am_ids       = am0;
        e.out_drafts   = out1;
        e.tok_ids_next = ids1;
        e.tok_pos      = d_pos;
        e.tok_pos_next = pn1;
        e.cu_seqlens   = cu_bad;
        e.hnext        = d_hx0;
        e.hin          = hin1;
        e.S = 1, e.dim = dim, e.prev_rows = T, e.depth = 0, e.chain_depth = K;
        ST(launch_nc_mtp_chain_advance(g.st(), e));
        CHECK(dn_i32(g, pn1, 1)[0] == 0, "advance d0 (cu out of range): tok_pos_next != 0");
        CHECK(ncw4_bits_eq(dn_bf(g, hin1, dim), std::vector<float>(dim, 0.0f)), "advance d0 (cu out of range): hin not zero");
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// (3) mtp_forward_chain vs sequential mtp_forward
// ---------------------------------------------------------------------------------------------------------------------
void ncw4_chain_graph_case(std::vector<Gpu*> gpus, const HostModel& M, const NemoChonkDims& D,
                           const std::vector<std::vector<int32_t>>& prompts) {
    const uint32_t                  tp = uint32_t(gpus.size());
    std::vector<NemoChonkRankViews> views(tp);
    std::vector<HipDevice*>         devs;
    for (uint32_t r = 0; r < tp; ++r) {
        devs.push_back(gpus[r]->dev.get());
        ST(bind_uploaded(*gpus[r], tp == 1u ? M : shard(M, D, r), D, tp, false, &views[r]));
    }
    NemoChonkGraphOptions o;
    o.tp = tp, o.max_slots = 8, o.max_model_len = 64, o.max_tokens = 64, o.logits_rows = 64, o.page_tokens = 16;
    o.num_kv_pages = 48, o.p2p_blocks = 4, o.p2p_spin_limit = tp == 2u ? (1ull << 28) : 0u;
    o.indexer_scores_bytes = uint64_t(8u) * o.max_model_len * 4u;
    o.moe_workspace_bytes  = mxfp4_moe_workspace_bytes(16u, D.moe_topk, D.expert_hidden_dim);
    o.mtp_depth            = 3;
    std::unique_ptr<NemoChonkGraph> graph;
    ST(NemoChonkGraph::create(o, D, std::span<HipDevice* const>(devs.data(), devs.size()), std::move(views), {}, &graph));
    if (!graph || !graph->mtp_enabled()) {
        CHECK(false, "tp=%u chain: MTP not enabled", tp);
        return;
    }
    NemoChonkStatePool& pool = graph->state_pool();
    const uint32_t      K    = 3;

    // One full run over fresh slots: trunk prefill of S ragged prompts (one forward) -> MTP pre-catch-up of positions
    // [0, P_i - n0) (no drafts) -> the tested catch-up of the last n0 rows + K drafts, either as ONE mtp_forward_chain
    // call or as mtp_forward + (K - 1) chained mtp_forward calls. out = [K * S] column-major drafts.
    auto run = [&](uint32_t S, uint32_t n0, bool chain, std::vector<int32_t>* out) {
        out->assign(size_t(K) * S, -1);
        std::vector<uint32_t> slots(S);
        for (uint32_t i = 0; i < S; ++i) ST(pool.acquire_any_slot(&slots[i]));
        std::vector<NcSeqInput> in(S);
        std::vector<int32_t>    hoff(S);
        int32_t                 off = 0;
        for (uint32_t i = 0; i < S; ++i) {
            in[i].slot   = slots[i];
            in[i].tokens = std::span<const int32_t>(prompts[i].data(), prompts[i].size());
            hoff[i]      = off;
            off += int32_t(prompts[i].size());
        }
        NcForwardRequest fr;
        fr.seqs = std::span<const NcSeqInput>(in.data(), in.size());
        NcForwardResult res;
        ST(graph->forward(fr, &res));

        std::vector<std::vector<int32_t>> pre_t(S), cat_t(S);
        std::vector<NcMtpSeq>             pre(S), cat(S);
        std::vector<uint32_t>             last(S);
        for (uint32_t i = 0; i < S; ++i) {
            const std::vector<int32_t>& p  = prompts[i];
            const uint32_t              P  = uint32_t(p.size());
            const uint32_t              p0 = P - n0;
            const int32_t               first = int32_t(3u + 5u * i);   // stand-in for the first sampled token
            pre_t[i].assign(p.begin() + 1, p.begin() + ptrdiff_t(p0) + 1);   // tokens 1 .. p0
            for (uint32_t j = 0; j < n0; ++j) cat_t[i].push_back(p0 + j + 1u < P ? p[p0 + j + 1u] : first);
            pre[i].slot = slots[i], pre[i].pos0 = 0, pre[i].h_row = hoff[i], pre[i].want_draft = false;
            pre[i].tokens = std::span<const int32_t>(pre_t[i].data(), pre_t[i].size());
            cat[i].slot = slots[i], cat[i].pos0 = p0, cat[i].h_row = hoff[i] + int32_t(p0), cat[i].want_draft = true;
            cat[i].tokens = std::span<const int32_t>(cat_t[i].data(), cat_t[i].size());
            last[i]       = p0 + n0 - 1u;
        }
        NcMtpRequest         mr;
        std::vector<int32_t> d(S, 0);
        mr.seqs = std::span<const NcMtpSeq>(pre.data(), pre.size());
        ST(graph->mtp_forward(mr, d));
        mr.seqs = std::span<const NcMtpSeq>(cat.data(), cat.size());
        if (chain) {
            ST(graph->mtp_forward_chain(mr, K, *out));
        } else {
            ST(graph->mtp_forward(mr, d));
            for (uint32_t i = 0; i < S; ++i) (*out)[i] = d[i];
            std::vector<NcMtpSeq> c(S);
            for (uint32_t k = 1; k < K; ++k) {
                for (uint32_t i = 0; i < S; ++i) {
                    c[i].slot       = slots[i];
                    c[i].pos0       = last[i] + k;
                    c[i].tokens     = std::span<const int32_t>(out->data() + size_t(k - 1u) * S + i, 1u);
                    c[i].h_row      = -1;
                    c[i].prev_seq   = i;
                    c[i].want_draft = true;
                }
                mr.seqs = std::span<const NcMtpSeq>(c.data(), c.size());
                ST(graph->mtp_forward(mr, d));
                for (uint32_t i = 0; i < S; ++i) (*out)[size_t(k) * S + i] = d[i];
            }
        }
        for (uint32_t i = 0; i < S; ++i) pool.free_slot(slots[i]);
    };

    uint32_t cases = 0, matched = 0;
    for (uint32_t S : {1u, 4u}) {
        for (uint32_t n0 = 1; n0 <= 4u; ++n0) {
            std::vector<int32_t> seq, ch0, ch1;
            run(S, n0, false, &seq);
            run(S, n0, true, &ch0);
            run(S, n0, true, &ch1);   // second chain run: HipGraph capture / replay path
            bool in_vocab = true;
            for (int32_t t : seq) in_vocab = in_vocab && t >= 0 && uint32_t(t) < D.vocab_size;
            CHECK(in_vocab, "tp=%u S=%u n0=%u: sequential draft id out of range", tp, S, n0);
            CHECK(ch0 == seq, "tp=%u S=%u n0=%u: mtp_forward_chain drafts != sequential mtp_forward drafts", tp, S, n0);
            CHECK(ch1 == seq, "tp=%u S=%u n0=%u: mtp_forward_chain (replay) drafts != sequential drafts", tp, S, n0);
            ++cases;
            matched += (ch0 == seq && ch1 == seq) ? 1u : 0u;
        }
    }
    std::printf("  tp=%u mtp_forward_chain(depth 3) vs sequential mtp_forward: %u / %u cases bitwise identical\n", tp,
                matched, cases);

    // [nc-w8-embed-host-chain] Zero-copy host_embed mtp_forward_chain vs VRAM embed_host=false (0-bit identical,
    // both eager 1st run and HipGraph replay 2nd run) + MAGNETO_NO_NC_W8_EMBED_HOST_CHAIN=1 rollback check.
    {
        auto host_emb = std::make_shared<std::vector<uint16_t>>();
        const HT& emb_t = M.at(std::string(NcNames::kEmbed));
        host_emb->resize(emb_t.f.size());
        for (size_t i = 0; i < emb_t.f.size(); ++i) (*host_emb)[i] = f2bf(emb_t.f[i]);

        std::vector<NemoChonkRankViews> eh_views(tp);
        for (uint32_t r = 0; r < tp; ++r) {
            ST(bind_uploaded(*gpus[r], tp == 1u ? M : shard(M, D, r), D, tp, false, &eh_views[r]));
            eh_views[r].embed      = DeviceView{};
            eh_views[r].host_embed = host_emb;
        }
        NemoChonkGraphOptions eho = o;
        eho.embed_host            = true;
        std::unique_ptr<NemoChonkGraph> eh_graph;
        ST(NemoChonkGraph::create(eho, D, std::span<HipDevice* const>(devs.data(), devs.size()), std::move(eh_views),
                                  {}, &eh_graph));
        NemoChonkStatePool& eh_pool = eh_graph->state_pool();

        auto run_eh = [&](uint32_t S, uint32_t n0, std::vector<int32_t>* out) {
            out->assign(size_t(K) * S, -1);
            std::vector<uint32_t> slots(S);
            for (uint32_t i = 0; i < S; ++i) ST(eh_pool.acquire_any_slot(&slots[i]));
            std::vector<NcSeqInput> in(S);
            std::vector<int32_t>    hoff(S);
            int32_t                 off = 0;
            for (uint32_t i = 0; i < S; ++i) {
                in[i].slot   = slots[i];
                in[i].tokens = std::span<const int32_t>(prompts[i].data(), prompts[i].size());
                hoff[i]      = off;
                off += int32_t(prompts[i].size());
            }
            NcForwardRequest fr;
            fr.seqs = std::span<const NcSeqInput>(in.data(), in.size());
            NcForwardResult res;
            ST(eh_graph->forward(fr, &res));

            std::vector<std::vector<int32_t>> pre_t(S), cat_t(S);
            std::vector<NcMtpSeq>             pre(S), cat(S);
            for (uint32_t i = 0; i < S; ++i) {
                const std::vector<int32_t>& p     = prompts[i];
                const uint32_t              P     = uint32_t(p.size());
                const uint32_t              p0    = P - n0;
                const int32_t               first = int32_t(3u + 5u * i);
                pre_t[i].assign(p.begin() + 1, p.begin() + ptrdiff_t(p0) + 1);
                for (uint32_t j = 0; j < n0; ++j) cat_t[i].push_back(p0 + j + 1u < P ? p[p0 + j + 1u] : first);
                pre[i].slot = slots[i], pre[i].pos0 = 0, pre[i].h_row = hoff[i], pre[i].want_draft = false;
                pre[i].tokens = std::span<const int32_t>(pre_t[i].data(), pre_t[i].size());
                cat[i].slot = slots[i], cat[i].pos0 = p0, cat[i].h_row = hoff[i] + int32_t(p0), cat[i].want_draft = true;
                cat[i].tokens = std::span<const int32_t>(cat_t[i].data(), cat_t[i].size());
            }
            NcMtpRequest         mr;
            std::vector<int32_t> d(S, 0);
            mr.seqs = std::span<const NcMtpSeq>(pre.data(), pre.size());
            ST(eh_graph->mtp_forward(mr, d));
            mr.seqs = std::span<const NcMtpSeq>(cat.data(), cat.size());
            ST(eh_graph->mtp_forward_chain(mr, K, *out));
            for (uint32_t i = 0; i < S; ++i) eh_pool.free_slot(slots[i]);
        };

        uint32_t eh_cases = 0, eh_matched = 0;
        for (uint32_t S : {1u, 4u}) {
            for (uint32_t n0 : {1u, 4u}) {
                std::vector<int32_t> ref_vram, eh_eager, eh_replay;
                run(S, n0, true, &ref_vram);
                run_eh(S, n0, &eh_eager);
                run_eh(S, n0, &eh_replay);   // HipGraph capture + replay
                run_eh(S, n0, &eh_replay);   // second replay
                CHECK(eh_eager == ref_vram,
                      "tp=%u S=%u n0=%u: embed_host mtp_forward_chain (eager) != VRAM embed_host=false", tp, S, n0);
                CHECK(eh_replay == ref_vram,
                      "tp=%u S=%u n0=%u: embed_host mtp_forward_chain (HipGraph replay) != VRAM embed_host=false", tp,
                      S, n0);
                ++eh_cases;
                eh_matched += (eh_eager == ref_vram && eh_replay == ref_vram) ? 1u : 0u;
            }
        }
        std::printf("  tp=%u embed_host=1 mtp_forward_chain (eager + HipGraph replay) vs VRAM: %u / %u 0-bit identical\n",
                    tp, eh_matched, eh_cases);
        eh_graph.reset();

        // Rollback check: MAGNETO_NO_NC_W8_EMBED_HOST_CHAIN=1 must return Unsupported cleanly.
        const char* prev_env = std::getenv("MAGNETO_NO_NC_W8_EMBED_HOST_CHAIN");
        std::string saved    = prev_env ? prev_env : "";
        const bool  had_env  = prev_env != nullptr;
        ::setenv("MAGNETO_NO_NC_W8_EMBED_HOST_CHAIN", "1", 1);
        std::vector<NemoChonkRankViews> rb_views(tp);
        for (uint32_t r = 0; r < tp; ++r) {
            ST(bind_uploaded(*gpus[r], tp == 1u ? M : shard(M, D, r), D, tp, false, &rb_views[r]));
            rb_views[r].embed      = DeviceView{};
            rb_views[r].host_embed = host_emb;
        }
        std::unique_ptr<NemoChonkGraph> rb_graph;
        ST(NemoChonkGraph::create(eho, D, std::span<HipDevice* const>(devs.data(), devs.size()), std::move(rb_views),
                                  {}, &rb_graph));
        if (had_env) ::setenv("MAGNETO_NO_NC_W8_EMBED_HOST_CHAIN", saved.c_str(), 1);
        else ::unsetenv("MAGNETO_NO_NC_W8_EMBED_HOST_CHAIN");

        uint32_t rbs = 0;
        ST(rb_graph->state_pool().acquire_any_slot(&rbs));
        NcSeqInput rb_in;
        rb_in.slot   = rbs;
        rb_in.tokens = std::span<const int32_t>(prompts[0].data(), prompts[0].size());
        NcForwardRequest rb_fr;
        rb_fr.seqs = std::span<const NcSeqInput>(&rb_in, 1u);
        NcForwardResult rb_res;
        ST(rb_graph->forward(rb_fr, &rb_res));
        const int32_t rb_tok = prompts[0][1];
        NcMtpSeq      rb_m;
        rb_m.slot   = rbs;
        rb_m.pos0   = 0;
        rb_m.tokens = std::span<const int32_t>(&rb_tok, 1u);
        rb_m.h_row  = 0;
        NcMtpRequest         rb_mr;
        rb_mr.seqs = std::span<const NcMtpSeq>(&rb_m, 1u);
        std::vector<int32_t> rb_out(K, -1);
        const Status         rb_st = rb_graph->mtp_forward_chain(rb_mr, K, rb_out);
        CHECK(rb_st.code == ErrorCode::Unsupported,
              "tp=%u: MAGNETO_NO_NC_W8_EMBED_HOST_CHAIN=1 expected Unsupported, got %d (%s)", tp, int(rb_st.code),
              rb_st.message.c_str());
        rb_graph->state_pool().free_slot(rbs);
    }

    // [R1] KV-only catch-up: the MTP layer's K / V / indexer-K rows must be bit-identical to the full step's for whole
    // prompts in one call, rows taken from the lazy stash, and the KV-only chain; two chunks are only comparable while every
    // call stays on the small-T GEMV path (T <= 16). Drafts may differ in rounding, so only their range is checked.
    {
        std::vector<PinnedBuffer> stage(tp);
        for (uint32_t r = 0; r < tp; ++r) ST(devs[r]->alloc_pinned(1u << 16, &stage[r]));
        enum class Mode { Full, KvOnly, TwoChunks, Stash, Chain };
        auto export_mtp_kv = [&](uint32_t S, Mode mode, std::vector<uint8_t>* out) {
            std::vector<uint32_t>             slots(S);
            std::vector<NcSeqInput>           in(S);
            std::vector<std::vector<int32_t>> toks(S);
            std::vector<NcMtpSeq>             q(S);
            uint32_t                          off = 0;
            for (uint32_t i = 0; i < S; ++i) {
                ST(pool.acquire_any_slot(&slots[i]));
                in[i].slot   = slots[i];
                in[i].tokens = std::span<const int32_t>(prompts[i].data(), prompts[i].size());
                toks[i].assign(prompts[i].begin() + 1, prompts[i].end());
                toks[i].push_back(int32_t(3u + 5u * i));
                q[i].slot = slots[i], q[i].pos0 = 0, q[i].h_row = int32_t(off), q[i].want_draft = true;
                q[i].tokens = std::span<const int32_t>(toks[i].data(), toks[i].size());
                off += uint32_t(prompts[i].size());
            }
            NcForwardRequest fr;
            fr.seqs = std::span<const NcSeqInput>(in.data(), in.size());
            NcForwardResult res;
            ST(graph->forward(fr, &res));
            NcMtpRequest         mr;
            std::vector<int32_t> d(size_t(K) * S, 0);
            mr.kv_only = mode != Mode::Full;
            if (mode == Mode::TwoChunks) {   // only the 2nd chunk drafts
                std::vector<NcMtpSeq> c = q;
                for (NcMtpSeq& m : c) {
                    m.tokens     = m.tokens.first(m.tokens.size() / 2u);
                    m.want_draft = false;
                }
                mr.seqs = std::span<const NcMtpSeq>(c.data(), c.size());
                ST(graph->mtp_forward(mr, d));
                for (uint32_t i = 0; i < S; ++i) {
                    const size_t h = c[i].tokens.size();
                    q[i].tokens    = q[i].tokens.subspan(h);
                    q[i].pos0      = uint32_t(h);
                    q[i].h_row += int32_t(h);
                }
            } else if (mode == Mode::Stash) {
                std::vector<NcMtpStash> st;
                for (NcMtpSeq& m : q) {
                    const uint32_t n = std::min<uint32_t>(3u, uint32_t(m.tokens.size()) - 1u);
                    st.push_back({m.slot, uint32_t(m.h_row), n, 0u});
                    m.stash_rows = n;
                    m.h_row += int32_t(n);
                }
                ST(graph->mtp_stash(st));
            }
            mr.seqs = std::span<const NcMtpSeq>(q.data(), q.size());
            if (mode == Mode::Chain) {
                ST(graph->mtp_forward_chain(mr, K, d));
            } else {
                ST(graph->mtp_forward(mr, d));
            }
            for (int32_t t : d) CHECK(t >= 0 && uint32_t(t) < D.vocab_size, "tp=%u kv_only: draft id out of range", tp);
            for (uint32_t i = 0; i < S; ++i) {
                const uint32_t       len = pool.seq_len(slots[i]);
                std::vector<uint8_t> pl(pool.prefix_payload_bytes(len));
                ST(pool.export_slot_prefix(slots[i], stage, pl));
                // The MTP layer is the last DSA layer of the payload.
                const uint64_t layer = (pl.size() - pool.prefix_payload_bytes(0u)) / pool.config().num_dsa_layers;
                out->insert(out->end(), pl.end() - ptrdiff_t(layer), pl.end());
                pool.free_slot(slots[i]);
            }
        };
        auto mtp_kv = [&](uint32_t S, Mode mode) {
            std::vector<uint8_t> v;
            export_mtp_kv(S, mode, &v);
            return v;
        };
        for (uint32_t S : {1u, 4u}) {
            const std::vector<uint8_t> ref = mtp_kv(S, Mode::Full);
            const bool any = std::any_of(ref.begin(), ref.end(), [](uint8_t b) { return b != 0u; });
            CHECK(any, "tp=%u S=%u: empty MTP KV", tp, S);
            CHECK(mtp_kv(S, Mode::KvOnly) == ref, "tp=%u S=%u: KV-only MTP KV != full step", tp, S);
            CHECK(mtp_kv(S, Mode::Stash) == ref, "tp=%u S=%u: KV-only MTP KV from the stash != full step", tp, S);
            CHECK(mtp_kv(S, Mode::Chain) == ref, "tp=%u S=%u: KV-only chain MTP KV != full step", tp, S);
            uint32_t rows = 0;
            for (uint32_t i = 0; i < S; ++i) rows += uint32_t(prompts[i].size());
            const std::vector<uint8_t> two = mtp_kv(S, Mode::TwoChunks);
            if (rows <= 16u) {
                CHECK(two == ref, "tp=%u S=%u: two-chunk KV-only MTP KV != full step", tp, S);
            }
        }
    }

    // API validation: out too small, chain_depth 0.
    {
        uint32_t s = 0;
        ST(pool.acquire_any_slot(&s));
        NcSeqInput q;
        q.slot   = s;
        q.tokens = std::span<const int32_t>(prompts[0].data(), prompts[0].size());
        NcForwardRequest fr;
        fr.seqs = std::span<const NcSeqInput>(&q, 1u);
        NcForwardResult res;
        ST(graph->forward(fr, &res));
        const int32_t tok = prompts[0][1];
        NcMtpSeq      m;
        m.slot   = s;
        m.pos0   = 0;
        m.tokens = std::span<const int32_t>(&tok, 1u);
        m.h_row  = 0;
        NcMtpRequest mr;
        mr.seqs = std::span<const NcMtpSeq>(&m, 1u);
        std::vector<int32_t> small(K - 1u, 0), zero(K, 0);
        CHECK(!graph->mtp_forward_chain(mr, K, small).ok(), "tp=%u: mtp_forward_chain accepted out < K * S", tp);
        CHECK(!graph->mtp_forward_chain(mr, 0u, zero).ok(), "tp=%u: mtp_forward_chain accepted chain_depth 0", tp);
        pool.free_slot(s);
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// (4) [R2] deep verify (R <= 8 rows of one sequence) vs R = 1 decode, KV-only HipGraph replay
// ---------------------------------------------------------------------------------------------------------------------
void ncr2_graph(const std::vector<Gpu*>& gpus, const HostModel& M, const NemoChonkDims& D, uint32_t max_tokens,
                uint32_t max_len, std::unique_ptr<NemoChonkGraph>* out) {
    const uint32_t                  tp = uint32_t(gpus.size());
    std::vector<NemoChonkRankViews> views(tp);
    std::vector<HipDevice*>         devs;
    for (uint32_t r = 0; r < tp; ++r) {
        devs.push_back(gpus[r]->dev.get());
        ST(bind_uploaded(*gpus[r], tp == 1u ? M : shard(M, D, r), D, tp, false, &views[r]));
    }
    NemoChonkGraphOptions o;
    o.tp = tp, o.max_slots = 4, o.max_model_len = max_len, o.max_tokens = max_tokens, o.logits_rows = 32, o.page_tokens = 16;
    o.num_kv_pages = 4u * (max_len / 16u), o.p2p_blocks = 4, o.p2p_spin_limit = tp == 2u ? (1ull << 28) : 0u;
    o.indexer_scores_bytes = uint64_t(8u) * o.max_model_len * 4u;
    o.moe_workspace_bytes  = mxfp4_moe_workspace_bytes(16u, D.moe_topk, D.expert_hidden_dim);
    o.mtp_depth            = 3;
    ST(NemoChonkGraph::create(o, D, std::span<HipDevice* const>(devs.data(), devs.size()), std::move(views), {}, out));
}

void ncr2_deep_verify_case(const std::vector<Gpu*>& gpus, const HostModel& M, const NemoChonkDims& D,
                           const std::vector<std::vector<int32_t>>& prompts) {
    const uint32_t                  tp = uint32_t(gpus.size());
    std::unique_ptr<NemoChonkGraph> graph;
    ncr2_graph(gpus, M, D, 64u, 64u, &graph);
    if (!graph || !graph->mtp_enabled()) {
        CHECK(false, "tp=%u deep verify: no MTP graph", tp);
        return;
    }
    NemoChonkStatePool& pool = graph->state_pool();
    CHECK(pool.config().spec_records_limit() == kNcTrainFreeMaxDepth, "tp=%u: spec_records_limit %u", tp,
          pool.config().spec_records_limit());
    struct In {
        uint32_t             slot = 0;
        std::vector<int32_t> toks;
        bool                 verify = false;
    };
    // One forward; `rows` = the F32 logits rows of every token (last token only for prompts).
    using Rows    = std::vector<std::vector<float>>;
    auto fwd_into = [&](const std::vector<In>& in, Rows& rows) {
        std::vector<NcSeqInput> q(in.size());
        for (size_t i = 0; i < in.size(); ++i) {
            q[i].slot = in[i].slot, q[i].verify = q[i].all_logits = in[i].verify;
            q[i].tokens = std::span<const int32_t>(in[i].toks.data(), in[i].toks.size());
        }
        NcForwardRequest fr;
        fr.seqs = std::span<const NcSeqInput>(q.data(), q.size());
        NcForwardResult res;
        ST(graph->forward(fr, &res));
        CHECK(res.num_logit_rows == rows.size(), "tp=%u: %u logits rows, expected %zu", tp, res.num_logit_rows, rows.size());
        for (uint32_t k = 0; k < rows.size(); ++k) ST(graph->logits_row(k, rows[k]));
    };
    auto fwd = [&](const std::vector<In>& in) {   // rows stay zero after a failed (and reported) forward
        size_t n = 0;
        for (const In& x : in) n += x.verify ? x.toks.size() : 1u;
        Rows rows(n, std::vector<float>(D.vocab_size, 0.0f));
        fwd_into(in, rows);
        return rows;
    };
    const auto argmax = [](const std::vector<float>& v) { return int32_t(std::max_element(v.begin(), v.end()) - v.begin()); };
    auto prefill = [&](uint32_t p) {
        uint32_t     s  = 0;
        const Status as = pool.acquire_any_slot(&s);
        CHECK(as.ok(), "tp=%u: no free slot", tp);
        (void)fwd({In{s, prompts[p], false}});
        return s;
    };
    // R = 1 references: toks[p][i] is fed at step i and yields ref[p][i].
    constexpr uint32_t                           N = 10;
    std::array<std::vector<int32_t>, 2>            toks;
    std::array<Rows, 2>                          ref;
    for (uint32_t p = 0; p < 2u; ++p) {
        const uint32_t s = prefill(p);
        toks[p].push_back(int32_t(5u + p));
        for (uint32_t i = 0; i < N; ++i) {
            ref[p].push_back(fwd({In{s, {toks[p][i]}, false}})[0]);
            toks[p].push_back(argmax(ref[p][i]));
        }
        pool.free_slot(s);
    }
    const auto head = [&](uint32_t p, uint32_t n) { return std::vector<int32_t>(toks[p].begin(), toks[p].begin() + ptrdiff_t(n)); };
    uint32_t   cases = 0;
    for (uint32_t R = 5; R <= 8u; ++R) {
        for (uint32_t a : {1u, 4u, R}) {   // eager warm-up, capture + replay, replay
            const uint32_t s    = prefill(0u);
            const uint32_t P    = pool.seq_len(s);
            const auto     rows = fwd({In{s, head(0u, R), true}});
            for (uint32_t j = 0; j < R; ++j) CHECK(ncw4_bits_eq(rows[j], ref[0][j]), "tp=%u R=%u row %u != R=1 logits", tp, R, j);
            ST(graph->accept(s, P + a, a));
            const auto next = fwd({In{s, {toks[0][a]}, false}});   // recurrent state + KV after the accepted prefix
            CHECK(ncw4_bits_eq(next[0], ref[0][a]), "tp=%u R=%u accept %u: next step != R=1 logits", tp, R, a);
            pool.free_slot(s);
            ++cases;
        }
    }
    for (uint32_t it = 0; it < 3u; ++it) {   // two deep sequences: 8 + 6 rows use all 12 shared records
        const uint32_t s0 = prefill(0u), s1 = prefill(1u);
        const uint32_t P0 = pool.seq_len(s0), P1 = pool.seq_len(s1);
        const auto     rows = fwd({In{s0, head(0u, 8u), true}, In{s1, head(1u, 6u), true}});
        for (uint32_t j = 0; j < 8u; ++j) CHECK(ncw4_bits_eq(rows[j], ref[0][j]), "tp=%u c=2 seq 0 row %u != R=1", tp, j);
        for (uint32_t j = 0; j < 6u; ++j) CHECK(ncw4_bits_eq(rows[8u + j], ref[1][j]), "tp=%u c=2 seq 1 row %u != R=1", tp, j);
        ST(graph->accept(s0, P0 + 8u, 8u));
        ST(graph->accept(s1, P1 + 5u, 5u));
        const auto next = fwd({In{s0, {toks[0][8]}, false}, In{s1, {toks[1][5]}, false}});
        CHECK(ncw4_bits_eq(next[0], ref[0][8]) && ncw4_bits_eq(next[1], ref[1][5]), "tp=%u c=2: next step != R=1", tp);
        pool.free_slot(s0);
        pool.free_slot(s1);
        ++cases;
    }
    CHECK(pool.metrics().spec_leases_free == pool.metrics().spec_leases, "tp=%u: leaked speculative records", tp);

    // KV-only catch-up without drafts: eager warm-up, then HipGraph replays; the MTP KV must not change by a bit.
    std::vector<uint8_t>      kv_ref;
    std::vector<PinnedBuffer> stage(tp);
    for (uint32_t r = 0; r < tp; ++r) ST(gpus[r]->dev->alloc_pinned(1u << 16, &stage[r]));
    const NemoChonkGraphMetrics m0 = graph->metrics();
    for (uint32_t it = 0; it < 4u; ++it) {
        const uint32_t       s = prefill(0u);
        std::vector<int32_t> t(prompts[0].begin() + 1, prompts[0].end());
        t.push_back(5);
        NcMtpSeq q;
        q.slot = s, q.pos0 = 0u, q.h_row = 0, q.want_draft = false;
        q.tokens = std::span<const int32_t>(t.data(), t.size());
        NcMtpRequest mr;
        mr.seqs    = std::span<const NcMtpSeq>(&q, 1u);
        mr.kv_only = true;
        ST(graph->mtp_forward(mr, {}));
        std::vector<uint8_t> pl(pool.prefix_payload_bytes(pool.seq_len(s)));
        ST(pool.export_slot_prefix(s, stage, pl));
        if (it == 0u) kv_ref = pl;
        else CHECK(pl == kv_ref, "tp=%u: KV-only HipGraph run %u != eager MTP KV", tp, it);
        pool.free_slot(s);
    }
    const NemoChonkGraphMetrics m1 = graph->metrics();
    CHECK(m1.hip_graph_hits >= m0.hip_graph_hits + 3u && m1.mtp_eager_ineligible == m0.mtp_eager_ineligible,
          "tp=%u: KV-only catch-ups did not replay", tp);
    std::printf("  tp=%u deep verify R = 5..8 and 8 + 6 rows vs R = 1: %u cases; KV-only replay checked\n", tp, cases);
}

// (5) [R2] prefill with the MoE AllReduces on the auxiliary stream vs the serial order: 0-bit streams and logits.
void ncr2_overlap_case(Gpu& g0, Gpu& g1, const HostModel& M, const NemoChonkDims& D) {
    constexpr uint32_t   T = 320;   // >= 256 rows: the bulk copy-engine channel
    Rng                  rng(0x52F0);
    std::vector<int32_t> toks(T);
    for (int32_t& t : toks) t = int32_t(3u + rng.next() % (D.vocab_size - 3u));
    std::array<std::vector<float>, 2> streams, logits;
    const char*                       env   = "MAGNETO_NO_NC_R2_PF_OVERLAP";
    const char*                       old   = std::getenv(env);
    const std::string                 saved = old != nullptr ? old : "";
    for (uint32_t on = 0; on < 2u; ++on) {
        ::setenv(env, on != 0u ? "0" : "1", 1);
        std::unique_ptr<NemoChonkGraph> graph;
        // prefill_chunk >= 2048 ensures tiny_dims payload (2048 * (dim + lat) * 2 = 1.31 MiB) >= kP2PBulkMinSlotBytes (1 MiB)
        // so the P2P bulk channel is allocated and the overlap path actually executes at T = 320.
        ncr2_graph({&g0, &g1}, M, D, 2048u, 2048u + 64u, &graph);
        if (!graph) continue;
        for (uint32_t it = 0; it < 8u; ++it) {
            uint32_t s = 0;
            ST(graph->state_pool().acquire_any_slot(&s));
            NcSeqInput q;
            q.slot = s, q.tokens = std::span<const int32_t>(toks.data(), toks.size());
            NcForwardRequest fr;
            fr.seqs = std::span<const NcSeqInput>(&q, 1u);
            NcForwardResult res;
            ST(graph->forward(fr, &res));
            std::vector<float> st, lg(D.vocab_size);
            ST(graph->download_streams(&st));
            ST(graph->logits_row(0u, lg));
            if (it == 0u) streams[on] = st, logits[on] = lg;
            CHECK(ncw4_bits_eq(st, streams[0]) && ncw4_bits_eq(lg, logits[0]), "prefill overlap=%u run %u != serial", on, it);
            graph->state_pool().free_slot(s);
        }
        CHECK((graph->metrics().prefill_overlap_blocks > 0u) == (on != 0u), "prefill overlap=%u: %llu overlapped blocks", on,
              (unsigned long long)graph->metrics().prefill_overlap_blocks);
        graph.reset();
    }
    if (old != nullptr) ::setenv(env, saved.c_str(), 1);
    else ::unsetenv(env);
    std::printf("  tp=2 prefill AllReduce overlap vs serial (T = %u, 8 runs each) checked\n", T);

    // [R3] shared_out aux-stream overlap ON vs OFF (0-bit identical streams and logits).
    const char*       sh_env   = "MAGNETO_NO_NC_R3_SHARED_AR_OVL";
    const char*       sh_old   = std::getenv(sh_env);
    const std::string sh_saved = sh_old != nullptr ? sh_old : "";
    std::array<std::vector<float>, 2> sh_streams, sh_logits;
    for (uint32_t on = 0; on < 2u; ++on) {
        ::setenv(sh_env, on != 0u ? "0" : "1", 1);
        std::unique_ptr<NemoChonkGraph> graph;
        ncr2_graph({&g0, &g1}, M, D, 2048u, 2048u + 64u, &graph);
        if (!graph) continue;
        uint32_t s = 0;
        ST(graph->state_pool().acquire_any_slot(&s));
        NcSeqInput q;
        q.slot = s, q.tokens = std::span<const int32_t>(toks.data(), toks.size());
        NcForwardRequest fr;
        fr.seqs = std::span<const NcSeqInput>(&q, 1u);
        NcForwardResult res;
        ST(graph->forward(fr, &res));
        sh_logits[on].resize(D.vocab_size);
        ST(graph->download_streams(&sh_streams[on]));
        ST(graph->logits_row(0u, sh_logits[on]));
        CHECK(graph->metrics().prefill_overlap_blocks > 0u, "r3 shared_ar_ovl=%u: expected overlap blocks > 0", on);
        graph->state_pool().free_slot(s);
        graph.reset();
    }
    CHECK(ncw4_bits_eq(sh_streams[0], sh_streams[1]) && ncw4_bits_eq(sh_logits[0], sh_logits[1]),
          "r3 shared_ar_ovl ON != OFF (streams/logits differ)");
    if (sh_old != nullptr) ::setenv(sh_env, sh_saved.c_str(), 1);
    else ::unsetenv(sh_env);
    std::printf("  tp=2 r3 shared_out aux-stream AR overlap ON vs OFF (T = %u): 0-bit identical\n", T);
}

// (6) [R3] GDP projection concat ([wq|wk|wv|wo_gate] FP8 + [w_decay|w_beta] BF16) inside NemoChonkGraph:
//     FP8 [wq|wk|wv|wo_gate] concat vs 4 separate FP8 GEMMs + pack_qkv is 0-bit identical at T = 64;
//     with [w_decay|w_beta] concat added, prefill matches within BF16 rounding and decode stays 0-bit identical.
void ncr3_gdp_concat_case(Gpu& g, const HostModel& M, const NemoChonkDims& D) {
    constexpr uint32_t   T = 64u;
    Rng                  rng(0x52334743u);
    std::vector<int32_t> toks(T);
    for (int32_t& t : toks) t = int32_t(3u + rng.next() % (D.vocab_size - 3u));

    auto run_graph = [&](bool with_db, bool concat_on, std::vector<float>* pf_st, std::vector<float>* pf_lg,
                         std::vector<float>* dec_lg) {
        const char*       env   = "MAGNETO_NO_NC_R3_GDP_CONCAT";
        const char*       old   = std::getenv(env);
        const std::string saved = old != nullptr ? old : "";
        ::setenv(env, concat_on ? "0" : "1", 1);

        NemoChonkRankViews rv;
        ST(bind_uploaded(g, M, D, 1u, false, &rv));
        const uint32_t dm = D.dim;
        for (const NcBlock& b : D.blocks) {
            if (b.mixer != NcMixerKind::Gdp) continue;
            NcBlockViews&  v  = rv.blocks[b.block_idx];
            const uint32_t qd = D.gdp_q_dim_local(1u), kd = D.gdp_k_dim_local(1u), vd = D.gdp_v_dim_local(1u);
            const uint32_t od = D.gdp_o_dim_local(1u), C = qd + kd + vd;
            const uint64_t Ntot = uint64_t(C) + od;
            const uint64_t qb   = nc_moe_align256(Ntot * dm), sb = nc_moe_align256(Ntot * 4u);
            const DeviceView buf   = galloc(g, qb + sb);
            const DeviceView q_all = buf.slice(0u, Ntot * dm);
            const DeviceView s_all = buf.slice(qb, Ntot * 4u);
            const uint64_t   o_q = 0u, o_k = qd, o_v = uint64_t(qd) + kd, o_g = C;
            ST(launch_nc_fp8_quantize_rows(g.st(), v.gdp_wq, q_all.slice(o_q * dm, uint64_t(qd) * dm),
                                           s_all.slice(o_q * 4u, uint64_t(qd) * 4u), qd, dm));
            ST(launch_nc_fp8_quantize_rows(g.st(), v.gdp_wk, q_all.slice(o_k * dm, uint64_t(kd) * dm),
                                           s_all.slice(o_k * 4u, uint64_t(kd) * 4u), kd, dm));
            ST(launch_nc_fp8_quantize_rows(g.st(), v.gdp_wv, q_all.slice(o_v * dm, uint64_t(vd) * dm),
                                           s_all.slice(o_v * 4u, uint64_t(vd) * 4u), vd, dm));
            ST(launch_nc_fp8_quantize_rows(g.st(), v.gdp_wo_gate, q_all.slice(o_g * dm, uint64_t(od) * dm),
                                           s_all.slice(o_g * 4u, uint64_t(od) * 4u), od, dm));
            v.gdp_wq = v.gdp_wk = v.gdp_wv = v.gdp_wo_gate = DeviceView{};
            v.gdp_wqkvg_q        = NcQuantView{q_all, s_all};
            v.q[kNcLinGdpWq]     = NcQuantView{q_all.slice(o_q * dm, uint64_t(qd) * dm), s_all.slice(o_q * 4u, uint64_t(qd) * 4u)};
            v.q[kNcLinGdpWk]     = NcQuantView{q_all.slice(o_k * dm, uint64_t(kd) * dm), s_all.slice(o_k * 4u, uint64_t(kd) * 4u)};
            v.q[kNcLinGdpWv]     = NcQuantView{q_all.slice(o_v * dm, uint64_t(vd) * dm), s_all.slice(o_v * 4u, uint64_t(vd) * 4u)};
            v.q[kNcLinGdpWoGate] = NcQuantView{q_all.slice(o_g * dm, uint64_t(od) * dm), s_all.slice(o_g * 4u, uint64_t(od) * 4u)};
            if (with_db) {
                const uint32_t   nh = D.gdp_heads_local(1u), hr = D.gdp_householder;
                const uint64_t   dd = uint64_t(nh) * dm * 2u, bb = uint64_t(nh) * hr * dm * 2u;
                const DeviceView db = galloc(g, dd + bb);
                ST(g.st().copy_d2d_async(v.gdp_w_decay, db.slice(0u, dd), dd));
                ST(g.st().copy_d2d_async(v.gdp_w_beta, db.slice(dd, bb), bb));
                v.gdp_w_db    = db;
                v.gdp_w_decay = db.slice(0u, dd);
                v.gdp_w_beta  = db.slice(dd, bb);
            }
        }
        ST(g.st().synchronize());

        NemoChonkGraphOptions o;
        o.tp = 1u, o.max_slots = 2u, o.max_model_len = 128u, o.max_tokens = 128u, o.logits_rows = 16u;
        o.page_tokens = 16u, o.num_kv_pages = 32u;
        o.indexer_scores_bytes = uint64_t(8u) * o.max_model_len * 4u;
        o.moe_workspace_bytes  = mxfp4_moe_workspace_bytes(16u, D.moe_topk, D.expert_hidden_dim);
        std::vector<NemoChonkRankViews> views;
        views.push_back(std::move(rv));
        HipDevice*                      dev = g.dev.get();
        std::unique_ptr<NemoChonkGraph> graph;
        ST(NemoChonkGraph::create(o, D, std::span<HipDevice* const>(&dev, 1u), std::move(views), {}, &graph));
        if (old != nullptr) ::setenv(env, saved.c_str(), 1);
        else ::unsetenv(env);
        if (!graph) return;

        uint32_t s = 0;
        ST(graph->state_pool().acquire_any_slot(&s));
        NcSeqInput q;
        q.slot = s, q.tokens = std::span<const int32_t>(toks.data(), toks.size());
        NcForwardRequest fr;
        fr.seqs = std::span<const NcSeqInput>(&q, 1u);
        NcForwardResult res;
        ST(graph->forward(fr, &res));
        pf_lg->resize(D.vocab_size);
        ST(graph->download_streams(pf_st));
        ST(graph->logits_row(0u, *pf_lg));

        const int32_t next_tok = 7;
        q.tokens               = std::span<const int32_t>(&next_tok, 1u);
        ST(graph->forward(fr, &res));
        dec_lg->resize(D.vocab_size);
        ST(graph->logits_row(0u, *dec_lg));
        graph->state_pool().free_slot(s);
    };

    std::vector<float> st0, lg0, dl0, st1, lg1, dl1, st2, lg2, dl2;
    run_graph(false, false, &st0, &lg0, &dl0);
    run_graph(false, true, &st1, &lg1, &dl1);
    CHECK(ncw4_bits_eq(st0, st1) && ncw4_bits_eq(lg0, lg1) && ncw4_bits_eq(dl0, dl1),
          "r3 gdp [wq|wk|wv|wo_gate] concat != unfused (not 0-bit identical)");

    run_graph(true, true, &st2, &lg2, &dl2);
    const Diff d_pf = diff(lg2, lg0, lg0.size());
    CHECK(d_pf.nonfinite == 0u && d_pf.max_abs < 2e-2,
          "r3 gdp concat (+w_db): prefill max_abs=%.3e nonfinite=%llu", d_pf.max_abs,
          (unsigned long long)d_pf.nonfinite);
    std::printf("  r3 gdp concat graph (T=%u): qkvg 0-bit identical; +w_db max_abs=%.3e\n", T, d_pf.max_abs);
}

void test_nc_w4_mtp_chain(Gpu& g0, Gpu* g1) {
    ncw4_test_gather(g0);
    g0.keep.clear();
    ncw4_test_advance(g0);
    g0.keep.clear();

    const NemoChonkDims D = tiny_dims();
    HostModel           M = make_tiny(D, 42);
    add_tiny_mtp(M, D, 77);
    Rng rng(0x57A3);
    // Ragged prompts of 7..10 tokens (sum 34 <= max_tokens): catch-up + chain positions straddle index_topk = 8.
    std::vector<std::vector<int32_t>> prompts(4);
    for (uint32_t i = 0; i < 4u; ++i) {
        prompts[i].resize(7u + i);
        for (int32_t& t : prompts[i]) t = int32_t(3u + rng.next() % (D.vocab_size - 3u));
    }
    ncw4_chain_graph_case({&g0}, M, D, prompts);
    g0.keep.clear();
    ncr2_deep_verify_case({&g0}, M, D, prompts);
    g0.keep.clear();
    ncr3_gdp_concat_case(g0, M, D);
    g0.keep.clear();
    if (g1 != nullptr && D.validate(2).ok()) {
        ncw4_chain_graph_case({&g0, g1}, M, D, prompts);
        g0.keep.clear();
        g1->keep.clear();
        ncr2_deep_verify_case({&g0, g1}, M, D, prompts);
        g0.keep.clear();
        g1->keep.clear();
        ncr2_overlap_case(g0, *g1, M, D);
        g0.keep.clear();
        g1->keep.clear();
    } else {
        std::printf("  SKIP tp=2 mtp_forward_chain case: no second GPU\n");
    }
}
