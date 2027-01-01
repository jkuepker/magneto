// models/nemochonk/tests/test_nc_w6_prefix_cache.inc — NemoChonk hybrid RAM / SSD prefix cache (GPU property test).
//
// Wiring (test_nemochonk_kernels_gpu.cpp): include next to the other Wave .inc suites, inside the anonymous namespace
// (needs Gpu, CHECK, ST, Rng, tiny_dims / make_tiny / add_tiny_mtp / shard / bind_uploaded), and register
//   {"nc_w6_prefix_cache", [&] { test_nc_w6_prefix_cache(g0, g1p); }},
//
// Property: for TP = 1 / 2 x KV bf16 / fp8 x spec off / mtp,
//   COLD (prefill [0, N), capture, prefill [N, L), decode) == RAM restore == SSD restore
// bit for bit (suffix logits and generated ids), with the slot and its pages dirtied by another sequence in between.
// The cold path is split at N like the warm one: prefill kernels are not bit-invariant to the chunking.

} // namespace

#include "nemochonk_prefix_cache.hpp"

#include <bit>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <stdlib.h>
#include <unistd.h>

namespace {

constexpr uint32_t kW6Gen = 6;

struct W6Run {
    std::vector<uint32_t> logit_bits;   // last-row logits of every prefill segment after the restore point
    std::vector<int32_t>  ids;          // greedy tokens
    bool operator==(const W6Run&) const = default;
};

struct W6Ctx {
    NemoChonkGraph* graph = nullptr;
    bool            mtp   = false;
    uint32_t        V     = 0;
};

// Teacher-forced prefill of toks[from, to) on `slot` (+ MTP catch-up with shifted tokens). Appends the last row's
// logits to `run` and returns the greedy next token (and, with mtp, the first draft).
void w6_prefill(W6Ctx& c, uint32_t slot, const std::vector<int32_t>& toks, uint32_t from, uint32_t to, W6Run* run,
                int32_t* next, int32_t* draft) {
    const uint32_t n = to - from;
    NcSeqInput     q;
    q.slot   = slot;
    q.tokens = std::span<const int32_t>(toks.data() + from, n);
    NcForwardRequest req;
    req.seqs = std::span<const NcSeqInput>(&q, 1u);
    NcForwardResult res;
    ST(c.graph->forward(req, &res));
    std::vector<float> row(c.V);
    ST(c.graph->logits_row(0, row));
    for (float v : row) run->logit_bits.push_back(std::bit_cast<uint32_t>(v));
    *next = int32_t(std::max_element(row.begin(), row.end()) - row.begin());
    if (!c.mtp) return;
    std::vector<int32_t> shifted(n);
    for (uint32_t j = 0; j < n; ++j) shifted[j] = from + j + 1u < toks.size() ? toks[from + j + 1u] : *next;
    NcMtpSeq m;
    m.slot   = slot;
    m.pos0   = from;
    m.tokens = std::span<const int32_t>(shifted.data(), n);
    NcMtpRequest mr;
    mr.seqs = std::span<const NcMtpSeq>(&m, 1u);
    std::vector<int32_t> d(1, 0);
    ST(c.graph->mtp_forward(mr, d));
    *draft = d[0];
}

// Greedy continuation: one-token decode, or (mtp) verify [anchor, draft] + catch-up.
void w6_decode(W6Ctx& c, uint32_t slot, int32_t anchor, int32_t draft, W6Run* run) {
    NemoChonkStatePool& pool = c.graph->state_pool();
    std::vector<float>  row(c.V);
    run->ids.push_back(anchor);
    while (run->ids.size() < kW6Gen) {
        const uint32_t             base = pool.seq_len(slot);
        const std::array<int32_t, 2> in{anchor, draft};
        const uint32_t             R = c.mtp ? 2u : 1u;
        NcSeqInput                 q;
        q.slot       = slot;
        q.tokens     = std::span<const int32_t>(in.data(), R);
        q.verify     = c.mtp;
        q.all_logits = c.mtp;
        NcForwardRequest req;
        req.seqs = std::span<const NcSeqInput>(&q, 1u);
        NcForwardResult res;
        ST(c.graph->forward(req, &res));
        std::array<int32_t, 2> g{};
        for (uint32_t j = 0; j < R; ++j) {
            ST(c.graph->logits_row(j, row));
            g[j] = int32_t(std::max_element(row.begin(), row.end()) - row.begin());
        }
        uint32_t a = 1u;
        if (c.mtp) {
            a = draft == g[0] ? 2u : 1u;
            ST(c.graph->accept(slot, base + a, a));
        }
        for (uint32_t j = 0; j < a; ++j) run->ids.push_back(g[j]);
        anchor = g[a - 1u];
        if (c.mtp) {
            NcMtpSeq m;
            m.slot   = slot;
            m.pos0   = base;
            m.tokens = std::span<const int32_t>(g.data(), a);
            NcMtpRequest mr;
            mr.seqs = std::span<const NcMtpSeq>(&m, 1u);
            std::vector<int32_t> d(1, 0);
            ST(c.graph->mtp_forward(mr, d));
            draft = d[0];
        }
    }
    run->ids.resize(kW6Gen);
}

// Runs another sequence through a slot so the records / KV pages the next restore gets hold foreign data.
void w6_dirty(W6Ctx& c, const std::vector<int32_t>& junk) {
    NemoChonkStatePool& pool = c.graph->state_pool();
    uint32_t            slot = 0;
    ST(pool.acquire_any_slot(&slot));
    W6Run   r;
    int32_t next = 0, draft = 0;
    w6_prefill(c, slot, junk, 0u, uint32_t(junk.size()), &r, &next, &draft);
    pool.free_slot(slot);
}

void w6_case(std::vector<Gpu*> gpus, const HostModel& M, const NemoChonkDims& D, bool kv_fp8, bool mtp) {
    const uint32_t                  tp = uint32_t(gpus.size());
    std::vector<NemoChonkRankViews> views(tp);
    std::vector<HipDevice*>         devs;
    for (uint32_t r = 0; r < tp; ++r) {
        devs.push_back(gpus[r]->dev.get());
        ST(bind_uploaded(*gpus[r], tp == 1u ? M : shard(M, D, r), D, tp, false, &views[r]));
    }
    NemoChonkGraphOptions o;
    o.tp = tp, o.max_slots = 2, o.max_model_len = 1024, o.max_tokens = 320, o.logits_rows = 32, o.page_tokens = 256;
    o.num_kv_pages = 8, o.p2p_blocks = 4, o.p2p_spin_limit = tp == 2u ? (1ull << 28) : 0u;
    o.indexer_scores_bytes = uint64_t(8u) * o.max_model_len * 4u;
    o.moe_workspace_bytes  = mxfp4_moe_workspace_bytes(16u, D.moe_topk, D.expert_hidden_dim);
    o.kv_fp8               = kv_fp8;
    o.mtp_depth            = mtp ? 3u : 0u;
    std::unique_ptr<NemoChonkGraph> graph;
    ST(NemoChonkGraph::create(o, D, std::span<HipDevice* const>(devs.data(), devs.size()), std::move(views), {}, &graph));
    if (!graph) return;
    NemoChonkStatePool& pool = graph->state_pool();
    W6Ctx               c{graph.get(), mtp, D.vocab_size};

    char        tmpl[] = "/tmp/nc_w6_prefix_XXXXXX";
    const char* dir    = ::mkdtemp(tmpl);
    CHECK(dir != nullptr, "mkdtemp failed");
    if (dir == nullptr) return;

    NcPrefixCacheConfig pc;
    pc.ram_max_bytes = 64ull << 20;
    pc.ssd_dir       = dir;
    pc.ssd_max_bytes = 256ull << 20;
    pc.stage_bytes   = 64ull << 10;   // smaller than a KV page / GDP record: exercises the chunked staging
    pc.build_fp[0]   = 0x6D;
    pc.tp            = tp;
    pc.kv_fp8        = pool.config().kv_fp8;
    pc.mtp_layer     = mtp ? pool.config().num_dsa_layers - 1u : UINT32_MAX;
    auto make_cache  = [&](std::unique_ptr<NemoChonkPrefixCache>* out) {
        return NemoChonkPrefixCache::create(pc, std::span<HipDevice* const>(devs.data(), devs.size()), out);
    };

    Rng  rng(606u + tp + (kv_fp8 ? 10u : 0u));
    auto random_tokens = [&](uint32_t n) {
        std::vector<int32_t> v(n);
        for (int32_t& t : v) t = int32_t(3u + rng.next() % (D.vocab_size - 3u));
        return v;
    };
    const std::vector<int32_t> junk = random_tokens(300);
    const char*                kv   = kv_fp8 ? "fp8" : "bf16";
    const char*                spec = mtp ? "mtp" : "off";

    // Restores the longest prefix of `toks` and replays the rest (split at `splits`), expecting `want_n` tokens.
    auto warm = [&](NemoChonkPrefixCache& cache, const std::vector<int32_t>& toks, uint32_t want_n, bool from_ssd,
                    W6Run* run) {
        w6_dirty(c, junk);
        uint32_t slot = 0;
        ST(pool.acquire_any_slot(&slot));
        NcPrefixMatch m;
        ST(cache.lookup_and_restore(slot, toks, pool, &m));
        CHECK(m.matched_tokens == want_n, "tp=%u %s %s: matched %u != %u", tp, kv, spec, m.matched_tokens, want_n);
        CHECK(m.from_ssd == from_ssd && m.from_ram == !from_ssd, "tp=%u %s %s: tier ram=%d ssd=%d", tp, kv, spec,
              int(m.from_ram), int(m.from_ssd));
        CHECK(pool.seq_len(slot) == want_n, "tp=%u %s %s: seq_len %u != %u", tp, kv, spec, pool.seq_len(slot), want_n);
        if (m.matched_tokens == want_n) {
            int32_t next = 0, draft = 0;
            w6_prefill(c, slot, toks, want_n, uint32_t(toks.size()), run, &next, &draft);
            w6_decode(c, slot, next, draft, run);
        }
        pool.free_slot(slot);
    };

    // ---- partial / full pages: COLD == RAM == SSD ----
    for (const uint32_t N : {17u, 255u, 256u, 257u}) {
        const std::vector<int32_t>            toks = random_tokens(N + 9u);
        const std::span<const int32_t>        head(toks.data(), N);
        std::unique_ptr<NemoChonkPrefixCache> cache, reopened;
        ST(make_cache(&cache));
        W6Run cold_head, cold, ram, ssd;
        {
            uint32_t slot = 0;
            ST(pool.acquire_any_slot(&slot));
            int32_t next = 0, draft = 0;
            w6_prefill(c, slot, toks, 0u, N, &cold_head, &next, &draft);
            ST(cache->capture(slot, head, pool, mtp ? N : 0u));
            CHECK(cache->contains(head, mtp ? N : 0u), "tp=%u %s %s N=%u: not cached", tp, kv, spec, N);
            w6_prefill(c, slot, toks, N, N + 9u, &cold, &next, &draft);
            w6_decode(c, slot, next, draft, &cold);
            pool.free_slot(slot);
        }
        warm(*cache, toks, N, false, &ram);
        CHECK(ram == cold, "tp=%u %s %s N=%u: RAM restore differs from cold", tp, kv, spec, N);
        cache->flush();
        ST(make_cache(&reopened));
        CHECK(reopened->ssd_cache_on(), "ssd tier off");
        warm(*reopened, toks, N, true, &ssd);
        CHECK(ssd == cold, "tp=%u %s %s N=%u: SSD restore differs from cold", tp, kv, spec, N);
        const NcPrefixCacheStats a = cache->stats(), b = reopened->stats();
        CHECK(a.ram_hits == 1u && a.ssd_writes == 1u && b.ssd_hits == 1u && b.ssd_reads == 1u && b.ram_bytes > 0u,
              "tp=%u %s %s N=%u: stats ram_hits=%llu writes=%llu ssd_hits=%llu reads=%llu", tp, kv, spec, N,
              (unsigned long long)a.ram_hits, (unsigned long long)a.ssd_writes, (unsigned long long)b.ssd_hits,
              (unsigned long long)b.ssd_reads);

        // Strictness: the exact cached sequence itself is not a hit.
        uint32_t slot = 0;
        ST(pool.acquire_any_slot(&slot));
        NcPrefixMatch m;
        ST(cache->lookup_and_restore(slot, head, pool, &m));
        CHECK(m.matched_tokens != N, "tp=%u %s %s N=%u: non-strict prefix hit", tp, kv, spec, N);
        pool.free_slot(slot);
        std::filesystem::remove_all(dir);
    }

    // ---- multi-turn: N1 < N2, the second checkpoint is captured from a restored slot ----
    {
        constexpr uint32_t                    N1 = 40, N2 = 300, L = 309;
        const std::vector<int32_t>            toks = random_tokens(L);
        const std::vector<int32_t>            turn2(toks.begin(), toks.begin() + N2);
        std::unique_ptr<NemoChonkPrefixCache> cache, reopened;
        ST(make_cache(&cache));
        W6Run   scratch, cold, ram, ssd;
        int32_t next = 0, draft = 0;
        uint32_t slot = 0;
        ST(pool.acquire_any_slot(&slot));
        w6_prefill(c, slot, toks, 0u, N1, &scratch, &next, &draft);
        // Lagging MTP capture (like a finish-boundary checkpoint where the final step's a rows weren't fed to MTP):
        // restore must zero [N1 - 2, N1) and still allow subsequent turns to capture MTP rows >= N1.
        const uint32_t mtp_n1 = mtp ? (N1 - 2u) : 0u;
        ST(cache->capture(slot, std::span<const int32_t>(toks.data(), N1), pool, mtp_n1));
        pool.free_slot(slot);
        w6_dirty(c, junk);
        ST(pool.acquire_any_slot(&slot));
        NcPrefixMatch m;
        ST(cache->lookup_and_restore(slot, turn2, pool, &m));
        CHECK(m.matched_tokens == N1 && m.mtp_rows == mtp_n1, "tp=%u %s %s turn 2: matched %u mtp_rows %u", tp, kv, spec,
              m.matched_tokens, m.mtp_rows);
        w6_prefill(c, slot, toks, N1, N2, &scratch, &next, &draft);
        ST(cache->capture(slot, turn2, pool, mtp ? N2 : 0u));
        w6_prefill(c, slot, toks, N2, L, &cold, &next, &draft);
        w6_decode(c, slot, next, draft, &cold);
        pool.free_slot(slot);
        warm(*cache, toks, N2, false, &ram);
        cache->flush();
        ST(make_cache(&reopened));
        warm(*reopened, toks, N2, true, &ssd);
        CHECK(ram == cold && ssd == cold, "tp=%u %s %s multi-turn: restore differs from cold", tp, kv, spec);

        // ---- corrupted SSD payload: rejected by the checksum, clean miss, file dropped ----
        uint32_t files = 0;
        for (const auto& e : std::filesystem::recursive_directory_iterator(dir)) {
            if (e.path().extension() != ".ncpc") continue;
            std::fstream f(e.path(), std::ios::in | std::ios::out | std::ios::binary);
            f.seekg(std::streamoff(kSsdFileAlign + 5u));
            const char b = char(f.get() ^ 0x40);
            f.seekp(std::streamoff(kSsdFileAlign + 5u));
            f.put(b);
            ++files;
        }
        CHECK(files == 2u, "tp=%u %s %s: %u cache files != 2", tp, kv, spec, files);
        std::unique_ptr<NemoChonkPrefixCache> bad;
        ST(make_cache(&bad));
        ST(pool.acquire_any_slot(&slot));
        ST(bad->lookup_and_restore(slot, toks, pool, &m));
        const NcPrefixCacheStats st = bad->stats();
        CHECK(m.matched_tokens == 0u && pool.seq_len(slot) == 0u, "tp=%u %s %s: corrupt entry restored", tp, kv, spec);
        CHECK(st.misses == 1u && st.ssd_reads == 2u && st.ssd_bytes == 0u,
              "tp=%u %s %s corrupt: misses=%llu reads=%llu bytes=%llu", tp, kv, spec, (unsigned long long)st.misses,
              (unsigned long long)st.ssd_reads, (unsigned long long)st.ssd_bytes);
        pool.free_slot(slot);
    }
    std::filesystem::remove_all(dir);
    std::printf("  tp=%u kv=%s spec=%s prefix cache done\n", tp, kv, spec);
}

void test_nc_w6_prefix_cache(Gpu& g0, Gpu* g1) {
    const NemoChonkDims D = tiny_dims();
    HostModel           M = make_tiny(D, 42);
    add_tiny_mtp(M, D, 77);
    for (const bool mtp : {false, true}) {
        for (const bool fp8 : {false, true}) {
            (void)g0.dev->set_current();
            w6_case({&g0}, M, D, fp8, mtp);
            g0.keep.clear();
            if (g1 != nullptr && D.validate(2).ok()) {
                w6_case({&g0, g1}, M, D, fp8, mtp);
                g0.keep.clear();
                g1->keep.clear();
            }
        }
    }
}
