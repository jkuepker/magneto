// models/qwen4/tests/test_p30_fitq_dflash_ple.inc -- [p30] Phase 30 Slice A GPU property tests:
//   (A) FITQ rank-local EXACT argmax head (`launch_fitq_plain8_hs_pipeline`, the kernel behind
//       `Qwen4Graph::project_lm_head_argmax_fitq_rank` / the DFlash2 greedy head) vs the full exact Plain8 F32 lm_head argmax,
//   (B) HipGraph capture / replay invariance of that head,
//   (C) the optional TP = 2 cross-rank seed-threshold exchange (`FitqHsP2PSeed`, MAGNETO_FITQ_HS_P2P_SEED_P30),
//   (D) PLE host tables under MAGNETO_Q4_PLE_MADV_P30 (MADV_RANDOM arenas): byte-identical rows / scales and gather parity.
//
// NOT a standalone TU. Coordinator wiring in models/qwen4/tests/test_qwen4_kernels_gpu.cpp (INSIDE its anonymous namespace,
// after the last existing test include, i.e. right after `#include "test_p29w6_gqa_mhc.inc"`):
//     #include "test_p30_fitq_dflash_ple.inc"
// and in main(), after the last Phase 29 call:
//     test_p30_fitq_dflash_ple();
// Like test_p29w2_hs_p2p_seed.inc, this file closes / reopens the anonymous namespace once to include `qwen4/ple_host.hpp` and to
// declare the P30 knob hooks that have no public header (ple_host.hpp is frozen in P30).
// Helpers used from the host TU: CHECK, CHECK_OK, g_failures, gpu (`st`), sync, dalloc, dup, dl, upload_bytes, Rng, f2b, f2h_pos,
// rand_u32, HipGraphExec. Headers used (already included by that TU): "fitq_head_screen.hpp", "fitq_launchers.hpp".
//
// Asserts:
//   A. TP = 2 emulation on ONE GPU: a [2 * 8192, 2048] Plain8 lm_head split into two 8192-row shards, each with its own 4-bit (+ 2-bit)
//      HeadScreen tables + workspace (what Qwen4Graph builds per rank). 15 hidden rows through `launch_fitq_rotate_quant_a8`
//      (rot_in 1 and 128). Planted rows (rot_in 1): row A (identical bytes + scale) at shard-0 local ids 300 AND 5000 and shard-1
//      local id 100 -> an exact 3-way tie; row B only at shard-1 local id 7000. Rows m % 3 == 0 align with A (tie: shard-0 local
//      300 < 5000, merged global 300 = rank 0 wins the cross-rank tie), m % 3 == 1 align with B (winner rank 1), m % 3 == 2 iid.
//      For k in {1, 4, 8, 15} (k == 1 also through the 2-bit screen, as the graph passes it) and P25 dedup fallback off / on:
//        * per rank: rank-local id AND value bits == the exact host argmax of that shard (ties -> lower id), ids in [0, Vs);
//        * merged (larger value, ties -> rank 0 = lower global id): == the exact argmax of the FULL [16384, 2048] F32 lm_head
//          (host replica of `k_fitq_plain8_coalesced<true>`, bit-exact: only exact products and one rounded subtraction).
//   B. One graph = rotate_quant + both shards' pipelines (k = 8, rot_in 128), replayed 3x with new hidden rows uploaded to the same
//      fixed addresses: ids / value bits == the eager run on the same buffers.
//   C. FitqHsP2PSeed: knob override normalization, valid(), no-op cases (nullptr / invalid / override 0 / M > max_rows: zero extra
//      launches, identical outputs, seq untouched); staged two-rank exchange for k in {1, 4, 8, 15}: exactly one exchange launch per
//      rank, seq == 1, merged result == non-exchanged merge == full exact argmax, the winner rank's local output unchanged, per-row
//      candidate counts never grow (and drop to 0 on rank 0 for rows whose dominant token sits on rank 1); timeout (spin 256) and
//      future-epoch (poisoned payload) fall back to the local seed bit for bit; single-GPU loopback captured once, replayed 20x:
//      outputs == base, launches counted once, device seq == 20.
//   D. PleHostTables::from_int8row_host with MAGNETO_Q4_PLE_MADV_P30 forced ON and OFF: stored rows / scales byte-identical to the
//      input, `gather_bf16` == `emit_rows` == the scalar reference dequant per head, ON == OFF output; on Linux the arena VMA in
//      /proc/self/smaps carries `rr` (VM_RAND_READ) exactly when the knob is on (skipped if smaps is unreadable).

} // namespace

#include "qwen4/ple_host.hpp"

namespace magneto::qwen4 {
bool ple_madv_p30_enabled() noexcept;                        // ple_host.cpp ([P30], no public header)
void ple_set_madv_p30_override_for_test(int mode) noexcept;  // -1 = env, 0 = off, else on
} // namespace magneto::qwen4

namespace magneto::kernels {
void fitq_set_hs_dedup_p25_override_for_test(int mode);  // fitq_head_screen.hip (P25)
} // namespace magneto::kernels

namespace {
namespace p30fdp {

namespace fk = magneto::kernels;

constexpr uint32_t kK = 2048u, kVs = 8192u, kVt = 2u * kVs, kMmax = 15u;
constexpr uint32_t kRows = fk::kFitqPlain8HsMaxRows;
constexpr uint32_t kTieA0 = 300u, kTieA1 = 5000u, kTieA2 = 100u, kWinB = 7000u;  // planted local ids (A: 0, 0, 1; B: 1)
constexpr uint64_t al256(uint64_t b) { return (b + 255ULL) & ~255ULL; }
// White-box workspace offsets of `seed_bits` / `cand_cnt` (all regions before `u_buf`; independent of V / rows).
constexpr uint64_t kSeedOff = al256(uint64_t(kRows) * (fk::kFitqPlain8HsMaxK / 32u) * 4ULL) + al256(uint64_t(kRows) * 8ULL * 4ULL) +
                              al256(3ULL * kRows * 4ULL) + al256(uint64_t(kRows) * 512ULL * 4ULL) + 2ULL * al256(uint64_t(kRows) * 64ULL * 4ULL);
constexpr uint64_t kCandCntOff = kSeedOff + 2ULL * al256(uint64_t(kRows) * 4ULL);
static_assert(kSeedOff == 58112ULL, "FITQ HeadScreen workspace layout (seed_bits) changed");
static_assert(kMmax < kRows, "k = 1..15 greedy rows fit one HeadScreen chunk");
int g_msgs = 0;

inline uint32_t bits_of(float f) { uint32_t u = 0u; std::memcpy(&u, &f, 4); return u; }
inline float    f_of(uint32_t u) { float f = 0.0f; std::memcpy(&f, &u, 4); return f; }
// Exact FP16 -> FP32 for the positive normal halves produced by `f2h_pos`.
inline float h2f_pos(uint16_t h) {
    const int e = (h >> 10) & 0x1F;
    const int m = (h & 0x3FF) | 0x400;
    return std::ldexp(static_cast<float>(m), e - 25);
}
// `k_fitq_plain8_coalesced<true>` formula, left to right (both products exact; one rounded subtraction, two rounded multiplies).
inline float exact_logit(int32_t tot, int32_t suma, float tok_s, float sr) {
    const float centered = 256.0f * static_cast<float>(tot) - static_cast<float>(128 * 256) * static_cast<float>(suma);
    return centered * tok_s * sr;
}

void expect(bool ok, const char* what, uint32_t rot_in, uint32_t k, uint32_t m, const char* mode) {
    CHECK(ok);
    if (!ok && g_msgs++ < 32) {
        std::fprintf(stderr, "[p30] FAIL %s rot_in=%u k=%u row=%u mode=%s\n", what, rot_in, k, m, mode);
    }
}

struct Rank {
    DeviceBuffer p8, sr, q4, gs, beta, q2, beta2, ws, ids, vals;
};

struct Model {
    std::vector<uint8_t>  p8;  // [kVt, kK]
    std::vector<uint16_t> sr;  // [kVt]
    std::vector<float>    dir_a, dir_b;
    std::array<Rank, 2>   rk;
};

// Exact argmax (value, lower id on ties) of `n` finite logits.
inline std::pair<uint32_t, uint32_t> argmax_of(const float* row, uint32_t n) {
    uint32_t best = 0u;
    for (uint32_t v = 1u; v < n; ++v)
        if (row[v] > row[best]) best = v;
    return {best, bits_of(row[best])};
}

void build_model(Rng& r, Model& md) {
    void* st = gpu.st->native_handle();
    md.p8.resize(size_t(kVt) * kK);
    md.sr.resize(kVt);
    for (size_t i = 0; i < md.p8.size(); i += 8u) {
        const uint64_t u = r.u64();
        std::memcpy(&md.p8[i], &u, 8);
    }
    for (uint32_t i = 0; i < kVt; ++i) md.sr[i] = f2h_pos(0.05f + 0.30f * static_cast<float>(r.uni()));
    md.dir_a.resize(kK);
    md.dir_b.resize(kK);
    for (auto& d : md.dir_a) d = (r.below(2u) == 0u) ? 1.0f : -1.0f;
    for (auto& d : md.dir_b) d = (r.below(2u) == 0u) ? 1.0f : -1.0f;
    auto plant = [&](uint32_t grow, const std::vector<float>& dir) {
        for (uint32_t k = 0; k < kK; ++k) md.p8[size_t(grow) * kK + k] = static_cast<uint8_t>(128.0f + 100.0f * dir[k]);
        md.sr[grow] = f2h_pos(0.50f);  // strictly above every random row's scale (<= 0.35)
    };
    plant(kTieA0, md.dir_a);
    plant(kTieA1, md.dir_a);
    plant(kVs + kTieA2, md.dir_a);
    plant(kVs + kWinB, md.dir_b);

    const auto t4 = fk::fitq_plain8_hs_table_sizes(kVs, kK);
    const auto t2 = fk::fitq_plain8_hs2_table_sizes(kVs, kK);
    for (uint32_t q = 0; q < 2u; ++q) {
        const std::vector<uint8_t>  sub(md.p8.begin() + static_cast<std::ptrdiff_t>(q) * kVs * kK,
                                        md.p8.begin() + static_cast<std::ptrdiff_t>(q + 1u) * kVs * kK);
        const std::vector<uint16_t> ssr(md.sr.begin() + static_cast<std::ptrdiff_t>(q) * kVs,
                                        md.sr.begin() + static_cast<std::ptrdiff_t>(q + 1u) * kVs);
        Rank& k = md.rk[q];
        k.p8    = dup(sub);
        k.sr    = dup(ssr);
        k.q4    = dalloc(t4.q4_bytes);
        k.gs    = dalloc(t4.gscale_bytes);
        k.beta  = dalloc(t4.beta_bytes);
        k.q2    = dalloc(t2.q2_bytes);
        k.beta2 = dalloc(t2.beta_bytes);
        k.ws    = dalloc(fk::fitq_plain8_hs_workspace_bytes(kRows, kVs));  // what Qwen4Graph carves per rank (fhs_ws)
        k.ids   = dalloc(uint64_t(kRows) * 4u);
        k.vals  = dalloc(uint64_t(kRows) * 4u);
        fk::launch_fitq_plain8_hs_build(st, k.p8.dev_ptr(), k.sr.dev_ptr(), k.q4.dev_ptr(), k.gs.dev_ptr(), k.beta.dev_ptr(), kVs, kK);
        fk::launch_fitq_plain8_hs2_build(st, k.p8.dev_ptr(), k.gs.dev_ptr(), k.q2.dev_ptr(), k.beta2.dev_ptr(), kVs, kK);
    }
    sync();
}

// Hidden rows: m % 3 == 0 aligned with planted A, == 1 with planted B, == 2 iid (all BF16).
std::vector<uint16_t> make_hidden(Rng& r, const Model& md, uint32_t M) {
    std::vector<uint16_t> x(size_t(M) * kK);
    for (uint32_t m = 0; m < M; ++m) {
        for (uint32_t k = 0; k < kK; ++k) {
            const float g = static_cast<float>(r.gauss());
            const float v = (m % 3u == 0u) ? 2.5f * md.dir_a[k] + 0.05f * g : (m % 3u == 1u) ? 2.5f * md.dir_b[k] + 0.05f * g : g;
            x[size_t(m) * kK + k] = f2b(v);
        }
    }
    return x;
}

struct Act {
    DeviceBuffer x, sgn, a, amax, suma;
};

// Exact logits [M, kVt] of the full lm_head for the DOWNLOADED quantized activations.
std::vector<float> exact_logits(const Model& md, const Act& act, uint32_t M) {
    const auto a8   = dl<int8_t>(act.a.view(), size_t(M) * kK);
    const auto amax = dl<float>(act.amax.view(), M);
    const auto suma = dl<int32_t>(act.suma.view(), M);
    std::vector<float> out(size_t(M) * kVt);
    for (uint32_t m = 0; m < M; ++m) {
        const float   tok_s = (amax[m] / 127.0f) * (1.0f / 256.0f);
        const int8_t* a     = a8.data() + size_t(m) * kK;
        for (uint32_t v = 0; v < kVt; ++v) {
            const uint8_t* w   = md.p8.data() + size_t(v) * kK;
            int32_t        tot = 0;
            for (uint32_t k = 0; k < kK; ++k) tot += static_cast<int32_t>(a[k]) * static_cast<int32_t>(w[k]);
            out[size_t(m) * kVt + v] = exact_logit(tot, suma[m], tok_s, h2f_pos(md.sr[v]));
        }
    }
    return out;
}

struct Out {
    std::vector<int32_t>  id;
    std::vector<uint32_t> vb, seed, cand;
};

void launch_rank(Rank& k, const Act& act, uint32_t M, const fk::FitqHsP2PSeed* p2p) {
    const bool two_bit = (M == 1u);  // == Qwen4Graph::run_logits_head: the 2-bit screen tables for a single row
    fk::launch_fitq_plain8_hs_pipeline(gpu.st->native_handle(), act.a.dev_ptr(), act.amax.dev_ptr(), act.suma.dev_ptr(),
                                       k.p8.dev_ptr(), k.sr.dev_ptr(), k.q4.dev_ptr(), k.gs.dev_ptr(), k.beta.dev_ptr(),
                                       k.ws.dev_ptr(), k.ids.dev_ptr(), k.vals.dev_ptr(), M, kVs, kK,
                                       two_bit ? k.q2.dev_ptr() : nullptr, two_bit ? k.beta2.dev_ptr() : nullptr, p2p);
}
Out collect(Rank& k, uint32_t M) {
    sync();
    Out o;
    o.id   = dl<int32_t>(k.ids.view(0, uint64_t(M) * 4u), M);
    o.vb   = dl<uint32_t>(k.vals.view(0, uint64_t(M) * 4u), M);
    o.seed = dl<uint32_t>(k.ws.view(kSeedOff, uint64_t(M) * 4u), M);
    o.cand = dl<uint32_t>(k.ws.view(kCandCntOff, uint64_t(M) * 4u), M);
    return o;
}
Out run_rank(Rank& k, const Act& act, uint32_t M, const fk::FitqHsP2PSeed* p2p) {
    launch_rank(k, act, M, p2p);
    return collect(k, M);
}

using Merged = std::vector<std::pair<int64_t, uint32_t>>;  // (global id, value bits): larger IEEE value, ties -> rank 0 (lower id)
Merged merge(const Out& a, const Out& b) {
    Merged r;
    for (size_t m = 0; m < a.id.size() && m < b.id.size(); ++m) {
        const bool take_b = f_of(b.vb[m]) > f_of(a.vb[m]);
        r.emplace_back(take_b ? int64_t(b.id[m]) + kVs : int64_t(a.id[m]), take_b ? b.vb[m] : a.vb[m]);
    }
    return r;
}
bool same_local(const Out& a, const Out& b) { return a.id == b.id && a.vb == b.vb; }

// ---------------------------------------------------------------------------------------------------------------- (A)
void test_exact_argmax(Rng& r, Model& md, Act& act) {
    std::printf("[p30] FITQ rank-local exact argmax head vs full exact F32 lm_head argmax (TP=2 shards, k = 1/4/8/15)\n");
    void* st = gpu.st->native_handle();
    for (const uint32_t rot_in : {1u, 128u}) {
        const auto x = make_hidden(r, md, kMmax);
        upload_bytes(act.x.view(), x.data(), x.size() * 2u);
        fk::launch_fitq_rotate_quant_a8(st, act.x.dev_ptr(), rot_in > 1u ? act.sgn.dev_ptr() : nullptr, act.a.dev_ptr(),
                                        act.amax.dev_ptr(), act.suma.dev_ptr(), kMmax, kK, rot_in);
        sync();
        const auto logits = exact_logits(md, act, kMmax);
        for (const int dedup : {0, 1}) {
            fk::fitq_set_hs_dedup_p25_override_for_test(dedup);
            const char* mode = dedup ? "dedup_p25" : "plain_fb";
            for (const uint32_t k : {1u, 4u, 8u, 15u}) {
                CHECK(fk::fitq_plain8_hs_argmax_supported(k, kVs, kK));
                const Out o0 = run_rank(md.rk[0], act, k, nullptr);
                const Out o1 = run_rank(md.rk[1], act, k, nullptr);
                const Merged mg = merge(o0, o1);
                uint32_t bad = 0u;
                for (uint32_t m = 0; m < k; ++m) {
                    const float* row = logits.data() + size_t(m) * kVt;
                    const auto   e0  = argmax_of(row, kVs);
                    const auto   e1  = argmax_of(row + kVs, kVs);
                    const auto   ef  = argmax_of(row, kVt);
                    const bool ok0 = o0.id[m] >= 0 && uint32_t(o0.id[m]) < kVs && uint32_t(o0.id[m]) == e0.first && o0.vb[m] == e0.second;
                    const bool ok1 = o1.id[m] >= 0 && uint32_t(o1.id[m]) < kVs && uint32_t(o1.id[m]) == e1.first && o1.vb[m] == e1.second;
                    const bool okf = mg[m].first == int64_t(ef.first) && mg[m].second == ef.second;
                    expect(ok0, "rank0-local-exact", rot_in, k, m, mode);
                    expect(ok1, "rank1-local-exact", rot_in, k, m, mode);
                    expect(okf, "merged-vs-full-lm_head", rot_in, k, m, mode);
                    bad += (ok0 && ok1 && okf) ? 0u : 1u;
                    if (rot_in == 1u && m % 3u == 0u) {  // planted exact 3-way tie: lowest local id per rank, rank 0 across ranks
                        expect(o0.id[m] == int32_t(kTieA0) && o1.id[m] == int32_t(kTieA2) && o0.vb[m] == o1.vb[m], "tie-lower-id",
                               rot_in, k, m, mode);
                        expect(mg[m].first == int64_t(kTieA0), "tie-merged-rank0", rot_in, k, m, mode);
                    }
                    if (rot_in == 1u && m % 3u == 1u) {
                        expect(o1.id[m] == int32_t(kWinB) && mg[m].first == int64_t(kVs + kWinB), "winner-rank1", rot_in, k, m, mode);
                    }
                }
                std::printf("  %s  fitq_argmax rot_in=%-3u k=%-2u %-9s rows bad %u/%u (0-bit-diff id + value)\n",
                            bad == 0u ? "ok  " : "FAIL", rot_in, k, mode, bad, k);
            }
        }
        fk::fitq_set_hs_dedup_p25_override_for_test(-1);
    }
}

// ---------------------------------------------------------------------------------------------------------------- (B)
void test_graph(Rng& r, Model& md, Act& act) {
    std::printf("[p30] FITQ argmax head: HipGraph capture / replay == eager (k = 8, rot_in 128, both shards)\n");
    void*              st = gpu.st->native_handle();
    constexpr uint32_t M  = 8u;
    auto               enqueue = [&]() {
        fk::launch_fitq_rotate_quant_a8(st, act.x.dev_ptr(), act.sgn.dev_ptr(), act.a.dev_ptr(), act.amax.dev_ptr(),
                                        act.suma.dev_ptr(), M, kK, 128u);
        launch_rank(md.rk[0], act, M, nullptr);
        launch_rank(md.rk[1], act, M, nullptr);
    };
    std::unique_ptr<HipGraphExec> exec;
    CHECK_OK(gpu.st->begin_capture());
    enqueue();
    CHECK_OK(gpu.st->end_capture(&exec));
    CHECK(exec != nullptr && exec->valid());
    if (exec == nullptr || !exec->valid()) return;
    uint32_t bad = 0u;
    for (int rep = 0; rep < 3; ++rep) {
        const auto x = make_hidden(r, md, M);
        upload_bytes(act.x.view(), x.data(), x.size() * 2u);
        CHECK_OK(gpu.st->memset_async(md.rk[0].ids.view(), 0, md.rk[0].ids.size()));
        CHECK_OK(gpu.st->memset_async(md.rk[1].ids.view(), 0, md.rk[1].ids.size()));
        CHECK_OK(gpu.st->launch_graph(*exec));
        const Out g0 = collect(md.rk[0], M), g1 = collect(md.rk[1], M);
        enqueue();
        const Out e0 = collect(md.rk[0], M), e1 = collect(md.rk[1], M);
        const bool ok = same_local(g0, e0) && same_local(g1, e1);
        expect(ok, "graph-vs-eager", 128u, M, uint32_t(rep), "graph");
        bad += ok ? 0u : 1u;
    }
    std::printf("  %s  fitq_argmax graph replays bad %u/3 (bit-identical ids + value bits)\n", bad == 0u ? "ok  " : "FAIL", bad);
}

// ---------------------------------------------------------------------------------------------------------------- (C)
struct SeedBufs {
    DeviceBuffer seed, flag, seq;
};
SeedBufs make_sb() {
    SeedBufs s;
    s.seed = dalloc(2u * kRows * 4u);
    s.flag = dalloc(16u);
    s.seq  = dalloc(8u);
    sync();
    return s;
}
// Stage slot 1 (the first active exchange uses seq = 1 -> slot 1): peer seed bits + flag value; resets seq_dev to 0.
void stage(SeedBufs& L, const std::vector<uint32_t>* peer, uint64_t flag1, uint32_t fill = 0u) {
    std::vector<uint32_t> s(2u * kRows, fill);
    if (peer != nullptr)
        for (size_t m = 0; m < peer->size(); ++m) s[kRows + m] = (*peer)[m];
    upload_bytes(L.seed.view(), s.data(), s.size() * 4u);
    const uint64_t fl[2] = {0ull, flag1};
    upload_bytes(L.flag.view(), fl, sizeof(fl));
    const uint64_t z = 0ull;
    upload_bytes(L.seq.view(), &z, sizeof(z));
}
uint64_t seq_of(SeedBufs& L) { return dl<uint64_t>(L.seq.view(0, 8u), 1u)[0]; }
fk::FitqHsP2PSeed wire(SeedBufs& L, SeedBufs& P, uint32_t rank, uint64_t spin = 0ull, uint32_t max_rows = kRows) {
    fk::FitqHsP2PSeed s;
    s.local_seed_buf = static_cast<uint32_t*>(L.seed.dev_ptr());
    s.peer_seed_buf  = static_cast<uint32_t*>(P.seed.dev_ptr());
    s.local_flag     = static_cast<uint64_t*>(L.flag.dev_ptr());
    s.peer_flag      = static_cast<uint64_t*>(P.flag.dev_ptr());
    s.seq_dev        = static_cast<uint64_t*>(L.seq.dev_ptr());
    s.rank           = rank;
    s.max_rows       = max_rows;
    s.spin_limit     = spin;
    return s;
}

void test_p2p_seed(Rng& r, Model& md, Act& act) {
    std::printf("[p30] FITQ HeadScreen TP=2 seed-threshold exchange (FitqHsP2PSeed): staged / timeout / desync / loopback graph\n");
    void* st = gpu.st->native_handle();
    // (1) knobs + validity
    const int pairs[][2] = {{-1, -1}, {-5, -1}, {0, 0}, {1, 1}, {7, 1}};
    for (const auto& p : pairs) {
        fk::fitq_hs_set_p2p_seed_p30_override_for_test(p[0]);
        CHECK(fk::fitq_hs_get_p2p_seed_p30_override_for_test() == p[1]);
    }
    fk::fitq_hs_set_p2p_seed_p30_override_for_test(-1);
    if (std::getenv("MAGNETO_FITQ_HS_P2P_SEED_P30") == nullptr) CHECK(!fk::fitq_hs_p2p_seed_p30_active());
    fk::fitq_hs_set_p2p_seed_p30_override_for_test(0);
    CHECK(!fk::fitq_hs_p2p_seed_p30_active());
    fk::fitq_hs_set_p2p_seed_p30_override_for_test(1);
    CHECK(fk::fitq_hs_p2p_seed_p30_active());
    CHECK(fk::fitq_plain8_hs_workspace_bytes(kRows, kVs) >= kSeedOff + 256ull);

    SeedBufs L0 = make_sb(), L1 = make_sb(), X = make_sb();
    const fk::FitqHsP2PSeed def{};
    CHECK(!def.valid());
    const fk::FitqHsP2PSeed good = wire(L0, X, 0u);
    CHECK(good.valid());
    fk::FitqHsP2PSeed bad = good;
    bad.peer_flag = nullptr;
    CHECK(!bad.valid());
    bad          = good;
    bad.max_rows = 0u;
    CHECK(!bad.valid());

    // Activations for every sub-test: 15 rows, rot_in 1 (planted structure active).
    const auto x = make_hidden(r, md, kMmax);
    upload_bytes(act.x.view(), x.data(), x.size() * 2u);
    fk::launch_fitq_rotate_quant_a8(st, act.x.dev_ptr(), nullptr, act.a.dev_ptr(), act.amax.dev_ptr(), act.suma.dev_ptr(), kMmax,
                                    kK, 1u);
    sync();
    const auto logits = exact_logits(md, act, kMmax);

    // (1b) no-op cases
    {
        constexpr uint32_t M = 8u;
        fk::fitq_hs_set_p2p_seed_p30_override_for_test(0);
        const Out              base  = run_rank(md.rk[0], act, M, nullptr);
        const fk::FitqHsP2PSeed small = wire(L0, X, 0u, 0ull, 4u);  // M = 8 > max_rows = 4
        struct Case { const char* name; int ov; const fk::FitqHsP2PSeed* p; };
        const Case cases[] = {{"nullptr", 1, nullptr}, {"invalid", 1, &def}, {"override0", 0, &good}, {"M>max_rows", 1, &small}};
        for (const Case& c : cases) {
            stage(L0, nullptr, 0ull);
            stage(X, nullptr, 0ull);
            fk::fitq_hs_set_p2p_seed_p30_override_for_test(c.ov);
            fk::fitq_hs_reset_p2p_seed_p30_launches_for_test();
            const Out o = run_rank(md.rk[0], act, M, c.p);
            expect(fk::fitq_hs_p2p_seed_p30_launches_for_test() == 0ull, c.name, 1u, M, 0u, "noop-launches");
            expect(same_local(o, base) && o.cand == base.cand, c.name, 1u, M, 0u, "noop-output");
            expect(seq_of(L0) == 0ull, c.name, 1u, M, 0u, "noop-seq");
        }
    }

    // (2) staged two-rank exchange (each rank sees the peer's real local seed exactly as the live exchange would post it)
    uint32_t bad_rows = 0u;
    for (const uint32_t k : {1u, 4u, 8u, 15u}) {
        fk::fitq_hs_set_p2p_seed_p30_override_for_test(0);
        const Out    b0 = run_rank(md.rk[0], act, k, nullptr), b1 = run_rank(md.rk[1], act, k, nullptr);
        const Merged mb = merge(b0, b1);
        fk::fitq_hs_set_p2p_seed_p30_override_for_test(1);
        fk::fitq_hs_reset_p2p_seed_p30_launches_for_test();
        stage(L0, &b1.seed, 1ull);
        stage(X, nullptr, 0ull);
        const fk::FitqHsP2PSeed s0 = wire(L0, X, 0u);
        const Out               p0 = run_rank(md.rk[0], act, k, &s0);
        stage(L1, &b0.seed, 1ull);
        stage(X, nullptr, 0ull);
        const fk::FitqHsP2PSeed s1 = wire(L1, X, 1u);
        const Out               p1 = run_rank(md.rk[1], act, k, &s1);
        const Merged            mp = merge(p0, p1);
        expect(fk::fitq_hs_p2p_seed_p30_launches_for_test() == 2ull, "launches", 1u, k, 0u, "staged");
        expect(seq_of(L0) == 1ull && seq_of(L1) == 1ull, "seq", 1u, k, 0u, "staged");
        expect(mp == mb, "merged-p2p-vs-base", 1u, k, 0u, "staged");
        for (uint32_t m = 0; m < k; ++m) {
            const auto ef  = argmax_of(logits.data() + size_t(m) * kVt, kVt);
            const bool okf = mp[m].first == int64_t(ef.first) && mp[m].second == ef.second;
            expect(okf, "merged-p2p-vs-full-lm_head", 1u, k, m, "staged");
            const bool win1 = mb[m].first >= int64_t(kVs);  // the global maximum sits on rank 1
            if (win1) expect(p1.id[m] == b1.id[m] && p1.vb[m] == b1.vb[m], "winner1-local", 1u, k, m, "staged");
            if (!win1) expect(p0.id[m] == b0.id[m] && p0.vb[m] == b0.vb[m], "winner0-local", 1u, k, m, "staged");
            expect(p0.cand[m] <= b0.cand[m] && p1.cand[m] <= b1.cand[m], "cand-never-grows", 1u, k, m, "staged");
            if (m % 3u == 1u) expect(p0.cand[m] == 0u, "rank0-cand-pruned-by-peer", 1u, k, m, "staged");
            bad_rows += okf ? 0u : 1u;
        }
    }
    std::printf("  %s  p2p seed staged exchange k=1/4/8/15 merged rows bad %u\n", bad_rows == 0u ? "ok  " : "FAIL", bad_rows);

    // (3) timeout / future epoch: poisoned payloads must never be adopted
    {
        constexpr uint32_t M = 4u;
        fk::fitq_hs_set_p2p_seed_p30_override_for_test(0);
        const Out base = run_rank(md.rk[0], act, M, nullptr);
        fk::fitq_hs_set_p2p_seed_p30_override_for_test(1);
        const uint32_t          poison = bits_of(1e30f);
        const fk::FitqHsP2PSeed sto    = wire(L0, X, 0u, 256ull);
        stage(L0, nullptr, 0ull, poison);
        stage(X, nullptr, 0ull);
        Out o = run_rank(md.rk[0], act, M, &sto);
        expect(same_local(o, base) && o.cand == base.cand, "timeout-fallback", 1u, M, 0u, "timeout");
        expect(seq_of(L0) == 1ull, "timeout-seq", 1u, M, 0u, "timeout");
        stage(L0, nullptr, 1ull + 4ull, poison);
        stage(X, nullptr, 0ull);
        o = run_rank(md.rk[0], act, M, &sto);
        expect(same_local(o, base) && o.cand == base.cand, "future-epoch", 1u, M, 0u, "desync");
    }

    // (4) single-GPU loopback (peer == local): captured once, replayed 20x with alternating inputs
    {
        constexpr uint32_t M = 8u;
        const auto         xa = make_hidden(r, md, M), xb = make_hidden(r, md, M);
        auto               quant = [&](const std::vector<uint16_t>& xi) {
            upload_bytes(act.x.view(), xi.data(), xi.size() * 2u);
            fk::launch_fitq_rotate_quant_a8(st, act.x.dev_ptr(), nullptr, act.a.dev_ptr(), act.amax.dev_ptr(), act.suma.dev_ptr(),
                                            M, kK, 1u);
        };
        fk::fitq_hs_set_p2p_seed_p30_override_for_test(0);
        quant(xa);
        const Out ea = run_rank(md.rk[0], act, M, nullptr);
        quant(xb);
        const Out eb = run_rank(md.rk[0], act, M, nullptr);
        fk::fitq_hs_set_p2p_seed_p30_override_for_test(1);
        SeedBufs LB = make_sb();
        stage(LB, nullptr, 0ull);
        const fk::FitqHsP2PSeed sl = wire(LB, LB, 0u);
        fk::fitq_hs_reset_p2p_seed_p30_launches_for_test();
        std::unique_ptr<HipGraphExec> g;
        CHECK_OK(gpu.st->begin_capture());
        launch_rank(md.rk[0], act, M, &sl);
        CHECK_OK(gpu.st->end_capture(&g));
        CHECK(fk::fitq_hs_p2p_seed_p30_launches_for_test() == 1ull);
        CHECK(g != nullptr && g->valid());
        if (g != nullptr && g->valid()) {
            int bad_rep = 0;
            for (int i = 0; i < 20; ++i) {
                quant((i & 1) ? xb : xa);
                CHECK_OK(gpu.st->launch_graph(*g));
                if (!same_local(collect(md.rk[0], M), (i & 1) ? eb : ea)) ++bad_rep;
            }
            expect(bad_rep == 0, "loopback-graph-output", 1u, M, 0u, "graph");
            expect(fk::fitq_hs_p2p_seed_p30_launches_for_test() == 1ull, "loopback-graph-launches", 1u, M, 0u, "graph");
            expect(seq_of(LB) == 20ull, "loopback-graph-seq", 1u, M, 0u, "graph");
            std::printf("  %s  p2p seed loopback graph 20 replays bad %d\n", bad_rep == 0 ? "ok  " : "FAIL", bad_rep);
        }
    }
    fk::fitq_hs_set_p2p_seed_p30_override_for_test(-1);
    fk::fitq_hs_reset_p2p_seed_p30_launches_for_test();
}

// ---------------------------------------------------------------------------------------------------------------- (D)
// /proc/self/smaps VmFlags of the VMA containing `p`: 1 = has `rr` (VM_RAND_READ), 0 = no `rr`, -1 = unknown / not Linux.
int vma_has_rr(const void* p) {
#if defined(__linux__)
    std::ifstream f("/proc/self/smaps");
    if (!f) return -1;
    const unsigned long a  = static_cast<unsigned long>(reinterpret_cast<uintptr_t>(p));
    bool                in = false;
    std::string         line;
    while (std::getline(f, line)) {
        unsigned long lo = 0, hi = 0;
        if (std::sscanf(line.c_str(), "%lx-%lx", &lo, &hi) == 2 && line.find(' ') != std::string::npos &&
            line.find(':') > line.find(' ')) {
            in = (a >= lo && a < hi);
            continue;
        }
        if (in && line.compare(0, 8, "VmFlags:") == 0) {
            std::istringstream is(line.substr(8));
            std::string        tok;
            while (is >> tok)
                if (tok == "rr") return 1;
            return 0;
        }
    }
    return -1;
#else
    (void)p;
    return -1;
#endif
}

void test_ple_madv() {
    std::printf("[p30] PLE host tables under MAGNETO_Q4_PLE_MADV_P30 (MADV_RANDOM arenas): rows / scales / gather parity\n");
    magneto::qwen4::ple_set_madv_p30_override_for_test(-1);
    if (std::getenv("MAGNETO_Q4_PLE_MADV_P30") == nullptr) CHECK(!magneto::qwen4::ple_madv_p30_enabled());
    Qwen4Config          cfg;  // defaults: heads_per_ngram 8 -> every head below is a bigram head
    const int64_t        mult[3] = {int64_t(0x1F3D5B79ull), int64_t(0x2C1B3C6Dull), int64_t(0x297A2D39ull)};
    constexpr uint32_t   rows = 600u, rd = 256u, nh = 4u, ntok = 48u;
    std::vector<uint8_t> u8(size_t(rows) * rd);
    std::vector<uint16_t> sc(rows);
    const uint16_t       pat[] = {0x3C00, 0xB800, 0x2E66, 0x0400, 0x3555, 0xBC00, 0x1C00, 0x4100};
    for (size_t i = 0; i < u8.size(); ++i) u8[i] = uint8_t((i * 131u + 7u) & 255u);
    for (size_t i = 0; i < sc.size(); ++i) sc[i] = pat[(i * 5u + 3u) % (sizeof(pat) / sizeof(pat[0]))];

    std::vector<int32_t>    toks(ntok);
    std::vector<PleContext> ctxs(ntok);
    PleContext              c = PleContext::initial(cfg.ple_eos());
    for (uint32_t i = 0; i < ntok; ++i) {
        const int32_t tok = (i % 11u == 10u) ? cfg.ple_eos() : int32_t((i * 2654435761u) % 200000u);
        toks[i]           = tok;
        ctxs[i]           = c;
        c                 = c.advanced(tok, cfg.ple_eos());
    }

    std::array<std::vector<uint16_t>, 2> outs;
    for (const int on : {1, 0}) {
        magneto::qwen4::ple_set_madv_p30_override_for_test(on);
        CHECK(magneto::qwen4::ple_madv_p30_enabled() == (on != 0));
        std::unique_ptr<PleHostTables> t;
        CHECK_OK(PleHostTables::from_int8row_host(cfg, mult, {0, 150, 300, 450}, {150, 150, 150, 150}, rd, u8, sc, &t));
        if (!t) continue;
        CHECK(t->num_heads() == nh && t->row_dim() == rd && t->total_rows() == rows);
        bool rows_ok = true;
        for (uint32_t g = 0; g < rows; ++g) {
            rows_ok = rows_ok && std::memcmp(t->row(g), u8.data() + size_t(g) * rd, rd) == 0 && t->scale_f16(g) == sc[g];
        }
        CHECK(rows_ok);
        const uint64_t        bpt = t->bytes_per_token();
        std::vector<uint16_t> got(size_t(ntok) * nh * rd, 0xDEADu), emit(got.size(), 0xBEEFu), ref(got.size(), 0u);
        CHECK_OK(t->gather_bf16(toks, ctxs, got.data(), got.size() * 2u));
        for (uint32_t i = 0; i < ntok; ++i) {
            std::array<int64_t, kPleMaxHeads> idx{};
            t->compute_ngram_indices(ctxs[i], toks[i], idx.data());
            t->emit_rows(idx.data(), reinterpret_cast<uint8_t*>(emit.data()) + uint64_t(i) * bpt);
            for (uint32_t h = 0; h < nh; ++h) {
                const uint64_t g = uint64_t(idx[h]);
                ple_dequant_int8row_bf16_scalar(t->row(g), t->scale_f16(g), rd, ref.data() + (size_t(i) * nh + h) * rd);
            }
        }
        CHECK(got == ref);
        CHECK(emit == ref);
        outs[on != 0 ? 0 : 1] = got;
        const int rr = vma_has_rr(t->row(0));
        if (rr < 0) {
            std::printf("  skip PLE arena VmFlags check (smaps unavailable) knob=%d\n", on);
        } else {
            CHECK(rr == (on != 0 ? 1 : 0));
            std::printf("  %s  PLE arena VmFlags rr=%d with MAGNETO_Q4_PLE_MADV_P30=%d\n", rr == (on != 0 ? 1 : 0) ? "ok  " : "FAIL",
                        rr, on);
        }
    }
    CHECK(outs[0] == outs[1]);
    magneto::qwen4::ple_set_madv_p30_override_for_test(-1);
}

} // namespace p30fdp

[[maybe_unused]] void test_p30_fitq_dflash_ple() {
    const int f0 = g_failures;
    Rng       r(0x30F17ULL);
    p30fdp::Model md;
    p30fdp::build_model(r, md);
    p30fdp::Act act;
    act.x    = dalloc(size_t(p30fdp::kMmax) * p30fdp::kK * 2u);
    act.a    = dalloc(size_t(p30fdp::kMmax) * p30fdp::kK);
    act.amax = dalloc(p30fdp::kMmax * 4u);
    act.suma = dalloc(p30fdp::kMmax * 4u);
    {
        std::vector<uint32_t> sgn(p30fdp::kK / 32u);
        for (auto& w : sgn) w = rand_u32(r);
        act.sgn = dup(sgn);
    }
    p30fdp::test_exact_argmax(r, md, act);
    p30fdp::test_graph(r, md, act);
    p30fdp::test_p2p_seed(r, md, act);
    p30fdp::test_ple_madv();
    std::printf("  [p30] FITQ DFlash2 exact argmax head + P2P seed + PLE MADV: %s\n", g_failures == f0 ? "PASS" : "FAIL");
}
