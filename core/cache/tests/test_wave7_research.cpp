// core/cache/tests/test_wave7_research.cpp — deterministic property tests of the armature Wave 7 research primitives
// as pinned by magneto: `plan_cost_aware_tree`, `spec_verify_tree_sampled`, `plan_memory_budget`, `WhtKvCodec` /
// `TurboQuantCodec` against magneto's WHT K8/V4 KV rows, `DualDrafterSelector`, `ChunkedSlabPlanner`, and the EXL3
// mcg / mul1 / mul24 reference decoder and matrix reconstruction.
// The latency curves and byte budgets below are synthetic inputs, not measurements.

#include "../cache_internal.hpp"
#include "armature/exl3.hpp"
#include "armature/kv_quant.hpp"
#include "armature/page_ledger.hpp"
#include "armature/spec_sampling.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <random>
#include <set>
#include <vector>

namespace {

namespace ac = armature::cache;
namespace af = armature::format;
namespace mq = magneto::cache::quant;
using magneto::KVDtype;

int g_fail = 0;
#define CHECK(c)                                                              \
    do {                                                                      \
        if (!(c)) {                                                           \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); \
            ++g_fail;                                                         \
        }                                                                     \
    } while (0)

// ---------------------------------------------------------------------------------------------------------
// Cost-aware tree planner: a chain's best size must equal brute force over every prefix length.
// ---------------------------------------------------------------------------------------------------------
void test_cost_aware_tree() {
    const std::vector<std::vector<double>> curves = {
        {4.0, 4.2, 4.4, 4.6, 4.8, 5.0, 5.2, 5.4},       // nearly flat
        {4.0, 4.1, 4.2, 4.3, 9.0, 9.1, 9.2, 9.3},       // staircase (kernel bucket boundary)
        {1.0, 3.0, 9.0, 27.0, 81.0, 243.0, 729.0, 2187.0} // every extra row costs more than it yields
    };
    std::mt19937 rng(0x72EEu);
    for (size_t c = 0; c < curves.size(); ++c) {
        for (int trial = 0; trial < 50; ++trial) {
            std::vector<ac::TreeCandidate> cand(7);
            for (size_t i = 0; i < cand.size(); ++i) {
                cand[i].parent_idx = int32_t(i) - 1;
                cand[i].token_id   = int32_t(100 + i);
                cand[i].log_prob   = std::log(0.05 + 0.95 * double(rng() % 1000u) / 1000.0);
            }
            ac::TreePlannerConfig cfg;
            cfg.t_verify_ms = curves[c];
            cfg.t_draft_ms  = 0.3;
            cfg.batch_size  = 1u + rng() % 4u;
            double best = -1.0, path = 1.0, expected = 1.0;
            size_t best_nodes = 0;
            for (size_t n = 0; n <= cand.size(); ++n) {
                const size_t rows = (n + 1u) * cfg.batch_size;
                if (rows > cfg.t_verify_ms.size()) break;
                if (n > 0) path *= std::exp(cand[n - 1].log_prob), expected += path;
                const double ms = cfg.t_verify_ms[rows - 1u] + (n > 0 ? cfg.t_draft_ms : 0.0);
                const double v  = double(cfg.batch_size) * expected / ms;
                if (v > best * (1.0 + 1e-12)) best = v, best_nodes = n;
            }
            ac::TreePlan plan;
            CHECK(ac::plan_cost_aware_tree(cand, cfg, &plan).ok());
            CHECK(std::fabs(plan.tokens_per_ms - best) <= 1e-9 * best);
            CHECK(plan.nodes.size() == best_nodes);
            CHECK(plan.rows_per_seq() * cfg.batch_size <= cfg.t_verify_ms.size());
            for (size_t i = 0; i < plan.nodes.size(); ++i) {
                CHECK(plan.nodes[i].parent_idx < int32_t(i));
                CHECK(plan.candidate_index[i] == i);
            }
            if (c == 2) CHECK(plan.nodes.empty());
        }
    }
}

// ---------------------------------------------------------------------------------------------------------
// T > 0 tree verification: the committed tokens are distributed as the target model's, whatever was drafted.
// ---------------------------------------------------------------------------------------------------------
constexpr int32_t kV = 5;

ac::SparseDist dist(std::initializer_list<double> p) {
    ac::SparseDist d;
    int32_t        id = 0;
    for (double v : p) d.entries.push_back({id++, v});
    return d;
}

void test_spec_verify_tree() {
    const ac::SparseDist root = dist({0.40, 0.25, 0.15, 0.12, 0.08});
    const ac::SparseDist q0   = dist({0.05, 0.10, 0.50, 0.15, 0.20});
    const ac::SparseDist q1   = dist({0.30, 0.30, 0.10, 0.20, 0.10});
    std::array<ac::SparseDist, kV> next;
    for (int32_t t = 0; t < kV; ++t) {
        std::array<double, kV> p{};
        for (int32_t v = 0; v < kV; ++v) p[size_t(v)] = v == (t + 1) % kV ? 0.6 : 0.1;
        next[size_t(t)] = dist({p[0], p[1], p[2], p[3], p[4]});
    }

    for (const bool sampled : {true, false}) {
        uint64_t                               rng = sampled ? 0x5A3Du : 0x1234u;
        constexpr int                          kTrials = 200000;
        std::array<double, kV>                 first{};
        std::array<std::array<double, kV>, kV> second{};
        std::array<double, kV>                 accepted_first{};
        for (int it = 0; it < kTrials; ++it) {
            // Two siblings under the anchor, one child under each.
            std::array<ac::DraftTreeNode, 4> nodes{};
            std::array<ac::SparseDist, 4>    draft{};
            std::array<ac::SparseDist, 4>    target{};
            for (size_t i = 0; i < 4; ++i) {
                nodes[i].parent_idx = i < 2 ? -1 : int32_t(i - 2);
                nodes[i].depth      = i < 2 ? 1u : 2u;
                if (sampled) {
                    draft[i]          = i < 2 ? q0 : q1;
                    nodes[i].token_id = ac::sample_dist(draft[i], &rng);
                } else {
                    nodes[i].token_id = i < 2 ? int32_t(2 * i) : 3; // point-mass proposals: empty draft dist
                }
            }
            for (size_t i = 0; i < 4; ++i) target[i] = next[size_t(nodes[i].token_id)];
            ac::SampledTreeInput in;
            in.nodes        = nodes;
            in.root_target  = &root;
            in.node_targets = target;
            if (sampled) in.draft_dists = draft;
            ac::SampledTreeResult out;
            const bool            ok = ac::spec_verify_tree_sampled(in, &rng, &out).ok();
            CHECK(ok);
            if (!ok) return;
            const int32_t t1 = out.accepted() > 0 ? nodes[out.accepted_nodes[0]].token_id : out.bonus_token;
            CHECK(t1 >= 0 && t1 < kV);
            first[size_t(t1)] += 1.0;
            if (out.accepted() > 0) {
                const int32_t t2 = out.accepted() > 1 ? nodes[out.accepted_nodes[1]].token_id : out.bonus_token;
                CHECK(t2 >= 0 && t2 < kV);
                accepted_first[size_t(t1)] += 1.0;
                second[size_t(t1)][size_t(t2)] += 1.0;
            }
        }
        for (int32_t t = 0; t < kV; ++t) {
            CHECK(std::fabs(first[size_t(t)] / kTrials - root.prob_of(t)) < 0.006);
            const double n = accepted_first[size_t(t)];
            if (n < 2000.0) continue;
            for (int32_t u = 0; u < kV; ++u) {
                const double p = next[size_t(t)].prob_of(u);
                CHECK(std::fabs(second[size_t(t)][size_t(u)] / n - p) < 5.0 * std::sqrt(p * (1.0 - p) / n));
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------------------
// Static memory budget: exact partition, explicit OOM, and the KV pages freed by a 4-entry snapshot LRU.
// ---------------------------------------------------------------------------------------------------------
void test_memory_budget() {
    constexpr uint64_t MiB = 1ull << 20, GiB = 1ull << 30;
    struct Arch {
        uint64_t weights, record, page;
        uint32_t spec_seqs, spec_records;
    };
    const Arch arches[] = {
        {19 * GiB, 31 * MiB, 2 * MiB, 24, 1},  // Qwen4-sized inputs (per card, TP=2)
        {24 * GiB, 14 * MiB, 1 * MiB, 4, 3},   // NemoChonk-95B-sized inputs (per card, TP=2)
    };
    for (const Arch& a : arches) {
        ac::MemoryBudgetRequest req;
        req.total_bytes          = 32 * GiB;
        req.weight_bytes         = a.weights;
        req.reserve_bytes        = 1 * GiB;
        req.page_bytes           = a.page;
        req.state_record_bytes   = a.record;
        req.max_seqs             = 16;
        req.max_snapshot_records = 16;
        req.max_spec_seqs        = a.spec_seqs;
        req.spec_records_per_seq = a.spec_records;
        ac::MemoryBudgetPlan full, lru;
        CHECK(ac::plan_memory_budget(req, &full).ok());
        req.max_snapshot_records = 4;
        CHECK(ac::plan_memory_budget(req, &lru).ok());
        for (const ac::MemoryBudgetPlan* p : {&full, &lru}) {
            CHECK(req.weight_bytes + req.reserve_bytes + p->committed_bytes + p->snapshot_bytes + p->spec_bytes +
                      p->kv_bytes + p->slack_bytes == req.total_bytes);
            CHECK(p->kv_bytes == uint64_t(p->kv_pages) * a.page);
        }
        CHECK(full.snapshot_bytes - lru.snapshot_bytes == 12u * a.record);
        CHECK(lru.kv_bytes + lru.slack_bytes - full.kv_bytes - full.slack_bytes == 12u * a.record);
        CHECK(lru.kv_pages > full.kv_pages);

        ac::MemoryBudgetPlan untouched;
        untouched.kv_pages = 777;
        req.weight_bytes   = 32 * GiB;
        CHECK(!ac::plan_memory_budget(req, &untouched).ok());
        CHECK(untouched.kv_pages == 777);
    }
}

// ---------------------------------------------------------------------------------------------------------
// WHT K8/V4: armature's codec and magneto's KV rows are byte-identical (1024-dim = four 256-dim Qwen4 heads).
// ---------------------------------------------------------------------------------------------------------
std::vector<float> random_row(std::mt19937& rng, uint32_t dim) {
    std::normal_distribution<float> n(0.0f, 1.0f);
    std::vector<float>              v(dim);
    const float                     scale = std::ldexp(1.0f, int(rng() % 13u) - 6);
    for (float& x : v) x = n(rng) * scale;
    return v;
}

double rel_err(std::span<const float> got, std::span<const float> want) {
    double e = 0.0, w = 0.0;
    for (size_t i = 0; i < want.size(); ++i) {
        e += (double(got[i]) - want[i]) * (double(got[i]) - want[i]);
        w += double(want[i]) * want[i];
    }
    return std::sqrt(e / w);
}

void test_wht_kv() {
    constexpr uint32_t D = 1024u, kHead = 256u;
    const ac::WhtKvCodec codec(ac::WhtKvFormat::K8V4);
    CHECK(codec.key_row_bytes(D) == D + D / 16u * 2u);
    CHECK(codec.value_row_bytes(D) == D / 2u + D / 32u * 2u);
    std::mt19937 rng(0x37A7u);
    for (int trial = 0; trial < 400; ++trial) {
        const std::vector<float> x = random_row(rng, D);
        for (const bool is_key : {true, false}) {
            const size_t         bytes = is_key ? codec.key_row_bytes(D) : codec.value_row_bytes(D);
            std::vector<uint8_t> mine(bytes), theirs(bytes);
            mq::quantize_kv_row(x.data(), KVDtype::WHT_KQ8B16_VQ4B32, is_key, mine.data());
            CHECK((is_key ? codec.encode_key(x, theirs) : codec.encode_value(x, theirs)).ok());
            CHECK(mine == theirs);
            std::vector<float> dm(D), dt(D);
            mq::dequantize_kv_row(mine.data(), KVDtype::WHT_KQ8B16_VQ4B32, is_key, dm.data());
            CHECK((is_key ? codec.decode_key(theirs, dt) : codec.decode_value(theirs, dt)).ok());
            CHECK(rel_err(dt, dm) < 1e-5);
            CHECK(rel_err(dm, x) < (is_key ? 0.02 : 0.2));

            // A 256-dim Qwen4 head is a self-contained row: same codes and scales as its slice of the wide row.
            const uint32_t     h = uint32_t(rng() % (D / kHead));
            std::vector<uint8_t> head(is_key ? codec.key_row_bytes(kHead) : codec.value_row_bytes(kHead));
            const std::span<const float> hx(x.data() + h * kHead, kHead);
            CHECK((is_key ? codec.encode_key(hx, head) : codec.encode_value(hx, head)).ok());
            const size_t code = is_key ? kHead : kHead / 2u, scales = kHead / (is_key ? 16u : 32u) * 2u;
            const size_t wide_codes = is_key ? D : D / 2u;
            CHECK(std::memcmp(head.data(), mine.data() + h * code, code) == 0);
            CHECK(std::memcmp(head.data() + code, mine.data() + wide_codes + h * scales, scales) == 0);
        }
    }
    // Keys: the WHT is orthogonal, so the encoded dot tracks the exact dot; attention over encoded rows stays close.
    constexpr uint32_t kRows = 64u;
    std::vector<float>   keys(size_t(kRows) * kHead), vals(size_t(kRows) * kHead), q = random_row(rng, kHead);
    std::vector<uint8_t> ek(kRows * codec.key_row_bytes(kHead)), ev(kRows * codec.value_row_bytes(kHead));
    std::normal_distribution<float> n(0.0f, 1.0f);
    for (float& v : keys) v = n(rng);
    for (float& v : vals) v = n(rng);
    float qn = 0.0f;
    for (float v : q) qn += v * v;
    for (float& v : q) v /= std::sqrt(qn);
    for (uint32_t i = 0; i < kRows; ++i) {
        CHECK(codec.encode_key({keys.data() + i * kHead, kHead},
                               {ek.data() + i * codec.key_row_bytes(kHead), codec.key_row_bytes(kHead)}).ok());
        CHECK(codec.encode_value({vals.data() + i * kHead, kHead},
                                 {ev.data() + i * codec.value_row_bytes(kHead), codec.value_row_bytes(kHead)}).ok());
    }
    std::vector<double> logit(kRows);
    double              top = -1e30, sum = 0.0;
    for (uint32_t i = 0; i < kRows; ++i) {
        double d = 0.0;
        for (uint32_t j = 0; j < kHead; ++j) d += double(q[j]) * keys[i * kHead + j];
        logit[i] = d;
        top      = std::max(top, d);
    }
    std::vector<float> exact(kHead, 0.0f), got(kHead);
    for (double& l : logit) l = std::exp(l - top), sum += l;
    for (uint32_t i = 0; i < kRows; ++i) {
        for (uint32_t j = 0; j < kHead; ++j) exact[j] += float(logit[i] / sum) * vals[i * kHead + j];
    }
    CHECK(codec.attend(q, ek, ev, kRows, 1.0, got).ok());
    CHECK(rel_err(got, exact) < 0.2);
}

void test_turboquant() {
    constexpr uint32_t D = 256u;
    const ac::TurboQuantCodec codec;
    // 3.69 bpw on average: 68 B keys and 50 B values per 128 elements.
    CHECK(codec.key_row_bytes(D) == 2u * 68u);
    CHECK(codec.value_row_bytes(D) == 2u * 50u);
    std::mt19937 rng(0x7B07u);
    double       worst_value = 0.0, worst_dot = 0.0;
    for (int trial = 0; trial < 200; ++trial) {
        const std::vector<float> v = random_row(rng, D), k = random_row(rng, D), q = random_row(rng, D);
        std::vector<uint8_t>     ev(codec.value_row_bytes(D)), ek(codec.key_row_bytes(D));
        CHECK(codec.encode_value(v, ev).ok() && codec.encode_key(k, ek).ok());
        std::vector<float> out(D);
        CHECK(codec.decode_value(ev, out).ok());
        worst_value = std::max(worst_value, rel_err(out, v));
        ac::TurboQuantCodec::Query pq;
        CHECK(codec.prepare_query(q, &pq).ok());
        double est = 0.0, truth = 0.0, qn = 0.0, kn = 0.0;
        CHECK(codec.dot(pq, ek, &est).ok());
        for (uint32_t i = 0; i < D; ++i) {
            truth += double(q[i]) * k[i], qn += double(q[i]) * q[i], kn += double(k[i]) * k[i];
        }
        worst_dot = std::max(worst_dot, std::fabs(est - truth) / std::sqrt(qn * kn));
    }
    std::printf("turboquant: worst value rel err %.4f, worst |dot err| / (|q||k|) %.4f\n", worst_value, worst_dot);
    CHECK(worst_value < 0.35);
    CHECK(worst_dot < 0.1);
}

// ---------------------------------------------------------------------------------------------------------
// Drafter selection follows the faster drafter, including after the workload changes; small gaps do not switch.
// ---------------------------------------------------------------------------------------------------------
void test_dual_drafter() {
    ac::DualDrafterSelector sel;
    const auto              run = [&](int steps, double rate0, double rate1) {
        int on1 = 0;
        for (int i = 0; i < steps; ++i) {
            const uint32_t d = sel.select();
            CHECK(d < 2u);
            on1 += int(d);
            sel.observe(d, 100u, 100.0 / (d == 0u ? rate0 : rate1));
        }
        return on1;
    };
    run(400, 1.0, 2.0);
    CHECK(sel.active() == 1u && sel.switches() == 1u);
    CHECK(std::fabs(sel.rate(1) - 2.0) < 1e-9);
    CHECK(run(1000, 1.0, 2.0) > 800);  // mostly exploits, still probes
    run(600, 3.0, 2.0);
    CHECK(sel.active() == 0u && sel.switches() == 2u);
    run(600, 3.0, 3.0 * 1.04);  // inside the 8% hysteresis
    CHECK(sel.active() == 0u && sel.switches() == 2u);

    const double before = sel.rate(0);
    sel.observe(7u, 100u, 1.0);
    sel.observe(0u, 100u, 0.0);
    sel.observe(0u, 100u, -1.0);
    CHECK(sel.rate(0) == before && sel.rate(7) == 0.0);
    sel.reset();
    CHECK(sel.active() == 0u && sel.select() == 0u && sel.switches() == 0u && sel.rate(1) == 0.0);
}

// ---------------------------------------------------------------------------------------------------------
// Slab planner: replaying its ops must never double-map or leak a granule and must agree with its own stats.
// ---------------------------------------------------------------------------------------------------------
void test_chunked_slab() {
    constexpr uint64_t    G = 64ull << 20;
    constexpr uint32_t    kMax = 12;
    ac::ChunkedSlabConfig cfg;
    cfg.max_granules = kMax;
    ac::ChunkedSlabPlanner plan(cfg);
    std::set<uint32_t>                                     backed;
    std::map<uint32_t, std::pair<uint32_t, uint64_t>>      mapped;  // granule -> (region, offset)
    std::vector<uint32_t>                                  live;
    std::mt19937                                           rng(0x51ABu);
    uint32_t                                               oom = 0;
    for (int step = 0; step < 3000; ++step) {
        std::vector<ac::SlabOp> ops;
        const uint32_t          action = rng() % 6u;
        const uint64_t          bytes  = uint64_t(1u + rng() % 6u) * G - rng() % 1024u;
        const size_t            pick   = live.empty() ? 0u : rng() % live.size();
        uint32_t                region = live.empty() ? 0u : live[pick];
        const uint32_t          avail  = plan.available_granules();
        if (action == 0) {
            if (plan.reserve(6 * G, &region).ok()) live.push_back(region);
        } else if (action == 1 && region != 0) {
            const uint64_t had = plan.mapped_bytes(region);
            const bool     ok  = plan.grow(region, bytes, &ops).ok();
            if (!ok) {
                CHECK(ops.empty() && plan.mapped_bytes(region) == had && plan.available_granules() == avail);
                ++oom;
            } else {
                CHECK(plan.mapped_bytes(region) >= bytes);
            }
        } else if (action == 2 && region != 0) {
            CHECK(plan.shrink(region, bytes, &ops).ok());
        } else if (action == 3 && region != 0) {
            CHECK(plan.release(region, &ops).ok());
            live.erase(live.begin() + std::ptrdiff_t(pick));
        } else if (action == 4) {
            uint32_t leased = 0;
            if (plan.lease_scratch(bytes, &leased, &ops).ok()) live.push_back(leased);
            else CHECK(ops.empty() && plan.available_granules() == avail);
        } else if (action == 5) {
            plan.trim(rng() % 3u, &ops);
        }
        for (const ac::SlabOp& op : ops) {
            switch (op.kind) {
            case ac::SlabOpKind::Create: CHECK(backed.insert(op.granule).second); break;
            case ac::SlabOpKind::Map:
                CHECK(backed.count(op.granule) == 1 && op.virtual_offset % G == 0);
                CHECK(mapped.emplace(op.granule, std::make_pair(op.region, op.virtual_offset)).second);
                break;
            case ac::SlabOpKind::Unmap: {
                const auto it = mapped.find(op.granule);
                CHECK(it != mapped.end() && it->second == std::make_pair(op.region, op.virtual_offset));
                if (it != mapped.end()) mapped.erase(it);
                break;
            }
            case ac::SlabOpKind::Destroy: CHECK(mapped.count(op.granule) == 0 && backed.erase(op.granule) == 1); break;
            }
        }
        const ac::SlabStats st = plan.stats();
        CHECK(backed.size() <= kMax && st.allocated_granules == backed.size() && st.mapped_granules == mapped.size());
        CHECK(plan.check_invariants());
        if (g_fail > 20) return;
    }
    CHECK(oom > 0u);
}

// ---------------------------------------------------------------------------------------------------------
// EXL3 mcg / mul1 / mul24: armature's decoder against the scalar formulas and element maps magneto's kernels use.
// ---------------------------------------------------------------------------------------------------------
uint32_t byte_sum(uint32_t p) { return (p & 0xFFu) + ((p >> 8) & 0xFFu) + ((p >> 16) & 0xFFu) + (p >> 24); }

float f16_value(uint16_t h) {
    const int   e = (h >> 10) & 31, m = h & 1023;
    const float a = e == 0 ? std::ldexp(float(m), -24) : std::ldexp(float(1024 + m), e - 25);
    return (h & 0x8000u) ? -a : a;
}

float mul1_weight(uint16_t state) { // magneto: fp16(fma(fp16(0x6400 + bytesum), fp16(0x1EEE), fp16(0xC931)))
    const uint32_t s = byte_sum(uint32_t(state) * 0x83DCD12Du);
    return float(double(f16_value(uint16_t(0x6400u + s))) * f16_value(0x1EEEu) + f16_value(0xC931u));
}

int32_t mul24_q(uint16_t state) {
    return int32_t(((byte_sum(uint32_t(state) * 0x00DCD12Du) + 3u) >> 2) & 0xFFu) - 128;
}

float mcg_weight(uint16_t state) { // magneto: fp16(lo) + fp16(hi) of the masked, xored product
    const uint32_t x = ((uint32_t(state) * 0xCBAC1FEDu) & 0x8FFF8FFFu) ^ 0x3B603B60u;
    return f16_value(uint16_t(x & 0xFFFFu)) + f16_value(uint16_t(x >> 16));
}

void test_exl3() {
    CHECK(af::exl3_codebook_from_multiplier(0x83DCD12Du) == af::Exl3Codebook::Mul1);
    CHECK(af::exl3_codebook_from_multiplier(0x00DCD12Du) == af::Exl3Codebook::Mul24);
    for (uint32_t s = 0; s < 65536u; ++s) {
        const uint16_t st = uint16_t(s);
        CHECK(af::exl3_mul24_q(st) == mul24_q(st));
        CHECK(af::exl3_mcg_decode_codeword(st, af::Exl3Codebook::Mul24) == 0.027069091796875f * float(mul24_q(st)));
        // armature keeps the FP16 value; magneto's reference rounds the FMA once to FP16.
        const float got = f16_value(af::exl3_decode_codeword_f16(st, af::Exl3Codebook::Mul1));
        const float want = mul1_weight(st);
        const float ulp  = std::ldexp(1.0f, std::ilogb(std::max(std::fabs(want), 0x1p-14f)) - 10);
        CHECK(std::fabs(got - want) <= 0.5f * ulp);
        const float mcg = f16_value(af::exl3_decode_codeword_f16(st, af::Exl3Codebook::Mcg));
        const float sum = mcg_weight(st);
        const float mu  = std::ldexp(1.0f, std::ilogb(std::max(std::fabs(sum), 0x1p-14f)) - 10);
        CHECK(std::fabs(mcg - sum) <= 0.5f * mu);
    }
    std::mt19937 rng(0xE713u);
    for (const uint32_t bits : {3u, 4u, 5u, 6u, 8u}) {
        CHECK(af::exl3_tile_int16s(float(bits)) == 16u * bits);
        for (int trial = 0; trial < 40; ++trial) {
            std::vector<uint32_t> words(8u * bits);
            for (uint32_t& w : words) w = rng();
            std::vector<int16_t> tile(16u * bits);
            std::memcpy(tile.data(), words.data(), words.size() * 4u);
            std::array<float, 256> mul1{}, mul24{}, mcg{};
            CHECK(af::exl3_unpack_tile16x16(tile, float(bits), af::Exl3Codebook::Mul1, mul1).ok());
            CHECK(af::exl3_unpack_tile16x16(tile, float(bits), af::Exl3Codebook::Mul24, mul24).ok());
            CHECK(af::exl3_unpack_tile16x16(tile, float(bits), af::Exl3Codebook::Mcg, mcg).ok());
            const uint32_t nbits = 256u * bits;
            for (uint32_t p = 0; p < 256u; ++p) {
                const uint32_t lane = p / 8u, j = p % 8u, start = ((p + 257u) * bits - 16u) % nbits;
                uint32_t       w16  = 0;
                for (uint32_t b = 0; b < 16u; ++b) {
                    const uint32_t at = (start + b) % nbits;
                    w16 = (w16 << 1) | ((words[at >> 5] >> (31u - (at & 31u))) & 1u);
                }
                const uint32_t k1 = (lane & 3u) * 2u + (j & 1u) + 8u * ((j >> 1) & 1u);
                const uint32_t n1 = (lane >> 2) + 8u * (j >> 2);
                const uint32_t k3 = 8u * (lane >> 4) + j, n3 = lane & 15u;
                const uint16_t st = uint16_t(w16);
                CHECK(mul1[k1 * 16u + n1] == f16_value(af::exl3_decode_codeword_f16(st, af::Exl3Codebook::Mul1)));
                CHECK(mcg[k1 * 16u + n1] == f16_value(af::exl3_decode_codeword_f16(st, af::Exl3Codebook::Mcg)));
                CHECK(mul24[k3 * 16u + n3] == 0.027069091796875f * float(mul24_q(st)));
            }
            if (g_fail > 20) return;
        }
    }
}

// W = diag(suh) H W_q H diag(svh), rebuilt with an explicit Sylvester matrix. K != N catches swapped axes.
void test_exl3_matrix() {
    constexpr uint32_t K = 128u, N = 256u, B = 128u, bits = 4u, kTile = 16u * bits;
    const auto         had = [](uint32_t i, uint32_t j) {
        return (std::popcount(i & j) & 1) ? -1.0 / std::sqrt(128.0) : 1.0 / std::sqrt(128.0);
    };
    std::mt19937 rng(0x3A7Du);
    const uint16_t scales[] = {0x3C00u, 0xBC00u, 0x3800u, 0x4000u};  // 1, -1, 0.5, 2
    for (const af::Exl3Codebook cb : {af::Exl3Codebook::Mcg, af::Exl3Codebook::Mul1, af::Exl3Codebook::Mul24}) {
        std::vector<int16_t>  trellis(size_t(K / 16u) * (N / 16u) * kTile);
        std::vector<uint16_t> suh(K), svh(N);
        for (int16_t& t : trellis) t = int16_t(uint16_t(rng()));
        for (uint16_t& v : suh) v = scales[rng() % 4u];
        for (uint16_t& v : svh) v = scales[rng() % 4u];
        std::vector<double> wq(size_t(K) * N), left(size_t(K) * N, 0.0);
        for (uint32_t kt = 0; kt < K / 16u; ++kt) {
            for (uint32_t nt = 0; nt < N / 16u; ++nt) {
                std::array<float, 256> tile{};
                CHECK(af::exl3_unpack_tile16x16({trellis.data() + size_t(kt * (N / 16u) + nt) * kTile, kTile},
                                                float(bits), cb, tile).ok());
                for (uint32_t p = 0; p < 256u; ++p) wq[size_t(kt * 16u + p / 16u) * N + nt * 16u + p % 16u] = tile[p];
            }
        }
        for (uint32_t k = 0; k < K; ++k) {
            for (uint32_t n = 0; n < N; ++n) {
                for (uint32_t j = 0; j < B; ++j) left[size_t(k) * N + n] += wq[size_t(k) * N + n / B * B + j] * had(j, n % B);
            }
        }
        const int64_t  shape[3] = {K / 16, N / 16, kTile};
        af::Exl3MatrixView view;
        view.meta.in_features   = K;
        view.meta.out_features  = N;
        view.meta.bits          = float(bits);
        view.meta.codebook      = cb;
        view.meta.trellis_shape = shape;
        view.meta.suh_count     = K;
        view.meta.svh_count     = N;
        view.trellis            = trellis;
        view.suh                = suh;
        view.svh                = svh;
        std::vector<float> got(size_t(K) * N), crop(size_t(100) * 200);
        CHECK(af::exl3_decode_matrix_fp32(view, got).ok());
        CHECK(af::exl3_decode_matrix_fp32(view, crop, 100, 200).ok());
        double worst = 0.0, scale = 0.0;
        for (uint32_t k = 0; k < K; ++k) {
            for (uint32_t n = 0; n < N; ++n) {
                double v = 0.0;
                for (uint32_t i = 0; i < B; ++i) v += had(k % B, i) * left[size_t(k / B * B + i) * N + n];
                v *= double(f16_value(suh[k])) * f16_value(svh[n]);
                worst = std::max(worst, std::fabs(v - got[size_t(k) * N + n]));
                scale = std::max(scale, std::fabs(v));
                if (k < 100u && n < 200u) CHECK(crop[size_t(k) * 200u + n] == got[size_t(k) * N + n]);
            }
        }
        CHECK(scale > 0.0 && worst <= 1e-6 * scale);
        CHECK(!af::exl3_decode_matrix_fp32(view, crop).ok());  // wrong output size
    }
}

} // namespace

int main() {
    test_cost_aware_tree();
    test_spec_verify_tree();
    test_memory_budget();
    test_wht_kv();
    test_turboquant();
    test_exl3();
    test_exl3_matrix();
    test_dual_drafter();
    test_chunked_slab();
    if (g_fail != 0) {
        std::fprintf(stderr, "test_wave7_research: %d failure(s)\n", g_fail);
        return 1;
    }
    std::printf("test_wave7_research: OK\n");
    return 0;
}
