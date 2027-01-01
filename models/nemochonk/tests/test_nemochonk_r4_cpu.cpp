// models/nemochonk/tests/test_nemochonk_r4_cpu.cpp — Round 4 targeted regression + deterministic-seed
// randomized property tests for NemoChonk (pure C++20 CPU):
//   1. Sampling, prompt logprobs, and TP=2 rank-0 NaN argmax merge property test (1,000 adversarial vectors).
//   2. `run_mtp_lazy` `>16`-row KV-only sub-batcher property test (B=1..16, a in [1,8], random want,
//      max_tokens in {16, 32, 64, 4096}; asserts sub_batch_T <= min(16, max_tokens), unique slots per
//      sub-batch, exact stash/trunk mapping, and exact causal coverage [0, seq_len)).
//   3. `NemoChonkPrefixCache` O_DIRECT pin/reload coherency property test (sync + async SSD: store -> pin ->
//      flush -> evict L1 -> lookup L2 & cold reload verifying valid checksum and pinned == true).
//   4. Vocab-bounds & max_model_len validation tests (`submit` < max_model_len, `eval_prompt_logprobs` <= max_model_len).
//   5. `PACKED_PREFILL` deterministic burst-wait + per-sequence small-proj dispatch + `moe_routed` `sn == 1`
//      guard + `nc_r3_catchup_price_enabled() == false` default check.

#include "nemochonk_prefix_cache.hpp"
#include "nemochonk_r2_helpers.hpp"
#include "nemochonk_r4_helpers.hpp"

#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <limits>
#include <memory>
#include <random>
#include <set>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace {

using namespace magneto;
using namespace magneto::nemochonk;

int g_fail = 0;

#define CHECK(cond)                                                                      \
    do {                                                                                 \
        if (!(cond)) {                                                                   \
            std::fprintf(stderr, "CHECK FAILED %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            ++g_fail;                                                                    \
        }                                                                                \
    } while (0)

std::vector<float> make_adversarial_logits(std::mt19937& rng, uint32_t V) {
    const float        qnan = std::numeric_limits<float>::quiet_NaN();
    const float        pinf = std::numeric_limits<float>::infinity();
    const float        ninf = -std::numeric_limits<float>::infinity();
    std::vector<float> v(V);
    const uint32_t     mode = rng() % 6u;
    for (uint32_t i = 0; i < V; ++i) {
        if (mode == 0u) {
            v[i] = qnan;
        } else if (mode == 1u) {
            v[i] = (rng() % 3u == 0u) ? qnan : ((rng() % 2u == 0u) ? ninf : pinf);
        } else if (mode == 2u) {
            const uint32_t k = rng() % 5u;
            v[i] = (k == 0u) ? qnan : (k == 1u) ? pinf : (k == 2u) ? ninf : (float(int32_t(rng() % 200) - 100) * 0.25f);
        } else if (mode == 3u) {
            v[i] = (i == V - 1u) ? -1000.0f : ((rng() % 4u == 0u) ? qnan : float(int32_t(rng() % 40) - 20));
        } else if (mode == 4u) {
            v[i] = (rng() % 2u == 0u) ? qnan : (1e30f * (rng() % 2u ? 1.0f : -1.0f));
        } else {
            v[i] = float(int32_t(rng() % 1000) - 500) * 0.05f;
        }
    }
    return v;
}

// =========================================================================================================
// 1. Sampling, Logprobs & TP=2 Rank-0 NaN Argmax Merge Property Test (1,000 adversarial vectors)
// =========================================================================================================
void test_sampling_logprobs_and_tp2_argmax() {
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    const float pinf = std::numeric_limits<float>::infinity();
    const float ninf = -std::numeric_limits<float>::infinity();

    // Targeted regression: TP=2 rank-0 NaN MUST NOT latch and beat a finite logit on rank 1!
    {
        const std::array<NcRankArgmax, 2> r0_nan = {NcRankArgmax{42, qnan}, NcRankArgmax{65536 + 7, -1e20f}};
        CHECK(nc_merge_tp_argmax(r0_nan) == 65536 + 7);

        const std::array<NcRankArgmax, 2> r1_nan = {NcRankArgmax{42, -5.0f}, NcRankArgmax{65536 + 7, qnan}};
        CHECK(nc_merge_tp_argmax(r1_nan) == 42);

        const std::array<NcRankArgmax, 2> both_nan = {NcRankArgmax{10, qnan}, NcRankArgmax{65536 + 5, qnan}};
        CHECK(nc_merge_tp_argmax(both_nan) == 10); // lowest rank/id deterministic tie-break

        const std::array<NcRankArgmax, 2> tie = {NcRankArgmax{10, 3.5f}, NcRankArgmax{65536 + 5, 3.5f}};
        CHECK(nc_merge_tp_argmax(tie) == 10);
    }

    // Targeted regression: +Inf / NaN / denorm temperature falls back to greedy valid argmax (never idx[n-1]).
    {
        std::vector<float> orig = {qnan, pinf, -2.0f, 7.5f, ninf, -99.0f};
        uint64_t           srng = 777ULL;
        for (float bad_t : {pinf, ninf, qnan, 0.0f, -0.1f, std::numeric_limits<float>::denorm_min()}) {
            std::vector<float> lg = orig;
            SamplingParams     sp{};
            sp.temperature = bad_t;
            int32_t tok    = -1;
            CHECK(nc_sample_logits_host(lg, sp, &srng, &tok).ok());
            CHECK(tok == 3); // highest finite logit is index 3 (7.5f), NOT pinf(1) and NOT last(5)
        }
    }

    // 1,000-trial seeded property test covering sample_row, append_logprob_entries, and TP=2 argmax merge.
    std::mt19937 rng(0x4E435234u);
    uint64_t     srng    = 0x123456789ABCDEF0ULL;
    const float  temps[] = {0.0f, -1.0f, 0.4f, 1.0f, 2.0f, 1e-38f, std::numeric_limits<float>::denorm_min(), pinf, ninf, qnan};

    for (uint32_t t = 0; t < 1000u; ++t) {
        const uint32_t     V    = 4u + (rng() % 128u);
        std::vector<float> orig = make_adversarial_logits(rng, V);

        // (a) nc_sample_logits_host
        {
            std::vector<float> work = orig;
            SamplingParams     sp{};
            sp.temperature = temps[rng() % (sizeof(temps) / sizeof(temps[0]))];
            sp.top_k       = (rng() % 3u == 0u) ? 0 : static_cast<int32_t>(1u + (rng() % V));
            sp.top_p       = (rng() % 3u == 0u) ? 1.0f : (0.1f + 0.85f * float(rng() % 100u) / 100.0f);
            sp.min_p       = (rng() % 3u == 0u) ? 0.0f : (0.05f * float(rng() % 10u));
            if (rng() % 4u == 0u) {
                sp.logit_bias.emplace_back(static_cast<int32_t>(rng() % V), (rng() % 2u) ? qnan : pinf);
            }
            int32_t tok = -1;
            CHECK(nc_sample_logits_host(work, sp, &srng, &tok).ok());
            CHECK(tok >= 0 && static_cast<uint32_t>(tok) < V);

            std::vector<float> eff = orig;
            for (float& x : eff) {
                if (std::isnan(x)) x = ninf;
            }
            for (const auto& [tid, b] : sp.logit_bias) {
                if (tid >= 0 && static_cast<uint32_t>(tid) < V) eff[static_cast<uint32_t>(tid)] += b;
            }
            bool any_finite = false;
            for (float x : eff) any_finite = any_finite || std::isfinite(x);
            if (any_finite) {
                CHECK(std::isfinite(eff[static_cast<uint32_t>(tok)]));
                if (!(sp.temperature > 0.0f) || !std::isfinite(sp.temperature)) {
                    CHECK(tok == nc_greedy_valid_argmax(eff));
                }
            }
        }

        // (b) nc_append_logprob_entries
        {
            const uint32_t            K      = 1u + (rng() % std::min<uint32_t>(V, 20u));
            const int32_t             target = static_cast<int32_t>(rng() % V);
            std::vector<LogprobEntry> out;
            nc_append_logprob_entries(orig, K, target, &out);
            CHECK(out.size() >= K && out.size() <= K + 1u);
            for (const auto& e : out) {
                CHECK(e.token_id >= 0 && static_cast<uint32_t>(e.token_id) < V);
                CHECK(!std::isnan(e.logprob));
                CHECK(e.logprob <= 1e-4f);
            }
        }

        // (c) TP=2 argmax merge vs exact full-vocab scan
        {
            const uint32_t half = V / 2u;
            // Per-rank argmax (deliberately inject raw NaN when a rank is all-NaN to simulate an unguarded kernel).
            auto rank_argmax = [&](uint32_t begin, uint32_t end) -> NcRankArgmax {
                bool    all_nan = true;
                float   best    = ninf;
                int32_t arg     = static_cast<int32_t>(begin);
                bool    have    = false;
                for (uint32_t i = begin; i < end; ++i) {
                    if (!std::isnan(orig[i])) all_nan = false;
                    const float sv = nc_sane_logit(orig[i]);
                    if (!have || sv > best) {
                        best = sv;
                        arg  = static_cast<int32_t>(i);
                        have = true;
                    }
                }
                return NcRankArgmax{arg, all_nan ? qnan : best};
            };
            const std::array<NcRankArgmax, 2> r = {rank_argmax(0u, half), rank_argmax(half, V)};
            const int32_t merged                = nc_merge_tp_argmax(r);

            float   ref_best = ninf;
            int32_t ref_arg  = 0;
            bool    ref_have = false;
            for (uint32_t i = 0; i < V; ++i) {
                const float sv = nc_sane_logit(orig[i]);
                if (!ref_have || sv > ref_best) {
                    ref_best = sv;
                    ref_arg  = static_cast<int32_t>(i);
                    ref_have = true;
                }
            }
            CHECK(merged == ref_arg);
        }
    }
}

// =========================================================================================================
// 2. `run_mtp_lazy` `>16`-Row KV-Only Sub-Batcher Property Test
// =========================================================================================================
void test_lazy_mtp_kv_subchunker_property() {
    std::mt19937             rng(0x4D545053u);
    const std::array<uint32_t, 4> max_toks_set = {16u, 32u, 64u, 4096u};

    for (uint32_t trial = 0; trial < 400u; ++trial) {
        const uint32_t B          = 1u + (rng() % 16u);
        const uint32_t max_tokens = max_toks_set[trial % max_toks_set.size()];
        const uint32_t kv_cap     = std::min<uint32_t>(kNcGemvMaxRows, max_tokens);

        struct SimSlot {
            NcLazyMtpState            lazy{};
            uint32_t                  seq_len = 0;
            std::vector<uint32_t>     stash_pos;   // stash_pos[r] = trunk position stored at stash row r
            std::vector<uint32_t>     written_kv;  // positions written to MTP KV in chronological order
        };
        std::vector<SimSlot> slots(B);
        for (auto& s : slots) s.stash_pos.assign(kNcR1MtpStashRows, UINT32_MAX);

        const uint32_t steps = 20u + (rng() % 25u);
        for (uint32_t step = 0; step < steps; ++step) {
            // Build synthetic trunk forward rows for this step (one contiguous chunk per slot).
            std::vector<uint32_t> step_a(B);
            std::vector<uint32_t> step_h0(B);
            std::vector<uint32_t> trunk_pos_of_row;
            for (uint32_t b = 0; b < B; ++b) {
                step_a[b]  = 1u + (rng() % 8u);
                step_h0[b] = static_cast<uint32_t>(trunk_pos_of_row.size());
                for (uint32_t j = 0; j < step_a[b]; ++j) {
                    trunk_pos_of_row.push_back(slots[b].seq_len + j);
                }
            }

            std::vector<NcLazyMtpKvJobDesc> kv_jobs;
            std::vector<uint32_t>           kv_slot_of_job;
            struct DraftRun {
                uint32_t     slot = 0;
                NcLazyMtpRun run{};
                uint32_t     h_base = 0;
            };
            std::vector<DraftRun> draft_runs;

            for (uint32_t b = 0; b < B; ++b) {
                const bool          want = (rng() % 5u == 0u);
                const NcLazyMtpPlan p    = nc_lazy_mtp_plan(&slots[b].lazy, slots[b].seq_len, step_a[b], want);
                if (p.stash_n > 0u) {
                    CHECK(p.stash_dst + p.stash_n <= kNcR1MtpStashRows);
                    for (uint32_t j = 0; j < p.stash_n; ++j) {
                        slots[b].stash_pos[p.stash_dst + j] = trunk_pos_of_row[step_h0[b] + j];
                    }
                }
                if (p.kv.rows > 0u) {
                    const uint32_t jidx = static_cast<uint32_t>(kv_jobs.size());
                    kv_jobs.push_back(NcLazyMtpKvJobDesc{jidx, p.kv.pos0, p.kv.rows, 0u, p.kv.stash_rows,
                                                         static_cast<int32_t>(step_h0[b] + p.kv.h_off)});
                    kv_slot_of_job.push_back(b);
                }
                if (p.draft.rows > 0u) {
                    draft_runs.push_back(DraftRun{b, p.draft, step_h0[b]});
                }
                slots[b].seq_len += step_a[b];
            }

            // Sub-chunk `kv_jobs` and verify every invariant!
            const auto batches = nc_plan_lazy_mtp_kv_subbatches(kv_jobs, kv_cap);
            for (const auto& batch : batches) {
                uint32_t           batch_T = 0u;
                std::set<uint32_t> seen_slots;
                for (const NcLazyMtpKvSlice& sl : batch) {
                    CHECK(sl.rows > 0u);
                    batch_T += sl.rows;
                    const uint32_t b = kv_slot_of_job[sl.job_idx];
                    CHECK(seen_slots.insert(b).second); // no duplicate slot in one sub-batch
                    CHECK(sl.stash_rows <= sl.rows);
                    CHECK(sl.stash_off + sl.stash_rows <= kNcR1MtpStashRows);
                    const uint32_t trunk_rows = sl.rows - sl.stash_rows;
                    CHECK(sl.h_row >= 0);
                    CHECK(static_cast<uint32_t>(sl.h_row) + trunk_rows <= trunk_pos_of_row.size());

                    // Verify EVERY single row maps to the exact expected causal trunk position!
                    for (uint32_t j = 0; j < sl.rows; ++j) {
                        const uint32_t expected_pos = sl.pos0 + j;
                        const uint32_t actual_pos =
                            (j < sl.stash_rows)
                                ? slots[b].stash_pos[sl.stash_off + j]
                                : trunk_pos_of_row[static_cast<uint32_t>(sl.h_row) + (j - sl.stash_rows)];
                        CHECK(actual_pos == expected_pos);
                        slots[b].written_kv.push_back(expected_pos);
                    }
                }
                CHECK(batch_T >= 1u && batch_T <= kv_cap);
                CHECK(batch_T <= max_tokens);
            }

            // Execute draft runs after KV flushes and verify positions too.
            for (const DraftRun& dr : draft_runs) {
                for (uint32_t j = 0; j < dr.run.rows; ++j) {
                    const uint32_t expected_pos = dr.run.pos0 + j;
                    const uint32_t actual_pos =
                        (j < dr.run.stash_rows)
                            ? slots[dr.slot].stash_pos[j]
                            : trunk_pos_of_row[dr.h_base + dr.run.h_off + (j - dr.run.stash_rows)];
                    CHECK(actual_pos == expected_pos);
                    slots[dr.slot].written_kv.push_back(expected_pos);
                }
            }
        }

        // Flush any remaining stashed rows at the end of the trajectory (with a final want=true step of a=1)
        // and assert exact contiguous causal coverage [0, seq_len) for EVERY slot!
        for (uint32_t b = 0; b < B; ++b) {
            const uint32_t      final_pos = slots[b].seq_len;
            const NcLazyMtpPlan p         = nc_lazy_mtp_plan(&slots[b].lazy, final_pos, 1u, true);
            if (p.kv.rows > 0u) {
                const NcLazyMtpKvJobDesc desc{0u, p.kv.pos0, p.kv.rows, 0u, p.kv.stash_rows, 0};
                const auto               batches = nc_plan_lazy_mtp_kv_subbatches(std::span(&desc, 1u), kv_cap);
                for (const auto& batch : batches) {
                    uint32_t batch_T = 0u;
                    for (const auto& sl : batch) {
                        batch_T += sl.rows;
                        for (uint32_t j = 0; j < sl.rows; ++j) {
                            const uint32_t actual =
                                (j < sl.stash_rows) ? slots[b].stash_pos[sl.stash_off + j] : final_pos;
                            CHECK(actual == sl.pos0 + j);
                            slots[b].written_kv.push_back(sl.pos0 + j);
                        }
                    }
                    CHECK(batch_T <= kv_cap);
                }
            }
            for (uint32_t j = 0; j < p.draft.rows; ++j) {
                const uint32_t actual = (j < p.draft.stash_rows) ? slots[b].stash_pos[j] : final_pos;
                CHECK(actual == p.draft.pos0 + j);
                slots[b].written_kv.push_back(p.draft.pos0 + j);
            }
            slots[b].seq_len += 1u;

            CHECK(slots[b].written_kv.size() == slots[b].seq_len);
            for (uint32_t pos = 0; pos < slots[b].seq_len; ++pos) {
                CHECK(slots[b].written_kv[pos] == pos);
            }
        }
    }
}

// =========================================================================================================
// 3. `NemoChonkPrefixCache` O_DIRECT Pin/Reload Property Test
// =========================================================================================================
void test_nemochonk_prefix_cache_direct_pin_reload() {
    namespace fs = std::filesystem;
    const char*    tmp_env = std::getenv("TMPDIR");
    const fs::path base    = (tmp_env && tmp_env[0] != '\0') ? fs::path(tmp_env) : fs::temp_directory_path();
    const fs::path dir     = base / "nc_r4_direct_pin_test";
    std::error_code ec;
    fs::remove_all(dir, ec);
    fs::create_directories(dir, ec);

    Hash256 fp{};
    for (size_t i = 0; i < fp.size(); ++i) fp[i] = static_cast<uint8_t>(0x30u + i);

    NcPrefixCacheConfig cfg{};
    cfg.ram_max_bytes       = 48ULL * 1024ULL;
    cfg.ssd_dir             = dir.string();
    cfg.ssd_max_bytes       = 16ULL << 20;
    cfg.max_pinned_fraction = 0.50;
    cfg.build_fp            = fp;
    cfg.tp                  = 1u;
    cfg.mtp_layer           = 4u;
    cfg.async_ssd_max_jobs  = 64u;

    std::mt19937 rng(0x4E435049u);
    struct Saved {
        std::vector<int32_t> toks;
        std::vector<uint8_t> bytes;
        bool                 pinned = false;
    };
    std::vector<Saved> saved;

    {
        std::unique_ptr<NemoChonkPrefixCache> pc;
        CHECK(NemoChonkPrefixCache::create_cpu_for_test(cfg, &pc).ok());
        CHECK(pc->ssd_cache_on());

        for (uint32_t i = 0; i < 24u; ++i) {
            const uint32_t len = 10u + (rng() % 20u);
            Saved          s;
            s.toks.resize(len);
            for (uint32_t j = 0; j < len; ++j) s.toks[j] = static_cast<int32_t>(2000u + i * 64u + j);
            const size_t psz = 18000u + (rng() % 14000u);
            s.bytes.resize(psz);
            for (size_t b = 0; b < psz; ++b) s.bytes[b] = static_cast<uint8_t>((rng() ^ (i * 97u)) & 0xFFu);

            CHECK(pc->put_raw_for_test(s.toks, s.bytes, len, /*pinned=*/false).ok());
            if (i < 4u) {
                // Flush first so pin() takes the persist_ssd_pin(O_RDWR | O_DIRECT + fdatasync/fsync) path.
                pc->flush();
                pc->pin(s.toks);
                pc->flush();
                s.pinned = true;
            } else if (i < 8u) {
                // Pin while queued/in-flight (exercises write_ssd_file need_pin_patch O_DIRECT + sync path).
                pc->pin(s.toks);
                pc->flush();
                s.pinned = true;
            } else {
                // Flush before next insert evicts RAM so pending SSD writes are never cancelled.
                pc->flush();
            }
            saved.push_back(std::move(s));
        }
        pc->flush();

        // Entries 0..7 were evicted from L1 RAM by subsequent unpinned inserts; verify L2 lookup & pinned flag.
        for (uint32_t i = 0; i < 8u; ++i) {
            std::vector<int32_t> q = saved[i].toks;
            q.push_back(888888);
            NcPrefixMatch        m{};
            std::vector<uint8_t> got;
            CHECK(pc->lookup_raw_for_test(q, &m, &got).ok());
            CHECK(m.matched_tokens == saved[i].toks.size());
            CHECK(m.pinned);
            CHECK(got == saved[i].bytes);
        }
    }

    // Reopen fresh instance from the same SSD dir -> forces scan_ssd_dir + O_DIRECT header read + checksum verify!
    {
        std::unique_ptr<NemoChonkPrefixCache> reloaded;
        CHECK(NemoChonkPrefixCache::create_cpu_for_test(cfg, &reloaded).ok());
        CHECK(reloaded->ssd_cache_on());

        for (uint32_t i = 0; i < saved.size(); ++i) {
            CHECK(reloaded->contains(saved[i].toks, uint32_t(saved[i].toks.size())));
            CHECK(reloaded->is_pinned(saved[i].toks) == saved[i].pinned);

            std::vector<int32_t> q = saved[i].toks;
            q.push_back(555555);
            NcPrefixMatch        m{};
            std::vector<uint8_t> got;
            CHECK(reloaded->lookup_raw_for_test(q, &m, &got).ok());
            CHECK(m.from_ssd);
            CHECK(m.matched_tokens == saved[i].toks.size());
            CHECK(m.pinned == saved[i].pinned);
            CHECK(got == saved[i].bytes);
        }
    }

    fs::remove_all(dir, ec);
}

// =========================================================================================================
// 4. Vocab-Bounds & `max_model_len` Validation Tests
// =========================================================================================================
void test_vocab_and_context_bounds() {
    constexpr uint32_t kVocab  = 131072u;
    constexpr uint32_t kMaxLen = 128u;

    CHECK(nc_validate_prompt_tokens({}, kVocab, kMaxLen, false).code == ErrorCode::InvalidArgument);
    CHECK(nc_validate_prompt_tokens({}, kVocab, kMaxLen, true).code == ErrorCode::InvalidArgument);

    std::vector<int32_t> exact(kMaxLen, 42);
    CHECK(nc_validate_prompt_tokens(exact, kVocab, kMaxLen, false).code == ErrorCode::ContextOverflow);
    CHECK(nc_validate_prompt_tokens(exact, kVocab, kMaxLen, true).ok());

    std::vector<int32_t> over(kMaxLen + 1u, 42);
    CHECK(nc_validate_prompt_tokens(over, kVocab, kMaxLen, false).code == ErrorCode::ContextOverflow);
    CHECK(nc_validate_prompt_tokens(over, kVocab, kMaxLen, true).code == ErrorCode::ContextOverflow);

    std::vector<int32_t> neg = {0, -5, 1};
    CHECK(nc_validate_prompt_tokens(neg, kVocab, kMaxLen, false).code == ErrorCode::InvalidArgument);
    CHECK(nc_validate_prompt_tokens(neg, kVocab, kMaxLen, true).code == ErrorCode::InvalidArgument);

    std::vector<int32_t> oob = {0, static_cast<int32_t>(kVocab)};
    CHECK(nc_validate_prompt_tokens(oob, kVocab, kMaxLen, false).code == ErrorCode::InvalidArgument);
    CHECK(nc_validate_prompt_tokens(oob, kVocab, kMaxLen, true).code == ErrorCode::InvalidArgument);

    std::vector<int32_t> ok_toks = {0, static_cast<int32_t>(kVocab - 1u)};
    CHECK(nc_validate_prompt_tokens(ok_toks, kVocab, kMaxLen, false).ok());
    CHECK(nc_validate_prompt_tokens(ok_toks, kVocab, kMaxLen, true).ok());
}

// =========================================================================================================
// 5. `PACKED_PREFILL` Burst-Wait, Per-Seq Small-Proj Planner, `moe_routed` `sn == 1` Guard & R3 Flag
// =========================================================================================================
void test_packed_prefill_and_moe_sn1_guard() {
    // (a) R3 catch-up pricing remains opt-in default OFF.
    CHECK(!nc_r3_catchup_price_enabled());

    // (b) `moe_routed` `sn == 1` guard across all (n, moe_rows_f32, E, kk) combinations.
    std::mt19937 rng(0x4D4F4531u);
    for (uint32_t moe_rows_f32 : {2u, 4u, 8u, 16u, 32u}) {
        for (uint32_t n = 1u; n <= 64u; ++n) {
            const bool allow = (n >= 8u && n <= kNcMoeSmallDedupMaxTokens);
            for (uint32_t s0 = 0; s0 < n; s0 += moe_rows_f32) {
                const uint32_t sn = std::min(moe_rows_f32, n - s0);
                const bool     u  = nc_moe_subchunk_use_small_dedup(allow, sn, 512u, 10u);
                if (sn < 2u) {
                    // Targeted regression: `n % moe_rows_f32 == 1` tail MUST fall back to mxfp4_moe_forward!
                    CHECK(!u);
                } else if (allow && mxfp4_moe_small_dedup_supported(sn, 512u, 10u)) {
                    CHECK(u);
                }
            }
        }
    }

    // (c) `nc_plan_per_seq_small_proj` for packed prefill batch=4 ctx=1024 (N=48 gdp_w_db, N=128/512 moe_gate).
    {
        const std::array<uint32_t, 4> batch4 = {1024u, 1024u, 1024u, 1024u};
        for (const auto& [N, f32] : std::array<std::pair<uint32_t, bool>, 3>{{{48u, false}, {128u, true}, {512u, true}}}) {
            const auto plan = nc_plan_per_seq_small_proj(batch4, 4096u, N, 4096u, f32, true, false);
            CHECK(plan.size() == 4u);
            for (uint32_t i = 0; i < 4u; ++i) {
                CHECK(plan[i].row_off == i * 1024u);
                CHECK(plan[i].rows == 1024u);
                CHECK(plan[i].gemm_m == 1024u);
                CHECK(plan[i].path == NcSmallProjPath::Gemm);
            }
            // Strict rows-exact always uses row-invariant GEMV.
            const auto exact_plan = nc_plan_per_seq_small_proj(batch4, 4096u, N, 4096u, f32, true, true);
            CHECK(exact_plan.size() == 1u);
            CHECK(exact_plan[0].path == NcSmallProjPath::Gemv);
            CHECK(exact_plan[0].rows == 4096u);
        }
    }

    // Property test: random multi-seq splits never exceed `mp` on Gemm items and cover [0, sum) contiguously.
    for (uint32_t t = 0; t < 300u; ++t) {
        const uint32_t        mp = 64u * (1u + (rng() % 64u));
        const uint32_t        S  = 1u + (rng() % 8u);
        std::vector<uint32_t> lens;
        uint32_t              rem = mp;
        for (uint32_t i = 0; i < S && rem > 0u; ++i) {
            const uint32_t n = 1u + (rng() % std::min<uint32_t>(rem, 1024u));
            lens.push_back(n);
            rem -= n;
        }
        const uint32_t N   = (t % 3u == 0u) ? 48u : ((t % 3u == 1u) ? 128u : 512u);
        const bool     f32 = (t % 3u != 0u);
        const auto     pl  = nc_plan_per_seq_small_proj(lens, mp, N, 4096u, f32, true, false);
        uint32_t       off = 0u;
        for (const auto& it : pl) {
            CHECK(it.row_off == off);
            CHECK(it.rows > 0u);
            if (it.path == NcSmallProjPath::Gemm) {
                CHECK(it.row_off + it.gemm_m <= mp);
                CHECK(it.gemm_m >= it.rows);
            }
            off += it.rows;
        }
        uint32_t sum = 0u;
        for (uint32_t n : lens) sum += n;
        CHECK(off == sum);
    }

    // (d) `nc_burst_wait_for_packed_prefill`: 0 ms when counters == 0; drains cleanly when sibling holds counter.
    {
        std::atomic<uint32_t> sub{0u}, tok{0u};
        const auto            t0      = std::chrono::steady_clock::now();
        const bool            waited0 = nc_burst_wait_for_packed_prefill(sub, tok, [] { return false; });
        const auto            us0     = std::chrono::duration_cast<std::chrono::microseconds>(
                                std::chrono::steady_clock::now() - t0)
                                .count();
        CHECK(!waited0);
        CHECK(us0 < 1000); // instantaneous when both counters are 0

        sub.store(1u, std::memory_order_release);
        std::atomic<bool> released{false};
        std::thread       sibling([&] {
            std::this_thread::sleep_for(std::chrono::microseconds(300));
            released.store(true, std::memory_order_release);
            sub.store(0u, std::memory_order_release);
        });
        const bool waited1 = nc_burst_wait_for_packed_prefill(sub, tok, [] { return false; },
                                                              std::chrono::microseconds(10000));
        sibling.join();
        CHECK(waited1);
        CHECK(released.load(std::memory_order_acquire));
    }
}

} // namespace

int main() {
    test_sampling_logprobs_and_tp2_argmax();
    test_lazy_mtp_kv_subchunker_property();
    test_nemochonk_prefix_cache_direct_pin_reload();
    test_vocab_and_context_bounds();
    test_packed_prefill_and_moe_sn1_guard();
    if (g_fail != 0) {
        std::fprintf(stderr, "test_nemochonk_r4_cpu: %d failures\n", g_fail);
        return 1;
    }
    std::printf("test_nemochonk_r4_cpu: PASS\n");
    return 0;
}
