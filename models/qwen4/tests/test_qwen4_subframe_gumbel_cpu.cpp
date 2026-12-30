// models/qwen4/tests/test_qwen4_subframe_gumbel_cpu.cpp — CPU unit & deterministic property tests for:
//   1. Opt-in default-OFF flags (`MAGNETO_SPEC_GUMBEL_KEYED`, `MAGNETO_Q4_DFLASH_INGEST_SLOTLESS`,
//      `MAGNETO_Q4_DFLASH_TOPK_W2`).
//   2. Keyed Gumbel-Max Mode-B chi-square / TVD exactness (< 0.008 over 100k draws) + finite float-math noise.
//   3. Exact `spec=off == spec=dflash` seed parity across `k=0..7` and varied draft tokens.
//   4. Guardrail proving coupled keyed mode NEVER calls `spec_reject_step`.
//   5. Steady-state `TargetDistScratch` reuse (`qwen4_target_dist_into`).
//   6. Slotless ingest graph cache key-space test (`slot in 0..15, rows in 1..64, tap_row` -> <= 64 entries,
//      0 evictions, 0 eager fallbacks).
//   7. 5,000-trial randomized CPU reference oracle for the 1-barrier 2-stage wave32 top-K block selector
//      (including ties, `-Inf`, `+Inf`, `-0/+0`, and `NaN` handling).
//   8. Link coverage for all new HIP launchers / HIP-off stubs.

#include "../kernels/qwen4_dflash.hpp"
#include "../src/qwen4_sampled_window.hpp"
#include "attn_launchers.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <new>
#include <numeric>
#include <random>
#include <vector>

#if defined(__has_feature)
#  if __has_feature(address_sanitizer)
#    define Q4_TEST_HAS_ASAN 1
#  endif
#endif
#if defined(__SANITIZE_ADDRESS__)
#  define Q4_TEST_HAS_ASAN 1
#endif

namespace {
std::atomic<uint64_t> g_heap_alloc_count{0u};
std::atomic<bool>     g_heap_alloc_track{false};
} // namespace

#if !defined(Q4_TEST_HAS_ASAN)
void* operator new(std::size_t sz) {
    if (g_heap_alloc_track.load(std::memory_order_relaxed)) {
        g_heap_alloc_count.fetch_add(1u, std::memory_order_relaxed);
    }
    if (sz == 0u) sz = 1u;
    void* p = std::malloc(sz);
    if (p == nullptr) throw std::bad_alloc();
    return p;
}
void operator delete(void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void* operator new[](std::size_t sz) { return ::operator new(sz); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }
#endif

namespace magneto::k_attn {
void hip_launch_sample_keyed_gumbel_max(void* hip_stream, const SamplerLaunchArgs& a);
} // namespace magneto::k_attn

namespace {

int g_fail = 0;

#define CHECK(cond)                                                              \
    do {                                                                         \
        if (!(cond)) {                                                           \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            ++g_fail;                                                            \
        }                                                                        \
    } while (0)

using namespace magneto;
using namespace magneto::qwen4;
using namespace magneto::qwen4::k_dflash_subframe;

void test_opt_in_flags_default_off() {
    qwen4_set_spec_gumbel_keyed_override_for_test(-1);
    qwen4_set_dflash_ingest_slotless_override_for_test(-1);
    qwen4_set_dflash_topk_w2_override_for_test(-1);

    // Unless explicitly overridden in environment: Gumbel-keyed defaults OFF, promoted DFlash wins default ON.
    if (std::getenv("MAGNETO_SPEC_GUMBEL_KEYED") == nullptr) CHECK(!qwen4_spec_gumbel_keyed_enabled());
    if (std::getenv("MAGNETO_Q4_DFLASH_INGEST_SLOTLESS") == nullptr &&
        std::getenv("MAGNETO_NO_Q4_DFLASH_INGEST_SLOTLESS") == nullptr) {
        CHECK(qwen4_dflash_ingest_slotless_enabled());
    }
    if (std::getenv("MAGNETO_Q4_DFLASH_TOPK_W2") == nullptr &&
        std::getenv("MAGNETO_NO_Q4_DFLASH_TOPK_W2") == nullptr) {
        CHECK(qwen4_dflash_topk_w2_enabled());
    }

    qwen4_set_spec_gumbel_keyed_override_for_test(1);
    CHECK(qwen4_spec_gumbel_keyed_enabled());
    qwen4_set_spec_gumbel_keyed_override_for_test(0);
    CHECK(!qwen4_spec_gumbel_keyed_enabled());
    qwen4_set_spec_gumbel_keyed_override_for_test(-1);

    qwen4_set_dflash_ingest_slotless_override_for_test(1);
    CHECK(qwen4_dflash_ingest_slotless_enabled());
    qwen4_set_dflash_ingest_slotless_override_for_test(0);
    CHECK(!qwen4_dflash_ingest_slotless_enabled());
    qwen4_set_dflash_ingest_slotless_override_for_test(-1);

    qwen4_set_dflash_topk_w2_override_for_test(1);
    CHECK(qwen4_dflash_topk_w2_enabled());
    qwen4_set_dflash_topk_w2_override_for_test(0);
    CHECK(!qwen4_dflash_topk_w2_enabled());
    qwen4_set_dflash_topk_w2_override_for_test(-1);
}

void test_gumbel_keyed_tvd_and_chi_square() {
    // 1. Float-math Gumbel noise finiteness across extreme hashes & 100k draws.
    for (uint64_t key : {0ULL, 1ULL, 0x9E3779B97F4A7C15ULL, 0xFFFFFFFFFFFFFFFFULL}) {
        for (int32_t tok = 0; tok < 2048; ++tok) {
            const float g = qwen4_gumbel_keyed_f32(key, tok);
            CHECK(std::isfinite(g));
        }
    }

    // 2. Mode-B statistical exactness: TVD < 0.008 & chi-square check over 100,000 draws
    //    for BOTH double-precision `armature::cache::sample_dist_keyed` AND float-math Gumbel-Max!
    constexpr uint32_t kDraws = 100000u;
    const std::vector<std::vector<double>> dists = {
        {0.50, 0.25, 0.125, 0.075, 0.03, 0.02},
        {0.20, 0.20, 0.20, 0.20, 0.20},
        {0.82, 0.09, 0.05, 0.03, 0.01},
        {0.05, 0.15, 0.35, 0.30, 0.10, 0.05},
    };

    for (size_t di = 0; di < dists.size(); ++di) {
        const auto&               probs = dists[di];
        const size_t              M     = probs.size();
        armature::cache::SparseDist p{};
        std::vector<float>        log_p(M);
        for (size_t i = 0; i < M; ++i) {
            p.entries.push_back(armature::cache::ProbEntry{static_cast<int32_t>(i * 7u + 3u), probs[i]});
            log_p[i] = std::log(static_cast<float>(probs[i]));
        }

        std::vector<uint32_t> counts_f64(M, 0u);
        std::vector<uint32_t> counts_f32(M, 0u);
        const uint64_t        base_seed = 0x517CC1B727220A95ULL + static_cast<uint64_t>(di) * 1337ULL;

        for (uint32_t t = 0u; t < kDraws; ++t) {
            const uint64_t pos = static_cast<uint64_t>(t);
            const int32_t  y64 = armature::cache::sample_dist_keyed(p, base_seed, pos);
            int32_t        idx64 = -1;
            for (size_t i = 0; i < M; ++i) {
                if (p.entries[i].id == y64) {
                    idx64 = static_cast<int32_t>(i);
                    break;
                }
            }
            CHECK(idx64 >= 0);
            if (idx64 >= 0) ++counts_f64[static_cast<size_t>(idx64)];

            // Float-math kernel equivalent: argmax_i (log(p_i) + qwen4_gumbel_keyed_f32(pos_key, tok_i))
            const uint64_t pk = armature::cache::gumbel_pos_key(base_seed, pos);
            float          best_s = -std::numeric_limits<float>::infinity();
            size_t         best_i = 0u;
            for (size_t i = 0; i < M; ++i) {
                const float sc = log_p[i] + qwen4_gumbel_keyed_f32(pk, p.entries[i].id);
                if (i == 0u || sc > best_s) {
                    best_s = sc;
                    best_i = i;
                }
            }
            ++counts_f32[best_i];
        }

        double tvd64 = 0.0, chi64 = 0.0;
        double tvd32 = 0.0, chi32 = 0.0;
        for (size_t i = 0; i < M; ++i) {
            const double emp64 = static_cast<double>(counts_f64[i]) / static_cast<double>(kDraws);
            const double emp32 = static_cast<double>(counts_f32[i]) / static_cast<double>(kDraws);
            const double exp_c = probs[i] * static_cast<double>(kDraws);
            tvd64 += 0.5 * std::abs(emp64 - probs[i]);
            tvd32 += 0.5 * std::abs(emp32 - probs[i]);
            chi64 += (static_cast<double>(counts_f64[i]) - exp_c) * (static_cast<double>(counts_f64[i]) - exp_c) / exp_c;
            chi32 += (static_cast<double>(counts_f32[i]) - exp_c) * (static_cast<double>(counts_f32[i]) - exp_c) / exp_c;
        }
        CHECK(tvd64 < 0.008);
        CHECK(tvd32 < 0.008);
        // df <= 5: chi-square < 30 corresponds to p > 1e-5 (ultra-safe against random flakiness, catches any bias!).
        CHECK(chi64 < 30.0);
        CHECK(chi32 < 30.0);
    }
}

void test_spec_off_vs_dflash_seed_parity_and_guardrail() {
    std::mt19937_64                     rng(0xD1A542026ULL);
    std::uniform_real_distribution<float> lg_dist(-4.0f, 4.0f);
    constexpr uint32_t                  kVocab = 128u;
    constexpr uint32_t                  kSteps = 12u;

    armature::cache::TargetDistScratch scratch;
    scratch.reserve(kVocab);
    armature::cache::SparseDist target_dist;
    target_dist.entries.reserve(kVocab);
    std::vector<float>   logits_buf(kVocab, 0.0f);
    std::vector<float>   rej_work;
    std::vector<int32_t> rej_ids;
    std::vector<double>  rej_probs;
    rej_work.reserve(kVocab);
    rej_ids.reserve(kVocab);
    rej_probs.reserve(kVocab);

    SamplingParams sp{};
    sp.temperature = 0.7f;
    sp.top_p       = 0.95f;
    sp.top_k       = 32;
    sp.min_p       = 0.02f;

    Qwen4SampledVerifyCounters guardrail_counters{};

    // Warm up the exact engine helper once so scratch capacities are settled before counting heap allocs.
    {
        std::vector<float> warm(kVocab, 0.0f);
        qwen4_target_dist_into(warm, sp, scratch, target_dist);
    }

    for (uint32_t trial = 0u; trial < 40u; ++trial) {
        const uint64_t seq_seed = rng();
        const uint64_t pos0     = 17u + (rng() % 2000u);

        // Pre-generate fixed raw logits & reference target distributions for positions [pos0, pos0 + kSteps).
        std::vector<std::vector<float>>          all_logits(kSteps, std::vector<float>(kVocab));
        std::vector<armature::cache::SparseDist> all_dists(kSteps);
        for (uint32_t s = 0u; s < kSteps; ++s) {
            for (uint32_t v = 0u; v < kVocab; ++v) all_logits[s][v] = lg_dist(rng);
            qwen4_target_dist_into(all_logits[s], sp, scratch, all_dists[s]);
        }

        // Reference `spec=off` (k = 0) sequence:
        std::vector<int32_t> ref_seq(kSteps);
        for (uint32_t s = 0u; s < kSteps; ++s) {
            ref_seq[s] = armature::cache::sample_dist_keyed(all_dists[s], seq_seed, pos0 + s);
        }

        // Verify exact bitwise token-ID parity across EVERY k in 0..7 and varied draft strategies
        // using `qwen4_verify_sampled_rows` — the EXACT shared helper called by `Qwen4Engine`!
        for (uint32_t k = 0u; k <= 7u; ++k) {
            for (uint32_t mode_variant = 0u; mode_variant < 3u; ++mode_variant) {
                std::vector<int32_t> emitted;
                emitted.reserve(kSteps);
                uint32_t cur = 0u;
                while (cur < kSteps) {
                    const uint32_t rem    = kSteps - cur;
                    const uint32_t step_k = std::min<uint32_t>(k, rem > 0u ? rem - 1u : 0u);
                    std::array<int32_t, 8>          drafts{};
                    std::array<Qwen4SparseDist16, 8> dummy_qs{};
                    std::array<int32_t, 16>         out_toks{};

                    for (uint32_t j = 0u; j < step_k; ++j) {
                        if (mode_variant == 0u) {
                            // Coupled DFlash-2 keyed Gumbel-Max candidate scoring:
                            std::array<int32_t, 16> cids{};
                            std::array<float, 16>   clgs{};
                            for (uint32_t c = 0u; c < 16u; ++c) {
                                cids[c] = static_cast<int32_t>((cur + j * 13u + c * 5u) % kVocab);
                                clgs[c] = lg_dist(rng);
                            }
                            const Qwen4GumbelPick pk = qwen4_score_dflash_row_gumbel_keyed(
                                cids.data(), clgs.data(), 16u, sp.temperature, seq_seed, pos0 + cur + j, 0.0f, kVocab);
                            drafts[j] = pk.token_id;
                        } else if (mode_variant == 1u) {
                            // Perfect oracle drafts (forces full-chain acceptance + bonus token):
                            drafts[j] = ref_seq[cur + j];
                        } else {
                            // Adversarial mismatch at position 0 (proves lazy early-exit fetches only 1 row!):
                            drafts[j] = (ref_seq[cur + j] + 1) % static_cast<int32_t>(kVocab);
                        }
                    }

                    const Qwen4SampledVerifyMode vmode = qwen4_sampled_verify_mode_for_step(/*keyed_coupled=*/true);
                    CHECK(vmode == Qwen4SampledVerifyMode::GumbelKeyed);
                    uint64_t                   dummy_rng = 0x12345678ULL;
                    Qwen4SampledVerifyOut      vout{};
                    Qwen4SampledVerifyCounters step_counters{};

                    const size_t cap_lg  = logits_buf.capacity();
                    const size_t cap_idx = scratch.indices.capacity();
                    const size_t cap_prb = scratch.probs.capacity();
                    const size_t cap_out = target_dist.entries.capacity();

                    g_heap_alloc_count.store(0u, std::memory_order_relaxed);
                    g_heap_alloc_track.store(true, std::memory_order_relaxed);
                    Status vs = qwen4_verify_sampled_rows(
                        vmode, step_k, drafts.data(), dummy_qs.data(), sp, seq_seed, pos0 + cur, &dummy_rng,
                        logits_buf, scratch, target_dist, rej_work, rej_ids, rej_probs, out_toks.data(),
                        static_cast<uint32_t>(out_toks.size()),
                        [&](uint32_t j, std::vector<float>& buf) -> Status {
                            std::copy(all_logits[cur + j].begin(), all_logits[cur + j].end(), buf.begin());
                            return Status::Ok();
                        },
                        &vout, &step_counters);
                    g_heap_alloc_track.store(false, std::memory_order_relaxed);
                    const uint64_t step_allocs = g_heap_alloc_count.load(std::memory_order_relaxed);

                    CHECK(vs.ok());
                    // 0-alloc steady-state guarantee on the exact engine path!
                    CHECK(step_allocs == 0u);
                    CHECK(logits_buf.capacity() == cap_lg);
                    CHECK(scratch.indices.capacity() == cap_idx);
                    CHECK(scratch.probs.capacity() == cap_prb);
                    CHECK(target_dist.entries.capacity() == cap_out);

                    // Lazy early-exit guarantee: stops on first mismatch, never fetches/builds unused tail rows!
                    const uint32_t expect_rows = std::min<uint32_t>(vout.accepted + 1u, step_k + 1u);
                    CHECK(vout.emitted == expect_rows);
                    CHECK(step_counters.rows_fetched == expect_rows);
                    if (mode_variant == 2u && step_k > 0u) {
                        CHECK(vout.accepted == 0u);
                        CHECK(step_counters.rows_fetched == 1u);
                    }
                    // Guardrail: `spec_reject_step` NEVER called and `rng_state` untouched!
                    CHECK(step_counters.reject_step_calls == 0u);
                    CHECK(dummy_rng == 0x12345678ULL);

                    guardrail_counters.keyed_verify_calls += step_counters.keyed_verify_calls;
                    guardrail_counters.reject_step_calls += step_counters.reject_step_calls;
                    guardrail_counters.rows_fetched += step_counters.rows_fetched;

                    // Cross-check bit-exact equivalence against `armature::cache::spec_verify_chain_keyed`!
                    if (trial < 4u) {
                        std::vector<int32_t>                     dv(drafts.begin(), drafts.begin() + step_k);
                        std::vector<armature::cache::SparseDist> sdv(all_dists.begin() + cur,
                                                                     all_dists.begin() + cur + step_k + 1u);
                        const auto ref_kv = armature::cache::spec_verify_chain_keyed(dv, sdv, seq_seed, pos0 + cur);
                        CHECK(vout.accepted == ref_kv.accepted);
                        CHECK(vout.emitted == ref_kv.committed);
                        for (uint32_t e = 0u; e < vout.emitted; ++e) CHECK(out_toks[e] == ref_kv.emitted[e]);
                    }

                    for (uint32_t e = 0u; e < vout.emitted; ++e) {
                        if (emitted.size() < kSteps) emitted.push_back(out_toks[e]);
                    }
                    cur += vout.emitted;
                }
                CHECK(emitted == ref_seq);
            }
        }
    }

    // CRITICAL GUARDRAIL ASSERTION: coupled keyed mode NEVER invoked `spec_reject_step`!
    CHECK(guardrail_counters.keyed_verify_calls > 1000u);
    CHECK(guardrail_counters.reject_step_calls == 0u);

    // Verify default Rejection mode (`keyed_coupled=false`) routes through `qwen4_verify_sampled_rows` to rejection sampling.
    {
        Qwen4SampledVerifyCounters rej_counters{};
        const Qwen4SampledVerifyMode rmode = qwen4_sampled_verify_mode_for_step(/*keyed_coupled=*/false);
        CHECK(rmode == Qwen4SampledVerifyMode::Rejection);
        std::vector<float> flat_logits(kVocab, -10.0f);
        flat_logits[1] = 2.0f;
        flat_logits[2] = 1.6f;
        std::array<int32_t, 2>           drafts = {1, 2};
        Qwen4SparseDist16                q{};
        q.count    = 2u;
        q.ids[0]   = 1;
        q.probs[0] = 0.5f;
        q.ids[1]   = 2;
        q.probs[1] = 0.5f;
        std::array<Qwen4SparseDist16, 2> qs = {q, q};
        std::array<int32_t, 4>           out_toks{};
        uint64_t                         rstate = 0xCAFEBABEULL;
        Qwen4SampledVerifyOut            vout{};
        Status vs = qwen4_verify_sampled_rows(
            rmode, 2u, drafts.data(), qs.data(), sp, 0ULL, 0ULL, &rstate, logits_buf, scratch, target_dist,
            rej_work, rej_ids, rej_probs, out_toks.data(), static_cast<uint32_t>(out_toks.size()),
            [&](uint32_t /*j*/, std::vector<float>& buf) -> Status {
                buf = flat_logits;
                return Status::Ok();
            },
            &vout, &rej_counters);
        CHECK(vs.ok());
        CHECK(vout.emitted >= 1u);
        CHECK(rej_counters.reject_step_calls >= 1u);
        CHECK(rej_counters.keyed_verify_calls == 0u);
    }

    // Verify `top_p == 0.0f` means "disabled" in `qwen4_target_dist_into` (matching `Qwen4Graph::sample_row`),
    // NOT argmax!
    {
        std::vector<float> tie_logits(64u, -1e9f);
        tie_logits[5]  = 2.0f;
        tie_logits[11] = 2.0f;
        tie_logits[29] = 2.0f;
        SamplingParams sp0{};
        sp0.temperature = 1.0f;
        sp0.top_p       = 0.0f;
        sp0.top_k       = 0;
        sp0.min_p       = 0.0f;
        qwen4_target_dist_into(tie_logits, sp0, scratch, target_dist);
        CHECK(target_dist.entries.size() >= 3u);
        double p5 = 0.0, p11 = 0.0, p29 = 0.0;
        for (const auto& e : target_dist.entries) {
            if (e.id == 5) p5 = e.prob;
            if (e.id == 11) p11 = e.prob;
            if (e.id == 29) p29 = e.prob;
        }
        CHECK(std::abs(p5 - (1.0 / 3.0)) < 1e-5);
        CHECK(std::abs(p11 - (1.0 / 3.0)) < 1e-5);
        CHECK(std::abs(p29 - (1.0 / 3.0)) < 1e-5);
    }
}

void test_target_dist_scratch_zero_realloc_steady_state() {
    constexpr uint32_t                 kVocab = 4096u;
    std::mt19937                       rng(0x5C8A7C4u);
    std::uniform_real_distribution<float> dist(-6.0f, 6.0f);
    std::vector<float>                 logits(kVocab);
    SamplingParams                     sp{};
    sp.temperature = 0.8f;
    sp.top_k       = 64;
    sp.top_p       = 0.9f;
    sp.min_p       = 0.01f;

    armature::cache::TargetDistScratch scratch;
    scratch.reserve(kVocab);
    armature::cache::SparseDist out;
    out.entries.reserve(kVocab);

    // Warmup call
    for (uint32_t i = 0u; i < kVocab; ++i) logits[i] = dist(rng);
    qwen4_target_dist_into(logits, sp, scratch, out);
    const size_t cap_idx = scratch.indices.capacity();
    const size_t cap_prb = scratch.probs.capacity();
    const size_t cap_out = out.entries.capacity();

    for (uint32_t it = 0u; it < 200u; ++it) {
        for (uint32_t i = 0u; i < kVocab; ++i) logits[i] = dist(rng);
        g_heap_alloc_count.store(0u, std::memory_order_relaxed);
        g_heap_alloc_track.store(true, std::memory_order_relaxed);
        qwen4_target_dist_into(logits, sp, scratch, out);
        g_heap_alloc_track.store(false, std::memory_order_relaxed);
        CHECK(g_heap_alloc_count.load(std::memory_order_relaxed) == 0u);
        CHECK(scratch.indices.capacity() == cap_idx);
        CHECK(scratch.probs.capacity() == cap_prb);
        CHECK(out.entries.capacity() == cap_out);
        CHECK(!out.empty());
        // Exact equivalence with `armature::cache::build_target_dist` (with zero_top_p_keeps_one=false):
        if (it < 10u) {
            const armature::cache::SparseDist ref = armature::cache::build_target_dist(logits, sp);
            CHECK(out.entries.size() == ref.entries.size());
            for (size_t i = 0; i < out.entries.size(); ++i) {
                CHECK(out.entries[i].id == ref.entries[i].id);
                CHECK(out.entries[i].prob == ref.entries[i].prob);
            }
        }
    }
}

void test_slotless_ingest_cache_key_space() {
    DFlashSlotlessIngestDirectory dir;
    dir.reset();

    // Out-of-range widths fail closed cleanly.
    CHECK(slotless_ingest_cache_index(0u) == kSlotlessIngestMaxRows);
    CHECK(slotless_ingest_cache_index(65u) == kSlotlessIngestMaxRows);
    CHECK(dir.lookup_or_capture(0u, 0u, 0u, 1u) == kSlotlessIngestMaxRows);
    CHECK(dir.lookup_or_capture(0u, 65u, 0u, 1u) == kSlotlessIngestMaxRows);
    CHECK(dir.overflow_eagers == 2u);
    dir.reset();

    // Exhaustive sweep over `slot in 0..15`, `rows in 1..64`, and varied `tap_row` (warmup_steps = 1):
    // First pass warms each width once (64 warmups), second pass captures each width once (64 captures),
    // every subsequent call across arbitrary slots & tap_rows is a 100% cache hit!
    const uint32_t tap_offsets[] = {0u, 1u, 3u, 7u, 15u, 31u, 63u, 127u, 511u, 2047u};
    for (uint32_t slot = 0u; slot < 16u; ++slot) {
        for (uint32_t rows = 1u; rows <= 64u; ++rows) {
            const uint32_t tap_row = tap_offsets[(slot * 7u + rows) % 10u];
            const uint32_t idx     = dir.lookup_or_capture(slot, rows, tap_row, /*warmup_steps=*/1u);
            CHECK(idx == rows - 1u);
            CHECK(idx < kSlotlessIngestMaxRows);
        }
    }
    CHECK(dir.active_entries() == 64u);
    CHECK(dir.captures == 64u);
    CHECK(dir.warmup_eagers == 64u);
    CHECK(dir.evictions == 0u);
    CHECK(dir.overflow_eagers == 0u);

    // 5,000 randomized `(slot in 0..15, rows in 1..64, tap_row in 0..4095)` calls after full warmup:
    // MUST have ZERO new captures, ZERO evictions, ZERO eager fallbacks!
    std::mt19937 rng(0x51071E55u);
    const uint64_t prev_hits     = dir.hits;
    const uint64_t prev_captures = dir.captures;
    const uint64_t prev_warmups  = dir.warmup_eagers;
    for (uint32_t i = 0u; i < 5000u; ++i) {
        const uint32_t slot    = rng() % 16u;
        const uint32_t rows    = 1u + (rng() % 64u);
        const uint32_t tap_row = rng() % 4096u;
        const uint32_t idx     = dir.lookup_or_capture(slot, rows, tap_row, 1u);
        CHECK(idx == rows - 1u);
    }
    CHECK(dir.hits == prev_hits + 5000u);
    CHECK(dir.captures == prev_captures);
    CHECK(dir.warmup_eagers == prev_warmups);
    CHECK(dir.active_entries() <= 64u);
    CHECK(dir.evictions == 0u);
    CHECK(dir.overflow_eagers == 0u);
}

void test_wave2_block_topk_oracle_5000_trials() {
    std::mt19937                          rng(0x709B10C4u);
    std::uniform_real_distribution<float> fdist(-100.0f, 100.0f);

    auto run_and_check = [](const std::vector<float>& bmax, uint32_t nb, uint32_t hot) {
        std::vector<int32_t> got_ids(hot, -999);
        std::vector<float>   got_vals(hot, 0.0f);
        dflash_wave2_block_topk_cpu(bmax.data(), 1u, nb, hot, got_ids.data(), got_vals.data());

        // Independent full-sort ground truth oracle.
        std::vector<int32_t> ref_ids(nb);
        std::iota(ref_ids.begin(), ref_ids.end(), 0);
        std::sort(ref_ids.begin(), ref_ids.end(), [&](int32_t a, int32_t b) {
            return wave2_topk_better(bmax[static_cast<size_t>(a)], a, bmax[static_cast<size_t>(b)], b);
        });

        const uint32_t expect_valid = std::min<uint32_t>(nb, hot);
        for (uint32_t k = 0u; k < expect_valid; ++k) {
            CHECK(got_ids[k] == ref_ids[k]);
            const float gv = got_vals[k];
            const float rv = bmax[static_cast<size_t>(ref_ids[k])];
            if (std::isnan(rv)) {
                CHECK(std::isnan(gv));
            } else {
                CHECK(gv == rv);
            }
        }
        for (uint32_t k = expect_valid; k < hot; ++k) {
            CHECK(got_ids[k] == -1);
            CHECK(std::isinf(got_vals[k]) && got_vals[k] < 0.0f);
        }
    };

    const float qnan = std::numeric_limits<float>::quiet_NaN();
    const float ninf = -std::numeric_limits<float>::infinity();
    const float pinf = std::numeric_limits<float>::infinity();

    // Explicit edge cases first:
    // 1. All NaN
    run_and_check(std::vector<float>(64, qnan), 64u, 16u);
    // 2. All -Inf
    run_and_check(std::vector<float>(100, ninf), 100u, 16u);
    // 3. Mixed NaN, -Inf, +0.0f, -0.0f, +Inf
    {
        std::vector<float> v(300, qnan);
        v[10]  = ninf;
        v[266] = ninf;
        v[50]  = -0.0f;
        v[12]  = +0.0f;
        v[299] = pinf;
        v[3]   = pinf;
        run_and_check(v, 300u, 32u);
    }
    // 4. Adversarial stride-256 collision (all top-8 blocks on tid == 0)
    {
        std::vector<float> v(2048, -10.0f);
        for (uint32_t c = 0u; c < 8u; ++c) v[c * 256u] = 50.0f + static_cast<float>(c);
        run_and_check(v, 2048u, 16u);
    }
    // 5. nb < hot (tiny arrays)
    run_and_check({3.0f, 3.0f, -1.0f}, 3u, 16u);
    run_and_check({qnan}, 1u, 8u);

    // 5,000 randomized trials covering varied nb, hot, ties, -Inf, +Inf, and NaN injections!
    constexpr uint32_t kTrials = 5000u;
    std::vector<float> buf;
    buf.reserve(kWave2MaxBlocks);
    for (uint32_t t = 0u; t < kTrials; ++t) {
        const uint32_t mode = t % 10u;
        uint32_t       nb   = 0u;
        if (mode == 0u) nb = 1u + (rng() % 32u);
        else if (mode == 1u) nb = 250u + (rng() % 20u);
        else if (mode == 2u) nb = 768u;
        else if (mode == 3u) nb = kWave2MaxBlocks;
        else nb = 1u + (rng() % kWave2MaxBlocks);

        const uint32_t hot = 1u + (rng() % kWave2MaxHot);
        buf.resize(nb);

        const uint32_t dist_kind = rng() % 5u;
        for (uint32_t i = 0u; i < nb; ++i) {
            if (dist_kind == 0u) {
                // Continuous random floats
                buf[i] = fdist(rng);
            } else if (dist_kind == 1u) {
                // Heavy ties (small integer values)
                buf[i] = static_cast<float>(static_cast<int32_t>(rng() % 7u) - 3);
            } else if (dist_kind == 2u) {
                // Mix with -Inf and NaN
                const uint32_t r = rng() % 10u;
                if (r == 0u) buf[i] = qnan;
                else if (r == 1u) buf[i] = ninf;
                else if (r == 2u) buf[i] = pinf;
                else buf[i] = fdist(rng);
            } else if (dist_kind == 3u) {
                // Mostly -Inf / NaN with a few finite entries
                const uint32_t r = rng() % 16u;
                if (r == 0u) buf[i] = fdist(rng);
                else if (r < 8u) buf[i] = ninf;
                else buf[i] = qnan;
            } else {
                // Signed zeros & constant ties
                buf[i] = ((rng() & 1u) == 0u) ? +0.0f : -0.0f;
            }
        }
        run_and_check(buf, nb, hot);
    }
}

void test_head_topk_w2_oracle_5000_trials() {
    std::mt19937                          rng(0x4EAD709Cu);
    std::uniform_real_distribution<float> fdist(-100.0f, 100.0f);

    auto run_and_check = [](const std::vector<float>& logits, uint32_t rows, uint32_t vocab_local, uint32_t top_k,
                            int32_t vocab_offset) {
        std::vector<int32_t> got_ids(static_cast<size_t>(rows) * top_k, -999);
        std::vector<float>   got_vals(static_cast<size_t>(rows) * top_k, 0.0f);
        dflash_head_topk_w2_cpu(logits.data(), rows, vocab_local, top_k, vocab_offset, got_ids.data(), got_vals.data());

        std::vector<int32_t> ref_ids(vocab_local);
        for (uint32_t r = 0u; r < rows; ++r) {
            const float* row = logits.data() + static_cast<size_t>(r) * vocab_local;
            for (uint32_t v = 0u; v < vocab_local; ++v) ref_ids[v] = vocab_offset + static_cast<int32_t>(v);
            std::sort(ref_ids.begin(), ref_ids.end(), [&](int32_t a, int32_t b) {
                const float va = row[static_cast<size_t>(a - vocab_offset)];
                const float vb = row[static_cast<size_t>(b - vocab_offset)];
                return wave2_topk_better(va, a, vb, b);
            });
            const uint32_t expect_valid = std::min<uint32_t>(vocab_local, top_k);
            const int32_t* gi           = got_ids.data() + static_cast<size_t>(r) * top_k;
            const float*   gv           = got_vals.data() + static_cast<size_t>(r) * top_k;
            for (uint32_t k = 0u; k < expect_valid; ++k) {
                CHECK(gi[k] == ref_ids[k]);
                const float rv = row[static_cast<size_t>(ref_ids[k] - vocab_offset)];
                if (std::isnan(rv)) {
                    CHECK(std::isnan(gv[k]));
                } else {
                    CHECK(gv[k] == rv);
                }
            }
            for (uint32_t k = expect_valid; k < top_k; ++k) {
                CHECK(gi[k] == -1);
                CHECK(std::isinf(gv[k]) && gv[k] < 0.0f);
            }
        }
    };

    const float qnan = std::numeric_limits<float>::quiet_NaN();
    const float ninf = -std::numeric_limits<float>::infinity();
    const float pinf = std::numeric_limits<float>::infinity();

    // Explicit edge cases:
    // 1. All NaN & all -Inf
    run_and_check(std::vector<float>(67, qnan), 1u, 67u, 16u, 0);
    run_and_check(std::vector<float>(101, ninf), 1u, 101u, 16u, 75968);
    // 2. vocab_local < top_k (non-multiple of 4)
    run_and_check({3.0f, 3.0f, -1.0f}, 1u, 3u, 16u, 100);
    run_and_check({qnan}, 1u, 1u, 8u, 0);
    // 3. Mixed NaN, -Inf, -0.0f, +0.0f, +Inf, including tail elements past (vocab_local & ~3u)
    {
        std::vector<float> v(303, qnan);
        v[10]  = ninf;
        v[266] = ninf;
        v[50]  = -0.0f;
        v[12]  = +0.0f;
        v[300] = pinf; // tail element!
        v[302] = pinf; // tail element!
        v[3]   = pinf;
        run_and_check(v, 1u, 303u, 16u, 5000);
    }
    // 4. Multi-chunk rows > kDraftHeadChunkRows (70 rows > 64)
    {
        const uint32_t     rows = 70u;
        const uint32_t     vloc = 131u; // non-multiple of 4
        std::vector<float> mat(static_cast<size_t>(rows) * vloc);
        for (float& x : mat) x = fdist(rng);
        run_and_check(mat, rows, vloc, 16u, 4096);
    }

    // 5,000 randomized trials covering varied vocab_local (incl. non-multiple-of-4 tails), top_k 1..16,
    // non-zero vocab_offset, ties, -Inf, +Inf, signed zeros, and NaNs!
    constexpr uint32_t kTrials = 5000u;
    std::vector<float> buf;
    buf.reserve(2100u);
    for (uint32_t t = 0u; t < kTrials; ++t) {
        const uint32_t mode = t % 8u;
        uint32_t       vloc = 0u;
        if (mode == 0u) vloc = 1u + (rng() % 20u);
        else if (mode == 1u) vloc = 1020u + (rng() % 16u); // crosses 256*4 = 1024 stride boundary
        else if (mode == 2u) vloc = 4u * (1u + (rng() % 256u)) + (1u + (rng() % 3u)); // guaranteed non-mult-of-4 tail
        else vloc = 1u + (rng() % 2050u);

        const uint32_t top_k  = 1u + (rng() % kDraftHeadMaxTopK);
        const int32_t  offset = (t % 3u == 0u) ? 0 : static_cast<int32_t>(rng() % 100000u);
        buf.resize(vloc);

        const uint32_t dist_kind = rng() % 5u;
        for (uint32_t i = 0u; i < vloc; ++i) {
            if (dist_kind == 0u) {
                buf[i] = fdist(rng);
            } else if (dist_kind == 1u) {
                buf[i] = static_cast<float>(static_cast<int32_t>(rng() % 7u) - 3);
            } else if (dist_kind == 2u) {
                const uint32_t r = rng() % 10u;
                if (r == 0u) buf[i] = qnan;
                else if (r == 1u) buf[i] = ninf;
                else if (r == 2u) buf[i] = pinf;
                else buf[i] = fdist(rng);
            } else if (dist_kind == 3u) {
                const uint32_t r = rng() % 16u;
                if (r == 0u) buf[i] = fdist(rng);
                else if (r < 8u) buf[i] = ninf;
                else buf[i] = qnan;
            } else {
                buf[i] = ((rng() & 1u) == 0u) ? +0.0f : -0.0f;
            }
        }
        run_and_check(buf, 1u, vloc, top_k, offset);
    }
}

void test_launchers_link() {
    const volatile bool never = false;
    const void* const   fns[] = {
        reinterpret_cast<const void*>(&launch_dflash_slotless_gather_taps),
        reinterpret_cast<const void*>(&launch_dflash_slotless_kv_rope_ring_layers),
        reinterpret_cast<const void*>(&launch_dflash_cand_select_gumbel_keyed),
        reinterpret_cast<const void*>(&launch_dflash_wave2_block_topk),
        reinterpret_cast<const void*>(&launch_dflash_head_topk_chunked),
        reinterpret_cast<const void*>(&magneto::k_attn::hip_launch_sample_keyed_gumbel_max),
    };
    for (const void* f : fns) CHECK(never || f != nullptr);
}

} // namespace

int main() {
    test_opt_in_flags_default_off();
    test_gumbel_keyed_tvd_and_chi_square();
    test_spec_off_vs_dflash_seed_parity_and_guardrail();
    test_target_dist_scratch_zero_realloc_steady_state();
    test_slotless_ingest_cache_key_space();
    test_wave2_block_topk_oracle_5000_trials();
    test_head_topk_w2_oracle_5000_trials();
    test_launchers_link();
    if (g_fail != 0) {
        std::fprintf(stderr, "test_qwen4_subframe_gumbel_cpu: %d failure(s)\n", g_fail);
        return 1;
    }
    std::puts("test_qwen4_subframe_gumbel_cpu: ALL CHECKS PASSED");
    return 0;
}
