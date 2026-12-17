// models/qwen4/tests/test_p23_w3_spec.inc -- [P23-W3] speculation boost (MAGNETO_Q4_SPEC_BOOST_P23): confidence-gated 2-round DFlash2
// on TP = 1 AND TP = 2 (MAGNETO_Q4_SPEC_CHAIN2_CONF_P23), high-precision prompt-lookup bypass + gated tail extension
// (MAGNETO_Q4_SPEC_HYB_P23), early-EOS commit clamping of chained drafts.
//
// TWO sections, selected by the including TU. Not a standalone TU and it #includes nothing.
//
// (1) CPU SECTION (default; no /dev/kfd, no HIP). Uses only what `test_qwen4_cpu.cpp` already provides at file scope: CHECK,
//     `using namespace magneto::qwen4`, "../src/qwen4_dflash.hpp" (P23 knobs, qwen4_p23_gated_eligible, qwen4_p23_r2_decide,
//     qwen4_dflash_chain2_*_ref, qwen4_pl6_lookup), "../src/qwen4_verify_util.hpp" (P23 engine policy, count_deliverable_tokens,
//     verify_commit_rows), <array>, <cmath>, <cstdio>, <cstdlib>, <cstdint>, <vector>. Wire it up in `test_qwen4_cpu.cpp` (coordinator):
//
//         #include "test_p23_w3_spec.inc"       // file scope, next to `test_p19_w4_engine.inc`
//         ...
//         test_p23_w3_spec_cpu();               // in main(), after test_p19_w4_engine_cpu()
//
// (2) GPU SECTION (`#define MAGNETO_P23W3_SPEC_GPU_SECTION 1` before the include; GPU TU only, label `gpu`). Helpers used: CHECK,
//     CHECK_OK, gpu.st, sync, dalloc, dup, dl, check_bits, HipGraphExec, k_dflash::hip_launch_dflash_cand_select /
//     DFlashSelectorLaunchArgs ("dflash_launchers.hpp", already included by `test_qwen4_kernels_gpu.cpp`):
//
//         #define MAGNETO_P23W3_SPEC_GPU_SECTION 1
//         #include "test_p23_w3_spec.inc"       // in test_qwen4_kernels_gpu.cpp, after test_p22_w4_gdn_prefill.inc
//         #undef MAGNETO_P23W3_SPEC_GPU_SECTION
//         ...
//         test_p23_w3_spec_gpu();               // in main(), after test_p22_w4_gdn_prefill_gpu()
//
// Asserts (CPU):
//   KNOBS.   master / sub-flag overrides (sub-flags are off whenever the master is off), env defaults ON, p23_chained_cap, tau parse
//            + 0.05 quantization, unit-interval parse edge cases.
//   GATED.   qwen4_p23_gated_eligible: TP = 1 needs output_multiplier == 1, TP = 2 needs the P2P head for k1 rows, greedy only,
//            k > k1 only, TP >= 3 never.
//   DECIDE.  qwen4_p23_r2_decide truth table (short Round 1 / low confidence / prep failure (stop id, out-of-vocab) / run) on top of
//            qwen4_dflash_chain2_prep_ref, for TP = 1 and TP = 2 eligibility; a host model of the selector probe (running product
//            of per-step confidence vs tau) triggers Round 2 iff prod >= tau; the split (gated) path's merged draft == the fused P19
//            chain whenever Round 2 runs, == Round 1 alone otherwise.
//   POLICY.  qwen4_p23_widen_k / full-accept EMA / easy span; bypass gate (match_len >= 8, n >= k) + cooldown (exactly 8 skipped
//            opportunities); a real 6-gram history: a 10-token match triggers, a 7-token match (which the P15 adaptive bypass
//            accepts) does not; tail-extension gate truth table.
//   EOS.     early-EOS / stop / max_tokens / max_model_len commit clamping of a 14-token chained draft (EOS inside Round 2,
//            inside Round 1, min_tokens masking, ignore_eos): count_deliverable_tokens + verify_commit_rows never commit a
//            post-terminal row.
// Asserts (GPU):
//   PROBE.   the core candidate selector re-run with cum_cut = tau (the P23 Round-1 probe, exactly as
//            Qwen4DFlashDrafter::launch_probe issues it) on the SAME candidates: ids are a prefix of the main selector's (cum_cut =
//            0) ids, the main [nk | ids] block is untouched, and nk_probe == k1 iff the host product of per-step softmax confidence
//            >= tau (confident rows -> k1; one low-confidence row s >= 1 -> nk_probe == s; row 0 -> 1, since the drafter launches
//            the selector with min_draft_k = 1); captured [main; probe] HipGraph x3 replays
//            == eager, bit for bit.
//   MEGA.    MAGNETO_Q4_DFLASH_MEGA_P23: knob (override 0 / 7 / -1, getter, env default on unless a leading '0', counter reset);
//            launch_dflash_res_norm_kp_dyn_conv_q8_p23 == launch_dflash_dyn_conv_res_norm_q8 (branch 1) + launch_dflash_kp_dyn_conv_
//            q8_p21 bit for bit on x_out / n_out / dyn / c / the P21 Q8_0 activation + scales (padded rows incl.), for the Qwen4
//            DFlash2 shape (H 2048, Q4_0 kW 8 = 512-thread consumer, and Q8_0 = 256-thread), K_conv 1, a small shape (H 512, kW 4),
//            T = 1 / 2 / 5 / 8 / 12 / 16 and seq_len = T / 4; one counted launch each; HipGraph capture once + 3 replays with fresh
//            producer rows == eager unfused (replays never count); contract negatives (T 17, dyn_out aliasing the producer
//            kernels, H 4096) launch / count nothing. (The drafter wiring: block_body defers each fusable res_norm into its P21
//            consumer and ping-pongs the attention / MLP conv kernels between dyn_ / dyn2_.)
//            The test file includes "../kernels/qwen4_dflash_q8.hpp" at FILE scope (it briefly closes the anonymous namespace).
// Not covered here (needs the real drafter + target on tatooine): end-to-end T = 0 parity spec=off == spec=dflash with the knobs
// 0 / 1 at TP = 1 and TP = 2 (incl. 16-row verify windows at TP = 2), Round-1 graph == plain k1 proposal bytes with the probe
// appended, the HipGraph hit rate of the Round-2 key, and the tok/s A/B.

#if !defined(MAGNETO_P23W3_SPEC_GPU_SECTION)  // ===================== CPU SECTION =====================

static_assert(qwen4_p23_tau_quant(0.85f) == 17u && qwen4_p23_tau_quant(0.0f) == 0u && qwen4_p23_tau_quant(1.0f) == 20u);
static_assert(qwen4_p23_tau_quant(-3.0f) == 0u && qwen4_p23_tau_quant(7.0f) == 20u && qwen4_p23_tau_quant(0.874f) == 17u);
static_assert(qwen4_p23_r2_decide(7u, 7u, 7u, true) == Qwen4P23R2Why::Run);
static_assert(qwen4_p23_r2_decide(6u, 7u, 7u, true) == Qwen4P23R2Why::Short);
static_assert(qwen4_p23_r2_decide(7u, 6u, 7u, true) == Qwen4P23R2Why::LowConf);
static_assert(qwen4_p23_r2_decide(7u, 7u, 7u, false) == Qwen4P23R2Why::Prep);
static_assert(qwen4_p23_widen_k(7u, 7u, 14u, 100u, true) == 14u && qwen4_p23_widen_k(3u, 7u, 14u, 100u, true) == 3u);
static_assert(qwen4_p23_bypass_ok(8u, 7u, 7u, kQ4P23MinMatch) && !qwen4_p23_bypass_ok(7u, 7u, 7u, kQ4P23MinMatch));

namespace p23_w3_cpu {

// Host model of the core candidate selector's greedy stopping on per-step confidences conf[0..k) (cum_cut = tau, step_tau = 0,
// min_draft_k = 1 as the drafter launches it, no EOS): step 0 always drafts; afterwards drafts while running * conf[s] >= tau.
inline uint32_t probe_nk(const float* conf, uint32_t k, float tau) {
    float running = 1.0f;
    for (uint32_t s = 0u; s < k; ++s) {
        const float next = running * conf[s];
        if (s >= 1u && tau > 0.0f && next < tau) return s;
        running = next;
    }
    return k;
}

struct KnobGuard {
    ~KnobGuard() {
        qwen4_set_spec_boost_p23_override_for_test(-1);
        qwen4_set_spec_chain2_conf_p23_override_for_test(-1);
        qwen4_set_spec_hyb_p23_override_for_test(-1);
    }
};

}  // namespace p23_w3_cpu

[[maybe_unused]] static void test_p23_w3_spec_cpu() {
    std::printf("[p23-w3] spec boost: gated chain2 / PL + tail gates / EOS clamp (CPU)\n");
    namespace pc = p23_w3_cpu;

    // ---------------------------------------------------------------------------------------------------------------- KNOBS
    {
        pc::KnobGuard g;
        qwen4_set_spec_boost_p23_override_for_test(0);
        qwen4_set_spec_chain2_conf_p23_override_for_test(1);
        qwen4_set_spec_hyb_p23_override_for_test(1);
        CHECK(!qwen4_spec_boost_p23() && !qwen4_spec_chain2_conf_p23() && !qwen4_spec_hyb_p23());  // master off => all off
        CHECK(Qwen4DFlashDrafter::p23_chained_cap(8u) == 0u);
        qwen4_set_spec_boost_p23_override_for_test(7);  // any non-zero => on
        qwen4_set_spec_chain2_conf_p23_override_for_test(7);
        qwen4_set_spec_hyb_p23_override_for_test(7);
        CHECK(qwen4_spec_boost_p23() && qwen4_spec_chain2_conf_p23() && qwen4_spec_hyb_p23());
        CHECK(Qwen4DFlashDrafter::p23_chained_cap(8u) == 14u && Qwen4DFlashDrafter::p23_chained_cap(16u) == 15u &&
              Qwen4DFlashDrafter::p23_chained_cap(1u) == 0u);
        qwen4_set_spec_chain2_conf_p23_override_for_test(0);
        CHECK(!qwen4_spec_chain2_conf_p23() && qwen4_spec_hyb_p23() && Qwen4DFlashDrafter::p23_chained_cap(8u) == 0u);
        qwen4_set_spec_hyb_p23_override_for_test(0);
        qwen4_set_spec_chain2_conf_p23_override_for_test(1);
        CHECK(qwen4_spec_chain2_conf_p23() && !qwen4_spec_hyb_p23());
        // env defaults (override -1): pruned opt-in (OFF unless set and non-zero)
        qwen4_set_spec_boost_p23_override_for_test(-1);
        qwen4_set_spec_chain2_conf_p23_override_for_test(-1);
        qwen4_set_spec_hyb_p23_override_for_test(-1);
        const bool boost_env = qwen4_env_flag_default_off(std::getenv("MAGNETO_Q4_SPEC_BOOST_P23"));
        CHECK(qwen4_spec_boost_p23() == boost_env);
        CHECK(qwen4_spec_chain2_conf_p23() ==
              (boost_env && qwen4_env_flag_default_off(std::getenv("MAGNETO_Q4_SPEC_CHAIN2_CONF_P23"))));
        CHECK(qwen4_spec_hyb_p23() == (boost_env && qwen4_env_flag_default_off(std::getenv("MAGNETO_Q4_SPEC_HYB_P23"))));
        CHECK(qwen4_env_flag_default_off(nullptr) == false && qwen4_env_flag_default_off("") == false &&
              qwen4_env_flag_default_off("1") && !qwen4_env_flag_default_off("0") && !qwen4_env_flag_default_off("00"));
        // unit-interval parse
        CHECK(qwen4_p23_parse_unit(nullptr, 0.5f) == 0.5f && qwen4_p23_parse_unit("", 0.5f) == 0.5f);
        CHECK(std::fabs(qwen4_p23_parse_unit("0.85", 0.1f) - 0.85f) < 1e-6f);
        CHECK(std::fabs(qwen4_p23_parse_unit(".9", 0.1f) - 0.9f) < 1e-6f);
        CHECK(qwen4_p23_parse_unit("1", 0.1f) == 1.0f && qwen4_p23_parse_unit("0", 0.1f) == 0.0f);
        CHECK(qwen4_p23_parse_unit("1.5", 0.1f) == 0.1f && qwen4_p23_parse_unit("-0.5", 0.1f) == 0.1f);
        CHECK(qwen4_p23_parse_unit("0.8x", 0.1f) == 0.1f && qwen4_p23_parse_unit("0..8", 0.1f) == 0.1f &&
              qwen4_p23_parse_unit(".", 0.1f) == 0.1f && qwen4_p23_parse_unit("0.1234567891", 0.1f) == 0.1f);
        // the resolved tau is a 0.05 multiple in [0, 1]
        const float tau = qwen4_spec_chain2_tau_p23();
        CHECK(tau >= 0.0f && tau <= 1.0f && std::fabs(tau * 20.0f - std::round(tau * 20.0f)) < 1e-4f);
        const float mf = qwen4_spec_chain2_minfull_p23();
        CHECK(mf >= 0.0f && mf <= 1.0f);
        std::printf("  knobs (master gates sub-flags, env default on, cap, tau / unit parse): done\n");
    }

    // ---------------------------------------------------------------------------------------------------------------- GATED
    {
        const uint32_t k1 = 7u;
        // TP = 1: output_multiplier == 1 required; P2P irrelevant
        CHECK(qwen4_p23_gated_eligible(true, false, 14u, k1, 1u, true, false));
        CHECK(!qwen4_p23_gated_eligible(true, false, 14u, k1, 1u, false, true));
        // TP = 2: the P2P head for k1 rows required (both rounds are paired graphs); output_multiplier irrelevant (on-device merge)
        CHECK(qwen4_p23_gated_eligible(true, false, 14u, k1, 2u, true, true));
        CHECK(qwen4_p23_gated_eligible(true, false, 9u, k1, 2u, false, true));
        CHECK(!qwen4_p23_gated_eligible(true, false, 14u, k1, 2u, true, false));
        // never: drafter not gated, sampled, k <= k1, k1 == 0, TP >= 3
        CHECK(!qwen4_p23_gated_eligible(false, false, 14u, k1, 1u, true, true));
        CHECK(!qwen4_p23_gated_eligible(true, true, 14u, k1, 1u, true, true));
        CHECK(!qwen4_p23_gated_eligible(true, false, 7u, k1, 1u, true, true));
        CHECK(!qwen4_p23_gated_eligible(true, false, 3u, k1, 2u, true, true));
        CHECK(!qwen4_p23_gated_eligible(true, false, 14u, 0u, 1u, true, true));
        CHECK(!qwen4_p23_gated_eligible(true, false, 14u, k1, 4u, true, true));
        std::printf("  gated eligibility TP = 1 / TP = 2: done\n");
    }

    // ---------------------------------------------------------------------------------------------------------------- DECIDE
    {
        constexpr uint32_t B = 8u, k1 = B - 1u, V = 248320u;  // Qwen4 vocab: the stop ids (248044 / 248046) are in-vocab
        constexpr int32_t  kMask = 248000;
        const int32_t      stops[3] = {kTokImEnd, kTokImEnd, kTokEndOfText};  // the drafter passes {eos_token_, im_end, eot}
        uint32_t           runs = 0u, skips = 0u;
        for (const uint32_t tp : {1u, 2u}) {
            CHECK(qwen4_p23_gated_eligible(true, false, 14u, k1, tp, true, true));
            for (uint32_t nk1 = 0u; nk1 <= k1 + 1u; ++nk1) {
                for (uint32_t nkp = 0u; nkp <= k1; ++nkp) {
                    for (int variant = 0; variant < 4; ++variant) {
                        int32_t ids[16];
                        for (uint32_t i = 0u; i < 16u; ++i) ids[i] = int32_t(100u + 7u * i);
                        if (variant == 1) ids[3] = kTokImEnd;          // stop id inside Round 1
                        if (variant == 2) ids[k1 - 1u] = int32_t(V);   // out of vocab (anchor2 would be garbage)
                        const bool ignore_eos = variant == 3;          // variant 3: stop id + ignore_eos => prep passes
                        if (variant == 3) ids[2] = kTokEndOfText;
                        const Qwen4DfChain2Prep pr  = qwen4_dflash_chain2_prep_ref(nk1, ids, B, 50u, kMask, V, ignore_eos, stops, 3u);
                        const Qwen4P23R2Why     why = qwen4_p23_r2_decide(nk1, nkp, k1, pr.run_r2);
                        const bool want_run = nk1 == k1 && nkp >= k1 && (variant == 0 || variant == 3);
                        CHECK((why == Qwen4P23R2Why::Run) == want_run);
                        if (nk1 != k1) CHECK(why == Qwen4P23R2Why::Short);
                        if (nk1 == k1 && nkp < k1) CHECK(why == Qwen4P23R2Why::LowConf);
                        if (nk1 == k1 && nkp >= k1 && (variant == 1 || variant == 2)) CHECK(why == Qwen4P23R2Why::Prep);
                        if (want_run) CHECK(pr.run_r2 && pr.anchor2 == ids[k1 - 1u] && pr.anchor_pos2 == 50u + k1);
                        // split path (P23) vs fused P19 chain on the same Round 1 / Round 2 outputs
                        int32_t        ids2[16];
                        for (uint32_t i = 0u; i < 16u; ++i) ids2[i] = int32_t(500u + i);
                        for (const uint32_t ktot : {8u, 11u, 14u}) {
                            for (const uint32_t nk2 : {0u, 3u, 7u, 9u}) {
                                uint32_t nk_f = nk1, nk_s = nk1;
                                int32_t  of[16], os[16];
                                for (uint32_t i = 0u; i < 16u; ++i) of[i] = os[i] = ids[i];
                                (void)qwen4_dflash_chain2_merge_ref(pr.run_r2, k1, ktot, &nk_f, of, nk2, ids2);  // P19: device prep
                                if (why == Qwen4P23R2Why::Run) {
                                    (void)qwen4_dflash_chain2_merge_ref(true, k1, ktot, &nk_s, os, nk2, ids2);
                                    bool same = nk_s == nk_f;
                                    for (uint32_t i = 0u; i < 16u && same; ++i) same = os[i] == of[i];
                                    CHECK(same);  // Round 2 ran: byte-identical to the fused chain
                                    CHECK(nk_s == k1 + std::min(nk2, ktot - k1));
                                } else {
                                    bool same = nk_s == nk1;
                                    for (uint32_t i = 0u; i < 16u && same; ++i) same = os[i] == ids[i];
                                    CHECK(same);  // skipped: exactly Round 1 alone
                                }
                            }
                        }
                        (why == Qwen4P23R2Why::Run ? runs : skips) += 1u;
                    }
                }
            }
        }
        CHECK(runs > 0u && skips > runs);
        // Host model of the probe: Round 2 iff prod_{s < k1} conf_s >= tau.
        const float tau = 0.85f;
        float       hi[7], lo[7], edge[7];
        for (uint32_t s = 0u; s < k1; ++s) {
            hi[s]   = 0.99f;  // 0.99^7 = 0.932
            lo[s]   = 0.99f;
            edge[s] = 0.977f;  // 0.977^7 = 0.849 < 0.85
        }
        lo[4] = 0.50f;
        CHECK(pc::probe_nk(hi, k1, tau) == k1 && pc::probe_nk(lo, k1, tau) == 4u && pc::probe_nk(edge, k1, tau) < k1);
        CHECK(pc::probe_nk(lo, k1, 0.0f) == k1);  // tau 0: the probe always passes
        int32_t ids[16];
        for (uint32_t i = 0u; i < 16u; ++i) ids[i] = int32_t(100u + i);
        const auto pr = qwen4_dflash_chain2_prep_ref(k1, ids, B, 0u, kMask, V, false, stops, 3u);
        CHECK(qwen4_p23_r2_decide(k1, pc::probe_nk(hi, k1, tau), k1, pr.run_r2) == Qwen4P23R2Why::Run);
        CHECK(qwen4_p23_r2_decide(k1, pc::probe_nk(lo, k1, tau), k1, pr.run_r2) == Qwen4P23R2Why::LowConf);
        CHECK(qwen4_p23_r2_decide(k1, pc::probe_nk(edge, k1, tau), k1, pr.run_r2) == Qwen4P23R2Why::LowConf);
        std::printf("  r2 decide (short / lowconf / prep / run; split == fused when run, == round 1 when skipped): %u runs, %u skips\n",
                    runs, skips);
    }

    // ---------------------------------------------------------------------------------------------------------------- POLICY
    {
        // widen: only when the gate drafts the full block and the slot / path allows it; bounded by the cap, budget and 15
        CHECK(qwen4_p23_widen_k(7u, 7u, 14u, 100u, true) == 14u);
        CHECK(qwen4_p23_widen_k(7u, 7u, 14u, 10u, true) == 10u);   // remaining budget
        CHECK(qwen4_p23_widen_k(7u, 7u, 14u, 7u, true) == 7u);     // no room
        CHECK(qwen4_p23_widen_k(6u, 7u, 14u, 100u, true) == 6u);   // gate below the full block
        CHECK(qwen4_p23_widen_k(7u, 7u, 14u, 100u, false) == 7u);  // not allowed (B >= 2 / not easy / not gated)
        CHECK(qwen4_p23_widen_k(15u, 15u, 30u, 100u, true) == 15u);
        CHECK(qwen4_p23_widen_k(8u, 8u, 30u, 100u, true) == kQ4MaxSpecRows);
        CHECK(qwen4_p23_widen_k(0u, 0u, 14u, 100u, true) == 0u);

        // full-accept EMA + easy span
        Qwen4P23SlotConf c{};
        CHECK(qwen4_p23_easy_span(c, 0.6f));  // no history => allowed
        qwen4_p23_full_record(c, 0u, 0u, 7u);  // nothing drafted: no-op
        CHECK(c.full_ema < 0.0f);
        qwen4_p23_full_record(c, 7u, 3u, 7u);  // partial
        CHECK(c.full_ema == 0.0f && !qwen4_p23_easy_span(c, 0.6f));
        qwen4_p23_full_record(c, 14u, 7u, 7u);  // Round 1 fully accepted (Round 2 rejected): full
        CHECK(std::fabs(c.full_ema - kQ4P23FullAlpha) < 1e-6f);
        for (int i = 0; i < 8; ++i) qwen4_p23_full_record(c, 7u, 7u, 7u);
        CHECK(c.full_ema > 0.85f && qwen4_p23_easy_span(c, 0.6f));
        qwen4_p23_full_record(c, 3u, 3u, 7u);  // EOS-short Round 1, all accepted: full
        CHECK(c.full_ema > 0.85f);
        for (int i = 0; i < 8; ++i) qwen4_p23_full_record(c, 7u, 6u, 7u);
        CHECK(!qwen4_p23_easy_span(c, 0.6f));
        CHECK(qwen4_p23_easy_span(c, 0.0f));

        // bypass gate + cooldown (exactly kQ4P23CooldownSteps skipped opportunities)
        CHECK(qwen4_p23_bypass_ok(8u, 7u, 7u, kQ4P23MinMatch) && qwen4_p23_bypass_ok(64u, 9u, 7u, kQ4P23MinMatch));
        CHECK(!qwen4_p23_bypass_ok(7u, 7u, 7u, kQ4P23MinMatch) && !qwen4_p23_bypass_ok(12u, 6u, 7u, kQ4P23MinMatch));
        CHECK(!qwen4_p23_bypass_ok(12u, 0u, 0u, kQ4P23MinMatch) && !qwen4_p23_bypass_ok(12u, 7u, 0u, kQ4P23MinMatch));
        Qwen4P23Hyst h{};
        CHECK(qwen4_p23_hyst_try(h));
        qwen4_p23_hyst_record(h, kQ4P23MinAccept);  // good outcome: no cooldown
        CHECK(h.cool == 0u && qwen4_p23_hyst_try(h));
        qwen4_p23_hyst_record(h, kQ4P23MinAccept - 1u);
        uint32_t skipped = 0u;
        while (!qwen4_p23_hyst_try(h) && skipped < 100u) ++skipped;
        CHECK(skipped == kQ4P23CooldownSteps);

        // real 6-gram lookup: a 10-token match triggers the P23 bypass, a 7-token match does not (but the P15 adaptive one would)
        const int32_t       stop_ids[2] = {kTokImEnd, kTokEndOfText};
        std::vector<int32_t> hist;
        for (int32_t t = 100; t < 120; ++t) hist.push_back(t);
        for (int32_t t = 200; t < 205; ++t) hist.push_back(t);
        for (int32_t t = 100; t < 110; ++t) hist.push_back(t);  // last 10 tokens == hist[0, 10)
        int32_t            out[16] = {};
        const Qwen4PlMatch m10 = qwen4_pl6_lookup(std::span<const int32_t>(hist.data(), hist.size()), 7u,
                                                  std::span<const int32_t>(stop_ids, 2u), out);
        CHECK(m10.match_len == 10u && m10.n == 7u && out[0] == 110 && out[6] == 116);
        CHECK(qwen4_p23_bypass_ok(m10.match_len, m10.n, 7u, kQ4P23MinMatch));
        std::vector<int32_t> h7;
        h7.push_back(50);
        for (int32_t t = 300; t < 307; ++t) h7.push_back(t);
        for (int32_t t = 400; t < 420; ++t) h7.push_back(t);
        h7.push_back(51);
        for (int32_t t = 300; t < 307; ++t) h7.push_back(t);  // 7-token match (50 != 51 before it)
        const Qwen4PlMatch m7 = qwen4_pl6_lookup(std::span<const int32_t>(h7.data(), h7.size()), 7u,
                                                 std::span<const int32_t>(stop_ids, 2u), out);
        CHECK(m7.match_len == 7u && m7.n == 7u);
        CHECK(!qwen4_p23_bypass_ok(m7.match_len, m7.n, 7u, kQ4P23MinMatch));

        // tail-extension gate: full neural draft, not Round 2, easy span, match >= 8
        CHECK(qwen4_p23_tail_ok(8u, true, false, true, kQ4P23MinMatch));
        CHECK(!qwen4_p23_tail_ok(7u, true, false, true, kQ4P23MinMatch));
        CHECK(!qwen4_p23_tail_ok(20u, false, false, true, kQ4P23MinMatch));
        CHECK(!qwen4_p23_tail_ok(20u, true, true, true, kQ4P23MinMatch));
        CHECK(!qwen4_p23_tail_ok(20u, true, false, false, kQ4P23MinMatch));
        std::printf("  policy (widen, easy-span EMA, bypass gate + cooldown, 6-gram history, tail gate): done\n");
    }

    // ---------------------------------------------------------------------------------------------------------------- EOS
    {
        // A 14-token chained draft fully accepted + the bonus token: out = [d0 .. d13, bonus] (15 tokens), anchor row committed.
        std::array<int32_t, 15> out{};
        for (uint32_t i = 0u; i < 15u; ++i) out[i] = int32_t(1000u + i);
        SamplingParams sp{};
        sp.max_tokens  = 4096u;
        sp.min_tokens  = 0u;
        sp.ignore_eos  = false;
        const uint32_t P = 100u, MML = 32768u;
        // no terminal: everything is committed (rows = accepted + 1)
        uint32_t ne = count_deliverable_tokens(out.data(), 15u, 0u, P, MML, sp);
        CHECK(ne == 15u && verify_commit_rows(14u, ne) == 15u);
        // EOS inside Round 2 (draft index 9 >= k1 = 7): emit 10 tokens (d0..d9), commit anchor + d0..d9 = 11 rows, never d10..d13
        out[9] = kTokImEnd;
        ne     = count_deliverable_tokens(out.data(), 15u, 0u, P, MML, sp);
        CHECK(ne == 10u && verify_commit_rows(14u, ne) == 11u);
        // EOS inside Round 1 (index 2) wins over the later one
        out[2] = kTokEndOfText;
        ne     = count_deliverable_tokens(out.data(), 15u, 0u, P, MML, sp);
        CHECK(ne == 3u && verify_commit_rows(14u, ne) == 4u);
        // min_tokens masks the stop: gen = completion + i + 1 < min_tokens => not a stop
        sp.min_tokens = 50u;
        ne            = count_deliverable_tokens(out.data(), 15u, 0u, P, MML, sp);
        CHECK(ne == 15u);
        sp.min_tokens = 0u;
        sp.ignore_eos = true;
        ne            = count_deliverable_tokens(out.data(), 15u, 0u, P, MML, sp);
        CHECK(ne == 15u && verify_commit_rows(14u, ne) == 15u);
        sp.ignore_eos = false;
        out[2]        = 1002;
        out[9]        = 1009;
        // stop_token_ids hit inside Round 2
        sp.stop_token_ids = {1011};
        ne                = count_deliverable_tokens(out.data(), 15u, 0u, P, MML, sp);
        CHECK(ne == 12u && verify_commit_rows(14u, ne) == 13u);
        sp.stop_token_ids.clear();
        // max_tokens reached inside Round 2: completion 100, max 108 => 8 tokens
        sp.max_tokens = 108u;
        ne            = count_deliverable_tokens(out.data(), 15u, 100u, P, MML, sp);
        CHECK(ne == 8u && verify_commit_rows(14u, ne) == 9u);
        sp.max_tokens = 4096u;
        // max_model_len reached: P + gen >= MML
        ne = count_deliverable_tokens(out.data(), 15u, 0u, P, P + 5u, sp);
        CHECK(ne == 5u && verify_commit_rows(14u, ne) == 6u);
        // partial acceptance: verified rows bound the commit (a = 4 accepted => 5 rows even if more were emittable)
        CHECK(verify_commit_rows(4u, 5u) == 5u && verify_commit_rows(4u, 2u) == 3u);
        std::printf("  early-EOS / stop / max_tokens / max_model_len commit clamping of a chained draft: done\n");
    }
}

#else  // ===================== GPU SECTION (test_qwen4_kernels_gpu.cpp, inside its anonymous namespace) =====================

}  // namespace
// [P23-W3] MAGNETO_Q4_DFLASH_MEGA_P23 launcher + knob (and the P21 launcher it is checked against), at FILE scope.
#include "../kernels/qwen4_dflash_q8.hpp"
namespace {

namespace p23_w3_gpu {

constexpr uint32_t kK1   = 7u;    // block_size 8
constexpr uint32_t kV    = 64u;   // selector codebook vocab
constexpr uint32_t kRank = 64u;   // selector rank (multiple of 64: the kernel's float4 lanes)
constexpr uint64_t kPack = 4u + 16u * 4u + 16u * 4u;  // [nk | ids[16] | probs[16]] (== the drafter's packed output)

// Per-row candidate logits: best = 10, the other 15 = 10 - d_s (distinct ids, no ties): conf_s = 1 / (1 + 15 e^{-d_s}).
struct Rows {
    std::vector<int32_t> ids;
    std::vector<float>   base;
    std::vector<int32_t> best;
    std::vector<float>   conf;
};

inline Rows make_rows(const float* d) {
    Rows r;
    r.ids.resize(size_t(kK1) * 16u);
    r.base.resize(size_t(kK1) * 16u);
    for (uint32_t s = 0u; s < kK1; ++s) {
        const uint32_t bj = (s * 5u + 3u) % 16u;  // best candidate slot varies per row
        for (uint32_t j = 0u; j < 16u; ++j) {
            r.ids[size_t(s) * 16u + j]  = int32_t((s * 3u + j * 4u) % kV);
            r.base[size_t(s) * 16u + j] = j == bj ? 10.0f : 10.0f - d[s] - 0.001f * float(j);
        }
        r.best.push_back(r.ids[size_t(s) * 16u + bj]);
        double sum = 0.0;
        for (uint32_t j = 0u; j < 16u; ++j) sum += std::exp(double(r.base[size_t(s) * 16u + j]) - 10.0);
        r.conf.push_back(float(1.0 / sum));
    }
    return r;
}

// Host reference of the greedy probe (cum_cut = tau, min_draft_k = 1, no EOS): step 0 always drafts, then while prod conf >= tau.
inline uint32_t ref_nk(const Rows& r, float tau) {
    double run = 1.0;
    for (uint32_t s = 0u; s < kK1; ++s) {
        const double nx = run * double(r.conf[s]);
        if (s >= 1u && tau > 0.0f && nx < double(tau)) return s;
        run = nx;
    }
    return kK1;
}

// The drafter's launch_select argument block (greedy, batch 1, d_step_params == nullptr) on explicit buffers.
inline ::magneto::k_dflash::DFlashSelectorLaunchArgs sel_args(const DeviceBuffer& ids, const DeviceBuffer& base, const DeviceBuffer& hp,
                                                              const DeviceBuffer& cb, const DeviceBuffer& anchor, DeviceBuffer& out,
                                                              float cum_cut) {
    ::magneto::k_dflash::DFlashSelectorLaunchArgs sa{};
    uint8_t* const o  = static_cast<uint8_t*>(out.dev_ptr());
    sa.cand_ids       = ids.dev_ptr();
    sa.cand_base      = base.dev_ptr();
    sa.hidden_proj    = hp.dev_ptr();
    sa.pred_cb        = cb.dev_ptr();
    sa.succ_cb        = cb.dev_ptr();
    sa.anchor_ids     = anchor.dev_ptr();
    sa.out_ids        = o + 4u;
    sa.out_probs      = o + 4u + 16u * 4u;
    sa.out_k          = o;
    sa.out_cand_probs = nullptr;
    sa.K_draft        = kK1;
    sa.top_k          = 16u;
    sa.rank           = kRank;
    sa.batch_count    = 1u;
    sa.out_stride     = kK1;
    sa.eos_token_id   = -1;  // no EOS: only the confidence cut stops the probe
    sa.ignore_eos_mask = 0u;
    sa.min_draft_k    = 1u;
    sa.vocab_cb       = kV;
    sa.softcap        = 0.0f;
    sa.step_tau       = 0.0f;  // Qwen4DFlashOptions::step_tau default
    sa.cum_cut        = cum_cut;
    sa.anchor_pos[0]  = 123u;
    sa.d_step_params  = nullptr;
    return sa;
}

// ---- MAGNETO_Q4_DFLASH_MEGA_P23: fused (res_norm recompute + P21) vs the unfused producer + P21 pair ----
struct MegaShape {
    uint32_t H, Kc, bits;
    uint32_t G() const { return H / 16u; }
    uint32_t N() const { return 2u * Kc * G(); }
};
constexpr uint32_t pad16(uint32_t T) { return (T + 15u) / 16u * 16u; }

struct MegaIn {  // producer inputs + consumer weights of one shape / row count
    DeviceBuffer x, dyn, rbase, res, nw, wq, ws, cbase;
};

inline MegaIn make_mega_in(Rng& rng, const MegaShape& sh, uint32_t T) {
    MegaIn         m;
    void* const    hs = gpu.st->native_handle();
    const uint32_t H = sh.H, N = sh.N();
    m.x     = dup(rand_bf16(rng, size_t(T) * H, 1.0));
    m.dyn   = dup(rand_bf16(rng, size_t(T) * N, 0.25));
    m.rbase = dup(rand_bf16(rng, size_t(2u) * sh.Kc * H, 0.5));
    m.res   = dup(rand_bf16(rng, size_t(T) * H, 1.5));
    m.nw    = dup(uni_bf16(rng, H, 0.5, 1.5));
    m.cbase = dup(rand_bf16(rng, size_t(2u) * sh.Kc * H, 0.5));
    const std::vector<uint16_t> wbf = rand_bf16(rng, size_t(N) * H, 0.05);
    DeviceBuffer                dwbf = dup(wbf);
    m.wq = dalloc(sh.bits == 4u ? uint64_t(N) * H / 2u : uint64_t(N) * H);
    m.ws = dalloc(uint64_t(N) * (H / 32u) * 2u);
    const int32_t rc =
        sh.bits == 4u ? ::magneto::qwen4::k_dflash_q8::launch_quantize_weight_q4_0(hs, dwbf.dev_ptr(), m.wq.dev_ptr(), m.ws.dev_ptr(), N, H)
                      : ::magneto::qwen4::k_dflash_q8::launch_quantize_weight_q8_0(hs, dwbf.dev_ptr(), m.wq.dev_ptr(), m.ws.dev_ptr(), N, H);
    CHECK(rc == 0);
    sync();
    return m;
}

struct MegaOut {  // every output of the pair, prefilled with 0xCD
    DeviceBuffer ores, onorm, dyn, c, a8, as;
};

inline MegaOut make_mega_out(const MegaShape& sh, uint32_t T) {
    MegaOut        o;
    const uint64_t rb = uint64_t(T) * sh.H * 2u, db = uint64_t(T) * sh.N() * 2u;
    const uint64_t ab = uint64_t(pad16(T)) * sh.H, sb = uint64_t(pad16(T)) * (sh.H / 32u) * 4u;
    o.ores  = dalloc(rb, false);
    o.onorm = dalloc(rb, false);
    o.dyn   = dalloc(db, false);
    o.c     = dalloc(rb, false);
    o.a8    = dalloc(ab, false);
    o.as    = dalloc(sb, false);
    CHECK_OK(gpu.st->memset_async(o.ores.view(), 0xCDu, rb));
    CHECK_OK(gpu.st->memset_async(o.onorm.view(), 0xCDu, rb));
    CHECK_OK(gpu.st->memset_async(o.dyn.view(), 0xCDu, db));
    CHECK_OK(gpu.st->memset_async(o.c.view(), 0xCDu, rb));
    CHECK_OK(gpu.st->memset_async(o.a8.view(), 0xCDu, ab));
    CHECK_OK(gpu.st->memset_async(o.as.view(), 0xCDu, sb));
    return o;
}

inline std::vector<uint8_t> mega_download(const MegaShape& sh, const MegaOut& o, uint32_t T) {
    sync();
    const size_t         rb = size_t(T) * sh.H * 2u, db = size_t(T) * sh.N() * 2u;
    const size_t         ab = size_t(pad16(T)) * sh.H, sb = size_t(pad16(T)) * (sh.H / 32u) * 4u;
    std::vector<uint8_t> all;
    for (const auto& part : {dl<uint8_t>(o.ores.view(), rb), dl<uint8_t>(o.onorm.view(), rb), dl<uint8_t>(o.dyn.view(), db),
                             dl<uint8_t>(o.c.view(), rb), dl<uint8_t>(o.a8.view(), ab), dl<uint8_t>(o.as.view(), sb)}) {
        all.insert(all.end(), part.begin(), part.end());
    }
    return all;
}

constexpr float kMegaEps = 1e-6f;

// The unfused P22 sequence: dyn_conv_res_norm_q8 (branch 1, into a scratch activation) -> kp + dyn_conv (P21) on its outputs.
inline void mega_ref(const MegaShape& sh, const MegaIn& m, const MegaOut& o, uint32_t T, uint32_t seq_len) {
    void* const    hs  = gpu.st->native_handle();
    const uint32_t H   = sh.H, G = sh.G();
    DeviceBuffer   a8t = dalloc(uint64_t(pad16(T)) * H, false), ast = dalloc(uint64_t(pad16(T)) * (H / 32u) * 4u, false);
    CHECK(::magneto::qwen4::k_dflash_q8::launch_dflash_dyn_conv_res_norm_q8(
              hs, m.x.dev_ptr(), m.dyn.dev_ptr(), m.rbase.dev_ptr(), m.res.dev_ptr(), m.nw.dev_ptr(), o.ores.dev_ptr(),
              o.onorm.dev_ptr(), a8t.dev_ptr(), ast.dev_ptr(), T, H, G, sh.Kc, 1u, seq_len, kMegaEps) == 0);
    CHECK(::magneto::qwen4::k_dflash_p21::launch_dflash_kp_dyn_conv_q8_p21(
              hs, a8t.dev_ptr(), ast.dev_ptr(), m.wq.dev_ptr(), m.ws.dev_ptr(), sh.bits, o.onorm.dev_ptr(), m.cbase.dev_ptr(),
              o.dyn.dev_ptr(), o.c.dev_ptr(), o.a8.dev_ptr(), o.as.dev_ptr(), T, H, G, sh.Kc, seq_len) == 0);
    sync();  // a8t / ast die here
}

inline int32_t mega_fused(const MegaShape& sh, const MegaIn& m, const MegaOut& o, uint32_t T, uint32_t seq_len,
                          const void* dyn_out_override = nullptr) {
    return ::magneto::qwen4::k_dflash_p23::launch_dflash_res_norm_kp_dyn_conv_q8_p23(
        gpu.st->native_handle(), m.x.dev_ptr(), m.dyn.dev_ptr(), m.rbase.dev_ptr(), m.res.dev_ptr(), m.nw.dev_ptr(),
        o.ores.dev_ptr(), o.onorm.dev_ptr(), kMegaEps, m.wq.dev_ptr(), m.ws.dev_ptr(), sh.bits, m.cbase.dev_ptr(),
        dyn_out_override != nullptr ? const_cast<void*>(dyn_out_override) : o.dyn.dev_ptr(), o.c.dev_ptr(), o.a8.dev_ptr(),
        o.as.dev_ptr(), T, sh.H, sh.G(), sh.Kc, seq_len);
}

}  // namespace p23_w3_gpu

[[maybe_unused]] void test_p23_w3_mega_gpu() {
    namespace pg = p23_w3_gpu;
    namespace q4 = ::magneto::qwen4;
    std::printf("[p23-w3] MAGNETO_Q4_DFLASH_MEGA_P23: res_norm recomputed inside the P21 consumer vs the unfused pair\n");
    Rng  rg(0x23A3E6AULL);
    bool all_ok = true;

    // ---- knob: override 0 / 7 / -1, getter, env default (on unless the env value starts with '0'), counter reset ----
    {
        bool ok = true;
        q4::qwen4_dflash_set_mega_p23_override_for_test(0);
        ok = ok && !q4::q4_dflash_mega_p23_enabled() && q4::qwen4_dflash_get_mega_p23_override_for_test() == 0;
        q4::qwen4_dflash_set_mega_p23_override_for_test(7);
        ok = ok && q4::q4_dflash_mega_p23_enabled() && q4::qwen4_dflash_get_mega_p23_override_for_test() == 1;
        q4::qwen4_dflash_set_mega_p23_override_for_test(-1);
        const char* e = std::getenv("MAGNETO_Q4_DFLASH_MEGA_P23");
        ok = ok && q4::qwen4_dflash_get_mega_p23_override_for_test() == -1 &&
             q4::q4_dflash_mega_p23_enabled() == (e != nullptr && e[0] != '\0' && e[0] != '0');
        q4::q4_dflash_reset_mega_p23_launches_for_test();
        ok = ok && q4::q4_dflash_mega_p23_launches_for_test() == 0u;
        static_assert(q4::k_dflash_p23::p23_res_norm_kp_supported(8u, 2048u, 128u, 2u, 4u));
        static_assert(!q4::k_dflash_p23::p23_res_norm_kp_supported(17u, 2048u, 128u, 2u, 4u));
        static_assert(!q4::k_dflash_p23::p23_res_norm_kp_supported(8u, 4096u, 256u, 2u, 4u));
        CHECK(ok);
        all_ok = all_ok && ok;
    }

    // ---- 0-bit-diff: Qwen4 DFlash2 shape (Q4_0 kW 8 / Q8_0), K_conv 1 / 2, small shape (Q4_0 kW 4), T = 1 .. 16 ----
    const pg::MegaShape shapes[] = {
        {2048u, 2u, 4u},  // Qwen4 DFlash2: G 128, N 512, Q4_0 kW 8 (512-thread consumer: 2 reference rows per pass)
        {2048u, 2u, 8u},  // Q8_0 (256-thread consumer)
        {2048u, 1u, 4u},  // K_conv 1 (no tap-1 rows, odd slot layout)
        {512u, 2u, 4u},   // small: G 32, Q4_0 kW 4 (256-thread consumer)
    };
    for (const pg::MegaShape& sh : shapes) {
        for (const uint32_t T : {1u, 2u, 5u, 8u, 12u, 16u}) {
            for (const uint32_t seq_len : {T, 4u}) {
                if (seq_len == 4u && T <= 4u) continue;
                const pg::MegaIn m = pg::make_mega_in(rg, sh, T);
                const pg::MegaOut ro = pg::make_mega_out(sh, T);
                pg::mega_ref(sh, m, ro, T, seq_len);
                const auto        ref = pg::mega_download(sh, ro, T);
                const pg::MegaOut fo  = pg::make_mega_out(sh, T);
                q4::q4_dflash_reset_mega_p23_launches_for_test();
                const int32_t rc  = pg::mega_fused(sh, m, fo, T, seq_len);
                const auto    got = pg::mega_download(sh, fo, T);
                const bool    ok  = rc == 0 && q4::q4_dflash_mega_p23_launches_for_test() == 1u && got.size() == ref.size() &&
                              std::memcmp(got.data(), ref.data(), ref.size()) == 0;
                if (!ok) {
                    std::fprintf(stderr, "  FAIL p23w3 mega fused != unfused H=%u Kc=%u bits=%u T=%u seq_len=%u (rc %d)\n", sh.H,
                                 sh.Kc, sh.bits, T, seq_len, rc);
                }
                CHECK(ok);
                all_ok = all_ok && ok;
            }
        }
    }

    // ---- HipGraph: fused launch captured once (Qwen4 shape, T = 8), 3 replays with fresh producer rows == eager unfused ----
    {
        const pg::MegaShape sh = shapes[0];
        const uint32_t      T  = 8u;
        pg::MegaIn          m  = pg::make_mega_in(rg, sh, T);
        const pg::MegaOut   go = pg::make_mega_out(sh, T);
        q4::q4_dflash_reset_mega_p23_launches_for_test();
        std::unique_ptr<HipGraphExec> exec;
        CHECK_OK(gpu.st->begin_capture());
        const int32_t rc = pg::mega_fused(sh, m, go, T, T);
        CHECK_OK(gpu.st->end_capture(&exec));
        CHECK(rc == 0 && q4::q4_dflash_mega_p23_launches_for_test() == 1u);
        CHECK(exec != nullptr && exec->valid());
        if (exec != nullptr && exec->valid()) {
            for (int rep = 0; rep < 3; ++rep) {
                const auto xs = rand_bf16(rg, size_t(T) * sh.H, 1.0);
                const auto rs = rand_bf16(rg, size_t(T) * sh.H, 1.5);
                upload_bytes(m.x.view(), xs.data(), xs.size() * 2u);
                upload_bytes(m.res.view(), rs.data(), rs.size() * 2u);
                CHECK_OK(gpu.st->memset_async(go.ores.view(), 0xCDu, uint64_t(T) * sh.H * 2u));
                CHECK_OK(gpu.st->memset_async(go.onorm.view(), 0xCDu, uint64_t(T) * sh.H * 2u));
                CHECK_OK(gpu.st->memset_async(go.dyn.view(), 0xCDu, uint64_t(T) * sh.N() * 2u));
                CHECK_OK(gpu.st->memset_async(go.c.view(), 0xCDu, uint64_t(T) * sh.H * 2u));
                CHECK_OK(gpu.st->memset_async(go.a8.view(), 0xCDu, uint64_t(pg::pad16(T)) * sh.H));
                CHECK_OK(gpu.st->memset_async(go.as.view(), 0xCDu, uint64_t(pg::pad16(T)) * (sh.H / 32u) * 4u));
                CHECK_OK(gpu.st->launch_graph(*exec));
                const auto        g  = pg::mega_download(sh, go, T);
                const pg::MegaOut ro = pg::make_mega_out(sh, T);
                pg::mega_ref(sh, m, ro, T, T);
                const auto r = pg::mega_download(sh, ro, T);
                check_bits(("p23w3 mega graph replay " + std::to_string(rep)).c_str(), g.data(), r.data(), r.size());
            }
        }
        CHECK(q4::q4_dflash_mega_p23_launches_for_test() == 1u);  // replays never count
    }

    // ---- contract negatives: launch nothing, count nothing ----
    {
        const pg::MegaShape sh = shapes[0];
        const pg::MegaIn    m  = pg::make_mega_in(rg, sh, 16u);
        const pg::MegaOut   o  = pg::make_mega_out(sh, 16u);
        q4::q4_dflash_reset_mega_p23_launches_for_test();
        const bool t17   = pg::mega_fused(sh, m, o, 17u, 17u) != 0;                   // > one M tile
        const bool alias = pg::mega_fused(sh, m, o, 8u, 8u, m.dyn.dev_ptr()) != 0;    // dyn_out aliases the producer kernels
        const pg::MegaShape big{4096u, 2u, 4u};
        const bool h4096 = pg::mega_fused(big, m, o, 8u, 8u) != 0;                    // H > 2048 (LDS sizing)
        const bool t0    = pg::mega_fused(sh, m, o, 0u, 0u) == 0;                     // empty launch: success, nothing done
        const bool ok    = t17 && alias && h4096 && t0 && q4::q4_dflash_mega_p23_launches_for_test() == 0u;
        CHECK(ok);
        all_ok = all_ok && ok;
    }
    q4::qwen4_dflash_set_mega_p23_override_for_test(-1);
    std::printf("  mega fused == unfused (x / n / dyn / c / a8 / scales, 4 shapes x T 1..16 x seq_len), graph x3, contract: %s\n",
                all_ok ? "PASS" : "FAIL");
}

[[maybe_unused]] void test_p23_w3_spec_gpu() {
    namespace pg = p23_w3_gpu;
    std::printf("[p23-w3] Round-1 confidence probe (core selector, cum_cut = tau) vs host product reference + graph\n");
    void* const hs  = gpu.st->native_handle();
    const float tau = 0.85f;

    const float d_hi[pg::kK1]  = {9.0f, 9.5f, 8.5f, 10.0f, 9.0f, 9.2f, 8.8f};  // conf ~0.998 each: prod ~0.99 >= tau
    float       d_lo3[pg::kK1] = {9.0f, 9.5f, 8.5f, 2.7f, 9.0f, 9.2f, 8.8f};   // row 3 conf ~0.50: probe stops at 3
    // row 0 conf ~0.33: step 0 always drafts (min_draft_k = 1), the running product is already < tau => probe stops at 1
    float       d_lo0[pg::kK1] = {2.0f, 9.5f, 8.5f, 9.0f, 9.0f, 9.2f, 8.8f};
    const float* const cases[3] = {d_hi, d_lo3, d_lo0};
    const uint32_t     want[3]  = {pg::kK1, 3u, 1u};

    auto hp     = dalloc(uint64_t(pg::kK1) * pg::kRank * 4u);  // zero hidden projection => selector logits == cand_base
    auto cb     = dalloc(uint64_t(pg::kV) * pg::kRank * 2u);   // zero codebooks
    auto anchor = dup(std::vector<int32_t>{5});
    bool all_ok = true;
    for (uint32_t c = 0u; c < 3u; ++c) {
        const pg::Rows r    = pg::make_rows(cases[c]);
        auto           dids = dup(r.ids), dbase = dup(r.base);
        auto           mainp = dalloc(pg::kPack), probe = dalloc(pg::kPack);
        CHECK(pg::ref_nk(r, tau) == want[c]);
        ::magneto::k_dflash::hip_launch_dflash_cand_select(hs, pg::sel_args(dids, dbase, hp, cb, anchor, mainp, 0.0f));
        const std::vector<uint8_t> main_before = [&] { sync(); return dl<uint8_t>(mainp.view(), pg::kPack); }();
        ::magneto::k_dflash::hip_launch_dflash_cand_select(hs, pg::sel_args(dids, dbase, hp, cb, anchor, probe, tau));
        sync();
        const auto mh = dl<uint8_t>(mainp.view(), pg::kPack);
        const auto ph = dl<uint8_t>(probe.view(), pg::kPack);
        uint32_t   nk_main = 0u, nk_probe = 0u;
        std::memcpy(&nk_main, mh.data(), 4u);
        std::memcpy(&nk_probe, ph.data(), 4u);
        bool ok = nk_main == pg::kK1 && nk_probe == want[c] && std::memcmp(mh.data(), main_before.data(), pg::kPack) == 0;
        for (uint32_t s = 0u; s < pg::kK1 && ok; ++s) {
            int32_t im = 0, ip = 0;
            std::memcpy(&im, mh.data() + 4u + s * 4u, 4u);
            std::memcpy(&ip, ph.data() + 4u + s * 4u, 4u);
            ok = im == r.best[s] && (s >= nk_probe || ip == im);  // probe ids are a prefix of the main ids
        }
        // the gate the drafter applies: Round 2 iff nk_probe >= k1
        ok = ok && ((nk_probe >= pg::kK1) == (c == 0u));
        if (!ok) std::fprintf(stderr, "  FAIL p23w3 probe case %u: nk_main %u nk_probe %u (want %u)\n", c, nk_main, nk_probe, want[c]);
        CHECK(ok);
        all_ok = all_ok && ok;
    }
    // HipGraph: [main select; probe select] captured once, 3 replays (fresh candidates each time) == eager, bit for bit.
    {
        const pg::Rows r0 = pg::make_rows(d_lo3);
        auto           dids = dup(r0.ids), dbase = dup(r0.base);
        auto           mainp = dalloc(pg::kPack), probe = dalloc(pg::kPack);
        std::unique_ptr<HipGraphExec> exec;
        CHECK_OK(gpu.st->begin_capture());
        ::magneto::k_dflash::hip_launch_dflash_cand_select(hs, pg::sel_args(dids, dbase, hp, cb, anchor, mainp, 0.0f));
        ::magneto::k_dflash::hip_launch_dflash_cand_select(hs, pg::sel_args(dids, dbase, hp, cb, anchor, probe, tau));
        CHECK_OK(gpu.st->end_capture(&exec));
        CHECK(exec != nullptr && exec->valid());
        if (exec != nullptr && exec->valid()) {
            for (uint32_t rep = 0u; rep < 3u; ++rep) {
                const pg::Rows r = pg::make_rows(cases[rep]);
                upload_bytes(dids.view(), r.ids.data(), r.ids.size() * 4u);
                upload_bytes(dbase.view(), r.base.data(), r.base.size() * 4u);
                CHECK_OK(gpu.st->memset_async(mainp.view(), 0xCDu, pg::kPack));
                CHECK_OK(gpu.st->memset_async(probe.view(), 0xCDu, pg::kPack));
                CHECK_OK(gpu.st->launch_graph(*exec));
                sync();
                const auto gm = dl<uint8_t>(mainp.view(), pg::kPack);
                const auto gp = dl<uint8_t>(probe.view(), pg::kPack);
                // eager on fresh buffers with the same 0xCD prefill
                auto em = dalloc(pg::kPack, false), ep = dalloc(pg::kPack, false);
                CHECK_OK(gpu.st->memset_async(em.view(), 0xCDu, pg::kPack));
                CHECK_OK(gpu.st->memset_async(ep.view(), 0xCDu, pg::kPack));
                ::magneto::k_dflash::hip_launch_dflash_cand_select(hs, pg::sel_args(dids, dbase, hp, cb, anchor, em, 0.0f));
                ::magneto::k_dflash::hip_launch_dflash_cand_select(hs, pg::sel_args(dids, dbase, hp, cb, anchor, ep, tau));
                sync();
                const auto hm = dl<uint8_t>(em.view(), pg::kPack);
                const auto hpb = dl<uint8_t>(ep.view(), pg::kPack);
                check_bits("p23w3 probe graph main", gm.data(), hm.data(), pg::kPack);
                check_bits("p23w3 probe graph probe", gp.data(), hpb.data(), pg::kPack);
                uint32_t nk = 0u;
                std::memcpy(&nk, gp.data(), 4u);
                CHECK(nk == want[rep]);
                all_ok = all_ok && nk == want[rep];
            }
        }
    }
    std::printf("  probe nk == host product gate (k1 / 3 / 1), prefix ids, main untouched, graph == eager: %s\n",
                all_ok ? "PASS" : "FAIL");
    test_p23_w3_mega_gpu();
}

#endif  // MAGNETO_P23W3_SPEC_GPU_SECTION
