// models/muse_glimmer/tests/test_muse_glimmer_math.cpp — Unit & property tests for Muse-Glimmer-1.5
// forward-pass math, norms, NeoX RoPE vs NoPE, sliding-window vs full GQA, gated attention, SwiGLU,
// softcap monotonicity, TP=1/TP=2 equivalence, and DFlash-2 k=15 contract invariants.

#include "check.hpp"
#include "../src/mg_draft_tree.hpp"
#include "muse_glimmer/mg_forward.hpp"
#include "muse_glimmer/nvfp4.hpp"
#include "muse_glimmer/weights_muse_glimmer.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <random>
#include <vector>

using namespace magneto;
using namespace magneto::muse_glimmer;

namespace {

bool approx(float a, float b, float tol = 1e-4f) {
    return std::fabs(a - b) <= tol * std::max(1.0f, std::max(std::fabs(a), std::fabs(b)));
}

MuseGlimmerConfig make_tiny_config() {
    MuseGlimmerConfig cfg;
    cfg.vocab_size              = 32;
    cfg.hidden_size             = 16;
    cfg.intermediate_size       = 32;
    cfg.num_layers              = 4; // [SWA, SWA, SWA, Full]
    cfg.num_heads               = 4;
    cfg.num_kv_heads            = 2;
    cfg.head_dim                = 4;
    cfg.sliding_window          = 2;
    cfg.max_position_embeddings = 64;
    cfg.rope_theta              = kRopeTheta;
    cfg.rms_norm_eps            = kRmsNormEps;
    cfg.post_norm_eps           = kPostNormEps;
    cfg.qk_scale_factor         = kQkScaleFactor;
    cfg.output_multiplier       = kOutputMultiplier;
    cfg.final_softcap           = kFinalSoftcap;
    cfg.full_attention          = {0, 0, 0, 1};
    return cfg;
}

MgRefModelWeights make_tiny_model(uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-0.25f, 0.25f);
    auto fill = [&](size_t n) {
        std::vector<float> v(n);
        for (float& x : v) x = dist(rng);
        return v;
    };

    MgRefModelWeights m;
    m.cfg          = make_tiny_config();
    const uint32_t H = m.cfg.hidden_size, I = m.cfg.intermediate_size, V = m.cfg.vocab_size;
    const uint32_t Q = uint32_t(m.cfg.q_dim()), KV = uint32_t(m.cfg.kv_dim());
    m.embed_tokens = fill(size_t(V) * H);
    m.final_norm   = fill(H);
    m.lm_head      = fill(size_t(V) * H);
    m.layers.resize(m.cfg.num_layers);
    for (auto& lw : m.layers) {
        lw.input_ln       = fill(H);
        lw.post_attn_ln   = fill(H);
        lw.pre_ffn_ln     = fill(H);
        lw.post_ffn_ln    = fill(H);
        lw.q_proj         = fill(size_t(Q) * H);
        lw.gate_proj_attn = fill(size_t(Q) * H);
        lw.k_proj         = fill(size_t(KV) * H);
        lw.v_proj         = fill(size_t(KV) * H);
        lw.o_proj         = fill(size_t(H) * Q);
        lw.mlp_gate_proj  = fill(size_t(I) * H);
        lw.mlp_up_proj    = fill(size_t(I) * H);
        lw.mlp_down_proj  = fill(size_t(H) * I);
    }
    return m;
}

} // namespace

int main() {
    // 1. CenteredRMSNorm (1 + w, eps 1e-5 vs 1e-8) vs StandardRMSNorm (w, NOT 1 + w).
    {
        const std::vector<float> x = {1e-3f, -1e-3f, 1e-3f, -1e-3f};
        const std::vector<float> zero_w(4, 0.0f);
        std::vector<float> c_pre(4), c_post(4), s_final(4);

        mg_centered_rmsnorm(x, zero_w, kRmsNormEps, c_pre);
        mg_centered_rmsnorm(x, zero_w, kPostNormEps, c_post);
        mg_standard_rmsnorm(x, zero_w, kRmsNormEps, s_final);

        // Zero weight: StandardRMSNorm outputs all 0; CenteredRMSNorm outputs non-zero (1 + 0 = 1).
        for (size_t i = 0; i < 4; ++i) {
            CHECK(s_final[i] == 0.0f);
            CHECK(std::fabs(c_post[i]) > std::fabs(c_pre[i]) * 2.0f); // 1e-8 vs 1e-5 matters at small magnitudes!
        }

        // Weightless QK RMSNorm with qk_scale_factor=3.87 has RMS == 3.87 (up to eps).
        const std::vector<float> q_in = {2.0f, -1.0f, 0.5f, -1.5f};
        std::vector<float> q_out(4);
        mg_rmsnorm_noscale(q_in, kRmsNormEps, kQkScaleFactor, q_out);
        double rms = 0.0;
        for (float v : q_out) rms += double(v) * double(v);
        rms = std::sqrt(rms / 4.0);
        CHECK(approx(float(rms), kQkScaleFactor, 1e-4f));
    }

    // 2. NeoX RoPE norm preservation (orthogonal rotation property across 50 random vectors & positions).
    {
        std::mt19937 rng(0x1501u);
        std::uniform_real_distribution<float> dist(-5.0f, 5.0f);
        for (int trial = 0; trial < 50; ++trial) {
            std::vector<float> v(16);
            for (float& x : v) x = dist(rng);
            double norm_before = 0.0;
            for (float x : v) norm_before += double(x) * double(x);
            const uint32_t pos = uint32_t(trial * 37);
            mg_apply_rope_neox(v, 2, 8, pos, kRopeTheta);
            double norm_after = 0.0;
            for (float x : v) norm_after += double(x) * double(x);
            CHECK(approx(float(norm_before), float(norm_after), 1e-4f));
        }
        // Position 0 is exact identity.
        const std::vector<float> orig = {1.0f, 2.0f, -3.0f, 4.0f};
        std::vector<float> at0 = orig;
        mg_apply_rope_neox(at0, 1, 4, 0, kRopeTheta);
        for (size_t i = 0; i < 4; ++i) CHECK(approx(at0[i], orig[i], 1e-6f));

        // Exact NeoX half-split layout & rotation direction check (catches interleaved or reversed sign).
        std::vector<float> neox = {1.0f, 0.0f, 0.0f, 0.0f};
        mg_apply_rope_neox(neox, 1, 4, 1, kRopeTheta);
        CHECK(approx(neox[0], std::cos(1.0f), 1e-6f));
        CHECK(approx(neox[2], std::sin(1.0f), 1e-6f));
        CHECK(neox[1] == 0.0f && neox[3] == 0.0f);
    }

    // 3. Sliding-window causal masking vs Full causal attention + gated output sigmoid(G).
    {
        // seq_len = 4, sliding_window = 2 -> SWA attends ONLY to positions {2, 3}, ignoring extreme token 0!
        // Full layer attends to {0, 1, 2, 3}, so changing token 0's V changes Full output but NOT SWA output!
        const std::vector<float> q = {1.0f, 0.0f, 0.0f, 0.0f};
        const std::vector<float> gate_zero = {0.0f, 0.0f, 0.0f, 0.0f}; // sigmoid(0) = 0.5
        const std::vector<float> k = {
            5.0f, 0.0f, 0.0f, 0.0f, // pos 0 (strong key, outside window=2!)
            0.0f, 0.0f, 0.0f, 0.0f, // pos 1
            1.0f, 0.0f, 0.0f, 0.0f, // pos 2
            1.0f, 0.0f, 0.0f, 0.0f, // pos 3
        };
        std::vector<float> v1 = {
            100.0f, 0.0f, 0.0f, 0.0f,
            0.0f,   0.0f, 0.0f, 0.0f,
            2.0f,   0.0f, 0.0f, 0.0f,
            4.0f,   0.0f, 0.0f, 0.0f,
        };
        std::vector<float> v2 = v1;
        v2[0] = -100.0f; // Mutate evicted pos 0.

        std::vector<float> swa1(4), swa2(4), full1(4), full2(4);
        CHECK_OK(mg_gqa_gated_attention_step(q, gate_zero, k, v1, 4, 1, 1, 4, 2, /*is_full=*/false, swa1));
        CHECK_OK(mg_gqa_gated_attention_step(q, gate_zero, k, v2, 4, 1, 1, 4, 2, /*is_full=*/false, swa2));
        CHECK_OK(mg_gqa_gated_attention_step(q, gate_zero, k, v1, 4, 1, 1, 4, 2, /*is_full=*/true, full1));
        CHECK_OK(mg_gqa_gated_attention_step(q, gate_zero, k, v2, 4, 1, 1, 4, 2, /*is_full=*/true, full2));

        // SWA must be bit-identical despite pos 0 mutation, and equal to 0.5 * mean(2, 4) = 1.5!
        CHECK(approx(swa1[0], 1.5f, 1e-5f));
        CHECK(swa1[0] == swa2[0]);
        // Full layer MUST reflect pos 0 strongly.
        CHECK(full1[0] > 30.0f && full2[0] < -30.0f);
    }

    // 4. Final logit softcap bounds & strict T=0 argmax monotonicity property test (50 seeds).
    {
        std::mt19937 rng(0x1504u);
        std::uniform_real_distribution<float> dist(-40.0f, 40.0f); // avoids FP32 tanh saturation ties
        for (int trial = 0; trial < 50; ++trial) {
            std::vector<float> raw(64), capped(64);
            for (float& x : raw) x = dist(rng);
            mg_final_logits_softcap(raw, kOutputMultiplier, kFinalSoftcap, capped);
            size_t arg_raw = 0, arg_cap = 0;
            for (size_t i = 0; i < raw.size(); ++i) {
                CHECK(std::fabs(capped[i]) <= kFinalSoftcap);
                if (raw[i] > raw[arg_raw]) arg_raw = i;
                if (capped[i] > capped[arg_cap]) arg_cap = i;
            }
            CHECK(arg_raw == arg_cap);
        }
        // Extreme magnitudes clamp strictly within [-softcap, +softcap] and saturate to +-softcap.
        const std::vector<float> extreme = {-2000.0f, 0.0f, 2000.0f};
        std::vector<float> capped_ext(3);
        mg_final_logits_softcap(extreme, kOutputMultiplier, kFinalSoftcap, capped_ext);
        CHECK(approx(capped_ext[0], -kFinalSoftcap, 1e-5f));
        CHECK(capped_ext[1] == 0.0f);
        CHECK(approx(capped_ext[2], kFinalSoftcap, 1e-5f));
    }

    // 5. Full multi-layer reference forward pass determinism & DFlash-2 tap export + k=15 contract.
    {
        const MgRefModelWeights model = make_tiny_model(0xCAFEu);
        MgRefKvCache c1, c2;
        c1.init(model.cfg.num_layers);
        c2.init(model.cfg.num_layers);
        std::vector<float> l1, l2;
        std::vector<std::vector<float>> taps;

        for (uint32_t tok : {1u, 7u, 15u, 3u}) {
            CHECK_OK(mg_ref_forward_step(model, tok, &c1, &l1, &taps));
            CHECK_OK(mg_ref_forward_step(model, tok, &c2, &l2, nullptr));
            CHECK(l1.size() == model.cfg.vocab_size);
            CHECK(l1 == l2);
            for (float v : l1) {
                CHECK(std::isfinite(v));
                CHECK(std::fabs(v) <= kFinalSoftcap);
            }
            // Tiny model has 4 layers (0..3), so only tap layer 1 fires.
            CHECK(taps.size() == 1 && taps[0].size() == model.cfg.hidden_size);
        }

        // DFlash-2 k=15 draft block contract invariants.
        std::vector<int32_t> valid_block(16, kDflashMaskTokenId);
        valid_block[0] = 42;
        CHECK_OK(validate_dflash_draft_block(15, valid_block, /*target=*/true, /*drafter=*/false));
        CHECK(!validate_dflash_draft_block(16, valid_block, true, false).ok());
        CHECK(!validate_dflash_draft_block(15, valid_block, /*target=*/false, false).ok());
        CHECK(!validate_dflash_draft_block(15, valid_block, true, /*drafter=*/true).ok());
        valid_block[5] = 99;
        CHECK(!validate_dflash_draft_block(15, valid_block, true, false).ok());

        // Validation guards: short weights or mismatched KV cache must fail cleanly without mutating cache.
        {
            MgRefModelWeights bad_model = model;
            bad_model.embed_tokens.pop_back();
            MgRefKvCache bad_cache;
            bad_cache.init(bad_model.cfg.num_layers);
            std::vector<float> out_bad;
            CHECK(!mg_ref_forward_step(bad_model, 0, &bad_cache, &out_bad).ok());
            CHECK(bad_cache.seq_len == 0 && bad_cache.k[0].empty());

            MgRefKvCache oversized_cache;
            oversized_cache.init(model.cfg.num_layers);
            oversized_cache.k[0].assign(model.cfg.kv_dim(), 1.0f);
            CHECK(!mg_ref_forward_step(model, 0, &oversized_cache, &out_bad).ok());
            CHECK(oversized_cache.seq_len == 0 && oversized_cache.k[1].empty());
        }

        // Independent analytic 1-layer golden check (closed-form formula verifies full target wiring).
        {
            MgRefModelWeights g;
            g.cfg.vocab_size = 2; g.cfg.hidden_size = 16; g.cfg.intermediate_size = 16;
            g.cfg.num_layers = 1; g.cfg.num_heads = 2; g.cfg.num_kv_heads = 1; g.cfg.head_dim = 8;
            g.cfg.sliding_window = 4; g.cfg.max_position_embeddings = 16;
            g.cfg.rope_theta = kRopeTheta; g.cfg.rms_norm_eps = kRmsNormEps; g.cfg.post_norm_eps = kPostNormEps;
            g.cfg.qk_scale_factor = kQkScaleFactor; g.cfg.output_multiplier = kOutputMultiplier;
            g.cfg.final_softcap = kFinalSoftcap; g.cfg.full_attention = {1}; // Full layer (NoPE)
            g.embed_tokens.assign(32, 2.0f);          // after embed_norm -> ~1.0f everywhere
            g.final_norm.assign(16, 2.0f);            // StandardRMSNorm: multiplies by 2.0 (NOT 1+2=3.0!)
            g.lm_head.assign(32, 0.0f);
            for (size_t i = 0; i < 16; ++i) {
                g.lm_head[i] = 1.0f;                  // token 0 logit = sum(final_normed_h)
                g.lm_head[16 + i] = -1.0f;            // token 1 logit = -sum(final_normed_h)
            }
            g.layers.resize(1);
            auto& lw = g.layers[0];
            lw.input_ln.assign(16, 0.0f);
            lw.post_attn_ln.assign(16, 0.0f);
            lw.pre_ffn_ln.assign(16, 0.0f);
            lw.post_ffn_ln.assign(16, 0.0f);
            lw.q_proj.assign(16 * 16, 0.0f);
            lw.gate_proj_attn.assign(16 * 16, 0.0f);  // gate = 0 -> sigmoid(0) = 0.5
            lw.k_proj.assign(8 * 16, 0.0f);
            lw.v_proj.assign(8 * 16, 0.0f);
            lw.o_proj.assign(16 * 16, 0.0f);          // zero attention branch -> h stays from embed_norm
            lw.mlp_gate_proj.assign(16 * 16, 0.0f);
            lw.mlp_up_proj.assign(16 * 16, 0.0f);
            lw.mlp_down_proj.assign(16 * 16, 0.0f);   // zero MLP branch -> h remains uniform positive!
            MgRefKvCache gc;
            gc.init(1);
            std::vector<float> gl;
            CHECK_OK(mg_ref_forward_step(g, 0, &gc, &gl));
            // Closed-form: h = const > 0 -> StandardRMSNorm(h, w=2) = 2 / sqrt(1 + eps) per element
            // -> raw_logit[0] = 16 * 2 / sqrt(1 + eps) ~= 32.0 -> softcap(32 * mult / 20) * 20!
            const float expected_normed = float(2.0 / std::sqrt(1.0 + double(kRmsNormEps)));
            const float expected_raw    = 16.0f * expected_normed;
            const float expected_l0     = kFinalSoftcap * std::tanh(expected_raw * kOutputMultiplier / kFinalSoftcap);
            CHECK(approx(gl[0], expected_l0, 1e-4f));
            CHECK(approx(gl[1], -expected_l0, 1e-4f));
        }
    }

    // 6. Direct ModelOpt NVFP4 weight_scale_2 + nibble-order check & TP=1 vs TP=2 equivalence.
    {
        // Explicit known-value check: catches inverse scale, /2688 bug, or swapped low/high nibbles!
        const std::vector<uint8_t> w_known(8, 0x21u); // low nibble=1 (0.5), high nibble=2 (1.0)
        const std::vector<uint8_t> s_known(1, 0x38u); // e4m3 1.0f
        std::vector<float> d_known(16);
        CHECK_OK(decode_nvfp4(w_known, s_known, 0.025f, 1, 16, d_known));
        for (size_t i = 0; i < 16; i += 2) {
            CHECK(approx(d_known[i], 0.0125f, 1e-6f));
            CHECK(approx(d_known[i + 1], 0.025f, 1e-6f));
        }

        std::mt19937 rng(0x1506u);
        const uint32_t N = 32, K = 32;
        std::vector<uint8_t> w_u8(size_t(N) * (K / 2));
        std::vector<uint8_t> sc_f8(size_t(N) * (K / 16), 0x38u); // e4m3 1.0f
        for (uint8_t& b : w_u8) b = uint8_t(rng() & 0xFFu);
        const float w_scale_2 = 0.025f;

        std::vector<float> w_f32(size_t(N) * K);
        CHECK_OK(decode_nvfp4(w_u8, sc_f8, w_scale_2, N, K, w_f32));

        std::vector<float> x(K);
        std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
        for (float& v : x) v = dist(rng);

        // TP=1 full matvec.
        std::vector<float> y_tp1(N, 0.0f);
        mg_matvec_f32(w_f32, x, N, K, y_tp1);

        // TP=2 K-sharded partial sum (rank 0 owns [0, K/2), rank 1 owns [K/2, K); AllReduce sums them).
        std::vector<float> w_r0(size_t(N) * (K / 2)), w_r1(size_t(N) * (K / 2));
        for (uint32_t r = 0; r < N; ++r) {
            for (uint32_t c = 0; c < K / 2; ++c) {
                w_r0[size_t(r) * (K / 2) + c] = w_f32[size_t(r) * K + c];
                w_r1[size_t(r) * (K / 2) + c] = w_f32[size_t(r) * K + (K / 2) + c];
            }
        }
        std::vector<float> y_r0(N), y_r1(N);
        mg_matvec_f32(w_r0, std::span<const float>(x.data(), K / 2), N, K / 2, y_r0);
        mg_matvec_f32(w_r1, std::span<const float>(x.data() + K / 2, K / 2), N, K / 2, y_r1);
        for (uint32_t r = 0; r < N; ++r) {
            CHECK(approx(y_tp1[r], y_r0[r] + y_r1[r], 1e-5f));
        }
    }

    // 7. DFlash-2 16-node Draft Tree topology, likeliest-first ordering, and T>0 follow() zero-bias property tests.
    {
        std::mt19937 rng(0x1507u);
        std::uniform_real_distribution<float> sc_dist(-4.0f, 4.0f);
        for (int trial = 0; trial < 40; ++trial) {
            MgDFlashLattice lat;
            lat.depth = 15u;
            lat.cand_ids.resize(lat.depth * MgDFlashLattice::kCandidates);
            lat.scores.resize(lat.depth * MgDFlashLattice::kCandidates * MgDFlashLattice::kCandidates);
            for (uint32_t d = 0; d < lat.depth; ++d) {
                for (uint32_t c = 0; c < MgDFlashLattice::kCandidates; ++c) {
                    lat.cand_ids[d * 16u + c] = int32_t(100 + d * 32u + c);
                }
            }
            for (float& s : lat.scores) s = sc_dist(rng);

            const uint32_t pos0 = uint32_t(trial * 17u);
            MgDFlashTree tree = MgDFlashTree::build(/*anchor=*/42, lat, 16u, pos0);
            CHECK(tree.size() == 16u);
            CHECK(tree.ids[0] == 42);
            CHECK(tree.parents[0] == -1);
            CHECK(tree.depths[0] == pos0);
            CHECK(tree.ancestors[0] == 1u);
            for (uint32_t i = 1u; i < tree.size(); ++i) {
                const int32_t p = tree.parents[i];
                CHECK(p >= 0 && uint32_t(p) < i);
                CHECK(tree.depths[i] == tree.depths[uint32_t(p)] + 1u);
                CHECK(tree.ancestors[i] == (tree.ancestors[uint32_t(p)] | (1u << i)));
                // No duplicate sibling token IDs under the same parent.
                for (uint32_t j = 1u; j < i; ++j) {
                    if (tree.parents[j] == p) CHECK(tree.ids[j] != tree.ids[i]);
                }
            }
            // Likeliest-first invariant: primary chain from node 0 occupies contiguous rows [0..L-1].
            uint32_t cur = 0u;
            while (true) {
                uint32_t first_child = tree.size();
                for (uint32_t i = cur + 1u; i < tree.size(); ++i) {
                    if (tree.parents[i] == static_cast<int32_t>(cur)) {
                        first_child = i;
                        break;
                    }
                }
                if (first_child == tree.size()) break;
                CHECK(first_child == cur + 1u);
                cur = first_child;
            }
        }

        // Statistical zero-bias test of Tree::follow at T > 0 (N = 25,000 trials over a 6-token alphabet).
        // Exact target distribution at node 0: p = [0.35, 0.25, 0.18, 0.12, 0.06, 0.04].
        // Tree branches on {0, 1, 2} from root (and misses {3, 4, 5}); marginal first-emitted token MUST match p!
        MgDFlashTree tree;
        tree.ids       = {99, 0, 1, 2, 0, 1};
        tree.parents   = {-1, 0, 0, 0, 1, 2};
        tree.depths    = {10, 11, 11, 11, 12, 12};
        tree.ancestors = {1u, 3u, 5u, 9u, 19u, 37u};
        const std::array<double, 6> p0 = {0.35, 0.25, 0.18, 0.12, 0.06, 0.04};
        std::array<uint64_t, 6> counts{};
        std::mt19937_64 trng(0x20261226ULL);
        std::uniform_real_distribution<double> u01(0.0, 1.0);
        constexpr uint64_t kTrials = 25000u;
        for (uint64_t t = 0; t < kTrials; ++t) {
            auto res = tree.follow([&](uint32_t /*row*/) -> int32_t {
                double u = u01(trng), acc = 0.0;
                for (int32_t tok = 0; tok < 6; ++tok) {
                    acc += p0[size_t(tok)];
                    if (u < acc) return tok;
                }
                return 5;
            });
            const int32_t first_emitted = (res.path.size() >= 2u) ? tree.ids[res.path[1]] : res.next_id;
            CHECK(first_emitted >= 0 && first_emitted < 6);
            counts[size_t(first_emitted)]++;
        }
        double chi2 = 0.0;
        for (size_t i = 0; i < 6; ++i) {
            const double exp_c = p0[i] * double(kTrials);
            const double diff  = double(counts[i]) - exp_c;
            chi2 += (diff * diff) / exp_c;
        }
        // df = 5, p=0.001 critical value is 20.52.
        CHECK(chi2 < 20.5);
    }

    // 8. MgContextCopy + MgRareTokenEma property tests.
    {
        std::vector<int32_t> prompt;
        for (int i = 0; i < 64; ++i) prompt.push_back(1000 + i);
        // Append a 20-token repeat of prompt[10..30) -> should propose prompt[30..30+limit).
        for (int i = 10; i < 30; ++i) prompt.push_back(1000 + i);
        MgContextCopy cc;
        cc.reset(prompt);
        std::vector<int32_t> prop;
        CHECK(cc.propose(8u, &prop));
        CHECK(prop.size() == 8u);
        for (size_t i = 0; i < 8u; ++i) CHECK(prop[i] == int32_t(1030 + i));
        // Cooldown after miss (< SHORTEST=4) raises match requirement to 24, then recovers to 16 on hit.
        cc.observe(2u);
        CHECK(cc.match_len() == MgContextCopy::kMatchAfterMiss);
        CHECK(!cc.propose(8u, &prop)); // only 20-token repeat < 24
        cc.observe(4u);
        CHECK(cc.match_len() == MgContextCopy::kMatch);
        CHECK(cc.propose(8u, &prop));

        MgRareTokenEma ema;
        CHECK(!ema.needs_full_vocab());
        for (int i = 0; i < 50; ++i) ema.observe(1234);
        CHECK(!ema.needs_full_vocab());
        // Two consecutive rare tokens (>= 98304) push EMA above 0.03 (0.03 + 0.0291 = 0.0591 > 0.03).
        ema.observe(150000);
        ema.observe(150001);
        CHECK(ema.needs_full_vocab());
        // Common tokens decay EMA back below 0.03.
        for (int i = 0; i < 60; ++i) ema.observe(500);
        CHECK(!ema.needs_full_vocab());
    }

    return finish("test_muse_glimmer_math");
}
