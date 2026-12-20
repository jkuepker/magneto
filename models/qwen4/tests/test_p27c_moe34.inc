// models/qwen4/tests/test_p27c_moe34.inc — Phase 27 [P27-C] projection-mixed routed MoE (gate, up, down) = (3, 3, 4), all `mul24`
// (EXL3-INT8): loader plan validation, graph / kernel route predicates (CPU) and routed-MoE parity on every W4A8 route (GPU).
//
// Wiring (the coordinator applies these; this file is never compiled on its own):
//
//   models/qwen4/tests/test_qwen4_cpu.cpp (2 lines, default CPU section):
//     #include "test_p27c_moe34.inc"   // AFTER `test_exl3_load_plan()` (~line 3309: it reuses `exl3_model_tensors`, `exl3_cfg_json`,
//                                      // `write_safetensors`, `TSpec`, `tmp_dir`, `CHECK` / `CHECK_OK`), at global scope
//     p27c_moe34_cpu_test();           // in `main()`, e.g. right after `test_exl3_load_plan();`
//
//   models/qwen4/tests/test_qwen4_exl3_gpu.cpp (4 lines, GPU section):
//     #define MAGNETO_P27C_MOE34_GPU_SECTION 1   // INSIDE the anonymous namespace, after `#include "test_p27b_exl3_pf.inc"`
//     #include "test_p27c_moe34.inc"             // (the GPU section reuses the `p25w4_*` helpers of test_p25_w4_exl3_kb3.inc)
//     #undef MAGNETO_P27C_MOE34_GPU_SECTION
//     p27c_moe34_gpu_test();                     // in `main()`, after `p27b_exl3_pf_gpu_test();`
//
// CPU section (`p27c_moe34_cpu_test()`):
//   (C1) `build_qwen4_exl3_plan` at TP = 1 and TP = 2: one layer repacked to (3, 3, 4) `mul24` is ACCEPTED (expert k_bits / codebook /
//        trellis bytes per rank as planned, everything else untouched), the uniform (3, 3, 3) `mul24` layer stays accepted, and
//        (3, 4, 3) / (4, 4, 3) / (3, 4, 4) / (4, 3, 4) / (3, 3, 5) / (3, 3, 4) with a `mul1` down (explicit scalar `.mul1 = 0x83DCD12D`)
//        are REJECTED with a `k_bits 3` message.
//   (C2) `qwen4_p19_exl3_moe_fills_output(3, 3, 4, 3, 3, 3, ...)` == false (the header predicate has no k_bits 3 entry: the caller keeps
//        its zero-fill on the SIMT branch -- conservative and correct; the W4A8 branch never consults it), (3, 3, 3) == false,
//        (4, 4, 4) control == true.
//   (C3) (MAGNETO_ENABLE_HIP builds) `exl3_w4a8_moe_dedup_tile_p22` (== `w4_p22_dedup_tile_sel`, host-only, no device access):
//        (3, 3, 4) `mul24` takes the dedup route (tile != 0, i.e. `w4_kb_moe3_ok` accepts it) and, with `DEDUP_FUSED = 1`, NEVER the
//        fused `dedup_w13_w2` tile: pinned M = 8 (`PREQ = 0`, `TILE4 = 0`, `int64` mode 1) gives 8 for (3, 3, 4) and 4 for the (3, 3, 3)
//        control; every rejected combination (and a non-`mul24` (3, 3, 4)) returns 0.
//
// GPU section (`p27c_moe34_gpu_test()`), E = 16, topk = 8, K = N = 2048, I = 512 (TP = 1) and 256 (TP = 2 shard), every projection
// `mul24`, gate / up k_bits 3, down k_bits 4:
//   (G1) reference = M = 1 per row (`simt_w13[_sk]` + `simt_w2` + P18 finalize) for all 1024 rows; FP64 parity (exact dequantized W_eff,
//        `rel_l2 < 0.035` on 20 sampled rows) and 0 NaN / Inf;
//   (G2) BITWISE == the reference for M = 2, 4, 8, 16, 17, 64: production dedup decode (W10 `dedup_w13_w10` x NB4, `dedup_w2` /
//        `dedup_w2_p24`, P18 fin on / off), PREQ = 1 (`dedup_w13_preq` / `dedup_w13_wmma` + `dedup_w2_wmma`), DEDUP_WMMA_FUSED,
//        DEDUP_FUSED = 1 (must NOT run `dedup_w13_w2`: `kDedupW13W2` delta 0, output still bitwise), dedup off (SIMT / grouped kBM 16),
//        grouped WMMA M = 17 / 64 (kBM 16 / 64, F32 + BF16) and the BM = 128 override; `dedup_precomputed` hand-off (tables from
//        `launch_exl3_w4a8_moe_dedup_tables_p22`, `kDedupPrecompP22` + 1);
//   (G3) prefill M = 256 / 1024 (non-atomic BF16 `ypair` fold, BM = 64 / 128): rel_l2 vs the M = 1 rows < 1e-2 (the P15-W1 (G2)
//        NOATOMIC tolerance) and FP64 parity; the
//        P22 reconstruct-once route BITWISE == recon off (`kMoeReconP22` + 1); fused shared combine `y = routed + sg * shared`;
//   (G4) shared-expert co-dispatch (P22 `simt_w13_sk_shared<3>` M = 1, P23 `dedup_w13_w10_shared<3>` M = 2 / 8 / 16, P22
//        `dedup_w13_shared<3>` PREQ = 1) with the (3, 3, 4) routed body BITWISE == the standalone pair;
//   (G5) HipGraph: decode (M = 16) and prefill (M = 1024) forwards captured once, 3 replays with mutated x / ids / weights == eager;
//   (G6) (3, 3, 3) control: DEDUP_FUSED = 1 DOES run `dedup_w13_w2` (`kDedupW13W2` + 1); rejected combinations ((3, 4, 3), (4, 4, 3),
//        (3, 4, 4), `mul1`-down (3, 3, 4)) launch nothing (poisoned output untouched, M = 1 / 8 / 64 / 256) and report dedup tile 0.
// Every override touched here is reset to -1 at the end (also on a failing CHECK: RAII guard).

#ifndef MAGNETO_P27C_MOE34_GPU_SECTION
// =====================================================================================================================================
// CPU section (test_qwen4_cpu.cpp)
// =====================================================================================================================================
#if defined(MAGNETO_ENABLE_HIP)
#include "exl3_w4a8_launchers.hpp" // pure C++20 host ABI (no HIP headers); `exl3_w4a8_moe_dedup_tile_p22` is host-only logic
#endif

// Rewrites the routed-expert trellis widths of ONE layer (`layer` = e.g. "model.language_model.layers.1.") of an
// `exl3_model_tensors` spec list and gives every expert of that layer a `mul24` codebook marker (`.mul1` [0] -> `.mul24` [0]); with
// `down_mul1` the down experts instead carry an explicit scalar `.mul1 = 0x83DCD12D` (codebook 2, independent of any config default).
inline void p27c_set_layer_moe(std::vector<TSpec>& sp, const std::string& layer, uint32_t kbg, uint32_t kbu, uint32_t kbd,
                               bool down_mul1) {
    const std::string pre = layer + "mlp.experts.";
    for (TSpec& t : sp) {
        if (t.name.rfind(pre, 0) != 0) continue;
        const bool g = t.name.find(".gate_proj.") != std::string::npos;
        const bool u = t.name.find(".up_proj.") != std::string::npos;
        const bool d = t.name.find(".down_proj.") != std::string::npos;
        const uint32_t kb = g ? kbg : (u ? kbu : (d ? kbd : 0u));
        if (kb == 0u) continue;
        const size_t n = t.name.size();
        if (n > 8u && t.name.compare(n - 8u, 8u, ".trellis") == 0) {
            t.shape[2] = 16ull * kb;
        } else if (n > 5u && t.name.compare(n - 5u, 5u, ".mul1") == 0) {
            if (d && down_mul1) {
                const uint32_t mul1 = 0x83DCD12Du;
                t.shape             = {};
                t.data.assign(4u, 0u);
                std::memcpy(t.data.data(), &mul1, 4u);
            } else {
                t.name  = t.name.substr(0, n - 5u) + ".mul24";
                t.shape = {0};
                t.data.clear();
            }
        }
    }
}

// Writes `sp` as ONE shard into a fresh directory (no config.json -> checkpoint default codebook 2) and builds the plan at `tp`.
inline Status p27c_plan(const Qwen4Config& c, const std::vector<TSpec>& sp, const std::string& tag, uint32_t tp,
                        Qwen4Exl3LoadPlan* pl) {
    namespace fs = std::filesystem;
    const fs::path dir = fs::path(tmp_dir()) / ("p27c_moe34_" + tag);
    fs::create_directories(dir);
    const std::string p = (dir / "model.safetensors").string();
    if (!write_safetensors(p, sp)) return Status::Err(ErrorCode::IoError, "p27c: write_safetensors failed");
    Qwen4Exl3ShardIndex sh;
    if (auto s = Qwen4Exl3ShardIndex::open_files({p}, &sh); !s.ok()) return s;
    return build_qwen4_exl3_plan(c, sh, tp, pl);
}

inline void p27c_loader_cpu(const Qwen4Config& c) {
    const std::string L1 = "model.language_model.layers.1.";
    auto find_lin = [](const Qwen4Exl3LoadPlan& p, const std::string& key) -> const Qwen4Exl3LinearEntry* {
        for (const auto& e : p.linears) if (e.key == key) return &e;
        return nullptr;
    };
    const uint64_t H = c.hidden_size, I = c.moe_intermediate_size;
    size_t         n_ok = 0u, n_rej = 0u;

    // ---- accepted: (3, 3, 4) mul24 and the uniform (3, 3, 3) mul24 control ----
    struct Good {
        uint32_t    g, u, d;
        const char* tag;
    };
    for (const Good& gd : {Good{3u, 3u, 4u, "w334"}, Good{3u, 3u, 3u, "w333"}}) {
        auto sp = exl3_model_tensors(c, 4u, 4u);
        p27c_set_layer_moe(sp, L1, gd.g, gd.u, gd.d, false);
        for (uint32_t tp : {1u, 2u}) {
            Qwen4Exl3LoadPlan pl;
            const Status      st = p27c_plan(c, sp, gd.tag, tp, &pl);
            CHECK_OK(st);
            if (!st.ok()) continue;
            CHECK(pl.unclaimed_tensors == 0);
            for (uint32_t e : {0u, c.num_experts - 1u}) {
                const std::string en = L1 + "mlp.experts." + std::to_string(e) + ".";
                const auto*       eg = find_lin(pl, en + "gate_proj");
                const auto*       eu = find_lin(pl, en + "up_proj");
                const auto*       ed = find_lin(pl, en + "down_proj");
                CHECK(eg && eg->k_bits == gd.g && eg->codebook == 3u && eg->mode == Qwen4Shard::RowSplit);
                CHECK(eu && eu->k_bits == gd.u && eu->codebook == 3u);
                CHECK(ed && ed->k_bits == gd.d && ed->codebook == 3u && ed->mode == Qwen4Shard::ColSplit);
                CHECK(eg && eg->trellis_bytes(tp) == (H / 16u) * (I / tp / 16u) * (16ull * gd.g) * 2u);
                CHECK(ed && ed->trellis_bytes(tp) == (I / tp / 16u) * (H / 16u) * (16ull * gd.d) * 2u);
            }
            // untouched layers keep the 4bpw mul1 experts
            const auto* o = find_lin(pl, "model.language_model.layers.0.mlp.experts.0.down_proj");
            CHECK(o && o->k_bits == 4u && o->codebook == 2u);
            ++n_ok;
        }
    }

    // ---- rejected ----
    struct Bad {
        uint32_t    g, u, d;
        bool        down_mul1;
        const char* substr;
        const char* tag;
    };
    const Bad bads[] = {{3u, 4u, 3u, false, "k_bits 3", "b343"}, {4u, 4u, 3u, false, "k_bits 3", "b443"},
                        {3u, 4u, 4u, false, "k_bits 3", "b344"}, {4u, 3u, 4u, false, "k_bits 3", "b434"},
                        {3u, 3u, 5u, false, "k_bits 3", "b335"}, {3u, 3u, 4u, true, "3/3/4 requires the mul24", "b334m1"}};
    for (const Bad& b : bads) {
        auto sp = exl3_model_tensors(c, 4u, 4u);
        p27c_set_layer_moe(sp, L1, b.g, b.u, b.d, b.down_mul1);
        for (uint32_t tp : {1u, 2u}) {
            Qwen4Exl3LoadPlan pl;
            const Status      st  = p27c_plan(c, sp, b.tag, tp, &pl);
            const bool        hit = !st.ok() && st.message.find(b.substr) != std::string::npos;
            if (!hit) {
                std::fprintf(stderr, "  p27c loader: (%u,%u,%u%s) tp=%u expected rejection '%s', got: %s\n", b.g, b.u, b.d,
                             b.down_mul1 ? ",mul1-down" : "", tp, b.substr, st.ok() ? "OK" : st.message.c_str());
            }
            CHECK(hit);
            n_rej += hit ? 1u : 0u;
        }
    }
    std::printf("  ok   p27c loader: (3,3,4)/(3,3,3) mul24 accepted at TP=1/2 (%zu plans), %zu broken mixes rejected\n", n_ok, n_rej);
}

inline void p27c_graph_pred_cpu() {
    constexpr uint32_t H = 2048u, I = 512u, T = 8u, K = 8u;
    CHECK(!qwen4_p19_exl3_moe_fills_output(3u, 3u, 4u, 3u, 3u, 3u, H, I, H, T, K)); // conservative: zero-fill kept
    CHECK(!qwen4_p19_exl3_moe_fills_output(3u, 3u, 4u, 3u, 3u, 3u, H, I / 2u, H, T, K));
    CHECK(!qwen4_p19_exl3_moe_fills_output(3u, 3u, 3u, 3u, 3u, 3u, H, I, H, T, K));
    CHECK(qwen4_p19_exl3_moe_fills_output(4u, 4u, 4u, 3u, 3u, 3u, H, I, H, T, K)); // control
    std::printf("  ok   p27c qwen4_p19_exl3_moe_fills_output: (3,3,4) -> false (zero-fill kept), (4,4,4) -> true\n");
}

#if defined(MAGNETO_ENABLE_HIP)
inline void p27c_reset_tile_hooks() {
    namespace k = ::magneto::kernels;
    k::exl3_w4a8_moe_set_dedup_fused_override_for_test(-1);
    k::exl3_w4a8_moe_set_dedup_wmma_fused_override_for_test(-1);
    k::exl3_w4a8_moe_set_i64_override_for_test(-1);
    k::exl3_w4a8_set_preq_override_for_test(-1);
    k::exl3_w4a8_set_moe_prepq_w16_override_for_test(-1);
    k::exl3_w4a8_set_dedup_tile4_override_for_test(-1);
    k::exl3_w4a8_moe_set_dedup_override_for_test(-1);
    k::exl3_w4a8_moe_set_dedup_p_max_override_for_test(-1);
}

struct P27cTileGuard {
    ~P27cTileGuard() { p27c_reset_tile_hooks(); }
};

inline void p27c_kernel_pred_cpu() {
    namespace k = ::magneto::kernels;
    P27cTileGuard      guard;
    constexpr uint32_t E = 16u, K = 2048u, I = 512u, N = 2048u, topk = 8u, M = 8u;
    // Host-only predicates: the views carry no device memory (never dereferenced).
    auto view = [](uint32_t Kd, uint32_t Nd, uint32_t kb, uint8_t cb) {
        k::Exl3MoeGroupView v{};
        v.E = E;
        v.K = Kd;
        v.N = Nd;
        v.k_bits = kb;
        v.codebook = cb;
        return v;
    };
    auto tile = [&](uint32_t g, uint32_t u, uint32_t d, uint8_t cbd) {
        return k::exl3_w4a8_moe_dedup_tile_p22(M, topk, view(K, I, g, 3u), view(K, I, u, 3u), view(I, N, d, cbd));
    };
    auto pin = [](int fused) {
        p27c_reset_tile_hooks();
        k::exl3_w4a8_moe_set_dedup_override_for_test(16);
        k::exl3_w4a8_moe_set_dedup_p_max_override_for_test(128);
        k::exl3_w4a8_moe_set_i64_override_for_test(1);
        k::exl3_w4a8_set_preq_override_for_test(0);
        k::exl3_w4a8_set_moe_prepq_w16_override_for_test(0);
        k::exl3_w4a8_moe_set_dedup_wmma_fused_override_for_test(0);
        k::exl3_w4a8_set_dedup_tile4_override_for_test(0); // M = 5..8 -> 8-pair SIMT tiles on the unfused route
        k::exl3_w4a8_moe_set_dedup_fused_override_for_test(fused);
    };
    pin(1);
    const uint32_t t334 = tile(3u, 3u, 4u, 3u), t333 = tile(3u, 3u, 3u, 3u), t444 = tile(4u, 4u, 4u, 3u);
    CHECK(t334 == 8u); // accepted (`w4_kb_moe3_ok`), unfused route (`w4_dedup_fused_kb_ok`)
    CHECK(t333 == 4u); // uniform 3bpw: fused `dedup_w13_w2<3, 3, 3>` tile (kW4DedupFusedTile)
    CHECK(t444 == 4u); // uniform 4bpw: fused route unchanged
    CHECK(tile(4u, 4u, 5u, 3u) == 4u); // mixed {4, 5, 6} layer: fused route unchanged (KBD dispatch)
    size_t rej_bad = 0u;
    struct C {
        uint32_t g, u, d;
        uint8_t  cbd;
    };
    for (const C& cc : {C{3u, 4u, 3u, 3u}, C{4u, 4u, 3u, 3u}, C{3u, 4u, 4u, 3u}, C{4u, 3u, 4u, 3u}, C{3u, 3u, 5u, 3u},
                        C{3u, 3u, 4u, 2u}}) {
        rej_bad += (tile(cc.g, cc.u, cc.d, cc.cbd) == 0u) ? 0u : 1u;
    }
    CHECK(rej_bad == 0u);
    pin(0);
    const uint32_t t334_unf = tile(3u, 3u, 4u, 3u);
    CHECK(t334_unf == t334); // DEDUP_FUSED does not change the (3, 3, 4) route
    CHECK(tile(3u, 3u, 3u, 3u) == 8u);
    std::printf("  ok   p27c dedup tile sel: (3,3,4) fused=1 -> %u (== fused=0 %u), (3,3,3) fused=1 -> %u, rejected combos -> 0 (bad=%zu)\n",
                t334, t334_unf, t333, rej_bad);
}
#endif // MAGNETO_ENABLE_HIP

inline void p27c_moe34_cpu_test() {
    std::printf("[P27-C] (3,3,4) mul24 routed MoE: loader / graph / kernel route predicates (CPU)...\n");
    Qwen4Config c;
    CHECK_OK(Qwen4Config::parse(exl3_cfg_json(), &c));
    p27c_loader_cpu(c);
    p27c_graph_pred_cpu();
#if defined(MAGNETO_ENABLE_HIP)
    p27c_kernel_pred_cpu();
#endif
}

#else // MAGNETO_P27C_MOE34_GPU_SECTION
// =====================================================================================================================================
// GPU section (test_qwen4_exl3_gpu.cpp, inside its anonymous namespace, after test_p25_w4_exl3_kb3.inc / test_p27b_exl3_pf.inc)
// =====================================================================================================================================
inline void p27c_reset_hooks() {
    p25w4_reset_hooks();
    exl3_w4a8_moe_set_noatomic_override_for_test(-1);
    exl3_w4a8_moe_set_combine_fused_override_for_test(-1);
    exl3_w4a8_moe_set_recon_p22_override_for_test(-1);
    exl3_w4a8_moe_set_recon_min_m_p22_override_for_test(-1);
    exl3_w4a8_moe_set_recon_min_tokens_p22_override_for_test(-1);
}

struct P27cHookGuard {
    ~P27cHookGuard() { p27c_reset_hooks(); }
};

struct P27cMoe {
    DeviceBuffer          d_tg, d_tu, d_td, d_gs, d_us, d_ds, d_gv, d_uv, d_dv;
    Exl3MoeGroupView      gv{}, uv{}, dv{};
    std::vector<int16_t>  tg, tu, td;
    std::vector<uint16_t> gsuh, usuh, dsuh, gsvh, usvh, dsvh;
    uint32_t              E = 0u, K = 0u, I = 0u, N = 0u, kbg = 0u, kbu = 0u, kbd = 0u;
};

// `p25w4_make_moe` with one k_bits per projection (`n_uniq` random trellis sets tiled over E; `suh` / `svh` per expert) and a separate
// down codebook (`cbd`; gate / up `mul24`).
inline void p27c_make_moe(Rng& r, P27cMoe& mo, uint32_t E, uint32_t n_uniq, uint32_t K, uint32_t I, uint32_t N, uint32_t kbg,
                          uint32_t kbu, uint32_t kbd, uint8_t cbd = kExl3CodebookMul24) {
    const size_t e_g = static_cast<size_t>(K / 16u) * (I / 16u) * (16u * kbg);
    const size_t e_u = static_cast<size_t>(K / 16u) * (I / 16u) * (16u * kbu);
    const size_t e_d = static_cast<size_t>(I / 16u) * (N / 16u) * (16u * kbd);
    mo.E = E; mo.K = K; mo.I = I; mo.N = N; mo.kbg = kbg; mo.kbu = kbu; mo.kbd = kbd;
    mo.tg.assign(E * e_g, 0);
    mo.tu.assign(E * e_u, 0);
    mo.td.assign(E * e_d, 0);
    mo.gsuh.assign(size_t(E) * K, 0u);
    mo.usuh.assign(size_t(E) * K, 0u);
    mo.dsuh.assign(size_t(E) * I, 0u);
    mo.gsvh.assign(size_t(E) * I, 0u);
    mo.usvh.assign(size_t(E) * I, 0u);
    mo.dsvh.assign(size_t(E) * N, 0u);
    std::vector<std::vector<int16_t>> ug(n_uniq), uu(n_uniq), ud(n_uniq);
    for (uint32_t q = 0u; q < n_uniq; ++q) {
        ug[q] = rand_trellis(r, K, I, kbg);
        uu[q] = rand_trellis(r, K, I, kbu);
        ud[q] = rand_trellis(r, I, N, kbd);
    }
    for (uint32_t e = 0u; e < E; ++e) {
        const uint32_t q = (e * 7u + 3u) % n_uniq;
        std::copy(ug[q].begin(), ug[q].end(), mo.tg.begin() + static_cast<ptrdiff_t>(e * e_g));
        std::copy(uu[q].begin(), uu[q].end(), mo.tu.begin() + static_cast<ptrdiff_t>(e * e_u));
        std::copy(ud[q].begin(), ud[q].end(), mo.td.begin() + static_cast<ptrdiff_t>(e * e_d));
        const auto s0 = rand_f16_signs(r, K), s1 = rand_f16_signs(r, K), s2 = rand_f16_signs(r, I);
        std::copy(s0.begin(), s0.end(), mo.gsuh.begin() + static_cast<ptrdiff_t>(size_t(e) * K));
        std::copy(s1.begin(), s1.end(), mo.usuh.begin() + static_cast<ptrdiff_t>(size_t(e) * K));
        std::copy(s2.begin(), s2.end(), mo.dsuh.begin() + static_cast<ptrdiff_t>(size_t(e) * I));
        const auto v0 = rand_f16_scales(r, I, 0.05, 0.18), v1 = rand_f16_scales(r, I, 0.05, 0.18);
        const auto v2 = rand_f16_scales(r, N, 0.05, 0.18);
        std::copy(v0.begin(), v0.end(), mo.gsvh.begin() + static_cast<ptrdiff_t>(size_t(e) * I));
        std::copy(v1.begin(), v1.end(), mo.usvh.begin() + static_cast<ptrdiff_t>(size_t(e) * I));
        std::copy(v2.begin(), v2.end(), mo.dsvh.begin() + static_cast<ptrdiff_t>(size_t(e) * N));
    }
    mo.d_tg = dup(mo.tg);
    mo.d_tu = dup(mo.tu);
    mo.d_td = dup(mo.td);
    mo.d_gs = dup(mo.gsuh);
    mo.d_us = dup(mo.usuh);
    mo.d_ds = dup(mo.dsuh);
    mo.d_gv = dup(mo.gsvh);
    mo.d_uv = dup(mo.usvh);
    mo.d_dv = dup(mo.dsvh);
    mo.gv   = Exl3MoeGroupView{mo.d_tg.dev_ptr(), mo.d_gs.dev_ptr(), mo.d_gv.dev_ptr(), E, K, I, kbg, kExl3CodebookMul24};
    mo.uv   = Exl3MoeGroupView{mo.d_tu.dev_ptr(), mo.d_us.dev_ptr(), mo.d_uv.dev_ptr(), E, K, I, kbu, kExl3CodebookMul24};
    mo.dv   = Exl3MoeGroupView{mo.d_td.dev_ptr(), mo.d_ds.dev_ptr(), mo.d_dv.dev_ptr(), E, I, N, kbd, cbd};
}

// FP64 routed-MoE reference on the token rows `rows` (exact `alpha * q_i8` weights of each projection at ITS width, `mul24` map).
inline std::vector<double> p27c_moe_ref(const P27cMoe& mo, const std::vector<uint16_t>& x, const std::vector<int32_t>& ids,
                                        const std::vector<float>& wts, const std::vector<uint32_t>& rows, uint32_t topk) {
    const uint32_t E = mo.E, K = mo.K, I = mo.I, N = mo.N;
    const size_t   e_g = static_cast<size_t>(K / 16u) * (I / 16u) * (16u * mo.kbg);
    const size_t   e_u = static_cast<size_t>(K / 16u) * (I / 16u) * (16u * mo.kbu);
    const size_t   e_d = static_cast<size_t>(I / 16u) * (N / 16u) * (16u * mo.kbd);
    std::vector<double> out(rows.size() * N, 0.0);
    for (uint32_t e = 0u; e < E; ++e) {
        bool used = false;
        for (uint32_t m : rows)
            for (uint32_t k = 0u; k < topk; ++k) used = used || (ids[size_t(m) * topk + k] == static_cast<int32_t>(e));
        if (!used) continue;
        const std::vector<int16_t> tg(mo.tg.begin() + static_cast<ptrdiff_t>(e * e_g), mo.tg.begin() + static_cast<ptrdiff_t>((e + 1u) * e_g));
        const std::vector<int16_t> tu(mo.tu.begin() + static_cast<ptrdiff_t>(e * e_u), mo.tu.begin() + static_cast<ptrdiff_t>((e + 1u) * e_u));
        const std::vector<int16_t> td(mo.td.begin() + static_cast<ptrdiff_t>(e * e_d), mo.td.begin() + static_cast<ptrdiff_t>((e + 1u) * e_d));
        std::vector<double>        wtg, wtu, wtd;
        decode_trellis_matrix_cpu(tg, K, I, mo.kbg, nullptr, &wtg, kExl3CodebookMul24);
        decode_trellis_matrix_cpu(tu, K, I, mo.kbu, nullptr, &wtu, kExl3CodebookMul24);
        decode_trellis_matrix_cpu(td, I, N, mo.kbd, nullptr, &wtd, kExl3CodebookMul24);
        const auto wg = compute_w_eff_cpu(wtg, &mo.gsuh[size_t(e) * K], &mo.gsvh[size_t(e) * I], K, I);
        const auto wu = compute_w_eff_cpu(wtu, &mo.usuh[size_t(e) * K], &mo.usvh[size_t(e) * I], K, I);
        const auto wd = compute_w_eff_cpu(wtd, &mo.dsuh[size_t(e) * I], &mo.dsvh[size_t(e) * N], I, N);
        std::vector<double> ag(I), au(I);
        for (size_t ri = 0u; ri < rows.size(); ++ri) {
            const uint32_t m = rows[ri];
            for (uint32_t k = 0u; k < topk; ++k) {
                const size_t p = static_cast<size_t>(m) * topk + k;
                if (ids[p] != static_cast<int32_t>(e)) continue;
                std::fill(ag.begin(), ag.end(), 0.0);
                std::fill(au.begin(), au.end(), 0.0);
                for (uint32_t h = 0u; h < K; ++h) {
                    const double  xv = static_cast<double>(b2f(x[static_cast<size_t>(m) * K + h]));
                    const double* gr = &wg[static_cast<size_t>(h) * I];
                    const double* ur = &wu[static_cast<size_t>(h) * I];
                    for (uint32_t i = 0u; i < I; ++i) {
                        ag[i] += xv * gr[i];
                        au[i] += xv * ur[i];
                    }
                }
                const double wt = static_cast<double>(wts[p]);
                double*      y  = &out[ri * N];
                for (uint32_t i = 0u; i < I; ++i) {
                    const double  mid = silu_d(ag[i]) * au[i] * wt;
                    const double* dr  = &wd[static_cast<size_t>(i) * N];
                    for (uint32_t n = 0u; n < N; ++n) y[n] += mid * dr[n];
                }
            }
        }
    }
    return out;
}

inline double p27c_rel_l2_bits(const std::vector<uint32_t>& got_f32, const std::vector<uint32_t>& ref_f32, size_t n) {
    double num = 0.0, den = 0.0;
    for (size_t i = 0u; i < n && i < got_f32.size() && i < ref_f32.size(); ++i) {
        const double g = static_cast<double>(bits_f32(got_f32[i]));
        const double r = static_cast<double>(bits_f32(ref_f32[i]));
        if (!std::isfinite(g)) return 1e9;
        num += (g - r) * (g - r);
        den += r * r;
    }
    return std::sqrt(num) / std::max(std::sqrt(den), 1e-30);
}

// (G1) - (G3), (G5) for one (3, 3, 4) shape.
inline void p27c_moe_routes(Rng& r, uint32_t I) {
    void* const        st = gpu.st->native_handle();
    constexpr uint32_t E = 16u, topk = 8u, K = 2048u, N = 2048u, kMmax = 1024u, kDec = 64u;
    P27cMoe            mo;
    p27c_make_moe(r, mo, E, 4u, K, I, N, 3u, 3u, 4u);
    const auto     x   = rand_bf16(r, static_cast<size_t>(kMmax) * K, 0.85);
    const auto     idv = p25w4_ids(kMmax, topk, E, 7u);
    const auto     wtv = p25w4_wts(idv.size(), topk, 7u);
    DeviceBuffer   d_x = dup(x), d_ids = dup(idv), d_wts = dup(wtv);
    const uint64_t ws_b = exl3_w4a8_moe_ws_bytes(kMmax, topk, E, K, I, N);
    // Separate workspaces like `Qwen4Graph`: the M = 1 reference, decode (persistent `int64` M <= 64) and prefill (M > 64).
    DeviceBuffer   ws_ref = dalloc(ws_b), ws_dec = dalloc(ws_b), ws_pf = dalloc(ws_b);
    const uint64_t y_b = uint64_t(kMmax) * N * 4u;
    DeviceBuffer   y_ref = dalloc(y_b), y_p = dalloc(y_b), y_q = dalloc(y_b);
    auto off = [](const DeviceBuffer& b, uint64_t bytes) -> const void* { return static_cast<const uint8_t*>(b.dev_ptr()) + bytes; };
    auto fwd = [&](DeviceBuffer& y, DeviceBuffer& ws, uint32_t M, bool f32, uint32_t row0) {
        launch_exl3_w4a8_moe_forward(st, off(d_x, uint64_t(row0) * K * 2u), off(d_ids, uint64_t(row0) * topk * 4u),
                                     off(d_wts, uint64_t(row0) * topk * 4u), mo.gv, mo.uv, mo.dv,
                                     static_cast<uint8_t*>(y.dev_ptr()) + uint64_t(row0) * N * (f32 ? 4u : 2u), ws.dev_ptr(), M, topk,
                                     f32, 4u);
    };
    size_t d_total = 0u, n_cases = 0u, nonfin = 0u, cnt_bad = 0u, d_graph = 0u;
    double worst64 = 0.0, worst_pf = 0.0;

    // ---- (G1) reference rows ----
    p27c_reset_hooks();
    for (uint32_t m = 0u; m < kMmax; ++m) fwd(y_ref, ws_ref, 1u, true, m);
    const auto ref_f = p25w4_bits(y_ref, static_cast<size_t>(kMmax) * N, true);
    for (uint32_t m = 0u; m < kDec; ++m) fwd(y_q, ws_ref, 1u, false, m);
    const auto ref_b = p25w4_bits(y_q, static_cast<size_t>(kDec) * N, false);
    nonfin += p25w4_nonfinite(ref_f);
    std::vector<uint32_t> rows;
    for (uint32_t m = 0u; m < 16u; ++m) rows.push_back(m);
    for (uint32_t m : {100u, 511u, 777u, 1023u}) rows.push_back(m);
    const auto ref64 = p27c_moe_ref(mo, x, idv, wtv, rows, topk);
    auto       fp64_rel = [&](const std::vector<uint32_t>& bits) {
        std::vector<float> g(rows.size() * N);
        for (size_t ri = 0u; ri < rows.size(); ++ri)
            for (uint32_t n = 0u; n < N; ++n) g[ri * N + n] = bits_f32(bits[size_t(rows[ri]) * N + n]);
        return rel_l2_f32(g, ref64);
    };
    {
        const double rl = fp64_rel(ref_f);
        CHECK(rl < 0.035);
        worst64 = std::max(worst64, rl);
    }

    // ---- (G2) decode / grouped routes, bitwise vs the M = 1 rows ----
    auto check = [&](const char* what, uint32_t M, bool f32) {
        CHECK_OK(gpu.st->memset_async(y_p.view(), 0xA5, y_b));
        fwd(y_p, ws_dec, M, f32, 0u);
        const auto   g  = p25w4_bits(y_p, static_cast<size_t>(M) * N, f32);
        const auto&  rr = f32 ? ref_f : ref_b;
        const size_t dd = p25w4_diff(g, std::vector<uint32_t>(rr.begin(), rr.begin() + static_cast<std::ptrdiff_t>(M) * N));
        if (dd != 0u) std::fprintf(stderr, "  FAIL p27c moe334 %s I=%u M=%u f32=%d diff=%zu\n", what, I, M, f32 ? 1 : 0, dd);
        if (f32) nonfin += p25w4_nonfinite(g);
        d_total += dd;
        ++n_cases;
    };
    const uint32_t dms[] = {2u, 4u, 8u, 16u};
    for (const int w2 : {0, 1, 2}) {
        for (const int nb4 : {0, 2}) {
            for (const int fin : {1, 0}) {
                p25w4_pin_decode(w2, nb4, fin);
                for (uint32_t M : dms) check("decode", M, true);
                if (fin == 1) check("decode-bf16", 16u, false);
            }
        }
    }
    p25w4_pin_decode(1, 1, 1);
    exl3_w4a8_set_preq_override_for_test(1);
    for (uint32_t M : dms) check("preq", M, true);
    // DEDUP_FUSED = 1: (3, 3, 4) must take the unfused chain (no `dedup_w13_w2<3, 3, 3>` decoding the 4-bit down), still bitwise.
    p27c_reset_hooks();
    exl3_w4a8_moe_set_i64_override_for_test(3);
    exl3_w4a8_moe_set_dedup_fused_override_for_test(1);
    {
        const uint64_t c0 = p25w4_cnt(Exl3W4A8P15Kernel::kDedupW13W2);
        for (uint32_t M : dms) check("dedup-fused-guard", M, true);
        const uint64_t dc = p25w4_cnt(Exl3W4A8P15Kernel::kDedupW13W2) - c0;
        if (dc != 0u) std::fprintf(stderr, "  FAIL p27c moe334 dedup_w13_w2 ran %llu times on (3,3,4)\n", static_cast<unsigned long long>(dc));
        cnt_bad += (dc == 0u) ? 0u : 1u;
        // the caller-side tile prediction agrees with the route actually taken (never the fused tile 4 with TILE4 = 0 at M = 8)
        exl3_w4a8_set_dedup_tile4_override_for_test(0);
        exl3_w4a8_set_preq_override_for_test(0);
        exl3_w4a8_set_moe_prepq_w16_override_for_test(0);
        const uint32_t t8 = exl3_w4a8_moe_dedup_tile_p22(8u, topk, mo.gv, mo.uv, mo.dv);
        cnt_bad += (t8 == 8u) ? 0u : 1u;
        // `dedup_precomputed` hand-off with that tile: bitwise and the bucketing skipped
        const uint64_t cp0 = p25w4_cnt(Exl3W4A8P15Kernel::kDedupPrecompP22);
        const uint32_t tt  = launch_exl3_w4a8_moe_dedup_tables_p22(st, d_ids.dev_ptr(), ws_dec.dev_ptr(), 8u, topk, mo.gv, mo.uv, mo.dv);
        CHECK_OK(gpu.st->memset_async(y_p.view(), 0xA5, y_b));
        launch_exl3_w4a8_moe_p22(st, d_x.dev_ptr(), d_ids.dev_ptr(), d_wts.dev_ptr(), mo.gv, mo.uv, mo.dv, y_p.dev_ptr(), ws_dec.dev_ptr(),
                                 8u, topk, true, 4u, nullptr, 0u, /*dedup_precomputed=*/true, nullptr, nullptr);
        const size_t dd = p25w4_diff(p25w4_bits(y_p, size_t(8u) * N, true),
                                     std::vector<uint32_t>(ref_f.begin(), ref_f.begin() + static_cast<std::ptrdiff_t>(8u) * N));
        d_total += dd;
        ++n_cases;
        cnt_bad += (tt == t8 && p25w4_cnt(Exl3W4A8P15Kernel::kDedupPrecompP22) - cp0 == 1u) ? 0u : 1u;
    }
    p27c_reset_hooks();
    exl3_w4a8_moe_set_i64_override_for_test(3);
    exl3_w4a8_moe_set_dedup_wmma_fused_override_for_test(1);
    for (uint32_t M : {8u, 16u}) check("dedup-wmma-fused", M, true);
    p27c_reset_hooks();
    exl3_w4a8_moe_set_dedup_override_for_test(0); // no dedup: SIMT M < 4, grouped WMMA (kBM 16) M >= 4
    for (uint32_t M : {2u, 4u, 8u, 16u}) check("nodedup", M, true);
    p27c_reset_hooks();
    for (uint32_t M : {17u, 64u}) {
        check("grouped", M, true);
        check("grouped-bf16", M, false);
    }
    exl3_w4a8_moe_set_bm128_override_for_test(33);
    check("grouped-bm128", 64u, true);
    p27c_reset_hooks();

    // ---- (G3) prefill M = 256 / 1024 (BF16 `ypair` fold: not bit-identical to the F32 rows by design) ----
    const uint64_t rs_b = exl3_w4a8_moe_recon_p22_scratch_bytes(K, I, N, 4u);
    DeviceBuffer   d_rs = dalloc(rs_b);
    for (const uint32_t M : {256u, 1024u}) {
        for (const int bm : {-1, 65}) {
            p27c_reset_hooks();
            exl3_w4a8_moe_set_bm128_override_for_test(bm);
            CHECK_OK(gpu.st->memset_async(y_p.view(), 0xA5, y_b));
            fwd(y_p, ws_pf, M, true, 0u);
            const auto g = p25w4_bits(y_p, static_cast<size_t>(M) * N, true);
            nonfin += p25w4_nonfinite(g);
            // tolerance of the existing NOATOMIC (BF16 `ypair` fold) vs F32 check: test_p15_w1.inc (G2) `rel_l2 < 1e-2`
            const double rl = p27c_rel_l2_bits(g, ref_f, size_t(M) * N);
            if (rl >= 1e-2) std::fprintf(stderr, "  FAIL p27c moe334 prefill I=%u M=%u bm=%d rel_l2 vs rows %.3e\n", I, M, bm, rl);
            CHECK(rl < 1e-2);
            worst_pf = std::max(worst_pf, rl);
            if (M == kMmax) {
                const double r64 = fp64_rel(g);
                CHECK(r64 < 0.035);
                worst64 = std::max(worst64, r64);
            }
            // P22 reconstruct-once (hot experts) == recon off, bitwise
            exl3_w4a8_moe_set_recon_p22_override_for_test(1);
            exl3_w4a8_moe_set_recon_min_m_p22_override_for_test(64);
            exl3_w4a8_moe_set_recon_min_tokens_p22_override_for_test(32);
            const uint64_t c0 = p25w4_cnt(Exl3W4A8P15Kernel::kMoeReconP22);
            CHECK_OK(gpu.st->memset_async(y_q.view(), 0xA5, y_b));
            launch_exl3_w4a8_moe_recon_p22(st, d_x.dev_ptr(), d_ids.dev_ptr(), d_wts.dev_ptr(), mo.gv, mo.uv, mo.dv, y_q.dev_ptr(),
                                           ws_pf.dev_ptr(), d_rs.dev_ptr(), rs_b, M, topk, true, 4u);
            const size_t dd = p25w4_diff(p25w4_bits(y_q, static_cast<size_t>(M) * N, true), g);
            if (dd != 0u) std::fprintf(stderr, "  FAIL p27c moe334 recon_p22 I=%u M=%u bm=%d diff=%zu\n", I, M, bm, dd);
            d_total += dd;
            cnt_bad += (p25w4_cnt(Exl3W4A8P15Kernel::kMoeReconP22) - c0 == 1u) ? 0u : 1u;
            ++n_cases;
        }
        // fused shared combine (F32 shared input): y = routed + sg * shared
        p27c_reset_hooks();
        exl3_w4a8_moe_set_combine_fused_override_for_test(1);
        const auto   shv = [&] {
            std::vector<float> v(size_t(M) * N);
            for (auto& f : v) f = static_cast<float>(r.gauss() * 0.05);
            return v;
        }();
        std::vector<float> sgv(M);
        for (auto& f : sgv) f = static_cast<float>(r.uni());
        DeviceBuffer d_sh = dup(shv), d_sg = dup(sgv);
        CHECK_OK(gpu.st->memset_async(y_p.view(), 0xA5, y_b));
        fwd(y_p, ws_pf, M, true, 0u);
        const auto routed = p25w4_bits(y_p, static_cast<size_t>(M) * N, true);
        CHECK_OK(gpu.st->memset_async(y_q.view(), 0xA5, y_b));
        const bool fused = launch_exl3_w4a8_moe_forward_fused(st, d_x.dev_ptr(), d_ids.dev_ptr(), d_wts.dev_ptr(), mo.gv, mo.uv, mo.dv,
                                                              d_sh.dev_ptr(), d_sg.dev_ptr(), false, y_q.dev_ptr(), true, nullptr,
                                                              ws_pf.dev_ptr(), M, topk, 4u);
        CHECK(fused);
        const auto yf  = p25w4_bits(y_q, static_cast<size_t>(M) * N, true);
        size_t     bad = 0u;
        for (uint32_t m = 0u; m < M; ++m) {
            for (uint32_t n = 0u; n < N; ++n) {
                const size_t i    = size_t(m) * N + n;
                const double want = double(bits_f32(routed[i])) + double(sgv[m]) * double(shv[i]);
                const double got  = double(bits_f32(yf[i]));
                bad += (std::fabs(got - want) <= 1e-5 * (1.0 + std::fabs(want))) ? 0u : 1u;
            }
        }
        if (bad != 0u) std::fprintf(stderr, "  FAIL p27c moe334 fused combine I=%u M=%u bad=%zu\n", I, M, bad);
        d_total += bad;
        ++n_cases;
    }
    p27c_reset_hooks();

    // ---- (G5) HipGraph capture + replay (decode M = 16 on the decode workspace, prefill M = 1024 on the prefill one) ----
    struct GCase {
        uint32_t      M;
        DeviceBuffer* ws;
        bool          decode;
    };
    for (const GCase& gc : {GCase{16u, &ws_dec, true}, GCase{kMmax, &ws_pf, false}}) {
        auto pin = [&]() {
            if (gc.decode) p25w4_pin_decode(1, 1, 1);
            else p27c_reset_hooks();
        };
        pin();
        std::unique_ptr<HipGraphExec> exec;
        CHECK_OK(gpu.st->begin_capture());
        fwd(y_q, *gc.ws, gc.M, true, 0u);
        CHECK_OK(gpu.st->end_capture(&exec));
        CHECK(exec != nullptr && exec->valid());
        if (exec == nullptr || !exec->valid()) continue;
        for (uint32_t rep = 1u; rep <= 3u; ++rep) {
            const auto nx   = rand_bf16(r, size_t(gc.M) * K, 0.85);
            const auto nids = p25w4_ids(gc.M, topk, E, 40u + rep);
            const auto nwts = p25w4_wts(nids.size(), topk, 60u + rep);
            upload_bytes(d_x.view(0, nx.size() * 2u), nx.data(), nx.size() * 2u);
            upload_bytes(d_ids.view(0, nids.size() * 4u), nids.data(), nids.size() * 4u);
            upload_bytes(d_wts.view(0, nwts.size() * 4u), nwts.data(), nwts.size() * 4u);
            CHECK_OK(gpu.st->memset_async(y_q.view(), 0xA5, y_b));
            CHECK_OK(gpu.st->launch_graph(*exec));
            const auto yg = p25w4_bits(y_q, size_t(gc.M) * N, true);
            nonfin += p25w4_nonfinite(yg);
            CHECK_OK(gpu.st->memset_async(y_p.view(), 0xA5, y_b));
            fwd(y_p, *gc.ws, gc.M, true, 0u);
            const size_t dd = p25w4_diff(yg, p25w4_bits(y_p, size_t(gc.M) * N, true));
            if (dd != 0u) std::fprintf(stderr, "  FAIL p27c moe334 graph I=%u M=%u replay %u diff=%zu\n", I, gc.M, rep, dd);
            d_graph += dd;
        }
        // restore the original rows (later shapes / callers never rely on them, but keep the buffers consistent)
        upload_bytes(d_x.view(0, x.size() * 2u), x.data(), x.size() * 2u);
        upload_bytes(d_ids.view(0, idv.size() * 4u), idv.data(), idv.size() * 4u);
        upload_bytes(d_wts.view(0, wtv.size() * 4u), wtv.data(), wtv.size() * 4u);
    }
    p27c_reset_hooks();

    CHECK(d_total == 0u);
    CHECK(nonfin == 0u);
    CHECK(cnt_bad == 0u);
    CHECK(d_graph == 0u);
    std::printf("  ok   p27c moe (3,3,4) I=%u: FP64 rel_l2<=%.5f, decode/grouped routes == M=1 rows diff=%zu (%zu cases), prefill "
                "rel_l2<=%.2e, counters bad=%zu, graph diff=%zu, nonfinite=%zu\n",
                I, worst64, d_total, n_cases, worst_pf, cnt_bad, d_graph, nonfin);
}

// (G4) shared-expert co-dispatch with the (3, 3, 4) routed body == the standalone `moe_p22` + `shared_mlp_acc` pair (bitwise).
inline void p27c_moe_shared(Rng& r, uint32_t I) {
    void* const        st = gpu.st->native_handle();
    constexpr uint32_t E = 16u, topk = 8u, K = 2048u, N = 2048u, Is = 512u, kMmax = 16u;
    const bool env_route_clean = p25w4_env_unset("MAGNETO_EXL3_W4A8_PREQ") && p25w4_env_unset("MAGNETO_EXL3_MOE_DEDUP_TILE4_MAX_M") &&
                                 p25w4_env_unset("MAGNETO_EXL3_W4A8_SK") && p25w4_env_unset("MAGNETO_EXL3_MOE_SIMT_SK");
    P27cMoe mo;
    p27c_make_moe(r, mo, E, 4u, K, I, N, 3u, 3u, 4u);
    DeviceBuffer   d_sg_t = dup(rand_trellis(r, K, Is, 4u)), d_su_t = dup(rand_trellis(r, K, Is, 4u)), d_sd_t = dup(rand_trellis(r, Is, N, 4u));
    DeviceBuffer   d_sg_s = dup(rand_f16_signs(r, K)), d_su_s = dup(rand_f16_signs(r, K)), d_sd_s = dup(rand_f16_signs(r, Is));
    DeviceBuffer   d_sg_v = dup(rand_f16_scales(r, Is, 0.05, 0.18)), d_su_v = dup(rand_f16_scales(r, Is, 0.05, 0.18));
    DeviceBuffer   d_sd_v = dup(rand_f16_scales(r, N, 0.05, 0.18));
    Exl3LinearView g{d_sg_t.dev_ptr(), d_sg_s.dev_ptr(), d_sg_v.dev_ptr(), K, Is, 4u, kExl3CodebookMul24};
    Exl3LinearView u{d_su_t.dev_ptr(), d_su_s.dev_ptr(), d_su_v.dev_ptr(), K, Is, 4u, kExl3CodebookMul24};
    Exl3LinearView d{d_sd_t.dev_ptr(), d_sd_s.dev_ptr(), d_sd_v.dev_ptr(), Is, N, 4u, kExl3CodebookMul24};
    const uint64_t moe_ws_b = exl3_w4a8_moe_ws_bytes(kMmax, topk, E, K, I, N);
    const uint64_t sh_ws_b  = exl3_w4a8_shared_mlp_ws_bytes(kMmax, K, Is, N);
    const uint64_t y_b = uint64_t(kMmax) * N * 4u, yb_b = uint64_t(kMmax) * N * 2u;
    DeviceBuffer   ws_m_ref = dalloc(moe_ws_b), ws_m_p = dalloc(moe_ws_b), ws_s_ref = dalloc(sh_ws_b), ws_s_p = dalloc(sh_ws_b);
    DeviceBuffer   y_ref = dalloc(y_b), y_p = dalloc(y_b), yb_ref = dalloc(yb_b), yb_p = dalloc(yb_b);
    DeviceBuffer   sg_ref = dalloc(256u), sg_p = dalloc(256u);
    DeviceBuffer   d_mid = dalloc(uint64_t(kMmax) * Is * 2u), d_dnv = dalloc(uint64_t(kMmax) * N * 4u);
    DeviceBuffer   d_x = dup(rand_bf16(r, size_t(kMmax) * K, 0.85)), d_gi = dup(rand_bf16(r, K, 0.05));
    const auto     idv = p25w4_ids(kMmax, topk, E, 3u);
    DeviceBuffer   d_ids = dup(idv), d_wts = dup(p25w4_wts(idv.size(), topk, 3u));
    auto pin = [&](int p22, int p23, int preq) {
        p25w4_pin_decode(1, 1, 1);
        exl3_w4a8_set_shared_fuse_dedup_p23_override_for_test(p23);
        exl3_w4a8_set_shared_fuse_p22_override_for_test(p22);
        exl3_w4a8_set_preq_override_for_test(preq);
        exl3_w4a8_set_atomic_sk_override_for_test(2);
        exl3_w4a8_set_shared_mlp_fused_override_for_test(1);
        exl3_w4a8_set_shared_acc_override_for_test(1);
        exl3_w4a8_set_shared_mlp_1pass_override_for_test(1);
        exl3_w4a8_set_shared_w13_override_for_test(0);
        exl3_w4a8_set_shared_2k_p20_override_for_test(0);
    };
    auto run = [&](bool ref, uint32_t M, bool tp1, bool* done) {
        DeviceBuffer& y   = ref ? y_ref : y_p;
        DeviceBuffer& yb  = ref ? yb_ref : yb_p;
        DeviceBuffer& sg  = ref ? sg_ref : sg_p;
        DeviceBuffer& wsm = ref ? ws_m_ref : ws_m_p;
        DeviceBuffer& wss = ref ? ws_s_ref : ws_s_p;
        CHECK_OK(gpu.st->memset_async(y.view(), 0xA5, y_b));
        CHECK_OK(gpu.st->memset_async(yb.view(), 0xA5, yb_b));
        CHECK_OK(gpu.st->memset_async(sg.view(), 0xA5, 256u));
        W4SharedFusedArgs a{};
        a.gate_w        = g;
        a.up_w          = u;
        a.down_w        = d;
        a.gate_inp_bf16 = d_gi.dev_ptr();
        a.sg_f32        = sg.dev_ptr();
        a.y_out_bf16    = tp1 ? yb.dev_ptr() : nullptr;
        a.ws            = wss.dev_ptr();
        a.ws_bytes      = sh_ws_b;
        launch_exl3_w4a8_moe_p22(st, d_x.dev_ptr(), d_ids.dev_ptr(), d_wts.dev_ptr(), mo.gv, mo.uv, mo.dv, y.dev_ptr(), wsm.dev_ptr(), M,
                                 topk, true, 4u, nullptr, 0u, false, &a, done);
        if (!*done) {
            launch_exl3_w4a8_shared_mlp_acc(st, d_x.dev_ptr(), a.gate_w, a.up_w, a.down_w, a.gate_inp_bf16, d_mid.dev_ptr(), sg.dev_ptr(),
                                            y.dev_ptr(), d_dnv.dev_ptr(), wss.dev_ptr(), M, 4u, true, a.y_out_bf16);
        }
        sync();
    };
    struct Arm {
        int      preq;
        uint32_t M;
    };
    size_t d_arm = 0u, co_miss = 0u, n_cases = 0u;
    for (const Arm& am : {Arm{0, 1u}, Arm{0, 2u}, Arm{0, 8u}, Arm{0, 16u}, Arm{1, 2u}}) {
        for (const bool tp1 : {true, false}) {
            pin(0, 0, am.preq);
            bool done_ref = false;
            run(true, am.M, tp1, &done_ref);
            pin(1, 1, am.preq);
            bool done = false;
            run(false, am.M, tp1, &done);
            size_t dd = p25w4_diff(p25w4_bits(y_p, size_t(am.M) * N, true), p25w4_bits(y_ref, size_t(am.M) * N, true));
            if (tp1) dd += p25w4_diff(p25w4_bits(yb_p, size_t(am.M) * N, false), p25w4_bits(yb_ref, size_t(am.M) * N, false));
            dd += p25w4_diff(dl<uint32_t>(sg_p.view(), am.M), dl<uint32_t>(sg_ref.view(), am.M));
            const bool miss = done_ref || (env_route_clean && !done);
            if (dd != 0u || miss) {
                std::fprintf(stderr, "  FAIL p27c moe334 shared co-dispatch I=%u M=%u preq=%d tp1=%d diff=%zu done=%d/%d\n", I, am.M,
                             am.preq, tp1 ? 1 : 0, dd, done ? 1 : 0, done_ref ? 1 : 0);
            }
            d_arm += dd;
            co_miss += miss ? 1u : 0u;
            ++n_cases;
        }
    }
    p27c_reset_hooks();
    CHECK(d_arm == 0u);
    CHECK(co_miss == 0u);
    std::printf("  ok   p27c moe (3,3,4) I=%u shared co-dispatch == standalone: diff=%zu co_miss=%zu cases=%zu\n", I, d_arm, co_miss, n_cases);
}

// (G6) (3, 3, 3) DEDUP_FUSED control + rejected combinations launch nothing.
inline void p27c_moe_control_reject(Rng& r) {
    void* const        st = gpu.st->native_handle();
    constexpr uint32_t E = 16u, topk = 8u, K = 2048u, N = 2048u, I = 256u, kM = 256u;
    const auto         x   = rand_bf16(r, size_t(kM) * K, 0.85);
    const auto         idv = p25w4_ids(kM, topk, E, 9u);
    DeviceBuffer       d_x = dup(x), d_ids = dup(idv), d_wts = dup(p25w4_wts(idv.size(), topk, 9u));
    const uint64_t     ws_b = exl3_w4a8_moe_ws_bytes(kM, topk, E, K, I, N), y_b = uint64_t(kM) * N * 4u;
    DeviceBuffer       ws = dalloc(ws_b), y = dalloc(y_b);
    size_t             bad = 0u;
    {
        P27cMoe mo;
        p27c_make_moe(r, mo, E, 4u, K, I, N, 3u, 3u, 3u);
        p27c_reset_hooks();
        exl3_w4a8_moe_set_i64_override_for_test(3);
        exl3_w4a8_moe_set_dedup_fused_override_for_test(1);
        const uint64_t c0 = p25w4_cnt(Exl3W4A8P15Kernel::kDedupW13W2);
        launch_exl3_w4a8_moe_forward(st, d_x.dev_ptr(), d_ids.dev_ptr(), d_wts.dev_ptr(), mo.gv, mo.uv, mo.dv, y.dev_ptr(), ws.dev_ptr(),
                                     8u, topk, true, 4u);
        sync();
        bad += (p25w4_cnt(Exl3W4A8P15Kernel::kDedupW13W2) - c0 == 1u) ? 0u : 1u;
        p27c_reset_hooks();
    }
    struct C {
        uint32_t g, u, d;
        uint8_t  cbd;
    };
    size_t touched = 0u, tile_bad = 0u;
    for (const C& cc : {C{3u, 4u, 3u, 3u}, C{4u, 4u, 3u, 3u}, C{3u, 4u, 4u, 3u}, C{3u, 3u, 4u, 2u}}) {
        P27cMoe mo;
        p27c_make_moe(r, mo, E, 2u, K, I, N, cc.g, cc.u, cc.d, cc.cbd);
        tile_bad += (exl3_w4a8_moe_dedup_tile_p22(8u, topk, mo.gv, mo.uv, mo.dv) == 0u) ? 0u : 1u;
        for (const uint32_t M : {1u, 8u, 64u, 256u}) {
            CHECK_OK(gpu.st->memset_async(y.view(), 0xA5, y_b));
            launch_exl3_w4a8_moe_forward(st, d_x.dev_ptr(), d_ids.dev_ptr(), d_wts.dev_ptr(), mo.gv, mo.uv, mo.dv, y.dev_ptr(),
                                         ws.dev_ptr(), M, topk, true, 4u);
            const auto g = dl<uint32_t>(y.view(), size_t(M) * N);
            for (uint32_t v : g) touched += (v == 0xA5A5A5A5u) ? 0u : 1u;
        }
    }
    CHECK(bad == 0u);
    CHECK(touched == 0u);
    CHECK(tile_bad == 0u);
    std::printf("  ok   p27c (3,3,3) DEDUP_FUSED control bad=%zu; rejected (3,4,3)/(4,4,3)/(3,4,4)/mul1-down (3,3,4): touched=%zu "
                "tile_bad=%zu\n",
                bad, touched, tile_bad);
}

inline void p27c_moe34_gpu_test() {
    std::printf("[P27-C] (3,3,4) mul24 routed MoE: SIMT / dedup / co-dispatch / grouped / BM128 / recon / fused-combine / HipGraph...\n");
    P27cHookGuard guard;
    Rng           r(2703u);
    for (const uint32_t I : {512u, 256u}) { // TP = 1, TP = 2 shard
        p27c_moe_routes(r, I);
        p27c_moe_shared(r, I);
    }
    p27c_moe_control_reject(r);
}

#endif // MAGNETO_P27C_MOE34_GPU_SECTION
