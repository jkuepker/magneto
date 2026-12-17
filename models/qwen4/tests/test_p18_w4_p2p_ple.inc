// models/qwen4/tests/test_p18_w4_p2p_ple.inc -- [p18-w4] PLE host SIMD dequant + cross-layer emit (CPU) and the P2P AllReduce 1wg shard /
// chunked-vec8 loopback GPU test.
//
// NOT a standalone TU and it #includes nothing. TWO consumers, selected by `MAGNETO_P18_W4_GPU_TESTS` (so `ctest -L cpu` has ZERO HIP
// dependencies and core/ never includes models/):
//
// (1) CPU -- `test_qwen4_cpu.cpp` (macro NOT defined). Uses only what that file provides at file scope BEFORE
//     `test_ple_w11_int8sym32_ragged`: CHECK, CHECK_OK, `using namespace magneto::qwen4`, cfg_json, as_i64, ref_f16_to_f32,
//     ref_bf16_rne, <array>, <cstring>, <memory>, <vector>. Wire it up:
//         #include "test_p18_w4_p2p_ple.inc"       // file scope, right after `test_ple_w11_int8sym32_ragged`
//         ...
//         test_p18_w4_ple_simd_dequant();          // in main(), after test_ple_w11_int8sym32_ragged();
//         test_p18_w4_ple_emit_layers();
//
// (2) GPU -- `models/qwen4/tests/test_qwen4_kernels_gpu.cpp` (label `gpu`): a SELF-CONTAINED loopback test `test_p18_w4_p2p_gpu()` (like
//     test_p14_w4.inc / test_p17_w1_hc_p2p.inc). Wire it up in that .cpp (not owned by this wave), INSIDE its anonymous namespace, AFTER the
//     harness helpers (gpu, dalloc, dup, dl, upload_bytes, f2b, b2f, Rng, rand_bf16, sync, CHECK, CHECK_OK) and `#include
//     "p2p_allreduce.hpp"` (already included for test_p14_w4.inc) -- e.g. right after `#include "test_p17_w1_hc_p2p.inc"`:
//         #define MAGNETO_P18_W4_GPU_TESTS 1
//         #include "test_p18_w4_p2p_ple.inc"
//         #undef MAGNETO_P18_W4_GPU_TESTS
//     and in main(), next to the other P2P calls (after p17w1_hc_p2p_test()):  test_p18_w4_p2p_gpu();
//     No edit of core/kernels/tests/test_p2p_allreduce_gpu.cpp / test_p15_w4.inc is needed: the legacy `blocks_per_token` is unchanged and
//     the shard kernel lives on its own sub-channel (no lockstep side effects on legacy 1wg tests).
//
// CPU asserts:
//   SIMD.  `ple_dequant_int8row_bf16` / `ple_dequant_int8sym32_bf16` with MAGNETO_Q4_PLE_SIMD_P18 ON are BIT-IDENTICAL to the
//          scalar reference (`*_scalar`) for ALL 65,536 FP16 scale patterns (zero, +-denormal, max, inf, every NaN payload) x
//          ALL 256 byte values (int8row: biased u8; sym32: two's-complement int8), ragged lengths included, and the SIMD-off
//          knob routes to the scalar loop. The int8row result also matches the independent reference of test_qwen4_cpu.cpp on
//          every finite scale.
//   XL.    `PleHostTables::emit_layers_p18` (ON and OFF) == the legacy per-table `compute_ngram_indices` + `emit_rows` loop
//          (scalar dequant) byte for byte over mixed Int8Row / Int8SymGroup32 tables (more than kPleXlTables), ragged row counts
//          around kPleXlRows, `dup_of` rows; padding between tables untouched; argument errors enqueue / write nothing.

#ifndef MAGNETO_P18_W4_GPU_TESTS  // ---- CPU tests (test_qwen4_cpu) ----

[[maybe_unused]] static void test_p18_w4_ple_simd_dequant() {
    std::printf("[p18-w4] PLE host SIMD dequant == scalar reference (all FP16 scales x all byte values)\n");
    ple_set_simd_p18_override_for_test(1);

    // ---- int8row: every scale x every biased byte in one 256-element row ----
    std::array<uint8_t, 256> u8{};
    for (uint32_t i = 0; i < 256; ++i) u8[i] = uint8_t(i);
    std::array<uint16_t, 256> got{}, want{};
    bool                      row_ok = true, ref_ok = true;
    for (uint32_t sc = 0; sc < 65536u; ++sc) {
        ple_dequant_int8row_bf16(u8.data(), uint16_t(sc), 256, got.data());
        ple_dequant_int8row_bf16_scalar(u8.data(), uint16_t(sc), 256, want.data());
        row_ok = row_ok && std::memcmp(got.data(), want.data(), sizeof(got)) == 0;
        const bool finite = ((sc >> 10) & 31u) != 31u;  // independent reference (no NaN handling) on finite scales
        if (finite) {
            const float rs = ref_f16_to_f32(uint16_t(sc));
            for (uint32_t i = 0; i < 256; ++i) ref_ok = ref_ok && got[i] == ref_bf16_rne(rs * float(int(i) - 128));
        }
    }
    CHECK(row_ok);
    CHECK(ref_ok);

    // ---- int8row ragged lengths (vector body + tail), offset (unaligned) source / destination ----
    {
        const uint16_t pats[] = {0x0000, 0x8000, 0x0001, 0x03FF, 0x0400, 0x3C00, 0xBC00, 0x7BFF, 0xFBFF, 0x7C00, 0xFC00, 0x7E00, 0x7C01, 0xFE00, 0x3555};
        std::vector<uint8_t>  src(300);
        for (size_t i = 0; i < src.size(); ++i) src[i] = uint8_t((i * 37 + 11) & 255u);
        bool ok = true;
        for (const uint16_t sc : pats) {
            for (const uint32_t d : {0u, 1u, 3u, 7u, 8u, 9u, 15u, 16u, 17u, 31u, 33u, 64u, 100u, 127u, 128u, 129u, 255u}) {
                for (const uint32_t off : {0u, 1u, 3u}) {
                    std::vector<uint16_t> a(d + 8, 0xDEAD), b(d + 8, 0xDEAD);
                    ple_dequant_int8row_bf16(src.data() + off, sc, d, a.data() + 1);
                    ple_dequant_int8row_bf16_scalar(src.data() + off, sc, d, b.data() + 1);
                    ok = ok && a == b;  // also proves nothing is written outside [1, d + 1)
                }
            }
        }
        CHECK(ok);
    }

    // ---- sym32: 8 groups of 32 per call, every scale x every int8 value ----
    {
        std::array<int8_t, 256> q{};
        for (uint32_t i = 0; i < 256; ++i) q[i] = int8_t(int(i) - 128);
        std::array<uint16_t, 8> sc8{};
        std::array<uint16_t, 256> g{}, w{};
        bool ok = true;
        for (uint32_t base = 0; base < 65536u; base += 8u) {
            for (uint32_t k = 0; k < 8; ++k) sc8[k] = uint16_t(base + k);
            ple_dequant_int8sym32_bf16(q.data(), sc8.data(), 256, g.data());
            ple_dequant_int8sym32_bf16_scalar(q.data(), sc8.data(), 256, w.data());
            ok = ok && std::memcmp(g.data(), w.data(), sizeof(g)) == 0;
            // the same scales over rotated q so every (scale, q) pair is covered
            for (uint32_t rot : {64u, 128u, 192u}) {
                std::array<int8_t, 256> qr{};
                for (uint32_t i = 0; i < 256; ++i) qr[i] = q[(i + rot) & 255u];
                ple_dequant_int8sym32_bf16(qr.data(), sc8.data(), 256, g.data());
                ple_dequant_int8sym32_bf16_scalar(qr.data(), sc8.data(), 256, w.data());
                ok = ok && std::memcmp(g.data(), w.data(), sizeof(g)) == 0;
            }
        }
        CHECK(ok);
        // d = 32 / 96 / 128 (one / three / four groups)
        for (const uint32_t d : {32u, 96u, 128u}) {
            std::array<uint16_t, 128> a{}, b{};
            const uint16_t scs[4] = {0x3C00, 0x7E00, 0x0001, 0xFBFF};
            ple_dequant_int8sym32_bf16(q.data(), scs, d, a.data());
            ple_dequant_int8sym32_bf16_scalar(q.data(), scs, d, b.data());
            CHECK(a == b);
        }
    }

    // ---- knob OFF: still the exact same values ----
    ple_set_simd_p18_override_for_test(0);
    CHECK(!ple_simd_p18_enabled());
    {
        std::array<uint16_t, 256> a{}, b{};
        ple_dequant_int8row_bf16(u8.data(), 0x3555, 256, a.data());
        ple_dequant_int8row_bf16_scalar(u8.data(), 0x3555, 256, b.data());
        CHECK(a == b);
    }
    ple_set_simd_p18_override_for_test(-1);
}

[[maybe_unused]] static void test_p18_w4_ple_emit_layers() {
    std::printf("[p18-w4] PleHostTables::emit_layers_p18 == per-table emit_rows loop (ON / OFF, dup rows, > 8 tables)\n");
    Qwen4Config cfg;
    CHECK_OK(Qwen4Config::parse(cfg_json(2, 1, 256), &cfg));
    const uint32_t nh = cfg.ple_num_heads(), rd = cfg.ple_row_dim();
    CHECK(nh == 2 && rd == 128);
    if (nh != 2 || rd != 128) return;
    const uint32_t rows = 97, ng = rd / 32;
    const int64_t  M[3] = {as_i64(0x9E3779B97F4A7C15ULL), as_i64(0xC2B2AE3D27D4EB4FULL), as_i64(0x165667B19E3779F9ULL)};
    const uint16_t pat[] = {0x3C00, 0xB800, 0x7BFF, 0x0001, 0x03FF, 0x8000, 0x3555, 0xFBFF, 0x0400, 0x2E66, 0x7E00, 0x7C00};

    constexpr uint32_t                          kTabs = 11;  // > kPleXlTables (8): two table groups
    std::vector<std::unique_ptr<PleHostTables>> owned;
    std::vector<const PleHostTables*>           tabs;
    for (uint32_t k = 0; k < kTabs; ++k) {
        std::unique_ptr<PleHostTables> t;
        if (k % 2 == 0) {
            std::vector<uint8_t>  u(size_t(rows) * rd);
            std::vector<uint16_t> sc(rows);
            for (size_t i = 0; i < u.size(); ++i) u[i] = uint8_t((i * 131 + 7 + k * 17) % 256);
            for (size_t i = 0; i < sc.size(); ++i) sc[i] = pat[(i * 7 + 3 + k) % (sizeof(pat) / sizeof(pat[0]))];
            CHECK_OK(PleHostTables::from_int8row_host(cfg, M, {0, 48}, {48, 49}, rd, u, sc, &t));
        } else {
            std::vector<int8_t>   q(size_t(rows) * rd);
            std::vector<uint16_t> sc(size_t(rows) * ng);
            for (size_t i = 0; i < q.size(); ++i) q[i] = static_cast<int8_t>(int((i * 131 + 7 + k * 29) % 256) - 128);
            for (size_t i = 0; i < sc.size(); ++i) sc[i] = pat[(i * 5 + 1 + k) % (sizeof(pat) / sizeof(pat[0]))];
            CHECK_OK(PleHostTables::from_int8sym32_host(cfg, M, {0, 48}, {48, 49}, rd, q, sc, &t));
        }
        if (!t) return;
        tabs.push_back(t.get());
        owned.push_back(std::move(t));
    }
    const uint64_t bpt = tabs[0]->bytes_per_token();
    CHECK(bpt == uint64_t(nh) * rd * 2u);
    const int32_t eos = cfg.ple_eos();

    for (const uint32_t n : {1u, 2u, 5u, 15u, 16u, 17u, 40u}) {
        for (const uint32_t nt : {1u, 7u, 8u, 9u, kTabs}) {
            for (const bool with_dup : {false, true}) {
                std::vector<PleRowRef>  rr(n);
                std::vector<uint32_t>   dup(n);
                PleContext              c = PleContext::initial(eos);
                for (uint32_t i = 0; i < n; ++i) {
                    const int32_t tok = (i % 13 == 12) ? eos : int32_t((i * 2654435761u) % 200000u);
                    rr[i]             = PleRowRef{tok, c};
                    c                 = c.advanced(tok, eos);
                    dup[i]            = i;
                }
                if (with_dup) {  // rows 3, 4, 20 (when present) repeat an earlier identical row
                    for (const uint32_t i : {3u, 4u, 20u, 33u}) {
                        if (i < n) { rr[i] = rr[i / 2]; dup[i] = i / 2; }
                    }
                }
                const uint64_t t_stride = ((uint64_t(n) * bpt + 255u) / 256u) * 256u + 256u;  // padded: tests the gap stays untouched
                const uint64_t total    = uint64_t(nt - 1) * t_stride + uint64_t(n) * bpt;
                // Reference: scalar dequant, the legacy per-table loop (compute -> emit), dup rows memcpy'd.
                ple_set_simd_p18_override_for_test(0);
                std::vector<uint8_t> want(total + 64, 0xAB);
                for (uint32_t k = 0; k < nt; ++k) {
                    for (uint32_t r = 0; r < n; ++r) {
                        uint8_t* p = want.data() + uint64_t(k) * t_stride + uint64_t(r) * bpt;
                        if (with_dup && dup[r] != r) {
                            std::memcpy(p, want.data() + uint64_t(k) * t_stride + uint64_t(dup[r]) * bpt, bpt);
                        } else {
                            std::array<int64_t, kPleMaxHeads> idx{};
                            tabs[k]->compute_ngram_indices(rr[r].ctx, rr[r].tok, idx.data());
                            tabs[k]->emit_rows(idx.data(), p);
                        }
                    }
                }
                for (const int xl : {1, 0}) {
                    for (const int simd : {1, 0}) {
                        ple_set_xlayer_p18_override_for_test(xl);
                        ple_set_simd_p18_override_for_test(simd);
                        std::vector<uint8_t> got(total + 64, 0xAB);
                        CHECK_OK(PleHostTables::emit_layers_p18(std::span<const PleHostTables* const>(tabs.data(), nt),
                                                                std::span<const PleRowRef>(rr.data(), n),
                                                                with_dup ? dup.data() : nullptr, got.data(), t_stride, got.size()));
                        CHECK(got == want);  // payload AND the 0xAB padding / guard bytes
                    }
                }
            }
        }
    }

    // ---- argument validation: nothing is written ----
    {
        ple_set_xlayer_p18_override_for_test(1);
        ple_set_simd_p18_override_for_test(1);
        std::vector<PleRowRef> rr(4, PleRowRef{5, PleContext::initial(eos)});
        std::vector<uint8_t>   buf(2 * 4 * bpt + 256, 0x5A), snap = buf;
        const std::span<const PleHostTables* const> ts(tabs.data(), 2);
        const std::span<const PleRowRef>            rs(rr.data(), 4);
        CHECK(!PleHostTables::emit_layers_p18(ts, rs, nullptr, buf.data(), 4 * bpt, 4 * bpt).ok());      // dst too small for 2 tables
        CHECK(!PleHostTables::emit_layers_p18(ts, rs, nullptr, buf.data(), 3 * bpt, buf.size()).ok());   // t_stride < rows * bpt
        const uint32_t bad_dup[4] = {0, 2, 2, 3};                                                         // dup_of[1] = 2 > 1
        CHECK(!PleHostTables::emit_layers_p18(ts, rs, bad_dup, buf.data(), 4 * bpt, buf.size()).ok());
        CHECK(!PleHostTables::emit_layers_p18(ts, rs, nullptr, nullptr, 4 * bpt, buf.size()).ok());
        CHECK(buf == snap);
        CHECK_OK(PleHostTables::emit_layers_p18(std::span<const PleHostTables* const>(), rs, nullptr, buf.data(), 0, 0));  // no tables: no-op
        CHECK_OK(PleHostTables::emit_layers_p18(ts, std::span<const PleRowRef>(), nullptr, buf.data(), 0, 0));              // no rows: no-op
    }
    ple_set_xlayer_p18_override_for_test(-1);
    ple_set_simd_p18_override_for_test(-1);
}

#else  // MAGNETO_P18_W4_GPU_TESTS ---- self-contained loopback GPU test (test_qwen4_kernels_gpu.cpp) ----
//
// Needs from the including TU (all already provided by `test_qwen4_kernels_gpu.cpp`, INSIDE its anonymous namespace): `gpu`
// (dev / st), dalloc, dup, dl, upload_bytes, f2b, b2f, Rng, rand_bf16, sync, CHECK, CHECK_OK, and `#include "p2p_allreduce.hpp"` +
// <memory> / <vector> / <string> / <cstring>. Loopback: the peer of the state is the state itself, so the AllReduce is y = x + x (wire_bf16:
// bf16(x) + bf16(x)); every launch is ONE single-device kernel on `gpu.st`.
//
// SHARD (MAGNETO_Q4_P2P_1WG_SHARD_P18): on a decode-sized single-block state AND a prefill-sized 8-block state, the 14-call sequence
//   {mode 2 shard T = 4, mode 1 T = 8, mode 4 T = 8, mode 2 shard T = 1, mode 2 shard-OFF T = 3, mode 2 shard T = 16, mode 1 T = 1,
//    mode 2 shard-OFF T = 7, mode 2 shard T = 9, mode 4 T = 4, mode 2 shard T = 5, mode 2 shard T = 2, mode 4 T = 16 (-> 1 WG / token),
//    mode 2 shard-OFF T = 16} is enqueued back-to-back on ONE live state per (wire, round) combo, with NO p2p_allreduce_reset anywhere
//   between the combos / modes. Every call's h is bit-identical to the host reference, and h + hn to the multi-block fused kernel
//   (mode 0). The shard sub-channel's seq words satisfy seq_shard[2 t] == seq_shard[2 t + 1] == #shard calls with T > t, and the legacy
//   seq1wg words equal exactly the legacy 1wg calls' index counts (shard calls never touch them). HipGraph: a shard call (T = 4)
//   captured once and replayed 4x with new x / h on the device, with eager legacy 1wg + shard calls interleaved between replays: each
//   replay == the eager multi-block reference. Knobs: effective_blocks_per_token vs the UNCHANGED blocks_per_token table.
// CHUNK (MAGNETO_Q4_P2P_VEC8_CHUNK_P18): on the 8-block state, eager F32-wire launch_p2p_allreduce_hc_write at T = 17 (below the
//   threshold: never chunked), 64, 77, 192, 300 with a generic AllReduce in between: phase A (knob ON, fresh reset), phase B (OFF, fresh
//   reset), phase C (knob alternating ON / OFF per call on the same live state). h is bit-identical to the host reference in every
//   phase; in A the last chunk flag of block 0 (flags bank 2, word kP2PChunks - 1) == seq[0] == #main-channel calls (the chunked
//   kernel ran, epochs in lockstep with the generic call), in B it is 0.

[[maybe_unused]] void test_p18_w4_p2p_gpu() {
    namespace kp = k_p2p;
    std::printf("[p18-w4] P2P 1wg shard (disjoint sub-channel, live mode interleave, graph replay) + chunked F32 vec8 (loopback)\n");
    constexpr uint32_t H = kp::kP2PNormHidden, HC = kp::kP2PNormHc;
    struct Guard {
        ~Guard() {
            kp::p2p_set_1wg_override_for_test(-1);
            kp::p2p_set_1wg_shard_override_for_test(-1);
            kp::p2p_set_vec8_chunk_override_for_test(-1);
        }
    } guard;

    static_assert(kp::kP2P1wgShardSlotBytes == 128u * 1024u, "shard slot: 16 tokens x 8 KiB");
    static_assert(kp::kP2P1wgRecvBytes == 768u * 1024u, "1wg recv = 2 x 256 KiB legacy + 2 x 128 KiB shard");
    static_assert(kp::kP2PCtrlBytes == kp::kP2PCtrlSeq1wgShardOffset + kp::kP2PSlotAlign, "shard seq line is the last ctrl line");

    // ---- states ----
    kp::P2PAllReduceState sB, sA;  // sB: decode-sized, ONE 512-thread block; sA: prefill-sized, 8 x 256 threads
    const auto make = [&](uint64_t max_bytes, uint32_t nb, kp::P2PAllReduceState* st) {
        CHECK_OK(kp::p2p_allreduce_create(*gpu.dev, 0, max_bytes, nb, st));
        st->spin_limit = 4000000u;
        CHECK_OK(kp::p2p_allreduce_connect_loopback(*st));
        CHECK_OK(kp::p2p_allreduce_reset(*gpu.st, *st, *gpu.st, *st));
        CHECK(st->recv.size() >= 2u * st->slot_bytes + kp::kP2P1wgRecvBytes);
        CHECK(st->flags.size() >= kp::kP2PFlagsBytes && st->ctrl.size() >= kp::kP2PCtrlBytes);
    };
    make(uint64_t(32) * H * 4u + 256u, 1u, &sB);
    make(uint64_t(512) * H * 4u + 256u, 8u, &sA);
    const auto err_clean = [&](kp::P2PAllReduceState& st, const std::string& tag) {
        uint32_t e = 0xFFFFFFFFu;
        CHECK_OK(kp::p2p_allreduce_read_error(*gpu.st, st, &e));
        if (e != 0u) std::fprintf(stderr, "p2p error word %u after %s\n", e, tag.c_str());
        CHECK(e == 0u);
    };

    // ---- host references (loopback: y = x + x) ----
    const auto hc_upd = [](uint16_t hb, float w, float y) -> uint16_t {
        const float  pf  = static_cast<float>(static_cast<double>(w) * static_cast<double>(y));
        const double sum = static_cast<double>(b2f(hb)) + static_cast<double>(pf);
        return f2b(static_cast<float>(sum));
    };
    const auto host_h = [&](const std::vector<float>& x, const std::vector<uint16_t>& h0, const std::vector<float>& inj, uint32_t T,
                            bool rnd, bool wire) {
        std::vector<uint16_t> out = h0;
        for (size_t t = 0; t < T; ++t) {
            for (size_t c = 0; c < H; ++c) {
                const float xv = wire ? b2f(f2b(x[t * H + c])) : x[t * H + c];
                float       y  = xv + xv;
                if (rnd) y = b2f(f2b(y));
                for (size_t s = 0; s < HC; ++s) {
                    uint16_t& hb = out[(t * HC + s) * H + c];
                    hb           = hc_upd(hb, inj[t * HC + s], y);
                }
            }
        }
        return out;
    };

    Rng        r(18004);
    const auto norm_w = rand_bf16(r, size_t(HC) * H, 0.3);
    auto       dnw    = dup(norm_w);

    // One fused hc_write + RMSNorm launch; `mode` = p2p_set_1wg_override_for_test (0 = multi-block), `shard` = shard override.
    const auto fused = [&](kp::P2PAllReduceState& st, int mode, int shard, uint32_t T, bool rnd, bool wire, const DeviceBuffer& dx,
                           const DeviceBuffer& dh, const DeviceBuffer& dinj, const DeviceBuffer& dhn) {
        kp::p2p_set_1wg_override_for_test(mode);
        kp::p2p_set_1wg_shard_override_for_test(shard);
        kp::P2PHcWriteNormArgs a;
        a.input      = dx.view();
        a.h          = dh.view();
        a.inj        = dinj.view();
        a.norm_w     = dnw.view();
        a.hn         = dhn.view();
        a.num_tokens = T;
        a.eps        = 1e-6f;
        a.round_bf16 = rnd;
        a.wire_bf16  = wire;
        return kp::launch_p2p_allreduce_hc_write_norm(*gpu.st, st, a);
    };

    // ------------------------------------------------------------------------------------------------------------
    // knobs: effective_blocks_per_token follows the dispatch, blocks_per_token is the UNCHANGED legacy table
    // ------------------------------------------------------------------------------------------------------------
    {
        kp::p2p_set_1wg_override_for_test(2);
        kp::p2p_set_1wg_shard_override_for_test(1);
        bool ok = kp::p2p_1wg_shard_p18();
        for (uint32_t T = 0; T <= 17; ++T) {
            const uint32_t legacy = (T == 0u || T > 16u) ? 0u : (T <= kp::kP2P1wg2MaxTokens ? 2u : 1u);
            const uint32_t eff    = (T == 0u || T > 16u) ? 0u : 2u;
            ok = ok && kp::p2p_hc_write_norm_1wg_blocks_per_token(T) == legacy &&
                 kp::p2p_hc_write_norm_1wg_effective_blocks_per_token(T) == eff &&
                 kp::p2p_hc_write_norm_uses_1wg(T) == (eff != 0u);
        }
        kp::p2p_set_1wg_shard_override_for_test(0);
        ok = ok && !kp::p2p_1wg_shard_p18();
        for (uint32_t T = 0; T <= 17; ++T) {
            ok = ok && kp::p2p_hc_write_norm_1wg_effective_blocks_per_token(T) == kp::p2p_hc_write_norm_1wg_blocks_per_token(T);
        }
        kp::p2p_set_1wg_shard_override_for_test(1);
        for (const int mode : {1, 4, 0}) {  // the shard kernel is mode 2 only
            kp::p2p_set_1wg_override_for_test(mode);
            for (uint32_t T = 0; T <= 17; ++T) {
                ok = ok && kp::p2p_hc_write_norm_1wg_effective_blocks_per_token(T) == kp::p2p_hc_write_norm_1wg_blocks_per_token(T);
            }
        }
        CHECK(ok);
        kp::p2p_set_1wg_override_for_test(-1);
        kp::p2p_set_1wg_shard_override_for_test(-1);
    }

    // ------------------------------------------------------------------------------------------------------------
    // SHARD: live mode 1 / 2 (shard on / off) / 4 interleaving, no reset
    // ------------------------------------------------------------------------------------------------------------
    struct Call {
        int      mode;   // p2p_set_1wg_override_for_test value
        int      shard;  // p2p_set_1wg_shard_override_for_test value (only meaningful for mode 2)
        uint32_t T;
    };
    const std::vector<Call> seq = {{2, 1, 4}, {1, 1, 8}, {4, 1, 8}, {2, 1, 1}, {2, 0, 3},  {2, 1, 16}, {1, 1, 1},
                                   {2, 0, 7}, {2, 1, 9}, {4, 1, 4}, {2, 1, 5}, {2, 1, 2},  {4, 1, 16},  {2, 0, 16}};
    struct NamedState {
        const char*            name;
        kp::P2PAllReduceState* st;
    };
    for (const NamedState& ns : {NamedState{"nb=1", &sB}, NamedState{"nb=8", &sA}}) {
        std::vector<uint64_t> leg(kp::kP2P1wgMaxIndices, 0), shd(kp::kP2P1wgMaxIndices, 0);  // expected seq words (no reset: cumulative)
        for (const bool wire : {false, true}) {
            for (const bool rnd : {false, true}) {
                struct Run {
                    std::vector<float>    x, inj;
                    std::vector<uint16_t> h0;
                    DeviceBuffer          dx, dinj, dh, dhn, rh, rhn;
                };
                std::vector<Run> runs(seq.size());
                for (size_t i = 0; i < seq.size(); ++i) {
                    const uint32_t T = seq[i].T;
                    Run&           q = runs[i];
                    q.x.resize(size_t(T) * H);
                    for (auto& v : q.x) v = static_cast<float>(r.gauss() * 1.5);
                    q.x[0] = -0.0f;
                    q.h0   = rand_bf16(r, size_t(T) * HC * H, 1.0);
                    q.inj.resize(size_t(T) * HC);
                    for (auto& v : q.inj) v = static_cast<float>(0.1 + 1.8 * r.uni());
                    q.dx   = dup(q.x);
                    q.dinj = dup(q.inj);
                    q.dh   = dup(q.h0);
                    q.rh   = dup(q.h0);
                    q.dhn  = dalloc(size_t(T) * HC * H * 4u);
                    q.rhn  = dalloc(size_t(T) * HC * H * 4u);
                }
                // The interleaved sequence, back-to-back, NO reset (mode / shard overrides flip per call).
                for (size_t i = 0; i < seq.size(); ++i) {
                    const Call& c = seq[i];
                    CHECK_OK(fused(*ns.st, c.mode, c.shard, c.T, rnd, wire, runs[i].dx, runs[i].dh, runs[i].dinj, runs[i].dhn));
                    const bool is_shard = (c.mode == 2 && c.shard != 0);
                    if (is_shard) {
                        for (uint32_t t = 0; t < c.T; ++t) {
                            ++shd[2u * t];
                            ++shd[2u * t + 1u];
                        }
                    } else {
                        const uint32_t G = (c.mode == 1) ? 1u : (c.mode == 2 ? (c.T <= kp::kP2P1wg2MaxTokens ? 2u : 1u)
                                                                             : (c.T <= kp::kP2P1wg4MaxTokens ? 4u : 1u));
                        for (uint32_t i2 = 0; i2 < c.T * G; ++i2) ++leg[i2];
                    }
                }
                // multi-block fused references (main channel, mode 0) on the same inputs
                for (size_t i = 0; i < seq.size(); ++i) {
                    CHECK_OK(fused(*ns.st, 0, 1, seq[i].T, rnd, wire, runs[i].dx, runs[i].rh, runs[i].dinj, runs[i].rhn));
                }
                kp::p2p_set_1wg_override_for_test(-1);
                kp::p2p_set_1wg_shard_override_for_test(-1);
                sync();
                const std::string tag = std::string("p18 shard ") + ns.name + (wire ? " wire_bf16" : " wire_f32") + (rnd ? " round" : " exact");
                err_clean(*ns.st, tag);
                bool ok_h = true, ok_ref = true;
                for (size_t i = 0; i < seq.size(); ++i) {
                    const uint32_t T  = seq[i].T;
                    const size_t   nh = size_t(T) * HC * H;
                    const auto     hg = dl<uint16_t>(runs[i].dh.view(), nh), hr = dl<uint16_t>(runs[i].rh.view(), nh);
                    const auto     ng = dl<float>(runs[i].dhn.view(), nh), nr = dl<float>(runs[i].rhn.view(), nh);
                    const auto     hh = host_h(runs[i].x, runs[i].h0, runs[i].inj, T, rnd, wire);
                    ok_h   = ok_h && std::memcmp(hg.data(), hh.data(), nh * 2u) == 0;
                    ok_ref = ok_ref && std::memcmp(hg.data(), hr.data(), nh * 2u) == 0 && std::memcmp(ng.data(), nr.data(), nh * 4u) == 0;
                }
                CHECK(ok_h);
                CHECK(ok_ref);
                std::printf("  %-34s %zu interleaved calls: h == host ref %s, h / hn == multi-block fused %s\n", tag.c_str(), seq.size(),
                            ok_h ? "BITEXACT" : "MISMATCH", ok_ref ? "BITEXACT" : "MISMATCH");
            }
        }
        // seq words: shard pairs in lockstep == expected, legacy words untouched by shard calls == expected
        const auto sq_shd = dl<uint64_t>(ns.st->ctrl.view(kp::kP2PCtrlSeq1wgShardOffset, kp::kP2P1wgMaxIndices * 8u), kp::kP2P1wgMaxIndices);
        const auto sq_leg = dl<uint64_t>(ns.st->ctrl.view(kp::kP2PCtrlSeq1wgOffset, kp::kP2P1wgMaxIndices * 8u), kp::kP2P1wgMaxIndices);
        bool       lock   = true;
        for (uint32_t t = 0; t < kp::kP2P1wgMaxTokens; ++t) lock = lock && sq_shd[2u * t] == sq_shd[2u * t + 1u];
        CHECK(lock);
        CHECK(sq_shd == shd);
        CHECK(sq_leg == leg);
    }

    // ---- HipGraph: capture ONE shard call, replay with new data, interleaved with eager legacy 1wg + shard calls ----
    {
        const uint32_t        T   = 4u;
        const bool            rnd = true, wire = false;
        std::vector<float>    x(size_t(T) * H), inj(size_t(T) * HC);
        std::vector<uint16_t> h0 = rand_bf16(r, size_t(T) * HC * H, 1.0);
        for (auto& v : x) v = static_cast<float>(r.gauss() * 1.5);
        for (auto& v : inj) v = static_cast<float>(0.1 + 1.8 * r.uni());
        auto dx = dup(x), dinj = dup(inj), dh = dup(h0), dhn = dalloc(size_t(T) * HC * H * 4u);
        auto rh = dup(h0), rhn = dalloc(size_t(T) * HC * H * 4u);
        // scratch buffers of the interleaved eager calls (T = 8)
        const uint32_t        Tsc = 8u;
        std::vector<float>    xs(size_t(Tsc) * H, 0.5f), injs(size_t(Tsc) * HC, 1.0f);
        std::vector<uint16_t> hs = rand_bf16(r, size_t(Tsc) * HC * H, 1.0);
        auto sx = dup(xs), sinj = dup(injs), sh = dup(hs), shn = dalloc(size_t(Tsc) * HC * H * 4u);

        std::unique_ptr<HipGraphExec> exec;
        CHECK_OK(gpu.st->begin_capture());
        CHECK_OK(fused(sB, 2, 1, T, rnd, wire, dx, dh, dinj, dhn));
        CHECK_OK(gpu.st->end_capture(&exec));
        kp::p2p_set_1wg_override_for_test(-1);
        kp::p2p_set_1wg_shard_override_for_test(-1);
        CHECK(exec != nullptr && exec->valid());
        if (exec != nullptr && exec->valid()) {
            bool ok = true;
            for (int rep = 0; rep < 4; ++rep) {
                for (auto& v : x) v = static_cast<float>(r.gauss() * 1.5);
                upload_bytes(dx.view(), x.data(), x.size() * 4u);
                upload_bytes(dh.view(), h0.data(), h0.size() * 2u);
                upload_bytes(rh.view(), h0.data(), h0.size() * 2u);
                CHECK_OK(gpu.st->launch_graph(*exec));
                if ((rep & 1) == 0) {  // legacy mode 1 / mode 4 between replays, then a shard call at another T
                    CHECK_OK(fused(sB, 1, 1, Tsc, false, false, sx, sh, sinj, shn));
                    CHECK_OK(fused(sB, 4, 1, Tsc, false, false, sx, sh, sinj, shn));
                }
                CHECK_OK(fused(sB, 2, 1, 3u, false, false, sx, sh, sinj, shn));
                CHECK_OK(fused(sB, 0, 1, T, rnd, wire, dx, rh, dinj, rhn));  // eager multi-block reference
                kp::p2p_set_1wg_override_for_test(-1);
                kp::p2p_set_1wg_shard_override_for_test(-1);
                sync();
                const size_t nh = size_t(T) * HC * H;
                const auto   hg = dl<uint16_t>(dh.view(), nh), hr = dl<uint16_t>(rh.view(), nh);
                const auto   ng = dl<float>(dhn.view(), nh), nr = dl<float>(rhn.view(), nh);
                const auto   hh = host_h(x, h0, inj, T, rnd, wire);
                ok = ok && std::memcmp(hg.data(), hh.data(), nh * 2u) == 0 && std::memcmp(hg.data(), hr.data(), nh * 2u) == 0 &&
                     std::memcmp(ng.data(), nr.data(), nh * 4u) == 0;
            }
            CHECK(ok);
            std::printf("  p18 shard graph replay x4 (+ eager legacy interleave): h / hn == host ref / multi-block fused: %s\n",
                        ok ? "BITEXACT" : "MISMATCH");
        }
        err_clean(sB, "shard graph replay");
    }

    // ------------------------------------------------------------------------------------------------------------
    // CHUNK: eager F32-wire vec8 chunked vs single-slice, bank-2 flag check
    // ------------------------------------------------------------------------------------------------------------
    {
        const uint64_t        max_T = sA.slot_bytes / (uint64_t(H) * 4u);
        std::vector<uint32_t> Ts;
        for (const uint32_t T : {17u, kp::kP2PVec8ChunkMinTokens, 77u, 192u, 300u}) {
            if (T <= max_T) Ts.push_back(T);
        }
        CHECK(Ts.size() >= 2u);
        const uint64_t     n_ar = 5u * 2048u + 3u;
        std::vector<float> axv(n_ar);
        for (auto& v : axv) v = static_cast<float>(r.gauss());
        auto       dax = dup(axv);
        auto       dao = dalloc(n_ar * 2u);
        const auto read_chunk_flag = [&]() {
            return dl<uint64_t>(sA.flags.view(kp::kP2PChunkFlagsOffsetU64 * 8u + (kp::kP2PChunks - 1u) * kp::kP2PFlagStrideU64 * 8u, 8u), 1)[0];
        };
        const auto read_seq0 = [&]() { return dl<uint64_t>(sA.ctrl.view(0, 8u), 1)[0]; };

        for (const bool rnd : {false, true}) {
            struct In {
                std::vector<float>    x, inj;
                std::vector<uint16_t> h0, ref;
                DeviceBuffer          dx, dinj;
            };
            std::vector<In> in(Ts.size());
            for (size_t i = 0; i < Ts.size(); ++i) {
                In& q = in[i];
                q.x.resize(size_t(Ts[i]) * H);
                for (auto& v : q.x) v = static_cast<float>(r.gauss() * 1.5);
                q.x[0] = -0.0f;
                q.h0   = rand_bf16(r, size_t(Ts[i]) * HC * H, 1.0);
                q.inj.resize(size_t(Ts[i]) * HC);
                for (auto& v : q.inj) v = static_cast<float>(0.1 + 1.8 * r.uni());
                q.ref  = host_h(q.x, q.h0, q.inj, Ts[i], rnd, /*wire=*/false);
                q.dx   = dup(q.x);
                q.dinj = dup(q.inj);
            }
            // phase: per-call chunk knob (1 / 0); `fresh` = p2p_allreduce_reset first. Returns {last chunk flag, seq0}.
            const auto phase = [&](const std::vector<int>& chunk, bool fresh, const char* name) {
                if (fresh) CHECK_OK(kp::p2p_allreduce_reset(*gpu.st, sA, *gpu.st, sA));
                std::vector<DeviceBuffer> dh(Ts.size());
                for (size_t i = 0; i < Ts.size(); ++i) dh[i] = dup(in[i].h0);
                for (size_t i = 0; i < Ts.size(); ++i) {
                    kp::p2p_set_vec8_chunk_override_for_test(chunk[i]);
                    kp::P2PAllReduceHcWriteArgs fa;
                    fa.input      = in[i].dx.view();
                    fa.h          = dh[i].view();
                    fa.inj        = in[i].dinj.view();
                    fa.num_tokens = Ts[i];
                    fa.hidden     = H;
                    fa.hc         = HC;
                    fa.round_bf16 = rnd;
                    fa.wire_bf16  = false;
                    CHECK_OK(kp::launch_p2p_allreduce_hc_write(*gpu.st, sA, fa));
                    if (i == 0u) {  // generic main-channel call between the hc_write calls (epoch / parity lockstep)
                        kp::P2PAllReduceArgs aa;
                        aa.input     = dax.view();
                        aa.output    = dao.view();
                        aa.num_elems = n_ar;
                        aa.in_dtype  = kp::P2PDType::F32;
                        aa.out_dtype = kp::P2PDType::BF16;
                        CHECK_OK(kp::launch_p2p_allreduce(*gpu.st, sA, aa));
                    }
                }
                kp::p2p_set_vec8_chunk_override_for_test(-1);
                sync();
                err_clean(sA, name);
                bool ok = true;
                for (size_t i = 0; i < Ts.size(); ++i) {
                    const auto hg = dl<uint16_t>(dh[i].view(), in[i].ref.size());
                    ok            = ok && std::memcmp(hg.data(), in[i].ref.data(), in[i].ref.size() * 2u) == 0;
                }
                CHECK(ok);
                std::printf("  p18 vec8 chunk %-8s %s: h == host ref %s\n", name, rnd ? "round" : "exact", ok ? "BITEXACT" : "MISMATCH");
                return std::make_pair(read_chunk_flag(), read_seq0());
            };
            const std::vector<int> all_on(Ts.size(), 1), all_off(Ts.size(), 0);
            std::vector<int>       alt(Ts.size());
            for (size_t i = 0; i < alt.size(); ++i) alt[i] = (i & 1u) ? 0 : 1;
            const auto a = phase(all_on, true, "ON");
            CHECK(a.second == Ts.size() + 1u && a.first == a.second);  // the chunked kernel ran; epochs in lockstep with the generic call
            const auto b = phase(all_off, true, "OFF");
            CHECK(b.second == Ts.size() + 1u && b.first == 0u);        // OFF never touches the chunk flag bank
            (void)phase(alt, false, "ON/OFF");                         // alternating on the same live state, no reset
        }
    }
}

#endif  // MAGNETO_P18_W4_GPU_TESTS
