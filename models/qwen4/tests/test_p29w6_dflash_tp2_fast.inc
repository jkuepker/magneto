// models/qwen4/tests/test_p29w6_dflash_tp2_fast.inc -- [P29W6] TP == 2 sharded DFlash2 fast paths (gfx1201):
//   (8a) MAGNETO_Q4_DF_SWIGLU_TP2_P29W6   k_dflash_p29::launch_swiglu_gu_q4_0_to_q8_p29 -> k_p29w6_swiglu_gu_q8_w8 at kW == 8 shapes
//   (8b) MAGNETO_Q4_DF_TP2_FUSE_AR_P29W6  k_dflash_p29w6::launch_dflash_p2p_ar_dyn_conv_res_norm_q8_p29w6 (P2P AllReduce + res_norm)
// (see models/qwen4/kernels/qwen4_dflash_q8.hpp (8)).
//
// NOT a standalone TU. Included INSIDE the anonymous namespace of `test_qwen4_kernels_gpu.cpp` (like every other .inc there), AFTER the
// harness helpers (`gpu`, `sync`, `dalloc`, `dup`, `dl`, `f2b`, `b2f`, `Rng`, `rand_bf16`, `CHECK`, `CHECK_OK`, `g_failures`) and
// `#include "../src/qwen4_dflash.hpp"` + `#include "p2p_allreduce.hpp"`. Like test_p29w5_dflash_tp2.inc it closes / reopens that anonymous
// namespace to include headers. Wire it up (coordinator), EXACTLY these 2 lines in `test_qwen4_kernels_gpu.cpp`:
//
//     #include "test_p29w6_dflash_tp2_fast.inc"        // after #include "test_p29w5_dflash_tp2.inc", before the closing `} // namespace`
//     CHECK(qwen4_p29w6_dflash_tp2_fast_gpu_test());    // in main(), after CHECK(qwen4_p29w5_dflash_tp2_gpu_test());
//
// Asserts:
//   KNOBS.   qwen4_p29w6_knob_parse table (static_assert), override round trip {0, 1, 7, -5} + getter for BOTH knobs; env defaults:
//            (8a) default on (unless the variable starts with '0'), (8b) default off (opt-in: non-empty and leading char != '0');
//            the (8a) / (8b) shape predicates (static_assert).
//   SWIGLU.  (I, K) in {(3072, 2048) = the TP == 2 shard, (1024, 2048)}, M = 1 .. 8: launch_swiglu_gu_q4_0_to_q8_p29 with the P29W6 knob
//            ON == the legacy launch_swiglu_gu_q4_0_to_q8 (k_q4_swiglu_gu_q8_w14<8u>) BYTE FOR BYTE (int8 [16, I] incl. the zeroed
//            padded rows + scales [I / 32][16], outputs pre-poisoned), P29W6 counter +1 per launch (P29 counter unchanged); knob OFF: the legacy kernel
//            (counter unchanged, same bytes); a 3-replay HipGraph of the P29W6 launch == eager.
//   AR.      fused AllReduce + dyn_conv_res_norm_q8 vs launch_p2p_allreduce + launch_dflash_dyn_conv_res_norm_q8 (branch 1), 0-bit-diff on
//            the reduced o, out_res, out_norm, a8 [16, H] (padded rows) and a8 scales, cases (T, K_conv, seq_len) in {(8, 2, 8),
//            (5, 2, 4), (8, 1, 8), (1, 2, 8)}:
//              * single GPU (always): a LOOPBACK AllReduce state (out = x + x), eager + a 3-replay HipGraph chain
//                [plain AR, fused, plain AR] (the plain ARs == host sums);
//              * 2 GPUs with P2P (else SKIPPED = PASS): both ranks fused, rank0 == rank1 on every output; rank 0 fused + rank 1 the plain
//                pair (wire / epoch interop); PAIRED single-device HipGraphs of the [plain AR, fused, plain AR] chain replayed 3x;
//                error words 0; a bounded-spin timeout (rank 1 absent) sets kP2PErrSpinTimeout and writes NO output.
//            Invalid arguments (T > 8, num_blocks != 1, misaligned input, overlapping outputs, payload > slot) return != 0, no launch.

} // namespace

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <vector>

#include "../kernels/qwen4_dflash_q8.hpp"
#include "p2p_allreduce.hpp"

namespace magneto::qwen4 {
// [P25] knob (defined in qwen4_dflash.hip; the same declarations as test_p25_w3_mhc_p2p.inc).
void qwen4_dflash_set_kern_p25_override_for_test(int mode);
bool q4_dflash_kern_p25_enabled() noexcept;
} // namespace magneto::qwen4

namespace {
namespace p29w6_df_test {

namespace mq  = ::magneto::qwen4;
namespace k6  = ::magneto::qwen4::k_dflash_p29w6;
namespace d29 = ::magneto::qwen4::k_dflash_p29;
namespace dq8 = ::magneto::qwen4::k_dflash_q8;
namespace kp  = ::magneto::k_p2p;

// ---------------------------------------------------------------------------------------------------------- compile-time checks
static_assert(mq::qwen4_p29w6_knob_parse(nullptr) && mq::qwen4_p29w6_knob_parse("") && mq::qwen4_p29w6_knob_parse("1") &&
                  mq::qwen4_p29w6_knob_parse("on") && !mq::qwen4_p29w6_knob_parse("0") && !mq::qwen4_p29w6_knob_parse("00"),
              "P29W6 (8a) knob: default on, a leading '0' disables");
static_assert(d29::p29w6_swiglu_w8_applies(1u, 3072u, 2048u) && d29::p29w6_swiglu_w8_applies(8u, 3072u, 2048u) &&
                  d29::p29w6_swiglu_w8_applies(8u, 1024u, 2048u) && !d29::p29w6_swiglu_w8_applies(9u, 3072u, 2048u) &&
                  !d29::p29w6_swiglu_w8_applies(8u, 6144u, 2048u) && !d29::p29w6_swiglu_w8_applies(8u, 96u, 512u) &&
                  !d29::p29w6_swiglu_w8_applies(0u, 3072u, 2048u),
              "P29W6 swiglu: M <= 8 and kW == 8 only");
static_assert(k6::p29w6_ar_res_norm_supported(8u, 2048u, 128u, 2u) && k6::p29w6_ar_res_norm_supported(1u, 512u, 32u, 1u) &&
                  !k6::p29w6_ar_res_norm_supported(9u, 2048u, 128u, 2u) && !k6::p29w6_ar_res_norm_supported(8u, 4096u, 256u, 2u) &&
                  !k6::p29w6_ar_res_norm_supported(8u, 2000u, 125u, 2u) && !k6::p29w6_ar_res_norm_supported(8u, 2048u, 128u, 3u) &&
                  !k6::p29w6_ar_res_norm_supported(0u, 2048u, 128u, 2u),
              "P29W6 fused AllReduce + res_norm contract");

constexpr uint64_t kSpin = 40000000ull;

struct Guard {
    Guard() = default;
    ~Guard() {
        mq::qwen4_set_df_swiglu_tp2_p29w6_override_for_test(-1);
        mq::qwen4_set_df_tp2_fuse_ar_p29w6_override_for_test(-1);
        mq::qwen4_dflash_set_q4_opt_p29_override_for_test(-1);
        mq::qwen4_dflash_set_kern_p25_override_for_test(-1);
    }
    Guard(const Guard&)            = delete;
    Guard& operator=(const Guard&) = delete;
};

std::vector<uint8_t> bytes_of(const DeviceBuffer& b) { return dl<uint8_t>(b.view(), size_t(b.size())); }

DeviceBuffer filled(uint64_t bytes, uint8_t v) {
    DeviceBuffer b = dalloc(bytes, false);
    if (b.valid()) CHECK_OK(gpu.st->memset_async(b.view(), v, b.size()));
    return b;
}

// ------------------------------------------------------------------------------------------------------------------ KNOBS
bool knob_test() {
    const int f0 = g_failures;
    struct Knob {
        const char* env;
        void (*set)(int) noexcept;
        int (*get)() noexcept;
        bool (*on)() noexcept;
        bool default_on;  // (8a) default 1 (qwen4_p29w6_knob_parse); (8b) opt-in, default 0
    };
    const Knob knobs[] = {
        {"MAGNETO_Q4_DF_SWIGLU_TP2_P29W6", &mq::qwen4_set_df_swiglu_tp2_p29w6_override_for_test,
         &mq::qwen4_get_df_swiglu_tp2_p29w6_override_for_test, &mq::qwen4_df_swiglu_tp2_p29w6_enabled, true},
        {"MAGNETO_Q4_DF_TP2_FUSE_AR_P29W6", &mq::qwen4_set_df_tp2_fuse_ar_p29w6_override_for_test,
         &mq::qwen4_get_df_tp2_fuse_ar_p29w6_override_for_test, &mq::qwen4_df_tp2_fuse_ar_p29w6_enabled, false},
    };
    for (const Knob& k : knobs) {
        for (const int m : {0, 1, 7, -5}) {
            k.set(m);
            if (m == 0) CHECK(!k.on() && k.get() == 0);
            if (m > 0) CHECK(k.on() && k.get() == 1);
            if (m < 0) CHECK(k.get() == -1);
        }
        const char* e = std::getenv(k.env);  // -5 == -1: env / default
        if (k.default_on) {
            CHECK(k.on() == mq::qwen4_p29w6_knob_parse(e));
            if (e == nullptr) CHECK(k.on());
        } else {
            const bool opt_in = (e != nullptr && e[0] != '\0' && e[0] != '0');
            CHECK(k.on() == opt_in);
            if (e == nullptr) CHECK(!k.on());
        }
        k.set(-1);
    }
    std::printf("  [p29w6] KNOBS (SWIGLU_TP2 default on / TP2_FUSE_AR default off (opt-in), overrides, predicates): %s\n",
                g_failures == f0 ? "PASS" : "FAIL");
    return g_failures == f0;
}

// ------------------------------------------------------------------------------------------------------------------ SWIGLU
struct Q4W {
    DeviceBuffer w, s;
};

Q4W quant_q4(const std::vector<uint16_t>& bf, uint32_t rows, uint32_t K) {
    Q4W q;
    q.w                    = filled(uint64_t(rows) * (K / 2u), 0x5Au);
    q.s                    = filled(uint64_t(rows) * (K / 32u) * 2u, 0x5Au);
    const DeviceBuffer src = dup(bf);
    CHECK(dq8::launch_quantize_weight_q4_0(gpu.st->native_handle(), src.dev_ptr(), q.w.dev_ptr(), q.s.dev_ptr(), rows, K) == 0);
    sync();
    return q;
}

bool swiglu_test() {
    const int f0 = g_failures;
    Rng       rg(0x29E6u);
    mq::qwen4_dflash_set_q4_opt_p29_override_for_test(1);
    mq::qwen4_dflash_set_kern_p25_override_for_test(0);
    void* const hs = gpu.st->native_handle();
    const struct {
        uint32_t I, K;
    } shapes[] = {{3072u, 2048u}, {1024u, 2048u}};
    uint32_t n_cases = 0u;
    for (const auto& sh : shapes) {
        const Q4W gu = quant_q4(rand_bf16(rg, size_t(2u) * sh.I * sh.K, 0.03), 2u * sh.I, sh.K);  // [gate rows | up rows]
        for (uint32_t M = 1u; M <= 8u; ++M) {
            const DeviceBuffer dx  = dup(rand_bf16(rg, size_t(M) * sh.K, 1.0));
            const DeviceBuffer a8  = dalloc(dq8::q8_act_bytes(M, sh.K));
            const DeviceBuffer as  = dalloc(dq8::q8_act_scale_bytes(M, sh.K));
            CHECK(dq8::launch_quantize_act_q8_0(hs, dx.dev_ptr(), a8.dev_ptr(), as.dev_ptr(), M, sh.K) == 0);
            const uint64_t     qb  = dq8::q8_act_bytes(M, sh.I), sb = dq8::q8_act_scale_bytes(M, sh.I);
            const DeviceBuffer rq = filled(qb, 0xA5u), rs = filled(sb, 0xA5u);  // legacy W14<8u>
            const DeviceBuffer gq = filled(qb, 0xA5u), gs = filled(sb, 0xA5u);  // P29W6 knob on
            const DeviceBuffer oq = filled(qb, 0xA5u), os = filled(sb, 0xA5u);  // P29W6 knob off
            CHECK(dq8::launch_swiglu_gu_q4_0_to_q8(hs, a8.dev_ptr(), as.dev_ptr(), gu.w.dev_ptr(), gu.s.dev_ptr(), rq.dev_ptr(),
                                                   rs.dev_ptr(), M, sh.I, sh.K) == 0);
            const uint64_t c6 = mq::qwen4_df_swiglu_tp2_p29w6_launches_for_test();
            const uint64_t c9 = mq::q4_dflash_q4_opt_p29_launches_for_test();
            mq::qwen4_set_df_swiglu_tp2_p29w6_override_for_test(1);
            CHECK(d29::launch_swiglu_gu_q4_0_to_q8_p29(hs, a8.dev_ptr(), as.dev_ptr(), gu.w.dev_ptr(), gu.s.dev_ptr(), gq.dev_ptr(),
                                                       gs.dev_ptr(), M, sh.I, sh.K) == 0);
            CHECK(mq::qwen4_df_swiglu_tp2_p29w6_launches_for_test() == c6 + 1u);
            CHECK(mq::q4_dflash_q4_opt_p29_launches_for_test() == c9);  // P29W6 bumps only its own counter
            mq::qwen4_set_df_swiglu_tp2_p29w6_override_for_test(0);
            CHECK(d29::launch_swiglu_gu_q4_0_to_q8_p29(hs, a8.dev_ptr(), as.dev_ptr(), gu.w.dev_ptr(), gu.s.dev_ptr(), oq.dev_ptr(),
                                                       os.dev_ptr(), M, sh.I, sh.K) == 0);
            CHECK(mq::qwen4_df_swiglu_tp2_p29w6_launches_for_test() == c6 + 1u);  // knob off: the legacy kernel
            sync();
            const auto ref_q = bytes_of(rq), ref_s = bytes_of(rs);
            const bool on_ok = bytes_of(gq) == ref_q && bytes_of(gs) == ref_s;
            const bool off_ok = bytes_of(oq) == ref_q && bytes_of(os) == ref_s;
            if (!on_ok || !off_ok) {
                std::fprintf(stderr, "  FAIL p29w6 swiglu I %u K %u M %u (knob on %d, knob off %d)\n", sh.I, sh.K, M, int(on_ok),
                             int(off_ok));
            }
            CHECK(on_ok && off_ok);
            ++n_cases;
            // HipGraph replay == eager (the TP == 2 shard at M = 8)
            if (sh.I == 3072u && M == 8u) {
                mq::qwen4_set_df_swiglu_tp2_p29w6_override_for_test(1);
                const DeviceBuffer            hq = filled(qb, 0xA5u), hsb = filled(sb, 0xA5u);
                std::unique_ptr<HipGraphExec> g;
                CHECK_OK(gpu.st->begin_capture());
                const int32_t rc = d29::launch_swiglu_gu_q4_0_to_q8_p29(hs, a8.dev_ptr(), as.dev_ptr(), gu.w.dev_ptr(), gu.s.dev_ptr(),
                                                                        hq.dev_ptr(), hsb.dev_ptr(), M, sh.I, sh.K);
                CHECK_OK(gpu.st->end_capture(&g));
                CHECK(rc == 0 && g != nullptr && g->valid());
                for (uint32_t rep = 0; rep < 3u && g != nullptr; ++rep) {
                    CHECK_OK(gpu.st->memset_async(hq.view(), 0xA5u, hq.size()));
                    CHECK_OK(gpu.st->memset_async(hsb.view(), 0xA5u, hsb.size()));
                    CHECK_OK(gpu.st->launch_graph(*g));
                    sync();
                    CHECK(bytes_of(hq) == ref_q && bytes_of(hsb) == ref_s);
                }
            }
            mq::qwen4_set_df_swiglu_tp2_p29w6_override_for_test(-1);
        }
    }
    mq::qwen4_dflash_set_q4_opt_p29_override_for_test(-1);
    mq::qwen4_dflash_set_kern_p25_override_for_test(-1);
    std::printf("  [p29w6] SWIGLU kW = 8 P29W6 == legacy W14<8u> byte-exact (%u cases, M = 1..8, knob off, 3-replay HipGraph): %s\n",
                n_cases, g_failures == f0 ? "PASS" : "FAIL");
    return g_failures == f0;
}

// ------------------------------------------------------------------------------------------------------------------ AR
constexpr uint32_t kB     = 8u;
constexpr uint32_t kH     = 2048u;
constexpr uint32_t kG     = kH / 16u;  // conv group size 16
constexpr uint32_t kKcMax = 2u;
constexpr float    kEps   = 1e-6f;
constexpr uint64_t kXb    = uint64_t(kB) * kH * 2u;
constexpr uint64_t kA8b   = 16ull * kH;
constexpr uint64_t kAsb   = uint64_t(kH / 32u) * 16u * 4u;
constexpr uint64_t kDynb  = uint64_t(kB) * 2u * kKcMax * kG * 2u;
constexpr uint64_t kBaseb = 2ull * kKcMax * kH * 2u;

struct Case {
    uint32_t T, Kc, seq;
};
constexpr Case kCases[] = {{8u, 2u, 8u}, {5u, 2u, 4u}, {8u, 1u, 8u}, {1u, 2u, 8u}};

// One rank: its device / stream / AllReduce state and every buffer of the fused launch, the unfused reference and the graph chain.
struct Side {
    HipDevice*             dev = nullptr;
    HipStream*             st  = nullptr;
    kp::P2PAllReduceState* ar  = nullptr;
    DeviceBuffer           o_in, x_out, dyn, base, res, nw, o_res, o_norm, a8, as;  // fused
    DeviceBuffer           r_o, r_res, r_norm, r_a8, r_as;                          // reference (unfused pair)
    DeviceBuffer           pA, oA, pB, oB;                                          // plain AllReduces around the fused call
};

DeviceBuffer alloc_on(Side& s, uint64_t bytes) {
    DeviceBuffer b;
    CHECK_OK(s.dev->set_current());
    CHECK_OK(s.dev->alloc_device(bytes, &b));
    return b;
}

void alloc_side(Side& s) {
    for (DeviceBuffer* b : {&s.o_in, &s.x_out, &s.res, &s.o_res, &s.o_norm, &s.r_o, &s.r_res, &s.r_norm, &s.pA, &s.oA, &s.pB, &s.oB}) {
        *b = alloc_on(s, kXb);
    }
    s.dyn  = alloc_on(s, kDynb);
    s.base = alloc_on(s, kBaseb);
    s.nw   = alloc_on(s, uint64_t(kH) * 2u);
    s.a8   = alloc_on(s, kA8b);
    s.r_a8 = alloc_on(s, kA8b);
    s.as   = alloc_on(s, kAsb);
    s.r_as = alloc_on(s, kAsb);
}

void put(Side& s, const DeviceBuffer& b, const std::vector<uint16_t>& v) {
    CHECK_OK(s.dev->set_current());
    CHECK_OK(s.st->upload_sync(v.data(), b.view(0, uint64_t(v.size()) * 2u), uint64_t(v.size()) * 2u));
}

std::vector<uint8_t> dget(Side& s, const DeviceBuffer& b, uint64_t bytes) {
    std::vector<uint8_t> v(bytes);
    CHECK_OK(s.dev->set_current());
    CHECK_OK(s.st->download_sync(b.view(0, bytes), v.data(), bytes));
    return v;
}

void poison_outputs(Side& s) {
    CHECK_OK(s.dev->set_current());
    for (DeviceBuffer* b : {&s.x_out, &s.o_res, &s.o_norm, &s.a8, &s.as, &s.r_o, &s.r_res, &s.r_norm, &s.r_a8, &s.r_as, &s.oA, &s.oB}) {
        CHECK_OK(s.st->memset_async(b->view(), 0x5Au, b->size()));
    }
}

void sync_sides(std::vector<Side>& sides) {
    for (Side& s : sides) {
        CHECK_OK(s.dev->set_current());
        CHECK_OK(s.st->synchronize());
    }
    CHECK_OK(gpu.dev->set_current());
}

bool errs_zero(std::vector<Side>& sides) {
    bool ok = true;
    for (Side& s : sides) {
        uint32_t e = 1u;
        CHECK_OK(s.dev->set_current());
        CHECK_OK(kp::p2p_allreduce_read_error(*s.st, *s.ar, &e));
        ok = ok && e == 0u;
    }
    CHECK_OK(gpu.dev->set_current());
    return ok;
}

k6::DfArP29W6 ar_of(const kp::P2PAllReduceState& st) {
    return k6::p29w6_ar_from_state(st, uint64_t(kp::kP2PMaxBlocks) * kp::kP2PFlagStrideU64, kp::kP2PCtrlSeqBytes, kp::kP2PErrSpinTimeout,
                                   kp::p2p_spin_sleep());
}

k6::DfArResNormP29W6 fused_args(const Side& s, const Case& c, bool store_x) {
    k6::DfArResNormP29W6 a;
    a.in_bf16       = s.o_in.dev_ptr();
    a.x_out_bf16    = store_x ? s.x_out.dev_ptr() : nullptr;
    a.dyn_kp_bf16   = s.dyn.dev_ptr();
    a.base_k_bf16   = s.base.dev_ptr();
    a.residual_bf16 = s.res.dev_ptr();
    a.norm_w_bf16   = s.nw.dev_ptr();
    a.out_res_bf16  = s.o_res.dev_ptr();
    a.out_norm_bf16 = s.o_norm.dev_ptr();
    a.a8            = s.a8.dev_ptr();
    a.a_scales_f32  = s.as.dev_ptr();
    a.T             = c.T;
    a.H             = kH;
    a.G             = kG;
    a.K_conv        = c.Kc;
    a.seq_len       = c.seq;
    a.eps           = kEps;
    return a;
}

kp::P2PAllReduceArgs plain_args(const DeviceBuffer& in, const DeviceBuffer& out, uint64_t n) {
    kp::P2PAllReduceArgs a;
    a.input     = in.view(0, n * 2u);
    a.output    = out.view(0, n * 2u);
    a.num_elems = n;
    a.in_dtype  = kp::P2PDType::BF16;
    a.out_dtype = kp::P2PDType::BF16;
    return a;
}

void enq_fused(Side& s, const Case& c, bool store_x) {
    CHECK_OK(s.dev->set_current());
    CHECK(k6::launch_dflash_p2p_ar_dyn_conv_res_norm_q8_p29w6(s.st->native_handle(), ar_of(*s.ar), fused_args(s, c, store_x)) == 0);
}

// The unfused pair: AllReduce(o_in -> o) + dyn_conv_res_norm_q8(o) into either the reference buffers or the fused ones (interop).
void enq_pair(Side& s, const Case& c, bool into_fused) {
    CHECK_OK(s.dev->set_current());
    const DeviceBuffer& o  = into_fused ? s.x_out : s.r_o;
    const DeviceBuffer& rr = into_fused ? s.o_res : s.r_res;
    const DeviceBuffer& rn = into_fused ? s.o_norm : s.r_norm;
    const DeviceBuffer& q  = into_fused ? s.a8 : s.r_a8;
    const DeviceBuffer& qs = into_fused ? s.as : s.r_as;
    CHECK_OK(kp::launch_p2p_allreduce(*s.st, *s.ar, plain_args(s.o_in, o, uint64_t(c.T) * kH)));
    CHECK(dq8::launch_dflash_dyn_conv_res_norm_q8(s.st->native_handle(), o.dev_ptr(), s.dyn.dev_ptr(), s.base.dev_ptr(), s.res.dev_ptr(),
                                                  s.nw.dev_ptr(), rr.dev_ptr(), rn.dev_ptr(), q.dev_ptr(), qs.dev_ptr(), c.T, kH, kG, c.Kc,
                                                  1u, c.seq, kEps) == 0);
}

// Fused outputs == reference outputs on this side (rows < T of the [T, H] tensors, all 16 padded a8 rows, every scale).
bool same_as_ref(Side& s, const Case& c, bool store_x) {
    const uint64_t tb = uint64_t(c.T) * kH * 2u;
    bool           ok = dget(s,s.o_res, tb) == dget(s,s.r_res, tb) && dget(s,s.o_norm, tb) == dget(s,s.r_norm, tb) &&
              dget(s,s.a8, kA8b) == dget(s,s.r_a8, kA8b) && dget(s,s.as, kAsb) == dget(s,s.r_as, kAsb);
    if (store_x) ok = ok && dget(s,s.x_out, tb) == dget(s,s.r_o, tb);
    return ok;
}

bool same_across(std::vector<Side>& sides, const Case& c, bool with_x) {
    if (sides.size() < 2u) return true;
    const uint64_t tb = uint64_t(c.T) * kH * 2u;
    return (!with_x || dget(sides[0], sides[0].x_out, tb) == dget(sides[1], sides[1].x_out, tb)) &&
           dget(sides[0], sides[0].o_res, tb) == dget(sides[1], sides[1].o_res, tb) &&
           dget(sides[0], sides[0].o_norm, tb) == dget(sides[1], sides[1].o_norm, tb) &&
           dget(sides[0], sides[0].a8, kA8b) == dget(sides[1], sides[1].a8, kA8b) &&
           dget(sides[0], sides[0].as, kAsb) == dget(sides[1], sides[1].as, kAsb);
}

// Replicated inputs (identical on every side, like the drafter's) + per-side partials.
void upload_case(std::vector<Side>& sides, const Case& c, Rng& rg) {
    const auto dyn  = rand_bf16(rg, size_t(c.T) * 2u * c.Kc * kG, 0.2);
    const auto base = rand_bf16(rg, size_t(2u) * c.Kc * kH, 0.5);
    const auto res  = rand_bf16(rg, size_t(c.T) * kH, 1.0);
    const auto nw   = rand_bf16(rg, kH, 0.5);
    for (Side& s : sides) {
        put(s, s.dyn, dyn);
        put(s, s.base, base);
        put(s, s.res, res);
        put(s, s.nw, nw);
        put(s, s.o_in, rand_bf16(rg, size_t(c.T) * kH, 0.7));
        poison_outputs(s);
    }
    sync_sides(sides);
}

std::vector<uint16_t> host_sum(const std::vector<uint16_t>& a, const std::vector<uint16_t>& b) {
    std::vector<uint16_t> o(a.size());
    for (size_t i = 0; i < a.size(); ++i) o[i] = f2b(b2f(a[i]) + b2f(b[i]));  // F32 sum in rank order, one RNE
    return o;
}

std::vector<uint8_t> as_bytes(const std::vector<uint16_t>& v) {
    std::vector<uint8_t> o(v.size() * 2u);
    if (!v.empty()) std::memcpy(o.data(), v.data(), o.size());
    return o;
}

// Eager cases (mode 0: every side fused; mode 1: side 0 fused, side 1 the plain pair) + the graph chain on `sides` (1 = loopback).
bool ar_cases(std::vector<Side>& sides, const char* tag) {
    const int f0 = g_failures;
    Rng       rg(sides.size() == 1u ? 0x29F6u : 0x29F7u);
    mq::qwen4_dflash_set_kern_p25_override_for_test(0);
    for (const uint32_t mode : {0u, 1u}) {
        if (mode == 1u && sides.size() < 2u) continue;
        for (const Case& c : kCases) {
            for (const bool store_x : {true, false}) {
                upload_case(sides, c, rg);
                const uint64_t n0 = mq::qwen4_df_tp2_fuse_ar_p29w6_launches_for_test();
                for (size_t r = 0; r < sides.size(); ++r) {
                    if (mode == 1u && r == 1u) {
                        enq_pair(sides[r], c, /*into_fused=*/true);
                    } else {
                        enq_fused(sides[r], c, store_x);
                    }
                }
                sync_sides(sides);
                const uint64_t want = mode == 1u ? 1u : uint64_t(sides.size());
                CHECK(mq::qwen4_df_tp2_fuse_ar_p29w6_launches_for_test() == n0 + want);
                for (Side& s : sides) enq_pair(s, c, /*into_fused=*/false);
                sync_sides(sides);
                bool ok = true;
                for (size_t r = 0; r < sides.size(); ++r) {
                    const bool sx = store_x || (mode == 1u && r == 1u);  // the plain pair always stores o
                    ok            = ok && same_as_ref(sides[r], c, sx);
                }
                ok = ok && same_across(sides, c, store_x);
                if (!store_x) {  // x_out untouched when not requested
                    const std::vector<uint8_t> poison(kXb, 0x5Au);
                    ok = ok && dget(sides[0], sides[0].x_out, kXb) == poison;
                }
                ok = ok && errs_zero(sides);
                if (!ok) {
                    std::fprintf(stderr, "  FAIL p29w6 %s fused AR + res_norm mode %u T %u Kc %u seq %u store_x %d\n", tag, mode, c.T, c.Kc,
                                 c.seq, int(store_x));
                }
                CHECK(ok);
            }
        }
    }
    // HipGraph chain per side [plain AR pA -> oA, fused, plain AR pB -> oB], captured once, replayed 3x (paired when 2 sides).
    {
        const Case                                 c = kCases[0];
        const uint64_t                             n = uint64_t(c.T) * kH;
        std::vector<std::unique_ptr<HipGraphExec>> g(sides.size());
        bool                                       ok_g = true;
        for (size_t r = 0; r < sides.size(); ++r) {
            Side& s = sides[r];
            CHECK_OK(s.dev->set_current());
            CHECK_OK(s.st->begin_capture());
            CHECK_OK(kp::launch_p2p_allreduce(*s.st, *s.ar, plain_args(s.pA, s.oA, n)));
            const int32_t rc = k6::launch_dflash_p2p_ar_dyn_conv_res_norm_q8_p29w6(s.st->native_handle(), ar_of(*s.ar),
                                                                                    fused_args(s, c, true));
            CHECK_OK(kp::launch_p2p_allreduce(*s.st, *s.ar, plain_args(s.pB, s.oB, n)));
            CHECK_OK(s.st->end_capture(&g[r]));
            CHECK(rc == 0);
            ok_g = ok_g && g[r] != nullptr && g[r]->valid();
        }
        CHECK_OK(gpu.dev->set_current());
        for (uint32_t rep = 0; rep < 3u && ok_g; ++rep) {
            upload_case(sides, c, rg);
            std::vector<std::vector<uint16_t>> pa(sides.size()), pb(sides.size());
            for (size_t r = 0; r < sides.size(); ++r) {
                pa[r] = rand_bf16(rg, n, 0.5);
                pb[r] = rand_bf16(rg, n, 0.5);
                put(sides[r], sides[r].pA, pa[r]);
                put(sides[r], sides[r].pB, pb[r]);
            }
            for (size_t r = 0; r < sides.size(); ++r) {
                CHECK_OK(sides[r].dev->set_current());
                CHECK_OK(sides[r].st->launch_graph(*g[r]));
            }
            sync_sides(sides);
            for (Side& s : sides) enq_pair(s, c, /*into_fused=*/false);
            sync_sides(sides);
            const std::vector<uint8_t> refA = as_bytes(host_sum(pa[0], sides.size() == 2u ? pa[1] : pa[0]));
            const std::vector<uint8_t> refB = as_bytes(host_sum(pb[0], sides.size() == 2u ? pb[1] : pb[0]));
            bool                       same = errs_zero(sides) && same_across(sides, c, true);
            for (Side& s : sides) {
                same = same && same_as_ref(s, c, true) && dget(s,s.oA, n * 2u) == refA && dget(s,s.oB, n * 2u) == refB;
            }
            if (!same) std::fprintf(stderr, "  FAIL p29w6 %s graph chain [AR, fused, AR] replay %u\n", tag, rep);
            ok_g = ok_g && same;
        }
        CHECK(ok_g);
    }
    mq::qwen4_dflash_set_kern_p25_override_for_test(-1);
    return g_failures == f0;
}

// Invalid arguments: no launch (the counter does not move), nothing is touched. Every case below is INVALID (a valid launch on these
// dummy pointers would spin forever).
bool invalid_test() {
    const int          f0 = g_failures;
    const DeviceBuffer d  = dalloc(1u << 20);
    uint8_t* const     p  = static_cast<uint8_t*>(d.dev_ptr());
    k6::DfArP29W6      ar;
    ar.peer_recv              = p;
    ar.local_recv             = p;
    ar.peer_flags             = p + 65536;
    ar.local_flags            = p + 65536;
    ar.seq                    = p + 131072;
    ar.err                    = p + 131072 + 512;
    ar.slot_bytes             = kXb;
    ar.flag_parity_stride_u64 = 512u;
    ar.spin_limit             = 1000u;
    ar.num_blocks             = 1u;
    k6::DfArResNormP29W6 a;
    a.in_bf16       = p + 196608;
    a.dyn_kp_bf16   = p + 262144;
    a.base_k_bf16   = p + 294912;
    a.residual_bf16 = p + 327680;
    a.norm_w_bf16   = p + 393216;
    a.out_res_bf16  = p + 458752;
    a.out_norm_bf16 = p + 524288;
    a.a8            = p + 589824;
    a.a_scales_f32  = p + 655360;
    a.T             = kB;
    a.H             = kH;
    a.G             = kG;
    a.K_conv        = 2u;
    a.seq_len       = kB;
    a.eps           = kEps;
    void* const    hs = gpu.st->native_handle();
    const uint64_t n0 = mq::qwen4_df_tp2_fuse_ar_p29w6_launches_for_test();
    {
        k6::DfArResNormP29W6 b = a;
        b.T                    = 9u;
        CHECK(k6::launch_dflash_p2p_ar_dyn_conv_res_norm_q8_p29w6(hs, ar, b) != 0);  // T > 8
    }
    {
        k6::DfArP29W6 b = ar;
        b.num_blocks    = 2u;
        CHECK(k6::launch_dflash_p2p_ar_dyn_conv_res_norm_q8_p29w6(hs, b, a) != 0);  // not the single-block main channel
    }
    {
        k6::DfArP29W6 b = ar;
        b.slot_bytes    = kXb - 256u;
        CHECK(k6::launch_dflash_p2p_ar_dyn_conv_res_norm_q8_p29w6(hs, b, a) != 0);  // payload > slot
    }
    {
        k6::DfArResNormP29W6 b = a;
        b.in_bf16              = p + 196608 + 2;
        CHECK(k6::launch_dflash_p2p_ar_dyn_conv_res_norm_q8_p29w6(hs, ar, b) != 0);  // misaligned input
    }
    {
        k6::DfArResNormP29W6 b = a;
        b.out_norm_bf16        = b.out_res_bf16;
        CHECK(k6::launch_dflash_p2p_ar_dyn_conv_res_norm_q8_p29w6(hs, ar, b) != 0);  // overlapping outputs
    }
    {
        k6::DfArResNormP29W6 b = a;
        b.x_out_bf16           = p + 196608 + 16;
        CHECK(k6::launch_dflash_p2p_ar_dyn_conv_res_norm_q8_p29w6(hs, ar, b) != 0);  // x_out partially aliasing in
    }
    {
        k6::DfArResNormP29W6 b = a;
        b.K_conv               = 3u;
        CHECK(k6::launch_dflash_p2p_ar_dyn_conv_res_norm_q8_p29w6(hs, ar, b) != 0);  // K_conv
    }
    {
        k6::DfArP29W6 b = ar;
        b.err           = nullptr;
        CHECK(k6::launch_dflash_p2p_ar_dyn_conv_res_norm_q8_p29w6(hs, b, a) != 0);  // null state pointer
    }
    sync();
    CHECK(mq::qwen4_df_tp2_fuse_ar_p29w6_launches_for_test() == n0);
    std::printf("  [p29w6] AR invalid arguments rejected without a launch: %s\n", g_failures == f0 ? "PASS" : "FAIL");
    return g_failures == f0;
}

bool ar_loopback_test() {
    const int             f0 = g_failures;
    kp::P2PAllReduceState st;
    CHECK_OK(kp::p2p_allreduce_create(*gpu.dev, 0, kXb, 1u, &st));
    CHECK_OK(kp::p2p_allreduce_connect_loopback(st));
    st.spin_limit = kSpin;
    std::vector<Side> sides(1u);
    sides[0].dev = gpu.dev.get();
    sides[0].st  = gpu.st;
    sides[0].ar  = &st;
    alloc_side(sides[0]);
    const bool ok = st.connected() && ar_cases(sides, "loopback");
    CHECK(ok);
    CHECK_OK(kp::p2p_allreduce_reset(*gpu.st, st, *gpu.st, st));
    std::printf("  [p29w6] AR loopback (1 GPU) fused == AllReduce + dyn_conv_res_norm_q8 (o, res, norm, a8 [16, H], scales; "
                "%zu cases x store_x, HipGraph [AR, fused, AR] x3): %s\n",
                sizeof(kCases) / sizeof(kCases[0]), g_failures == f0 ? "PASS" : "FAIL");
    return g_failures == f0;
}

bool ar_dual_test() {
    const int                  f0 = g_failures;
    std::unique_ptr<HipDevice> dev1;
    const Status               cs = HipDevice::create(1, 16ULL << 20, &dev1);
    CHECK_OK(gpu.dev->set_current());
    if (!cs.ok() || dev1 == nullptr) {
        std::printf("  [p29w6] AR dual-GPU: SKIPPED (< 2 HIP devices: %s) => PASS\n", cs.message.c_str());
        return true;
    }
    const int32_t id0 = gpu.dev->caps().device_id;
    const int32_t id1 = dev1->caps().device_id;
    bool          c01 = false, c10 = false;
    CHECK_OK(gpu.dev->can_access_peer(id1, &c01));
    CHECK_OK(dev1->can_access_peer(id0, &c10));
    if (!c01 || !c10) {
        std::printf("  [p29w6] AR dual-GPU: SKIPPED (P2P unavailable 0->1 %d, 1->0 %d) => PASS\n", int(c01), int(c10));
        CHECK_OK(gpu.dev->set_current());
        return true;
    }
    CHECK_OK(gpu.dev->enable_peer_access(id1));
    CHECK_OK(dev1->enable_peer_access(id0));
    {
        kp::P2PAllReduceState a0, a1;
        CHECK_OK(kp::p2p_allreduce_create(*gpu.dev, 0, kXb, 1u, &a0));
        CHECK_OK(dev1->set_current());
        CHECK_OK(kp::p2p_allreduce_create(*dev1, 1, kXb, 1u, &a1));
        CHECK_OK(gpu.dev->set_current());
        CHECK_OK(kp::p2p_allreduce_connect(a0, a1));
        a0.spin_limit = kSpin;
        a1.spin_limit = kSpin;
        std::vector<Side> sides(2u);
        sides[0].dev = gpu.dev.get();
        sides[0].st  = gpu.st;
        sides[0].ar  = &a0;
        sides[1].dev = dev1.get();
        sides[1].st  = &dev1->compute_stream();
        sides[1].ar  = &a1;
        for (Side& s : sides) alloc_side(s);
        CHECK_OK(gpu.dev->set_current());
        const bool ok = a0.connected() && a1.connected() && ar_cases(sides, "dual");
        CHECK(ok);
        // bounded-spin timeout: rank 1 never joins => rank 0's error word gets kP2PErrSpinTimeout, no output is written
        {
            Rng rt(0x29F8u);
            upload_case(sides, kCases[0], rt);
            a0.spin_limit = 20000u;
            enq_fused(sides[0], kCases[0], true);
            CHECK_OK(gpu.dev->set_current());
            CHECK_OK(gpu.st->synchronize());
            uint32_t e0 = 0u;
            CHECK_OK(kp::p2p_allreduce_read_error(*gpu.st, a0, &e0));
            const std::vector<uint8_t> poison_x(kXb, 0x5Au), poison_a8(kA8b, 0x5Au);
            const bool to_ok = (e0 & kp::kP2PErrSpinTimeout) != 0u && dget(sides[0], sides[0].x_out, kXb) == poison_x &&
                               dget(sides[0], sides[0].o_norm, kXb) == poison_x && dget(sides[0], sides[0].a8, kA8b) == poison_a8;
            if (!to_ok) std::fprintf(stderr, "  FAIL p29w6 dual timeout: err %u\n", e0);
            CHECK(to_ok);
            a0.spin_limit = kSpin;
        }
        CHECK_OK(gpu.dev->set_current());
        CHECK_OK(kp::p2p_allreduce_reset(*gpu.st, a0, dev1->compute_stream(), a1));
        CHECK_OK(gpu.dev->set_current());
        std::printf("  [p29w6] AR dual-GPU fused == AllReduce + dyn_conv_res_norm_q8 on both ranks (rank0 == rank1, fused / plain "
                    "interop, paired HipGraph [AR, fused, AR] x3, bounded-spin timeout): %s\n",
                    g_failures == f0 ? "PASS" : "FAIL");
    }
    CHECK_OK(gpu.dev->set_current());
    return g_failures == f0;
}

// ------------------------------------------------------------------------------------------------------------------ entry
bool run_all() {
    Guard     guard;
    const int f0 = g_failures;
    std::printf("[p29w6] DFlash2 TP == 2 fast paths (P29 kW = 8 SwiGLU, fused P2P AllReduce + dyn_conv_res_norm -> Q8_0)\n");
    knob_test();
    swiglu_test();
    invalid_test();
    ar_loopback_test();
    ar_dual_test();
    sync();
    return g_failures == f0;
}

} // namespace p29w6_df_test

[[maybe_unused]] inline bool qwen4_p29w6_dflash_tp2_fast_gpu_test() { return p29w6_df_test::run_all(); }
[[maybe_unused]] inline bool run_p29w6_dflash_tp2_fast_tests() { return qwen4_p29w6_dflash_tp2_fast_gpu_test(); }
