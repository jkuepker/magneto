// models/qwen4/tests/test_p29w5_dflash_tp2.inc -- [P29W5] TP == 2 sharded DFlash2 body (MAGNETO_Q4_DF_TP2_BODY_P29W5) + the
// MAGNETO_Q4_DF_ATTN_1PASS_P29W4 opt-in default, property tests (gfx1201).
//
// NOT a standalone TU. Included INSIDE the anonymous namespace of `test_qwen4_kernels_gpu.cpp` (like every other .inc there), AFTER the
// harness helpers (`gpu`, `sync`, `dalloc`, `dup`, `dl`, `upload_bytes`, `f2b`, `b2f`, `Rng`, `rand_bf16`, `rel_l2`, `CHECK`, `CHECK_OK`,
// `g_failures`) and `#include "../src/qwen4_dflash.hpp"` + `#include "p2p_allreduce.hpp"`. Like test_p29w4_dflash.inc it closes / reopens
// that anonymous namespace to include headers. Wire it up (coordinator), 2 lines in `test_qwen4_kernels_gpu.cpp`:
//
//     #include "test_p29w5_dflash_tp2.inc"          // after test_p29w4_dflash.inc, before the closing `} // namespace`
//     CHECK(qwen4_p29w5_dflash_tp2_gpu_test());     // in main(), after CHECK(qwen4_p29w4_dflash_gpu_test());
//
// Asserts:
//   KNOBS.   MAGNETO_Q4_DF_TP2_BODY_P29W5 parse table (static_assert), override round trip {0, 1, 7, -5}, env default ON (unless the
//            variable starts with '0'); the shard-geometry predicate (Qwen4 DFlash2 on, odd heads / odd kv / head_dim 64 / B 1 / H 4096
//            off); MAGNETO_Q4_DF_ATTN_1PASS_P29W4 opt-in rule + its static default (unset / empty env => knob off).
//   COPY.    launch_dflash_tp2_copy_rows_p29w5 == a host reference (16 B / 4 B / 1 B vector paths, ring wrap on src / dst, packed planes,
//            the scatter back), every untouched destination byte keeps its 0xA5 poison; a 5-replay HipGraph == eager; invalid
//            arguments return != 0 with no launch; the launch counter.
//   SHARD.   Q4_0 / Q8_0 column slices (o_proj / down shapes, k_dflash_p29w5::p29w5_col_slice_*) and row slices of the quantized full
//            matrix are BYTE-IDENTICAL to quantizing the BF16 slice directly (the sharded weights == the TP == 1 weights); the column-
//            sharded linear summed as bf16(bf16(y0) + bf16(y1)) == the full linear within 2e-2 rel-L2 with the same per-row top-1.
//   MLP.     one DFlash2 MLP sub-layer TP == 1 (gate|up [2I, H] + SwiGLU -> Q8_0 + down [H, I]) vs the TP == 2 split emulated on one
//            GPU (gate rows | up rows per rank, SwiGLU over I / 2, down column shard, partials summed): rel-L2 < 2e-2, same top-1.
//   AR.      (2 GPUs with P2P, else SKIPPED = PASS) the drafter's AllReduce configuration (BF16 [8, 2048], one block): eager outputs
//            rank0 == rank1 == bf16(f32(x0) + f32(x1)); the zero-contribution "broadcast" (block input) == x0 (+0 for -0); an 11-call
//            in-place chain captured as PAIRED single-device HipGraphs, replayed 3x == the host chain on both ranks, error words 0.

} // namespace

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <vector>

#include "../kernels/qwen4_dflash.hpp"
#include "../kernels/qwen4_dflash_q8.hpp"
#include "p2p_allreduce.hpp"

namespace {
namespace p29w5_tp2_test {

namespace mq  = ::magneto::qwen4;
namespace k5  = ::magneto::qwen4::k_dflash_p29w5;
namespace dq8 = ::magneto::qwen4::k_dflash_q8;
namespace d29 = ::magneto::qwen4::k_dflash_p29;
namespace kp  = ::magneto::k_p2p;

// ---------------------------------------------------------------------------------------------------------- compile-time checks
static_assert(mq::qwen4_df_tp2_body_p29w5_parse(nullptr) && mq::qwen4_df_tp2_body_p29w5_parse("") &&
                  mq::qwen4_df_tp2_body_p29w5_parse("1") && mq::qwen4_df_tp2_body_p29w5_parse("on") &&
                  !mq::qwen4_df_tp2_body_p29w5_parse("0") && !mq::qwen4_df_tp2_body_p29w5_parse("00"),
              "P29W5 TP2 body knob: default on, a leading '0' disables");
static_assert(!mq::qwen4_df_attn_1pass_p29w5_default(nullptr) && !mq::qwen4_df_attn_1pass_p29w5_default("") &&
                  !mq::qwen4_df_attn_1pass_p29w5_default("0") && mq::qwen4_df_attn_1pass_p29w5_default("1") &&
                  mq::qwen4_df_attn_1pass_p29w5_default("on"),
              "P29W5: MAGNETO_Q4_DF_ATTN_1PASS_P29W4 is opt-in");
static_assert(mq::qwen4_df_tp2_shard_ok_p29w5(16u, 2u, 128u, 2048u, 6144u, 8u), "Qwen4 DFlash2 geometry shards");
static_assert(!mq::qwen4_df_tp2_shard_ok_p29w5(15u, 3u, 128u, 2048u, 6144u, 8u) &&  // odd heads
                  !mq::qwen4_df_tp2_shard_ok_p29w5(16u, 1u, 128u, 2048u, 6144u, 8u) &&  // one kv head cannot split
                  !mq::qwen4_df_tp2_shard_ok_p29w5(16u, 2u, 64u, 2048u, 6144u, 8u) &&   // head_dim != 128
                  !mq::qwen4_df_tp2_shard_ok_p29w5(16u, 2u, 128u, 2048u, 6144u, 1u) &&  // B < 2
                  !mq::qwen4_df_tp2_shard_ok_p29w5(16u, 2u, 128u, 4096u, 6144u, 8u) &&  // H > 2048 (res_norm -> q8)
                  !mq::qwen4_df_tp2_shard_ok_p29w5(16u, 2u, 128u, 2048u, 6000u, 8u),    // I / 2 % 512
              "P29W5 shard geometry gates");
// Qwen4 o_proj [2048, 2048] Q4_0, rank 1 columns [1024, 2048): bytes [512, 1024) of every 1024 B row; scales: 128 tiles of
// [64 groups][16] halves -> [32][16], i.e. 1024 B at offset 1024 of every 2048 B tile row.
static_assert(k5::p29w5_col_slice_ok(4u, 2048u, 2048u, 1024u, 1024u) && !k5::p29w5_col_slice_ok(4u, 2048u, 2048u, 64u, 1024u) &&
                  k5::p29w5_col_slice_ok(8u, 2048u, 2048u, 64u, 1024u) && !k5::p29w5_col_slice_ok(4u, 2048u, 2048u, 1024u, 2048u),
              "P29W5 column slice gates");
static_assert(k5::p29w5_col_slice_w(4u, 2048u, 2048u, 1024u, 1024u).src_off == 512u &&
                  k5::p29w5_col_slice_w(4u, 2048u, 2048u, 1024u, 1024u).src_pitch == 1024u &&
                  k5::p29w5_col_slice_w(4u, 2048u, 2048u, 1024u, 1024u).row_bytes == 512u &&
                  k5::p29w5_col_slice_s(4u, 2048u, 2048u, 1024u, 1024u).src_off == 1024u &&
                  k5::p29w5_col_slice_s(4u, 2048u, 2048u, 1024u, 1024u).src_pitch == 2048u &&
                  k5::p29w5_col_slice_s(4u, 2048u, 2048u, 1024u, 1024u).rows == 128u &&
                  k5::p29w5_col_slice_s(8u, 2048u, 6144u, 3072u, 3072u).src_off == 192u &&
                  k5::p29w5_col_slice_s(8u, 2048u, 6144u, 3072u, 3072u).row_bytes == 192u &&
                  k5::p29w5_col_slice_s(8u, 2048u, 6144u, 3072u, 3072u).rows == 2048u,
              "P29W5 slice geometry");

constexpr uint64_t kSpin = 40000000ull;

struct Guard {
    Guard() = default;
    ~Guard() {
        mq::qwen4_set_df_tp2_body_p29w5_override_for_test(-1);
        mq::qwen4_reset_df_tp2_copy_p29w5_launches_for_test();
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
    for (const int m : {0, 1, 7, -5}) {
        mq::qwen4_set_df_tp2_body_p29w5_override_for_test(m);
        if (m == 0) CHECK(!mq::qwen4_df_tp2_body_p29w5_enabled());
        if (m > 0) CHECK(mq::qwen4_df_tp2_body_p29w5_enabled());
    }
    {  // -5 == -1: env / default
        const char* e = std::getenv("MAGNETO_Q4_DF_TP2_BODY_P29W5");
        CHECK(mq::qwen4_df_tp2_body_p29w5_enabled() == mq::qwen4_df_tp2_body_p29w5_parse(e));
        if (e == nullptr) CHECK(mq::qwen4_df_tp2_body_p29w5_enabled());
    }
    mq::qwen4_set_df_tp2_body_p29w5_override_for_test(-1);
    // Part 1: the device library's static initializer made an unset / empty MAGNETO_Q4_DF_ATTN_1PASS_P29W4 read "0".
    CHECK(mq::qwen4_df_attn_1pass_p29w5_default_applied());
    {
        const char* e = std::getenv("MAGNETO_Q4_DF_ATTN_1PASS_P29W4");
        CHECK(e != nullptr && e[0] != '\0');  // never left unset / empty
        mq::qwen4_set_df_attn_1pass_p29w4_override_for_test(-1);
        CHECK(mq::qwen4_df_attn_1pass_p29w4_enabled() == mq::qwen4_df_attn_1pass_p29w5_default(e));
        mq::qwen4_set_df_attn_1pass_p29w4_override_for_test(1);
        CHECK(mq::qwen4_df_attn_1pass_p29w4_enabled());
        mq::qwen4_set_df_attn_1pass_p29w4_override_for_test(0);
        CHECK(!mq::qwen4_df_attn_1pass_p29w4_enabled());
        mq::qwen4_set_df_attn_1pass_p29w4_override_for_test(-1);
    }
    std::printf("  [p29w5] KNOBS (TP2 body default on, ATTN_1PASS opt-in, shard / slice predicates): %s\n",
                g_failures == f0 ? "PASS" : "FAIL");
    return g_failures == f0;
}

// ------------------------------------------------------------------------------------------------------------------ COPY
void copy_ref(const std::vector<uint8_t>& src, std::vector<uint8_t>* dst, const k5::Tp2CopyRowsP29W5& a, uint64_t src_base,
              uint64_t dst_base) {
    for (uint32_t p = 0; p < a.planes; ++p) {
        for (uint32_t i = 0; i < a.rows; ++i) {
            const uint64_t sr = a.src_ring != 0u ? (uint64_t(a.src_row0) + i) % a.src_ring : uint64_t(a.src_row0) + i;
            const uint64_t dr = a.dst_ring != 0u ? (uint64_t(a.dst_row0) + i) % a.dst_ring : uint64_t(a.dst_row0) + i;
            const uint64_t so = src_base + p * a.src_plane_stride + sr * a.src_row_pitch + a.src_col_off;
            const uint64_t d  = dst_base + p * a.dst_plane_stride + dr * a.dst_row_pitch + a.dst_col_off;
            for (uint64_t b = 0; b < a.row_bytes; ++b) (*dst)[d + b] = src[so + b];
        }
    }
}

bool copy_test() {
    const int f0 = g_failures;
    Rng       rg(0x29A5u);
    struct Case {
        const char* name;
        uint64_t    src_off, dst_off;  // base offsets (alignment probes)
        k5::Tp2CopyRowsP29W5 a;
    };
    // (src_plane_stride, dst_plane_stride, src_row_pitch, dst_row_pitch, src_col_off, dst_col_off, row_bytes, src_row0, dst_row0,
    //  src_ring, dst_ring, rows, planes)
    const auto mk = [](const char* name, uint64_t so, uint64_t dof, uint64_t sps, uint64_t dps, uint64_t srp, uint64_t drp,
                       uint64_t sco, uint64_t dco, uint64_t rb, uint32_t sr0, uint32_t dr0, uint32_t sring, uint32_t dring,
                       uint32_t rows, uint32_t planes) {
        Case c{name, so, dof, {}};
        c.a.src_plane_stride = sps;
        c.a.dst_plane_stride = dps;
        c.a.src_row_pitch    = srp;
        c.a.dst_row_pitch    = drp;
        c.a.src_col_off      = sco;
        c.a.dst_col_off      = dco;
        c.a.row_bytes        = rb;
        c.a.src_row0         = sr0;
        c.a.dst_row0         = dr0;
        c.a.src_ring         = sring;
        c.a.dst_ring         = dring;
        c.a.rows             = rows;
        c.a.planes           = planes;
        return c;
    };
    const std::vector<Case> cases = {
        mk("16B column slice", 0u, 0u, 0u, 0u, 1024u, 512u, 512u, 0u, 512u, 0u, 0u, 0u, 0u, 64u, 1u),
        mk("4B rows", 4u, 8u, 0u, 0u, 20u, 16u, 4u, 4u, 12u, 0u, 0u, 0u, 0u, 33u, 1u),
        mk("1B rows, 2 planes", 3u, 1u, 13u * 21u, 9u * 21u + 5u, 13u, 9u, 3u, 0u, 7u, 0u, 0u, 0u, 0u, 21u, 2u),
        // KV mirror, rank 0: head block 0 of a [37, 2 x 256 B] full ring -> [37, 256 B] half ring, rows 30.. (wrap), 3 planes
        mk("ring -> half ring (wrap)", 0u, 0u, 37u * 512u, 37u * 256u, 512u, 256u, 0u, 0u, 256u, 30u, 30u, 37u, 37u, 12u, 3u),
        // KV mirror, pack: head block 1 -> packed [3][12][256 B]
        mk("ring -> packed (wrap)", 0u, 0u, 37u * 512u, 12u * 256u, 512u, 256u, 256u, 0u, 256u, 30u, 0u, 37u, 0u, 12u, 3u),
        // KV mirror, rank 1: packed -> half ring rows 30.. (wrap)
        mk("packed -> half ring (wrap)", 0u, 0u, 12u * 256u, 37u * 256u, 256u, 256u, 0u, 0u, 256u, 0u, 30u, 0u, 37u, 12u, 3u),
    };
    uint64_t launches = 0u;
    mq::qwen4_reset_df_tp2_copy_p29w5_launches_for_test();
    for (const Case& c : cases) {
        const uint64_t       sb = c.src_off + 64u * 1024u, db = c.dst_off + 64u * 1024u;
        std::vector<uint8_t> hs(sb);
        for (uint8_t& x : hs) x = static_cast<uint8_t>(rg.u64() >> 56);
        const DeviceBuffer   ds  = dup(hs);
        const DeviceBuffer   dd  = filled(db, 0xA5u);
        k5::Tp2CopyRowsP29W5 a   = c.a;
        a.src                    = static_cast<const uint8_t*>(ds.dev_ptr()) + c.src_off;
        a.dst                    = static_cast<uint8_t*>(dd.dev_ptr()) + c.dst_off;
        std::vector<uint8_t> ref(db, 0xA5u);
        copy_ref(hs, &ref, c.a, c.src_off, c.dst_off);
        CHECK(k5::launch_dflash_tp2_copy_rows_p29w5(gpu.st->native_handle(), a) == 0);
        ++launches;
        sync();
        const bool ok = bytes_of(dd) == ref;
        if (!ok) std::fprintf(stderr, "  FAIL p29w5 copy %s\n", c.name);
        CHECK(ok);
    }
    // graph replay == eager (the ring mirror case), counter +1 at capture only
    {
        const Case&          c = cases[3];
        std::vector<uint8_t> hs(64u * 1024u);
        for (uint8_t& x : hs) x = static_cast<uint8_t>(rg.u64() >> 56);
        const DeviceBuffer   ds = dup(hs);
        const DeviceBuffer   dd = filled(64u * 1024u, 0xA5u);
        k5::Tp2CopyRowsP29W5 a  = c.a;
        a.src                   = ds.dev_ptr();
        a.dst                   = dd.dev_ptr();
        std::vector<uint8_t> ref(64u * 1024u, 0xA5u);
        copy_ref(hs, &ref, c.a, 0u, 0u);
        std::unique_ptr<HipGraphExec> g;
        CHECK_OK(gpu.st->begin_capture());
        const int32_t rc = k5::launch_dflash_tp2_copy_rows_p29w5(gpu.st->native_handle(), a);
        CHECK_OK(gpu.st->end_capture(&g));
        CHECK(rc == 0 && g != nullptr && g->valid());
        ++launches;
        for (uint32_t rep = 0; rep < 5u && g != nullptr; ++rep) {
            CHECK_OK(gpu.st->memset_async(dd.view(), 0xA5u, dd.size()));
            CHECK_OK(gpu.st->launch_graph(*g));
            sync();
            CHECK(bytes_of(dd) == ref);
        }
    }
    // invalid arguments: no launch
    {
        k5::Tp2CopyRowsP29W5 a;
        a.rows      = 1u;
        a.row_bytes = 16u;
        CHECK(k5::launch_dflash_tp2_copy_rows_p29w5(gpu.st->native_handle(), a) != 0);  // null pointers
        const DeviceBuffer d = dalloc(256u);
        a.src                = d.dev_ptr();
        a.dst                = d.dev_ptr();
        a.planes             = 70000u;
        CHECK(k5::launch_dflash_tp2_copy_rows_p29w5(gpu.st->native_handle(), a) != 0);  // planes > 65535
        a.planes = 1u;
        a.rows   = 0u;
        CHECK(k5::launch_dflash_tp2_copy_rows_p29w5(gpu.st->native_handle(), a) == 0);  // empty: no-op, no launch
    }
    CHECK(mq::qwen4_df_tp2_copy_p29w5_launches_for_test() == launches);
    std::printf("  [p29w5] COPY strided rows / planes / ring wrap == host (%zu cases, 5-replay HipGraph, invalid): %s\n", cases.size(),
                g_failures == f0 ? "PASS" : "FAIL");
    return g_failures == f0;
}

// ------------------------------------------------------------------------------------------------------------------ SHARD
struct QMat {
    DeviceBuffer w, s;
    uint32_t     rows = 0, cols = 0, bits = 4;
};

QMat quantize(const std::vector<uint16_t>& bf, uint32_t rows, uint32_t cols, uint32_t bits) {
    QMat q;
    q.rows = rows;
    q.cols = cols;
    q.bits = bits;
    q.w    = filled(uint64_t(rows) * k5::p29w5_row_bytes_w(bits, cols), 0x5Au);
    q.s    = filled(uint64_t(rows) * k5::p29w5_row_bytes_s(cols), 0x5Au);
    const DeviceBuffer src = dup(bf);
    const int32_t      rc  = bits == 4u ? dq8::launch_quantize_weight_q4_0(gpu.st->native_handle(), src.dev_ptr(), q.w.dev_ptr(),
                                                                           q.s.dev_ptr(), rows, cols)
                                        : dq8::launch_quantize_weight_q8_0(gpu.st->native_handle(), src.dev_ptr(), q.w.dev_ptr(),
                                                                           q.s.dev_ptr(), rows, cols);
    CHECK(rc == 0);
    sync();
    return q;
}

std::vector<uint16_t> cols_of(const std::vector<uint16_t>& m, uint32_t rows, uint32_t cols, uint32_t c0, uint32_t kc) {
    std::vector<uint16_t> o(size_t(rows) * kc);
    for (uint32_t r = 0; r < rows; ++r) std::memcpy(&o[size_t(r) * kc], &m[size_t(r) * cols + c0], size_t(kc) * 2u);
    return o;
}

// Column slice of a quantized matrix through the drafter's copy kernel (== Qwen4DFlashDrafter::tp2_build_p29w5's cols_into).
QMat slice_cols(const QMat& q, uint32_t c0, uint32_t kc) {
    QMat o;
    o.rows = q.rows;
    o.cols = kc;
    o.bits = q.bits;
    o.w    = filled(uint64_t(q.rows) * k5::p29w5_row_bytes_w(q.bits, kc), 0x33u);
    o.s    = filled(uint64_t(q.rows) * k5::p29w5_row_bytes_s(kc), 0x33u);
    CHECK(k5::p29w5_col_slice_ok(q.bits, q.rows, q.cols, c0, kc));
    const auto run = [&](const DeviceBuffer& src, const DeviceBuffer& dst, const k5::Tp2SliceP29W5& sl) {
        k5::Tp2CopyRowsP29W5 a;
        a.src           = static_cast<const uint8_t*>(src.dev_ptr()) + sl.src_off;
        a.dst           = dst.dev_ptr();
        a.src_row_pitch = sl.src_pitch;
        a.dst_row_pitch = sl.dst_pitch;
        a.row_bytes     = sl.row_bytes;
        a.rows          = sl.rows;
        CHECK(k5::launch_dflash_tp2_copy_rows_p29w5(gpu.st->native_handle(), a) == 0);
    };
    run(q.w, o.w, k5::p29w5_col_slice_w(q.bits, q.rows, q.cols, c0, kc));
    run(q.s, o.s, k5::p29w5_col_slice_s(q.bits, q.rows, q.cols, c0, kc));
    sync();
    return o;
}

// y [M, N] BF16 = linear(quant_act(x [M, K]), q)
std::vector<uint16_t> linear(const QMat& q, const std::vector<uint16_t>& x, uint32_t M) {
    const DeviceBuffer dx  = dup(x);
    const DeviceBuffer a8  = dalloc(dq8::q8_act_bytes(M, q.cols));
    const DeviceBuffer as  = dalloc(dq8::q8_act_scale_bytes(M, q.cols));
    const DeviceBuffer out = dalloc(uint64_t(M) * q.rows * 2u);
    void* const        hs  = gpu.st->native_handle();
    CHECK(dq8::launch_quantize_act_q8_0(hs, dx.dev_ptr(), a8.dev_ptr(), as.dev_ptr(), M, q.cols) == 0);
    const int32_t rc = q.bits == 4u
                           ? d29::launch_linear_q4_0_p29(hs, a8.dev_ptr(), as.dev_ptr(), q.w.dev_ptr(), q.s.dev_ptr(), out.dev_ptr(), M,
                                                         q.rows, q.cols)
                           : dq8::launch_linear_q8_0(hs, a8.dev_ptr(), as.dev_ptr(), q.w.dev_ptr(), q.s.dev_ptr(), out.dev_ptr(), M,
                                                     q.rows, q.cols);
    CHECK(rc == 0);
    sync();
    return dl<uint16_t>(out.view(), size_t(M) * q.rows);
}

std::vector<uint16_t> bf16_sum(const std::vector<uint16_t>& a, const std::vector<uint16_t>& b) {
    std::vector<uint16_t> o(a.size());
    for (size_t i = 0; i < a.size(); ++i) o[i] = f2b(b2f(a[i]) + b2f(b[i]));  // == the AllReduce: F32 sum, one RNE
    return o;
}

// rel-L2 within tol and per-row top-1 equal (or the two candidates within 1 % of the row's max magnitude: a genuine near tie).
bool close_top1(const std::vector<uint16_t>& got, const std::vector<uint16_t>& ref, uint32_t M, uint32_t N, double tol,
                const char* what) {
    std::vector<double> g(got.size()), r(ref.size());
    for (size_t i = 0; i < got.size(); ++i) g[i] = double(b2f(got[i]));
    for (size_t i = 0; i < ref.size(); ++i) r[i] = double(b2f(ref[i]));
    const double rel = rel_l2(g.data(), r.data(), g.size());
    bool         ok  = std::isfinite(rel) && rel < tol;
    for (uint32_t m = 0; m < M; ++m) {
        const double* gr = &g[size_t(m) * N];
        const double* rr = &r[size_t(m) * N];
        const size_t  ig = size_t(std::max_element(gr, gr + N) - gr), ir = size_t(std::max_element(rr, rr + N) - rr);
        double        mx = 0.0;
        for (uint32_t n = 0; n < N; ++n) mx = std::max(mx, std::fabs(rr[n]));
        if (ig != ir && std::fabs(rr[ig] - rr[ir]) > 0.01 * mx) ok = false;
    }
    std::printf("  %s %-54s rel_l2=%.3g\n", ok ? "ok  " : "FAIL", what, rel);
    return ok;
}

bool shard_test() {
    const int f0 = g_failures;
    Rng       rg(0x29B5u);
    constexpr uint32_t M = 8u;
    for (const uint32_t bits : {4u, 8u}) {
        // column shards: o_proj-like [512, 2048] (2 x 1024) and down-like [256, 6144] (2 x 3072)
        const struct {
            uint32_t N, K;
        } shapes[] = {{512u, 2048u}, {256u, 6144u}};
        for (const auto& sh : shapes) {
            const std::vector<uint16_t> W  = rand_bf16(rg, size_t(sh.N) * sh.K, 0.05);
            const std::vector<uint16_t> X  = rand_bf16(rg, size_t(M) * sh.K, 1.0);
            const QMat                  qf = quantize(W, sh.N, sh.K, bits);
            const uint32_t              kc = sh.K / 2u;
            std::vector<uint16_t>       part[2];
            for (uint32_t r = 0; r < 2u; ++r) {
                const QMat qs = slice_cols(qf, r * kc, kc);
                const QMat qd = quantize(cols_of(W, sh.N, sh.K, r * kc, kc), sh.N, kc, bits);  // direct quantization of the slice
                const bool eq = bytes_of(qs.w) == bytes_of(qd.w) && bytes_of(qs.s) == bytes_of(qd.s);
                if (!eq) std::fprintf(stderr, "  FAIL p29w5 col slice bits %u [%u, %u] rank %u != direct\n", bits, sh.N, sh.K, r);
                CHECK(eq);
                part[r] = linear(qs, cols_of(X, M, sh.K, r * kc, kc), M);
            }
            const std::vector<uint16_t> full = linear(qf, X, M);
            char                        name[96];
            std::snprintf(name, sizeof(name), "col-shard sum == full (bits %u, [%u, %u])", bits, sh.N, sh.K);
            CHECK(close_top1(bf16_sum(part[0], part[1]), full, M, sh.N, 2e-2, name));
        }
        // row shards: q|k|v-like [2560, 2048] rows {q [r 1024, +1024), k [2048 + r 128, +128), v [2304 + r 128, +128)}
        {
            constexpr uint32_t N = 2560u, K = 2048u;
            const std::vector<uint16_t> W  = rand_bf16(rg, size_t(N) * K, 0.05);
            const QMat                  qf = quantize(W, N, K, bits);
            const uint64_t              rbw = k5::p29w5_row_bytes_w(bits, K), rbs = k5::p29w5_row_bytes_s(K);
            const auto                  wf = bytes_of(qf.w), sf = bytes_of(qf.s);
            for (uint32_t r = 0; r < 2u; ++r) {
                const uint32_t ranges[3][2] = {{r * 1024u, 1024u}, {2048u + r * 128u, 128u}, {2304u + r * 128u, 128u}};
                std::vector<uint16_t> Wr;
                std::vector<uint8_t>  ws, ss;
                for (const auto& rg2 : ranges) {
                    CHECK(k5::p29w5_row_slice_ok(N, rg2[0], rg2[1]));
                    Wr.insert(Wr.end(), W.begin() + ptrdiff_t(size_t(rg2[0]) * K), W.begin() + ptrdiff_t(size_t(rg2[0] + rg2[1]) * K));
                    ws.insert(ws.end(), wf.begin() + ptrdiff_t(rg2[0] * rbw), wf.begin() + ptrdiff_t((rg2[0] + rg2[1]) * rbw));
                    ss.insert(ss.end(), sf.begin() + ptrdiff_t(rg2[0] * rbs), sf.begin() + ptrdiff_t((rg2[0] + rg2[1]) * rbs));
                }
                const QMat qd = quantize(Wr, 1280u, K, bits);
                const bool eq = ws == bytes_of(qd.w) && ss == bytes_of(qd.s);
                if (!eq) std::fprintf(stderr, "  FAIL p29w5 row slice bits %u rank %u != direct\n", bits, r);
                CHECK(eq);
            }
        }
    }
    std::printf("  [p29w5] SHARD Q4_0 / Q8_0 column + row slices == direct quantization, partial sums == full: %s\n",
                g_failures == f0 ? "PASS" : "FAIL");
    return g_failures == f0;
}

// ------------------------------------------------------------------------------------------------------------------ MLP
// One MLP sub-layer: out = down(SwiGLU(gate|up(c))). TP == 1 = the drafter's fused Q4_0 path (or the Q8_0 path); TP == 2 emulated.
std::vector<uint16_t> mlp(const QMat& gu, const QMat& down, const std::vector<uint16_t>& c, uint32_t M, uint32_t I, uint32_t H) {
    void* const        hs  = gpu.st->native_handle();
    const DeviceBuffer dc  = dup(c);
    const DeviceBuffer a8  = dalloc(dq8::q8_act_bytes(M, std::max(H, I)));
    const DeviceBuffer as  = dalloc(dq8::q8_act_scale_bytes(M, std::max(H, I)));
    const DeviceBuffer mid = dalloc(std::max<uint64_t>(uint64_t(M) * I * 2u, dq8::q8_act_bytes(M, I)));
    const DeviceBuffer up  = dalloc(std::max<uint64_t>(uint64_t(M) * I * 2u, dq8::q8_act_scale_bytes(M, I)));
    const DeviceBuffer out = dalloc(uint64_t(M) * H * 2u);
    CHECK(dq8::launch_quantize_act_q8_0(hs, dc.dev_ptr(), a8.dev_ptr(), as.dev_ptr(), M, H) == 0);
    if (gu.bits == 4u) {
        CHECK(d29::launch_swiglu_gu_q4_0_to_q8_p29(hs, a8.dev_ptr(), as.dev_ptr(), gu.w.dev_ptr(), gu.s.dev_ptr(), mid.dev_ptr(),
                                                   up.dev_ptr(), M, I, H) == 0);
        CHECK(d29::launch_linear_q4_0_p29(hs, mid.dev_ptr(), up.dev_ptr(), down.w.dev_ptr(), down.s.dev_ptr(), out.dev_ptr(), M, H, I) ==
              0);
    } else {
        CHECK(dq8::launch_swiglu_gu_q8_0(hs, a8.dev_ptr(), as.dev_ptr(), gu.w.dev_ptr(), gu.s.dev_ptr(), mid.dev_ptr(), M, I, H) == 0);
        CHECK(dq8::launch_quantize_act_q8_0(hs, mid.dev_ptr(), a8.dev_ptr(), as.dev_ptr(), M, I) == 0);
        CHECK(dq8::launch_linear_q8_0(hs, a8.dev_ptr(), as.dev_ptr(), down.w.dev_ptr(), down.s.dev_ptr(), out.dev_ptr(), M, H, I) == 0);
    }
    sync();
    return dl<uint16_t>(out.view(), size_t(M) * H);
}

bool mlp_test() {
    const int          f0 = g_failures;
    Rng                rg(0x29C5u);
    constexpr uint32_t M = 8u, H = 2048u, I = 2048u, Ih = I / 2u;  // I / 2 % 512 == 0 (the drafter's shard contract)
    for (const uint32_t bits : {4u, 8u}) {
        const std::vector<uint16_t> GU = rand_bf16(rg, size_t(2u * I) * H, 0.03);  // [gate rows | up rows]
        const std::vector<uint16_t> DN = rand_bf16(rg, size_t(H) * I, 0.03);
        const std::vector<uint16_t> C  = rand_bf16(rg, size_t(M) * H, 1.0);
        const QMat                  gu = quantize(GU, 2u * I, H, bits);
        const QMat                  dn = quantize(DN, H, I, bits);
        const std::vector<uint16_t> full = mlp(gu, dn, C, M, I, H);
        std::vector<uint16_t>       part[2];
        for (uint32_t r = 0; r < 2u; ++r) {
            // gate rows [r Ih, +Ih) | up rows [I + r Ih, +Ih), assembled from the quantized full matrix (row slices)
            QMat           gr;
            gr.rows              = 2u * Ih;
            gr.cols              = H;
            gr.bits              = bits;
            const uint64_t rbw   = k5::p29w5_row_bytes_w(bits, H), rbs = k5::p29w5_row_bytes_s(H);
            gr.w                 = dalloc(uint64_t(gr.rows) * rbw);
            gr.s                 = dalloc(uint64_t(gr.rows) * rbs);
            const uint32_t r0[2] = {r * Ih, I + r * Ih};
            for (uint32_t h = 0; h < 2u; ++h) {
                CHECK_OK(gpu.st->copy_d2d_async(gu.w.view(uint64_t(r0[h]) * rbw, uint64_t(Ih) * rbw),
                                                gr.w.view(uint64_t(h) * Ih * rbw, uint64_t(Ih) * rbw), uint64_t(Ih) * rbw));
                CHECK_OK(gpu.st->copy_d2d_async(gu.s.view(uint64_t(r0[h]) * rbs, uint64_t(Ih) * rbs),
                                                gr.s.view(uint64_t(h) * Ih * rbs, uint64_t(Ih) * rbs), uint64_t(Ih) * rbs));
            }
            sync();
            part[r] = mlp(gr, slice_cols(dn, r * Ih, Ih), C, M, Ih, H);
        }
        char name[96];
        std::snprintf(name, sizeof(name), "TP2 MLP (gate|up rows + down cols) == TP1 (bits %u)", bits);
        CHECK(close_top1(bf16_sum(part[0], part[1]), full, M, H, 2e-2, name));
    }
    std::printf("  [p29w5] MLP sub-layer TP == 2 split == TP == 1 (Q4_0 fused + Q8_0): %s\n", g_failures == f0 ? "PASS" : "FAIL");
    return g_failures == f0;
}

// ------------------------------------------------------------------------------------------------------------------ AR (2 GPUs)
bool ar_test() {
    const int                  f0 = g_failures;
    std::unique_ptr<HipDevice> dev1;
    const Status               cs = HipDevice::create(1, 16ULL << 20, &dev1);
    CHECK_OK(gpu.dev->set_current());
    if (!cs.ok() || dev1 == nullptr) {
        std::printf("  [p29w5] AR dual-GPU: SKIPPED (< 2 HIP devices: %s) => PASS\n", cs.message.c_str());
        return true;
    }
    const int32_t id0 = gpu.dev->caps().device_id;
    const int32_t id1 = dev1->caps().device_id;
    bool          c01 = false, c10 = false;
    CHECK_OK(gpu.dev->can_access_peer(id1, &c01));
    CHECK_OK(dev1->can_access_peer(id0, &c10));
    if (!c01 || !c10) {
        std::printf("  [p29w5] AR dual-GPU: SKIPPED (P2P unavailable 0->1 %d, 1->0 %d) => PASS\n", int(c01), int(c10));
        CHECK_OK(gpu.dev->set_current());
        return true;
    }
    CHECK_OK(gpu.dev->enable_peer_access(id1));
    CHECK_OK(dev1->enable_peer_access(id0));
    constexpr uint32_t B = 8u, H = 2048u;
    constexpr uint64_t n = uint64_t(B) * H, bytes = n * 2u;
    HipStream&         s0 = *gpu.st;
    HipStream&         s1 = dev1->compute_stream();
    {
        kp::P2PAllReduceState a0, a1;
        CHECK_OK(kp::p2p_allreduce_create(*gpu.dev, 0, bytes, 1u, &a0));
        CHECK_OK(dev1->set_current());
        CHECK_OK(kp::p2p_allreduce_create(*dev1, 1, bytes, 1u, &a1));
        CHECK_OK(gpu.dev->set_current());
        CHECK_OK(kp::p2p_allreduce_connect(a0, a1));
        a0.spin_limit = kSpin;
        a1.spin_limit = kSpin;

        Rng                   rg(0x29D5u);
        std::vector<uint16_t> x0 = rand_bf16(rg, n, 1.0), x1 = rand_bf16(rg, n, 1.0);
        x0[0]                    = 0x8000u;  // -0.0: the broadcast canonicalizes it to +0.0
        DeviceBuffer b0, b1, z1;
        CHECK_OK(gpu.dev->alloc_device(bytes, &b0));
        CHECK_OK(dev1->set_current());
        CHECK_OK(dev1->alloc_device(bytes, &b1));
        CHECK_OK(dev1->alloc_device(bytes, &z1));
        CHECK_OK(s1.memset_async(z1.view(), 0u, bytes));
        CHECK_OK(s1.synchronize());
        CHECK_OK(gpu.dev->set_current());
        const auto args = [&](const DeviceBuffer& in, const DeviceBuffer& out) {
            kp::P2PAllReduceArgs a;
            a.input     = in.view(0, bytes);
            a.output    = out.view(0, bytes);
            a.num_elems = n;
            a.in_dtype  = kp::P2PDType::BF16;
            a.out_dtype = kp::P2PDType::BF16;
            return a;
        };
        const auto up0 = [&](const std::vector<uint16_t>& v) {
            CHECK_OK(gpu.dev->set_current());
            CHECK_OK(s0.upload_sync(v.data(), b0.view(), bytes));
        };
        const auto up1 = [&](const std::vector<uint16_t>& v) {
            CHECK_OK(dev1->set_current());
            CHECK_OK(s1.upload_sync(v.data(), b1.view(), bytes));
            CHECK_OK(gpu.dev->set_current());
        };
        const auto get = [&](uint32_t r) {
            std::vector<uint16_t> v(n);
            if (r == 0u) {
                CHECK_OK(gpu.dev->set_current());
                CHECK_OK(s0.download_sync(b0.view(), v.data(), bytes));
            } else {
                CHECK_OK(dev1->set_current());
                CHECK_OK(s1.download_sync(b1.view(), v.data(), bytes));
                CHECK_OK(gpu.dev->set_current());
            }
            return v;
        };
        const auto errs = [&]() {
            uint32_t e0 = 1u, e1 = 1u;
            CHECK_OK(gpu.dev->set_current());
            CHECK_OK(kp::p2p_allreduce_read_error(s0, a0, &e0));
            CHECK_OK(dev1->set_current());
            CHECK_OK(kp::p2p_allreduce_read_error(s1, a1, &e1));
            CHECK_OK(gpu.dev->set_current());
            return e0 == 0u && e1 == 0u;
        };
        // (a) eager sum, in place on both ranks
        up0(x0);
        up1(x1);
        CHECK_OK(kp::launch_p2p_allreduce(s0, a0, args(b0, b0)));
        CHECK_OK(dev1->set_current());
        CHECK_OK(kp::launch_p2p_allreduce(s1, a1, args(b1, b1)));
        CHECK_OK(s1.synchronize());
        CHECK_OK(gpu.dev->set_current());
        CHECK_OK(s0.synchronize());
        const std::vector<uint16_t> ref_sum = bf16_sum(x0, x1);
        const bool                  ok_sum  = get(0u) == ref_sum && get(1u) == ref_sum && errs();
        CHECK(ok_sum);
        // (b) block-input broadcast: rank 0 in place, rank 1 contributes its zero block
        up0(x0);
        CHECK_OK(kp::launch_p2p_allreduce(s0, a0, args(b0, b0)));
        CHECK_OK(dev1->set_current());
        CHECK_OK(kp::launch_p2p_allreduce(s1, a1, args(z1, b1)));
        CHECK_OK(s1.synchronize());
        CHECK_OK(gpu.dev->set_current());
        CHECK_OK(s0.synchronize());
        std::vector<uint16_t> ref_b(n);
        for (uint64_t i = 0; i < n; ++i) ref_b[i] = f2b(b2f(x0[i]) + 0.0f);
        const bool ok_b = get(0u) == ref_b && get(1u) == ref_b && ref_b[0] == 0u && errs();
        CHECK(ok_b);
        // (c) paired graphs: 11 in-place AllReduces (the drafter's 1 + 2 L at L = 5), replayed 3x
        constexpr uint32_t kChain = 11u;
        std::unique_ptr<HipGraphExec> g0, g1;
        CHECK_OK(gpu.dev->set_current());
        CHECK_OK(s0.begin_capture());
        for (uint32_t i = 0; i < kChain; ++i) CHECK_OK(kp::launch_p2p_allreduce(s0, a0, args(b0, b0)));
        CHECK_OK(s0.end_capture(&g0));
        CHECK_OK(dev1->set_current());
        CHECK_OK(s1.begin_capture());
        for (uint32_t i = 0; i < kChain; ++i) CHECK_OK(kp::launch_p2p_allreduce(s1, a1, args(b1, b1)));
        CHECK_OK(s1.end_capture(&g1));
        CHECK_OK(gpu.dev->set_current());
        bool ok_g = g0 != nullptr && g1 != nullptr && g0->valid() && g1->valid();
        for (uint32_t rep = 0; rep < 3u && ok_g; ++rep) {
            std::vector<uint16_t> v0 = rand_bf16(rg, n, 0.25), v1 = rand_bf16(rg, n, 0.25);
            up0(v0);
            up1(v1);
            std::vector<uint16_t> ref = bf16_sum(v0, v1);
            for (uint32_t i = 1; i < kChain; ++i) ref = bf16_sum(ref, ref);
            CHECK_OK(s0.launch_graph(*g0));
            CHECK_OK(dev1->set_current());
            CHECK_OK(s1.launch_graph(*g1));
            CHECK_OK(s1.synchronize());
            CHECK_OK(gpu.dev->set_current());
            CHECK_OK(s0.synchronize());
            const bool same = get(0u) == ref && get(1u) == ref && errs();
            if (!same) std::fprintf(stderr, "  FAIL p29w5 paired AllReduce chain replay %u\n", rep);
            ok_g = ok_g && same;
        }
        CHECK(ok_g);
        std::printf("  [p29w5] AR dual-GPU BF16 [8, 2048] (eager sum, zero-contribution broadcast, 11-call paired HipGraph x3): %s\n",
                    ok_sum && ok_b && ok_g ? "PASS" : "FAIL");
        CHECK_OK(kp::p2p_allreduce_reset(s0, a0, s1, a1));
    }
    CHECK_OK(gpu.dev->set_current());
    return g_failures == f0;
}

// ------------------------------------------------------------------------------------------------------------------ entry
bool run_all() {
    Guard     guard;
    const int f0 = g_failures;
    std::printf("[p29w5] DFlash2 TP == 2 sharded body (knobs, copy kernel, weight shards, MLP split, in-graph AllReduce)\n");
    knob_test();
    copy_test();
    shard_test();
    mlp_test();
    ar_test();
    sync();
    return g_failures == f0;
}

} // namespace p29w5_tp2_test

[[maybe_unused]] inline bool qwen4_p29w5_dflash_tp2_gpu_test() { return p29w5_tp2_test::run_all(); }
[[maybe_unused]] inline bool run_p29w5_dflash_tp2_tests() { return qwen4_p29w5_dflash_tp2_gpu_test(); }
