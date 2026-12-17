// [P16-W16] Decode launch-reduction unit tests (included inside the anonymous namespace of test_qwen4_kernels_gpu.cpp, AFTER the
// harness helpers it uses: `gpu`, `dalloc`, `dup`, `dl`, `upload_bytes`, `sync`, `CHECK`, `CHECK_OK`, `check_bits`, `Rng`,
// `rand_bf16`, `uni_bf16`, `make_batch`; and after test_p16_w15_router_df.inc). Entry point: `p16w16_dec_fuse_test()`.
//   A. MAGNETO_Q4_QSA_FUSE_W16 (`k_qsa_update_fused_w16`: norm_rope + compress + pending in ONE launch, T <= 16):
//      knob / override (-1/0/1) / default-on / launch counter (+1 per fused launch, +0 for T = 17 and when off); 0-bit-diff of
//      iq_out, ik_out, ik_pending (all slots), ik_groups (all slots), scores, sel_idx, sel_count vs the legacy 3-kernel path on
//      pre-populated (non-zero) pending / groups, T in {1, 2, 4, 8, 16, 17}, start positions crossing 4-token group boundaries
//      and wrapping the 16-entry ring (incl. T = 16 at 4g + 1: the in-batch pending store that hits the ring slot an EARLIER
//      token's compress reads), ctx = 4096 (score + select run) and positions > 2051; multi-sequence batches (2 / 4 / 8 slots,
//      slot = -1 / pos = -1 rows, T > 16 fallback); HipGraph capture (counter +1) + 3 replays with fresh iqk / tok_pos / tok_slot
//      == eager legacy.
//   B. launch_qsa_index_and_select_ex(skip_select): ctx <= 2051 leaves scores / sel_idx / sel_count untouched (poison intact)
//      with every other output 0-bit-diff; ctx > 2051 still scores + selects (0-bit-diff vs skip_select == false).
//   C. MAGNETO_Q4_DFLASH_FUSE_W16 (`k_dflash_q8::launch_dflash_block_attn_q8`, + launch_dflash_rmsnorm_q8_w16): knob / override /
//      default-on / counter; a8 [Mpad, q_dim] + a8s [Mpad / 16][q_dim / 32][16] (padded rows, pre-poisoned 0xA5) 0-bit-diff vs
//      k_dflash::hip_launch_dflash_block_attn + launch_quantize_act_q8_0 for B in {1, 4, 8, 12, 16}, splits 1 / 4 / 8 / 16 with
//      device step params and the nullptr (re-chosen splits) launcher, short / long / ring-wrapping contexts, causal and not,
//      all-zero V (d == 0 groups), optional BF16 out_attn == core; invalid arguments (no launch, no counter bump); in-place
//      rmsnorm_q8_w16 == hip_launch_dflash_rmsnorm + quant_act; HipGraph capture + 2 replays with updated DFlashStepParamsDev
//      and q == eager == unfused.

} // namespace

namespace magneto::qwen4 {

Status launch_qsa_index_and_select_ex(HipStream& stream, const Q4Batch& batch, const QsaDims& dims, const DeviceView& iqk_raw,
                                      const DeviceView& q_ln_w, const DeviceView& k_ln_w, const QsaBuffers& bufs,
                                      const DeviceView& iq_out, const DeviceView& ik_out, const DeviceView& scores,
                                      const DeviceView& sel_idx, const DeviceView& sel_count, uint32_t max_ctx_tokens, float eps,
                                      bool skip_select);
bool     qsa_fuse_w16_enabled() noexcept;
void     qsa_set_fuse_w16_override_for_test(int mode);
uint64_t qsa_fuse_w16_launches_for_test();
void     qsa_reset_fuse_w16_launches_for_test();

} // namespace magneto::qwen4

namespace {

constexpr uint32_t kP16W16Slots = 8u;
constexpr uint32_t kP16W16MaxG  = 1100u;  // 4400 tokens of keys per slot

struct P16W16QsaCase {
    std::string          name;
    std::vector<int32_t> pos, slot;
    uint32_t             ctx = 4096u;  // max_ctx_tokens
};

struct P16W16QsaOut {
    std::vector<uint16_t> iq, ik, pend, grp;
    std::vector<float>    scores;
    std::vector<int32_t>  sel, cnt;
};

struct P16W16QsaState {
    std::vector<uint16_t> pend, grp, qlw, klw;
};

P16W16QsaOut p16w16_qsa_run(const P16W16QsaCase& c, const std::vector<uint16_t>& iqk, const P16W16QsaState& st, int fuse_mode,
                            bool skip_select) {
    qsa_set_fuse_w16_override_for_test(fuse_mode);
    const size_t   T       = c.pos.size();
    const uint32_t pend_st = kQ4QsaPendingSlots * 256u;
    const uint64_t grp_st  = uint64_t(kP16W16MaxG) * 256u;
    auto           b       = make_batch({0, static_cast<int32_t>(T)}, {-1}, std::vector<int32_t>(T, -1), c.pos, c.slot);
    auto           diqk = dup(iqk), dqlw = dup(st.qlw), dklw = dup(st.klw);
    auto           dpend = dup(st.pend), dgrp = dup(st.grp);
    QsaBuffers     bufs;
    bufs.ik_pending = SlotStateView{dpend.view(), pend_st};
    bufs.ik_groups  = SlotStateView{dgrp.view(), grp_st};
    bufs.max_groups = kP16W16MaxG;
    auto diq = dalloc(T * 4u * 128u * 2u), dik = dalloc(T * 128u * 2u), dsc = dalloc(T * kP16W16MaxG * 4u);
    auto dsel = dalloc(T * kSelStride * 4u), dcnt = dalloc(T * 4u);
    CHECK_OK(gpu.st->memset_async(diq.view(), 0xA5, diq.size()));
    CHECK_OK(gpu.st->memset_async(dik.view(), 0xA5, dik.size()));
    CHECK_OK(gpu.st->memset_async(dsc.view(), 0xA5, dsc.size()));
    CHECK_OK(gpu.st->memset_async(dsel.view(), 0xA5, dsel.size()));
    CHECK_OK(gpu.st->memset_async(dcnt.view(), 0xA5, dcnt.size()));
    CHECK_OK(launch_qsa_index_and_select_ex(*gpu.st, b.b, QsaDims{}, diqk.view(), dqlw.view(), dklw.view(), bufs, diq.view(),
                                            dik.view(), dsc.view(), dsel.view(), dcnt.view(), c.ctx, 1e-6f, skip_select));
    sync();
    P16W16QsaOut o;
    o.iq     = dl<uint16_t>(diq.view(), T * 4u * 128u);
    o.ik     = dl<uint16_t>(dik.view(), T * 128u);
    o.pend   = dl<uint16_t>(dpend.view(), st.pend.size());
    o.grp    = dl<uint16_t>(dgrp.view(), st.grp.size());
    o.scores = dl<float>(dsc.view(), T * kP16W16MaxG);
    o.sel    = dl<int32_t>(dsel.view(), T * kSelStride);
    o.cnt    = dl<int32_t>(dcnt.view(), T);
    return o;
}

void p16w16_qsa_compare(const std::string& tag, const P16W16QsaOut& a, const P16W16QsaOut& b, bool with_select) {
    check_bits(("p16w16 qsa iq_out " + tag).c_str(), a.iq.data(), b.iq.data(), a.iq.size() * 2u);
    check_bits(("p16w16 qsa ik_out " + tag).c_str(), a.ik.data(), b.ik.data(), a.ik.size() * 2u);
    check_bits(("p16w16 qsa ik_pending " + tag).c_str(), a.pend.data(), b.pend.data(), a.pend.size() * 2u);
    check_bits(("p16w16 qsa ik_groups " + tag).c_str(), a.grp.data(), b.grp.data(), a.grp.size() * 2u);
    if (!with_select) return;
    check_bits(("p16w16 qsa scores " + tag).c_str(), a.scores.data(), b.scores.data(), a.scores.size() * 4u);
    check_bits(("p16w16 qsa sel_idx " + tag).c_str(), a.sel.data(), b.sel.data(), a.sel.size() * 4u);
    check_bits(("p16w16 qsa sel_count " + tag).c_str(), a.cnt.data(), b.cnt.data(), a.cnt.size() * 4u);
}

[[maybe_unused]] void p16w16_test_qsa() {
    std::printf("[p16-w16] QSA_FUSE_W16 (k_qsa_update_fused_w16) + launch_qsa_index_and_select_ex(skip_select): 0-bit-diff vs 3 kernels\n");

    qsa_set_fuse_w16_override_for_test(0);
    CHECK(!qsa_fuse_w16_enabled());
    qsa_set_fuse_w16_override_for_test(1);
    CHECK(qsa_fuse_w16_enabled());
    qsa_set_fuse_w16_override_for_test(-1);
    if (std::getenv("MAGNETO_Q4_QSA_FUSE_W16") == nullptr) CHECK(qsa_fuse_w16_enabled());

    Rng              rg(0x1616A001ULL);
    P16W16QsaState   st;
    st.pend = rand_bf16(rg, size_t(kP16W16Slots) * kQ4QsaPendingSlots * 128u, 1.0);   // non-zero history
    st.grp  = rand_bf16(rg, size_t(kP16W16Slots) * kP16W16MaxG * 128u, 1.0);
    st.qlw  = uni_bf16(rg, 128u, -0.5, 0.5);
    st.klw  = uni_bf16(rg, 128u, -0.5, 0.5);

    // ---- case list ----
    std::vector<P16W16QsaCase> cases;
    for (const uint32_t T : {1u, 2u, 4u, 8u, 16u, 17u}) {
        for (const int32_t p0 : {0, 1, 3, 4, 5, 13, 14, 2046, 2500, 4000}) {
            P16W16QsaCase c;
            c.name = "single-seq T=" + std::to_string(T) + " p0=" + std::to_string(p0);
            for (uint32_t i = 0; i < T; ++i) {
                c.pos.push_back(p0 + static_cast<int32_t>(i));
                c.slot.push_back(static_cast<int32_t>((p0 + T) % kP16W16Slots));
            }
            cases.push_back(std::move(c));
        }
    }
    {  // multi-sequence batches (deterministic LCG), mixed positions crossing group boundaries, inactive rows
        uint32_t     s   = 0x1616u;
        const auto   nxt = [&](uint32_t m) {
            s = s * 1664525u + 1013904223u;
            return (s >> 8) % m;
        };
        const int32_t starts[] = {0, 2, 3, 5, 14, 29, 2050, 2500};
        for (const uint32_t nseq : {2u, 4u, 8u}) {
            for (const uint32_t variant : {0u, 1u, 2u}) {  // 0 plain, 1 with inactive rows, 2 > 16 tokens (fallback)
                P16W16QsaCase c;
                c.name = "multi-seq nseq=" + std::to_string(nseq) + " variant=" + std::to_string(variant);
                for (uint32_t q = 0; q < nseq; ++q) {
                    const uint32_t len = (variant == 2u) ? 3u : 1u + nxt(2u);
                    const int32_t  p0  = starts[nxt(8u)];
                    for (uint32_t i = 0; i < len; ++i) {
                        c.pos.push_back(p0 + static_cast<int32_t>(i));
                        c.slot.push_back(static_cast<int32_t>(q));
                    }
                    if (variant == 1u && q == 0u) {  // inactive rows: slot = -1 and pos = -1
                        c.pos.push_back(7);
                        c.slot.push_back(-1);
                        c.pos.push_back(-1);
                        c.slot.push_back(static_cast<int32_t>(q + 1u));
                    }
                }
                if (variant == 2u && c.pos.size() <= 16u) {  // force the fallback path
                    for (uint32_t i = 0; c.pos.size() <= 16u; ++i) {
                        c.pos.push_back(100 + static_cast<int32_t>(i));
                        c.slot.push_back(-1);  // inactive padding rows (norm_rope only)
                    }
                }
                cases.push_back(std::move(c));
            }
        }
    }

    for (const P16W16QsaCase& c : cases) {
        const size_t T   = c.pos.size();
        const auto   iqk = rand_bf16(rg, T * 640u, 1.2);
        const auto   tag = "[" + c.name + "]";
        const auto   ref = p16w16_qsa_run(c, iqk, st, 0, false);
        qsa_reset_fuse_w16_launches_for_test();
        const auto fus = p16w16_qsa_run(c, iqk, st, 1, false);
        CHECK(qsa_fuse_w16_launches_for_test() == (T <= 16u ? 1u : 0u));
        p16w16_qsa_compare(tag, ref, fus, true);

        // ---- skip_select: ctx > 2051 still scores + selects; ctx <= 2051 leaves the selection outputs untouched ----
        P16W16QsaCase low = c;
        low.ctx           = 2051u;
        const auto lref   = p16w16_qsa_run(low, iqk, st, 1, false);
        const auto lskip  = p16w16_qsa_run(low, iqk, st, 1, true);
        p16w16_qsa_compare(tag + " skip ctx=2051", lref, lskip, false);
        {
            const std::vector<float>   pf(lskip.scores.size(), __builtin_bit_cast(float, 0xA5A5A5A5u));
            const std::vector<int32_t> pi(lskip.sel.size(), static_cast<int32_t>(0xA5A5A5A5u)),
                pc(lskip.cnt.size(), static_cast<int32_t>(0xA5A5A5A5u));
            check_bits(("p16w16 qsa skip scores untouched " + tag).c_str(), lskip.scores.data(), pf.data(), pf.size() * 4u);
            check_bits(("p16w16 qsa skip sel_idx untouched " + tag).c_str(), lskip.sel.data(), pi.data(), pi.size() * 4u);
            check_bits(("p16w16 qsa skip sel_count untouched " + tag).c_str(), lskip.cnt.data(), pc.data(), pc.size() * 4u);
        }
        const auto hskip = p16w16_qsa_run(c, iqk, st, 1, true);  // ctx = 4096 > 2051
        p16w16_qsa_compare(tag + " skip ctx=4096", ref, hskip, true);
    }
    qsa_set_fuse_w16_override_for_test(-1);

    // ---- counter: off => no bump ----
    {
        P16W16QsaCase c;
        c.name = "counter";
        for (int32_t i = 0; i < 4; ++i) {
            c.pos.push_back(5 + i);
            c.slot.push_back(0);
        }
        const auto iqk = rand_bf16(rg, 4u * 640u, 1.0);
        qsa_reset_fuse_w16_launches_for_test();
        (void)p16w16_qsa_run(c, iqk, st, 0, false);
        CHECK(qsa_fuse_w16_launches_for_test() == 0u);
        (void)p16w16_qsa_run(c, iqk, st, 1, false);
        CHECK(qsa_fuse_w16_launches_for_test() == 1u);
    }

    // ---- HipGraph: capture the fused launch ONCE (counter +1), replay 3x with fresh iqk / tok_pos / tok_slot == eager legacy ----
    {
        constexpr uint32_t T = 12u;
        P16W16QsaCase      c;
        c.name = "graph";
        c.ctx  = 4096u;
        for (uint32_t i = 0; i < T; ++i) {
            c.pos.push_back(5 + static_cast<int32_t>(i));
            c.slot.push_back(1);
        }
        const uint32_t pend_st = kQ4QsaPendingSlots * 256u;
        const uint64_t grp_st  = uint64_t(kP16W16MaxG) * 256u;
        auto           b       = make_batch({0, static_cast<int32_t>(T)}, {-1}, std::vector<int32_t>(T, -1), c.pos, c.slot);
        auto           diqk = dup(rand_bf16(rg, size_t(T) * 640u, 1.2)), dqlw = dup(st.qlw), dklw = dup(st.klw);
        auto           dpend = dup(st.pend), dgrp = dup(st.grp);
        QsaBuffers     bufs;
        bufs.ik_pending = SlotStateView{dpend.view(), pend_st};
        bufs.ik_groups  = SlotStateView{dgrp.view(), grp_st};
        bufs.max_groups = kP16W16MaxG;
        auto diq = dalloc(size_t(T) * 4u * 128u * 2u), dik = dalloc(size_t(T) * 128u * 2u),
             dsc = dalloc(size_t(T) * kP16W16MaxG * 4u);
        auto dsel = dalloc(size_t(T) * kSelStride * 4u), dcnt = dalloc(size_t(T) * 4u);
        const auto enqueue = [&]() {
            CHECK_OK(launch_qsa_index_and_select_ex(*gpu.st, b.b, QsaDims{}, diqk.view(), dqlw.view(), dklw.view(), bufs,
                                                    diq.view(), dik.view(), dsc.view(), dsel.view(), dcnt.view(), c.ctx, 1e-6f,
                                                    false));
        };
        const auto reset_state = [&]() {
            upload_bytes(dpend.view(), st.pend.data(), st.pend.size() * 2u);
            upload_bytes(dgrp.view(), st.grp.data(), st.grp.size() * 2u);
        };
        qsa_set_fuse_w16_override_for_test(1);
        qsa_reset_fuse_w16_launches_for_test();
        std::unique_ptr<HipGraphExec> exec;
        CHECK_OK(gpu.st->begin_capture());
        enqueue();
        CHECK_OK(gpu.st->end_capture(&exec));
        CHECK(qsa_fuse_w16_launches_for_test() == 1u);
        CHECK(exec != nullptr && exec->valid());
        if (exec != nullptr && exec->valid()) {
            for (int rep = 0; rep < 3; ++rep) {
                const int32_t p0 = 3 + 9 * rep;  // 3, 12, 21: group boundaries / ring wrap move every replay
                std::vector<int32_t> np, ns;
                for (uint32_t i = 0; i < T; ++i) {
                    np.push_back(p0 + static_cast<int32_t>(i));
                    ns.push_back(rep == 1 ? 2 : 1);
                }
                const auto nx = rand_bf16(rg, size_t(T) * 640u, 1.2);
                upload_bytes(diqk.view(), nx.data(), nx.size() * 2u);
                upload_bytes(b.b.tok_pos, np.data(), np.size() * 4u);
                upload_bytes(b.b.tok_slot, ns.data(), ns.size() * 4u);
                const auto grab = [&]() {
                    sync();
                    P16W16QsaOut o;
                    o.iq     = dl<uint16_t>(diq.view(), size_t(T) * 4u * 128u);
                    o.ik     = dl<uint16_t>(dik.view(), size_t(T) * 128u);
                    o.pend   = dl<uint16_t>(dpend.view(), st.pend.size());
                    o.grp    = dl<uint16_t>(dgrp.view(), st.grp.size());
                    o.scores = dl<float>(dsc.view(), size_t(T) * kP16W16MaxG);
                    o.sel    = dl<int32_t>(dsel.view(), size_t(T) * kSelStride);
                    o.cnt    = dl<int32_t>(dcnt.view(), size_t(T));
                    return o;
                };
                reset_state();
                CHECK_OK(gpu.st->launch_graph(*exec));
                const auto g = grab();
                qsa_set_fuse_w16_override_for_test(0);  // eager LEGACY 3-kernel path on the same inputs
                reset_state();
                enqueue();
                const auto e = grab();
                qsa_set_fuse_w16_override_for_test(1);
                p16w16_qsa_compare("graph replay " + std::to_string(rep) + " vs eager legacy", g, e, true);
            }
        }
        qsa_set_fuse_w16_override_for_test(-1);
    }

    // ---- skip_select validation: sel / scores may be EMPTY only when skip_select && ctx <= 2051 ----
    {
        P16W16QsaCase c;
        c.name = "validation";
        c.pos  = {5, 6};
        c.slot = {0, 0};
        const auto     iqk = rand_bf16(rg, 2u * 640u, 1.0);
        auto           b = make_batch({0, 2}, {-1}, {-1, -1}, c.pos, c.slot);
        auto           diqk = dup(iqk), dqlw = dup(st.qlw), dklw = dup(st.klw), dpend = dup(st.pend), dgrp = dup(st.grp);
        QsaBuffers     bufs;
        bufs.ik_pending = SlotStateView{dpend.view(), kQ4QsaPendingSlots * 256u};
        bufs.ik_groups  = SlotStateView{dgrp.view(), uint64_t(kP16W16MaxG) * 256u};
        bufs.max_groups = kP16W16MaxG;
        auto diq = dalloc(2u * 4u * 128u * 2u), dik = dalloc(2u * 128u * 2u);
        const DeviceView none{};
        CHECK(launch_qsa_index_and_select_ex(*gpu.st, b.b, QsaDims{}, diqk.view(), dqlw.view(), dklw.view(), bufs, diq.view(),
                                             dik.view(), none, none, none, 2051u, 1e-6f, true)
                  .ok());
        CHECK(!launch_qsa_index_and_select_ex(*gpu.st, b.b, QsaDims{}, diqk.view(), dqlw.view(), dklw.view(), bufs, diq.view(),
                                              dik.view(), none, none, none, 2051u, 1e-6f, false)
                   .ok());
        CHECK(!launch_qsa_index_and_select_ex(*gpu.st, b.b, QsaDims{}, diqk.view(), dqlw.view(), dklw.view(), bufs, diq.view(),
                                              dik.view(), none, none, none, 4096u, 1e-6f, true)
                   .ok());
        sync();
    }
}

// ---------------------------------------------------------------------------------------------------------------------

[[maybe_unused]] void p16w16_test_dflash_attn_q8() {
    namespace kq = magneto::qwen4::k_dflash_q8;
    std::printf("[p16-w16] DFLASH_FUSE_W16 (block attention -> q8, rmsnorm_q8_w16) vs hip_launch_dflash_block_attn + quantize_act_q8_0: 0-bit-diff\n");

    qwen4_dflash_set_fuse_w16_override_for_test(0);
    CHECK(!q4_dflash_fuse_w16_enabled());
    qwen4_dflash_set_fuse_w16_override_for_test(1);
    CHECK(q4_dflash_fuse_w16_enabled());
    qwen4_dflash_set_fuse_w16_override_for_test(-1);
    if (std::getenv("MAGNETO_Q4_DFLASH_FUSE_W16") == nullptr) CHECK(q4_dflash_fuse_w16_enabled());
    q4_dflash_reset_fuse_w16_launches_for_test();
    CHECK(q4_dflash_fuse_w16_launches_for_test() == 0u);

    constexpr uint32_t NQ = 16u, NKV = 2u, HD = 128u, WIN = 2048u, RING = 2112u, kMaxSplits = 16u;
    constexpr size_t   q_dim = size_t(NQ) * HD, kv_dim = size_t(NKV) * HD;
    constexpr uint32_t G32 = static_cast<uint32_t>(q_dim) / 32u;
    Rng                rg(0x1616C003ULL);
    void* const        hs = gpu.st->native_handle();
    const auto         kb = rand_bf16(rg, size_t(RING) * kv_dim, 1.0);
    const auto         vb = rand_bf16(rg, size_t(RING) * kv_dim, 1.0);
    auto               gk = dup(kb), gv = dup(vb);
    auto               gv0 = dup(std::vector<uint16_t>(vb.size(), uint16_t(0)));  // all-zero V -> d == 0 groups
    auto               d_sp = dalloc(64u);
    auto               ml = dalloc(size_t(NQ) * kMaxSplits * 16u * 8u), acc = dalloc(size_t(NQ) * kMaxSplits * 16u * HD * 4u);

    struct Ctx {
        const char* name;
        uint32_t    pos0, valid_lo;
    };
    const Ctx ctxs[] = {{"short pos0=16", 16u, 0u}, {"valid_lo pos0=300", 300u, 40u}, {"long pos0=1500", 1500u, 0u},
                        {"ring-wrap pos0=2500", 2500u, 0u}};

    const auto upload_sp = [&](uint32_t pos0, uint32_t vlo) {
        k_dflash::DFlashStepParamsDev sp{};
        sp.anchor_pos   = pos0;
        sp.valid_pos_lo = vlo;
        upload_bytes(d_sp.view(), &sp, sizeof(sp));
    };

    for (const bool causal : {true, false}) {
        for (const uint32_t T : {1u, 4u, 8u, 12u, 16u}) {
            const auto qb  = rand_bf16(rg, size_t(T) * q_dim, 1.0);
            auto       gq  = dup(qb);
            const uint64_t a8_b = kq::q8_act_bytes(T, q_dim), as_b = kq::q8_act_scale_bytes(T, q_dim);
            for (const Ctx& c : ctxs) {
                upload_sp(c.pos0, c.valid_lo);
                for (const bool zero_v : {false, true}) {
                    if (zero_v && (c.pos0 != 16u || T != 8u)) continue;
                    const void* vptr = zero_v ? gv0.dev_ptr() : gv.dev_ptr();
                    // dsp != nullptr: splits used verbatim (1 / 4 / 8 / 16); dsp == nullptr: launcher re-chooses (num_splits 1 here)
                    for (const uint32_t ns : {1u, 4u, 8u, 16u, 0u}) {
                        const bool     use_dsp = ns != 0u;
                        const uint32_t splits  = use_dsp ? ns : 1u;
                        const void*    dsp     = use_dsp ? d_sp.dev_ptr() : nullptr;
                        const auto     tag     = std::string(" causal=") + (causal ? "1" : "0") + " T=" + std::to_string(T) + " " + c.name +
                                         " splits=" + (use_dsp ? std::to_string(ns) : std::string("auto")) + (zero_v ? " zeroV" : "");
                        auto ref_out = dalloc(size_t(T) * q_dim * 2u), ref_a8 = dalloc(a8_b), ref_as = dalloc(as_b);
                        k_dflash::hip_launch_dflash_block_attn(hs, gq.dev_ptr(), gk.dev_ptr(), vptr, ml.dev_ptr(), acc.dev_ptr(),
                                                               ref_out.dev_ptr(), T, c.pos0, c.valid_lo, NQ, NKV, HD, RING, WIN,
                                                               splits, dsp, causal);
                        CHECK(kq::launch_quantize_act_q8_0(hs, ref_out.dev_ptr(), ref_a8.dev_ptr(), ref_as.dev_ptr(), T,
                                                           static_cast<uint32_t>(q_dim)) == 0);
                        auto fus_a8 = dalloc(a8_b), fus_as = dalloc(as_b), fus_out = dalloc(size_t(T) * q_dim * 2u);
                        CHECK_OK(gpu.st->memset_async(fus_a8.view(), 0xA5, a8_b));
                        CHECK_OK(gpu.st->memset_async(fus_as.view(), 0xA5, as_b));
                        CHECK_OK(gpu.st->memset_async(fus_out.view(), 0xA5, fus_out.size()));
                        const bool     with_out = (T == 8u);  // optional BF16 out_attn == core
                        const uint64_t c0       = q4_dflash_fuse_w16_launches_for_test();
                        CHECK(kq::launch_dflash_block_attn_q8(hs, gq.dev_ptr(), gk.dev_ptr(), vptr, ml.dev_ptr(), acc.dev_ptr(),
                                                              with_out ? fus_out.dev_ptr() : nullptr, fus_a8.dev_ptr(),
                                                              fus_as.dev_ptr(), T, c.pos0, c.valid_lo, NQ, NKV, HD, RING, WIN,
                                                              splits, dsp, causal) == 0);
                        CHECK(q4_dflash_fuse_w16_launches_for_test() == c0 + 1u);
                        sync();
                        const auto qa = dl<int8_t>(ref_a8.view(), a8_b), qb8 = dl<int8_t>(fus_a8.view(), a8_b);
                        const auto sa = dl<float>(ref_as.view(), as_b / 4u), sb = dl<float>(fus_as.view(), as_b / 4u);
                        check_bits(("p16w16 block_attn->q8 a8 (incl. pad rows)" + tag).c_str(), qa.data(), qb8.data(), qa.size());
                        check_bits(("p16w16 block_attn->q8 scales (incl. pad rows)" + tag).c_str(), sa.data(), sb.data(), sa.size() * 4u);
                        if (with_out) {
                            const auto ra = dl<uint16_t>(ref_out.view(), size_t(T) * q_dim),
                                       rb = dl<uint16_t>(fus_out.view(), size_t(T) * q_dim);
                            check_bits(("p16w16 block_attn->q8 BF16 out" + tag).c_str(), ra.data(), rb.data(), ra.size() * 2u);
                        }
                        if (zero_v) {  // all-zero V: every group has d == 0
                            bool allz = true;
                            for (const float s : sb) allz = allz && (s == 0.0f);
                            CHECK(allz);
                        }
                    }
                }
            }
        }
    }
    (void)G32;

    // ---- invalid arguments: no launch, no counter bump ----
    {
        const uint32_t T  = 8u;
        auto           gq = dup(rand_bf16(rg, size_t(T) * q_dim, 1.0));
        auto           a8 = dalloc(kq::q8_act_bytes(T, q_dim) + 64u), as = dalloc(kq::q8_act_scale_bytes(T, q_dim) + 8u);
        const uint64_t c0 = q4_dflash_fuse_w16_launches_for_test();
        const auto     bad = [&](uint32_t t, uint32_t nq, uint32_t nkv, uint32_t hd, void* a8p, void* asp, bool causal) {
            return kq::launch_dflash_block_attn_q8(hs, gq.dev_ptr(), gk.dev_ptr(), gv.dev_ptr(), ml.dev_ptr(), acc.dev_ptr(), nullptr, a8p,
                                                   asp, t, 100u, 0u, nq, nkv, hd, RING, WIN, 4u, nullptr, causal) != 0;
        };
        CHECK(bad(T, NQ, NKV, 64u, a8.dev_ptr(), as.dev_ptr(), true));                                       // head_dim != 128
        CHECK(bad(17u, NQ, NKV, HD, a8.dev_ptr(), as.dev_ptr(), true));                                       // T > 16
        CHECK(bad(T, 10u, NKV, HD, a8.dev_ptr(), as.dev_ptr(), true));                                        // q_dim 1280 % 512 != 0
        CHECK(bad(T, NQ, NKV, HD, static_cast<uint8_t*>(a8.dev_ptr()) + 4, as.dev_ptr(), true));              // a8 misaligned
        CHECK(bad(T, NQ, NKV, HD, a8.dev_ptr(), static_cast<uint8_t*>(as.dev_ptr()) + 2, true));              // scales misaligned
        CHECK(bad(8u, 16u, 4u, HD, a8.dev_ptr(), as.dev_ptr(), false));                                       // core WMMA config (gqa 4, T 8)
        CHECK(kq::launch_dflash_block_attn_q8(hs, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 0u, 0u, 0u, NQ,
                                              NKV, HD, RING, WIN, 1u, nullptr, true) == 0);  // T == 0: no-op
        sync();
        CHECK(q4_dflash_fuse_w16_launches_for_test() == c0);
    }

    // ---- ingest: in-place rmsnorm_q8_w16 == hip_launch_dflash_rmsnorm (src == dst) + quantize_act_q8_0 ----
    for (const uint32_t H : {1024u, 2048u}) {
        for (const uint32_t T : {1u, 5u, 16u, 17u, 33u}) {
            const auto     xb = rand_bf16(rg, size_t(T) * H, 2.0);
            const auto     nw = uni_bf16(rg, H, 0.5, 1.5);
            auto           d_nw = dup(nw), ref_x = dup(xb), fus_x = dup(xb);
            const uint64_t a8_b = kq::q8_act_bytes(T, H), as_b = kq::q8_act_scale_bytes(T, H);
            auto           ref_a8 = dalloc(a8_b), ref_as = dalloc(as_b), fus_a8 = dalloc(a8_b), fus_as = dalloc(as_b);
            CHECK_OK(gpu.st->memset_async(fus_a8.view(), 0xA5, a8_b));
            CHECK_OK(gpu.st->memset_async(fus_as.view(), 0xA5, as_b));
            k_dflash::hip_launch_dflash_rmsnorm(hs, ref_x.dev_ptr(), d_nw.dev_ptr(), ref_x.dev_ptr(), T, H, 0u, 0u, 0u, 1e-6f);
            CHECK(kq::launch_quantize_act_q8_0(hs, ref_x.dev_ptr(), ref_a8.dev_ptr(), ref_as.dev_ptr(), T, H) == 0);
            const uint64_t c0 = q4_dflash_fuse_w16_launches_for_test(), w0 = q4_dflash_fuse_actq8_w15_launches_for_test();
            CHECK(kq::launch_dflash_rmsnorm_q8_w16(hs, fus_x.dev_ptr(), d_nw.dev_ptr(), fus_x.dev_ptr(), fus_a8.dev_ptr(),
                                                   fus_as.dev_ptr(), T, H, 1e-6f) == 0);
            CHECK(q4_dflash_fuse_w16_launches_for_test() == c0 + 1u);
            CHECK(q4_dflash_fuse_actq8_w15_launches_for_test() == w0);
            sync();
            const auto tag = " H=" + std::to_string(H) + " T=" + std::to_string(T);
            const auto ra = dl<uint16_t>(ref_x.view(), size_t(T) * H), rb = dl<uint16_t>(fus_x.view(), size_t(T) * H);
            const auto qa = dl<int8_t>(ref_a8.view(), a8_b), qb = dl<int8_t>(fus_a8.view(), a8_b);
            const auto sa = dl<float>(ref_as.view(), as_b / 4u), sb = dl<float>(fus_as.view(), as_b / 4u);
            check_bits(("p16w16 ingest rmsnorm bf16 (in place)" + tag).c_str(), ra.data(), rb.data(), ra.size() * 2u);
            check_bits(("p16w16 ingest rmsnorm a8" + tag).c_str(), qa.data(), qb.data(), qa.size());
            check_bits(("p16w16 ingest rmsnorm scales" + tag).c_str(), sa.data(), sb.data(), sa.size() * 4u);
        }
    }

    // ---- HipGraph: capture block attention -> q8 (dsp, splits 4) ONCE, replay 2x with updated DFlashStepParamsDev + q ==
    //      eager fused == unfused ----
    {
        constexpr uint32_t T = 8u, ns = 4u;
        const uint64_t     a8_b = kq::q8_act_bytes(T, q_dim), as_b = kq::q8_act_scale_bytes(T, q_dim);
        auto               gq = dup(rand_bf16(rg, size_t(T) * q_dim, 1.0));
        auto               a8 = dalloc(a8_b), as = dalloc(as_b);
        auto               ref_out = dalloc(size_t(T) * q_dim * 2u), ref_a8 = dalloc(a8_b), ref_as = dalloc(as_b);
        upload_sp(16u, 0u);
        const auto enqueue = [&](void* stream) {
            CHECK(kq::launch_dflash_block_attn_q8(stream, gq.dev_ptr(), gk.dev_ptr(), gv.dev_ptr(), ml.dev_ptr(), acc.dev_ptr(), nullptr,
                                                  a8.dev_ptr(), as.dev_ptr(), T, 0u, 0u, NQ, NKV, HD, RING, WIN, ns, d_sp.dev_ptr(),
                                                  true) == 0);
        };
        std::unique_ptr<HipGraphExec> exec;
        CHECK_OK(gpu.st->begin_capture());
        enqueue(gpu.st->native_handle());
        CHECK_OK(gpu.st->end_capture(&exec));
        CHECK(exec != nullptr && exec->valid());
        if (exec != nullptr && exec->valid()) {
            const uint32_t anchors[] = {1500u, 2500u};
            for (int rep = 0; rep < 2; ++rep) {
                const auto nq = rand_bf16(rg, size_t(T) * q_dim, 1.0);
                upload_bytes(gq.view(), nq.data(), nq.size() * 2u);
                upload_sp(anchors[rep], rep == 0 ? 0u : 100u);
                CHECK_OK(gpu.st->launch_graph(*exec));
                sync();
                const auto ga = dl<int8_t>(a8.view(), a8_b);
                const auto gs = dl<float>(as.view(), as_b / 4u);
                enqueue(gpu.st->native_handle());  // eager fused, same inputs
                sync();
                const auto ea = dl<int8_t>(a8.view(), a8_b);
                const auto es = dl<float>(as.view(), as_b / 4u);
                k_dflash::hip_launch_dflash_block_attn(hs, gq.dev_ptr(), gk.dev_ptr(), gv.dev_ptr(), ml.dev_ptr(), acc.dev_ptr(),
                                                       ref_out.dev_ptr(), T, 0u, 0u, NQ, NKV, HD, RING, WIN, ns, d_sp.dev_ptr(), true);
                CHECK(kq::launch_quantize_act_q8_0(hs, ref_out.dev_ptr(), ref_a8.dev_ptr(), ref_as.dev_ptr(), T,
                                                   static_cast<uint32_t>(q_dim)) == 0);
                sync();
                const auto ua = dl<int8_t>(ref_a8.view(), a8_b);
                const auto us = dl<float>(ref_as.view(), as_b / 4u);
                const auto rt = " replay " + std::to_string(rep);
                check_bits(("p16w16 dflash graph a8 vs eager" + rt).c_str(), ga.data(), ea.data(), ga.size());
                check_bits(("p16w16 dflash graph scales vs eager" + rt).c_str(), gs.data(), es.data(), gs.size() * 4u);
                check_bits(("p16w16 dflash graph a8 vs unfused" + rt).c_str(), ga.data(), ua.data(), ga.size());
                check_bits(("p16w16 dflash graph scales vs unfused" + rt).c_str(), gs.data(), us.data(), gs.size() * 4u);
            }
        }
    }
}

[[maybe_unused]] void p16w16_dec_fuse_test() {
    struct OverrideGuard {
        ~OverrideGuard() {
            qsa_set_fuse_w16_override_for_test(-1);
            qwen4_dflash_set_fuse_w16_override_for_test(-1);
        }
    } guard;
    p16w16_test_qsa();
    p16w16_test_dflash_attn_q8();
}
