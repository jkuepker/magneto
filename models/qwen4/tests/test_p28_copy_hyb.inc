// models/qwen4/tests/test_p28_copy_hyb.inc -- [P28] lone-stream agreeing prompt-copy + tail hybrid (MAGNETO_Q4_DF_COPY_HYB_P28) and
// the spin-bounded small-D2H synchronize (MAGNETO_Q4_DF_SPIN_SYNC_P28, `HipStream::synchronize_spin`). Helpers: qwen4_verify_util.hpp
// [P28]; engine wiring: qwen4_engine.cpp (`p28_scope` / `p28_window` / `p28_record`, copy_hold bypass in `draft()`).
//
// CPU ONLY (no /dev/kfd, no HIP). Not a standalone TU and it #includes nothing: it uses what `test_qwen4_cpu.cpp` already provides at
// file scope: CHECK, g_fail, `using namespace magneto` / `magneto::qwen4`, "../src/qwen4_dflash.hpp" (qwen4_dflash_slot_advance,
// pulls in magneto/hip_ctx.hpp), "../src/qwen4_verify_util.hpp" (everything [P28]), <algorithm>, <array>, <cstdint>, <cstdio>,
// <memory>, <span>, <vector>.
//
// Wiring (coordinator, models/qwen4/tests/test_qwen4_cpu.cpp, 2 lines):
//
//     #include "test_p28_copy_hyb.inc"     // file scope, right after `#include "test_p27a_spec.inc"`
//     (void)qwen4_p28_copy_hyb_test();     // in main(), right after `p27a_spec_cpu_test();`
//
// Asserts:
//   KNOBS.   default-on flag + test override, MAGNETO_Q4_DFLASH_PL_WINDOW parse for P28 (default 16384, "0" / huge => 32768, never 0),
//            MAGNETO_Q4_DF_SPIN_SYNC_P28 parse (default 2000 us, "0" => 0, "1" => default, decimal >= 2 => us, clamp 100 ms).
//   SPIN.    `HipStream::synchronize_spin` base fallback on a fake stream: every budget (0 / default / explicit) is exactly one
//            `synchronize()`, and its Status (ok / error) is returned unchanged.
//   LOOKUP.  qwen4_p28_copy_lookup: 7-token match rejected vs 8-token match accepted; most recent occurrence wins; bounded window
//            (occurrence end outside => miss, inside => hit, exact boundary); EOS cut (continuation stops BEFORE the stop token,
//            a suffix holding a stop never matches); out-of-vocab (< 0 / >= vocab) cut; cap / 15 / available-history bounds; tail
//            mode (hist ++ d) incl. a match spanning the anchor; null / empty / tiny inputs => miss; random streams == brute-force
//            reference (n, match_end, ids), deterministic, ids in vocab and never a stop token, and no hit without an 8-token match.
//   MERGE.   qwen4_p28_agree_copy_merge: agree (c[0] == d[0]) vs mismatch (DFlash2 draft untouched unless the tail applies); whole
//            15-token fill past the 3 / 7 / 15 ramp, capped by min(15, h_cap, |c|); |c| < 8 agrees only when it extends past n;
//            copy tail fills rows n .. min(15, h_cap) - 1 (rows 8 .. 14 for n = 8); K <= min(15, h_cap) always.
//   HOLD.    engage after >= 6 accepted with no miss, keep at >= 4 with no miss (h_cap / |c| capped windows), drop on ANY miss,
//            < 4 accepted, a Tail / None / unverified step; hold_try needs scope && hold && k > 0.
//   PARITY.  toy file-edit decode loop (deterministic target that copies its prompt with sparse edits, noisy DFlash2 stand-in):
//            spec=off == P28 (whole / tail / hold) token for token over many seeds and h_cap / gate-depth mixes, with every P28 path
//            exercised; drafter KV bookkeeping (`qwen4_dflash_slot_advance`: ingest (L, a + 1), kv_len == next anchor position)
//            exact on expanded (K > n) and bypassed (hold) steps.
// Not covered here (needs the real drafter + target on tatooine): end-to-end spec=off == spec=dflash parity with the knobs 0 / 1,
// HipStreamImpl::synchronize_spin on a real stream (hipStreamQuery / hipErrorNotReady path), localeval / BetterBench tok/s A/B.

namespace p28_copy_hyb_detail {

constexpr uint32_t kV = kVocabReal;  // 248320: kEosTokenIds are in vocab

inline std::span<const int32_t> stops() noexcept { return std::span<const int32_t>(kEosTokenIds.data(), kEosTokenIds.size()); }

struct Rng {
    uint64_t s;
    uint64_t next() noexcept {
        uint64_t z = (s += 0x9E3779B97F4A7C15ull);
        z          = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z          = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        return z ^ (z >> 31);
    }
    uint32_t below(uint32_t n) noexcept { return n == 0u ? 0u : uint32_t(next() % n); }
};

inline bool is_stop(int32_t t) noexcept { return t == kTokImEnd || t == kTokEndOfText; }

// Independent brute-force model of qwen4_p28_copy_lookup.
struct RefCopy {
    bool                    found = false;
    uint32_t                e     = 0;
    std::vector<int32_t>    ids;
};
inline RefCopy ref_lookup(const std::vector<int32_t>& hist, const std::vector<int32_t>& tail, uint32_t cap, uint32_t vocab,
                          size_t window) {
    RefCopy r;
    std::vector<int32_t> v(hist);
    v.insert(v.end(), tail.begin(), tail.end());
    const size_t N0 = hist.size(), N = v.size();
    if (cap == 0u || vocab == 0u || N0 < 9u) return r;
    for (size_t i = N - 8u; i < N; ++i) {
        if (is_stop(v[i])) return r;
    }
    size_t e_min = 7u;
    if (window != 0u && N0 > window + 1u) e_min = std::max<size_t>(7u, N0 - 1u - window);
    for (size_t e = N0 - 2u + 1u; e-- > e_min;) {
        bool eq = true;
        for (size_t j = 0u; j < 8u && eq; ++j) eq = hist[e - j] == v[N - 1u - j];
        if (!eq) continue;
        r.found          = true;
        r.e              = uint32_t(e);
        const size_t lim = std::min<size_t>(std::min<uint32_t>(cap, 15u), N0 - 1u - e);
        for (size_t w = 0u; w < lim; ++w) {
            const int32_t t = hist[e + 1u + w];
            if (is_stop(t) || t < 0 || uint32_t(t) >= vocab) break;
            r.ids.push_back(t);
        }
        return r;
    }
    return r;
}

inline Qwen4P28Copy look(const std::vector<int32_t>& hist, const std::vector<int32_t>& tail, uint32_t cap, size_t window,
                         std::array<int32_t, kMaxDraftTokens>& out, uint32_t vocab = kV) {
    return qwen4_p28_copy_lookup(std::span<const int32_t>(hist.data(), hist.size()),
                                 std::span<const int32_t>(tail.data(), tail.size()), cap, vocab, stops(), window, out.data());
}

// Unique filler tokens (never collide with the planted spans, which use ids < 1000).
inline void filler(std::vector<int32_t>& h, size_t n, int32_t& next_unique) {
    for (size_t i = 0u; i < n; ++i) h.push_back(next_unique++);
}

class P28SpinFakeStream final : public HipStream {
public:
    uint32_t syncs     = 0;
    bool     fail_sync = false;
    void*    native_handle() const noexcept override { return nullptr; }
    int32_t  device_id() const noexcept override { return 0; }
    Status   upload_sync(const void*, const DeviceView&, uint64_t) override { return Status::Ok(); }
    Status   upload_async(const PinnedView&, const DeviceView&, uint64_t) override { return Status::Ok(); }
    Status   download_sync(const DeviceView&, void*, uint64_t) override { return Status::Ok(); }
    Status   download_async(const DeviceView&, const PinnedView&, uint64_t) override { return Status::Ok(); }
    Status   copy_d2d_async(const DeviceView&, const DeviceView&, uint64_t) override { return Status::Ok(); }
    Status   memset_async(const DeviceView&, uint8_t, uint64_t) override { return Status::Ok(); }
    Status   record_event(const HipEvent&) override { return Status::Ok(); }
    Status   wait_event(const HipEvent&) override { return Status::Ok(); }
    Status   synchronize() override {
        ++syncs;
        return fail_sync ? Status::Err(ErrorCode::BackendError, "p28 fake sync failure") : Status::Ok();
    }
    Status begin_capture() override { return Status::Ok(); }
    Status end_capture(std::unique_ptr<HipGraphExec>*) override { return Status::Ok(); }
    bool   is_capturing() const noexcept override { return false; }
    Status launch_graph(const HipGraphExec&) override { return Status::Ok(); }
};

// ---- toy file-edit decode loop (PARITY) -------------------------------------------------------------------------------
// Target: a substitution-edit copier of its prompt. For skip s = 0 .. 8 it looks for the 8 context tokens ending s tokens back
// inside the prompt (most recent occurrence first) and continues the prompt s + 1 tokens after it, so it re-aligns after a
// substituted token; at sparse hash-chosen "edit" points (and when nothing aligns) it emits a hash token from a small alphabet.
// Pure function of the context => greedy decode is well defined.
struct Toy {
    std::vector<int32_t> prompt;
    uint64_t             seed     = 0;
    uint32_t             alpha    = 64;
    uint32_t             edit_pct = 4;
    int32_t next(const std::vector<int32_t>& ctx) const {
        const size_t n = ctx.size();
        uint64_t     h = seed ^ (uint64_t(n) * 0x9E3779B97F4A7C15ull);
        for (size_t j = 0u; j < 3u && j < n; ++j) h = (h ^ uint64_t(uint32_t(ctx[n - 1u - j]))) * 0x100000001B3ull;
        h ^= h >> 29;
        const size_t P = prompt.size();
        if (h % 100u >= edit_pct) {
            for (size_t s = 0u; s <= 8u && n >= 8u + s; ++s) {
                for (size_t e = P - 1u - s; e-- > 7u;) {  // continuation prompt[e + 1 + s] must exist
                    bool eq = true;
                    for (size_t j = 0u; j < 8u && eq; ++j) eq = prompt[e - j] == ctx[n - 1u - s - j];
                    if (eq) return prompt[e + 1u + s];
                }
            }
        }
        return int32_t((h >> 7) % alpha);
    }
};

struct SimStats {
    uint32_t whole = 0, tail = 0, hold = 0, hold_drops = 0, engages = 0, expanded = 0, misses_in_copy = 0, steps = 0;
};

// Runs spec=off and the P28 loop for `gen` tokens; returns true iff the token streams are identical and every invariant held.
inline bool run_sim(uint64_t seed, uint32_t gen, SimStats& st) {
    Rng rng{seed * 7919u + 13u};
    Toy toy;
    toy.seed     = seed;
    toy.alpha    = 48u + rng.below(64u);
    toy.edit_pct = 1u + uint32_t(seed % 6u);
    // Prompt = a "file" (random tokens) + a short instruction; the expected output copies the file with sparse edits.
    const uint32_t file_len = 120u + rng.below(200u);
    for (uint32_t i = 0u; i < file_len; ++i) toy.prompt.push_back(int32_t(rng.below(toy.alpha)));
    for (uint32_t i = 0u; i < 6u; ++i) toy.prompt.push_back(int32_t(500u + i));
    // ... and its first 8 tokens again, so the answer starts in a copy regime.
    for (uint32_t i = 0u; i < 8u; ++i) toy.prompt.push_back(toy.prompt[i]);

    // spec = off
    std::vector<int32_t> plain = toy.prompt;
    for (uint32_t g = 0u; g < gen; ++g) plain.push_back(toy.next(plain));

    // spec = dflash + P28 (hist == pl_hist: positions [0, L], back() == the anchor)
    std::vector<int32_t> ctx = toy.prompt;
    ctx.push_back(toy.next(ctx));  // first token from the prompt's last row (prefill)
    Qwen4P28Hold hold{};
    bool         ok       = true;
    const size_t window   = (seed % 3u == 0u) ? size_t{64} : kQ4P28DefWindow;
    while (ctx.size() < toy.prompt.size() + gen) {
        ++st.steps;
        const uint32_t L      = uint32_t(ctx.size() - 1u);  // anchor position == drafter kv_len before the step
        const uint32_t remain = uint32_t(toy.prompt.size() + gen - ctx.size());
        static constexpr uint32_t kCaps[6] = {15u, 15u, 15u, 9u, 7u, 3u};
        const uint32_t h_cap  = std::min<uint32_t>(kCaps[rng.below(6u)], remain);
        static constexpr uint32_t kRamp[4] = {3u, 7u, 15u, 0u};
        const uint32_t k      = std::min<uint32_t>(kRamp[rng.below(4u)], h_cap);
        std::array<int32_t, kMaxDraftTokens> draft{};
        uint32_t                             K    = 0u;
        Qwen4P28Kind                         kind = Qwen4P28Kind::None;
        const bool                           held = hold.on;
        if (h_cap > 0u && qwen4_p28_hold_try(hold, true, k)) {
            std::array<int32_t, kMaxDraftTokens> c{};
            const Qwen4P28Copy cp = look(ctx, {}, h_cap, window, c);
            if (cp.n > 0u) {
                K    = cp.n;
                kind = Qwen4P28Kind::Hold;
                for (uint32_t i = 0u; i < K; ++i) draft[i] = c[i];
            } else {
                hold.on = false;
                ++st.hold_drops;
            }
        }
        if (kind == Qwen4P28Kind::None && h_cap > 0u && k > 0u) {
            // DFlash2 stand-in: up to k tokens, each the target's next token with p ~ 0.7 (then the chain continues on it).
            std::vector<int32_t> tmp = ctx;
            std::vector<int32_t> d;
            const uint32_t       nd = rng.below(k + 1u);
            for (uint32_t i = 0u; i < nd; ++i) {
                const int32_t t = rng.below(10u) < 7u ? toy.next(tmp) : int32_t(rng.below(toy.alpha));
                d.push_back(t);
                tmp.push_back(t);
            }
            std::array<int32_t, kMaxDraftTokens> c{}, t{};
            const uint32_t nc = look(ctx, {}, h_cap, window, c).n;
            uint32_t       nt = 0u;
            if (!qwen4_p28_copy_agrees(d.data(), uint32_t(d.size()), c.data(), nc) && d.size() < h_cap && !d.empty()) {
                nt = look(ctx, d, h_cap - uint32_t(d.size()), window, t).n;
            }
            const Qwen4P28Merge mg = qwen4_p28_agree_copy_merge(d.data(), uint32_t(d.size()), c.data(), nc, t.data(), nt, h_cap);
            K    = mg.count;
            kind = mg.kind;
            for (uint32_t i = 0u; i < K; ++i) draft[i] = mg.ids[i];
            if (K > d.size()) ++st.expanded;
            if (kind == Qwen4P28Kind::Whole) ++st.whole;
            if (kind == Qwen4P28Kind::Tail) ++st.tail;
        }
        if (kind == Qwen4P28Kind::Hold) ++st.hold;
        // K <= min(15, h_cap), every row in vocab and never a stop token (copy guard; the toy drafter never emits one).
        ok = ok && K <= std::min<uint32_t>(15u, h_cap);
        for (uint32_t i = 0u; i < K; ++i) ok = ok && draft[i] >= 0 && uint32_t(draft[i]) < kV && !is_stop(draft[i]);
        // A held step only follows a clean copy step.
        ok = ok && (kind != Qwen4P28Kind::Hold || held);
        // Verify (greedy): accept while draft == target argmax, emit the accepted drafts + the target's bonus token.
        std::vector<int32_t> v = ctx;
        uint32_t             a = 0u;
        while (a < K && draft[a] == toy.next(v)) v.push_back(draft[a++]);
        v.push_back(toy.next(v));
        if ((kind == Qwen4P28Kind::Whole || kind == Qwen4P28Kind::Hold) && a < K) ++st.misses_in_copy;
        // DFlash2 drafter KV bookkeeping: ingest (L, a + 1); kv_len then equals the next anchor position.
        const Qwen4DFlashSlotAdvance adv = qwen4_dflash_slot_advance(L, K, a);
        ok = ok && adv.ingest_pos0 == L && adv.ingest_rows == a + 1u && adv.new_len == uint32_t(v.size() - 1u);
        const bool was = hold.on;
        qwen4_p28_hold_record(hold, K > 0u ? kind : Qwen4P28Kind::None, K, a);
        if (!was && hold.on) ++st.engages;
        if (was && !hold.on) ++st.hold_drops;
        ok = ok && (!hold.on || ((kind == Qwen4P28Kind::Whole || kind == Qwen4P28Kind::Hold) && a == K &&
                                 a >= (was ? kQ4P28HoldKeep : kQ4P28HoldEngage)));
        ctx.swap(v);
    }
    ctx.resize(toy.prompt.size() + gen);
    ok = ok && ctx == plain;
    return ok;
}

}  // namespace p28_copy_hyb_detail

[[maybe_unused]] static bool qwen4_p28_copy_hyb_test() {
    namespace pd   = p28_copy_hyb_detail;
    const int fail0 = g_fail;
    std::printf("[p28] copy hybrid + copy_hold + spin sync (CPU)\n");

    // ---- KNOBS ---------------------------------------------------------------------------------------------------------
    static_assert(qwen4_p28_parse_window(nullptr) == kQ4P28DefWindow && qwen4_p28_parse_window("") == kQ4P28DefWindow);
    static_assert(qwen4_p28_parse_window("4096") == 4096u && qwen4_p28_parse_window("1") == 1u);
    static_assert(qwen4_p28_parse_window("0") == kQ4P28MaxWindow && qwen4_p28_parse_window("99999999999") == kQ4P28MaxWindow);
    static_assert(qwen4_p28_parse_window("32768") == 32768u && qwen4_p28_parse_window("32769") == kQ4P28MaxWindow);
    static_assert(qwen4_p28_parse_window("12k") == kQ4P28DefWindow && qwen4_p28_parse_window("-5") == kQ4P28DefWindow);
    static_assert(kQ4P28DefWindow == 16384u && kQ4P28MaxWindow == 32768u && kQ4P28MinMatch == 8u);
    static_assert(qwen4_p28_parse_spin_us(nullptr) == 0u && qwen4_p28_parse_spin_us("") == 0u);
    static_assert(qwen4_p28_parse_spin_us("0") == 0u && qwen4_p28_parse_spin_us("00") == 0u && qwen4_p28_parse_spin_us("0x") == 0u);
    static_assert(qwen4_p28_parse_spin_us("1") == kQ4P28DefSpinUs && qwen4_p28_parse_spin_us("on") == kQ4P28DefSpinUs);
    static_assert(qwen4_p28_parse_spin_us("2") == 2u && qwen4_p28_parse_spin_us("500") == 500u);
    static_assert(qwen4_p28_parse_spin_us("999999999999") == kQ4P28MaxSpinUs && kQ4P28DefSpinUs == 2000u);
    static_assert(qwen4_p28_step_allowed(true, true, true, true) && !qwen4_p28_step_allowed(false, true, true, true) &&
                  !qwen4_p28_step_allowed(true, false, true, true) && !qwen4_p28_step_allowed(true, true, false, true) &&
                  !qwen4_p28_step_allowed(true, true, true, false));
    qwen4_set_df_copy_hyb_p28_override_for_test(0);
    CHECK(!qwen4_df_copy_hyb_p28_enabled());
    qwen4_set_df_copy_hyb_p28_override_for_test(1);
    CHECK(qwen4_df_copy_hyb_p28_enabled());
    qwen4_set_df_copy_hyb_p28_override_for_test(7);  // any non-zero => on
    CHECK(qwen4_df_copy_hyb_p28_enabled());
    qwen4_set_df_copy_hyb_p28_override_for_test(-1);  // back to the env / default (default ON unless "0...")
    {
        const char* e = std::getenv("MAGNETO_Q4_DF_COPY_HYB_P28");
        CHECK(qwen4_df_copy_hyb_p28_enabled() == qwen4_p27_flag_on(e));
        CHECK(qwen4_df_copy_window_p28() >= 1u && qwen4_df_copy_window_p28() <= kQ4P28MaxWindow);
        CHECK(qwen4_df_spin_sync_us_p28() <= kQ4P28MaxSpinUs);
    }

    // ---- SPIN: HipStream::synchronize_spin base fallback ------------------------------------------------------------------
    {
        pd::P28SpinFakeStream fs;
        HipStream&            hs = fs;
        CHECK(hs.synchronize_spin(0u).ok() && fs.syncs == 1u);
        CHECK(hs.synchronize_spin().ok() && fs.syncs == 2u);
        CHECK(hs.synchronize_spin(kQ4P28MaxSpinUs).ok() && fs.syncs == 3u);
        fs.fail_sync     = true;
        const Status bad = hs.synchronize_spin(2000u);
        CHECK(!bad.ok() && bad.code == ErrorCode::BackendError && fs.syncs == 4u);
        CHECK(!hs.synchronize_spin(0u).ok() && fs.syncs == 5u);
    }

    std::array<int32_t, kMaxDraftTokens> out{};
    int32_t                              uniq = 10000;

    // ---- LOOKUP: 7-token match rejected vs 8-token match accepted ---------------------------------------------------------
    {
        const std::vector<int32_t> span = {1, 2, 3, 4, 5, 6, 7, 8};            // the suffix the history will end with
        const std::vector<int32_t> cont = {21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38};
        // 8-token earlier occurrence
        std::vector<int32_t> h8;
        pd::filler(h8, 5u, uniq);
        h8.insert(h8.end(), span.begin(), span.end());
        h8.insert(h8.end(), cont.begin(), cont.end());
        pd::filler(h8, 9u, uniq);
        h8.insert(h8.end(), span.begin(), span.end());
        const Qwen4P28Copy c8 = pd::look(h8, {}, 15u, 0u, out);
        CHECK(c8.n == 15u && c8.match_len == 8u && c8.match_end == 5u + 7u);
        bool eq = true;
        for (uint32_t i = 0u; i < c8.n; ++i) eq = eq && out[i] == cont[i];
        CHECK(eq);
        // the same history whose earlier occurrence only shares the last 7 tokens => miss (no spurious < 8 trigger)
        std::vector<int32_t> h7 = h8;
        h7[5] = 999;  // first token of the earlier occurrence
        CHECK(pd::look(h7, {}, 15u, 0u, out).n == 0u && pd::look(h7, {}, 15u, 0u, out).match_len == 0u);
        // longer common suffix => match_len extends (diagnostics), the copy is the same
        std::vector<int32_t> h9 = h8;
        h9[4]               = 77;
        h9[h9.size() - 9u]  = 77;
        const Qwen4P28Copy c9 = pd::look(h9, {}, 15u, 0u, out);
        CHECK(c9.n == 15u && c9.match_len == 9u);
        // cap / 15 / available-history bounds
        CHECK(pd::look(h8, {}, 4u, 0u, out).n == 4u);
        CHECK(pd::look(h8, {}, 40u, 0u, out).n == 15u);
        CHECK(pd::look(h8, {}, 0u, 0u, out).n == 0u);
        std::vector<int32_t> hs;  // earlier occurrence followed by only 3 real tokens before the current suffix begins
        pd::filler(hs, 3u, uniq);
        hs.insert(hs.end(), span.begin(), span.end());
        hs.push_back(1);
        hs.push_back(2);
        hs.push_back(3);  // the current suffix overlaps: continuation = real history only
        for (uint32_t i = 3u; i < 8u; ++i) hs.push_back(span[i]);
        const Qwen4P28Copy cs = pd::look(hs, {}, 15u, 0u, out);
        CHECK(cs.n == uint32_t(hs.size() - 1u - cs.match_end) && cs.n >= 1u && cs.n <= 15u);
        // null / empty / tiny / vocab 0
        CHECK(qwen4_p28_copy_lookup(std::span<const int32_t>(h8.data(), h8.size()), {}, 15u, pd::kV, pd::stops(), 0u, nullptr).n == 0u);
        CHECK(pd::look(std::vector<int32_t>{}, {}, 15u, 0u, out).n == 0u);
        CHECK(pd::look(span, {}, 15u, 0u, out).n == 0u);
        CHECK(pd::look(h8, {}, 15u, 0u, out, 0u).n == 0u);
    }

    // ---- LOOKUP: most recent occurrence wins; bounded window ---------------------------------------------------------------
    {
        const std::vector<int32_t> span = {40, 41, 42, 43, 44, 45, 46, 47};
        std::vector<int32_t>       h;
        pd::filler(h, 4u, uniq);
        h.insert(h.end(), span.begin(), span.end());
        h.push_back(100);  // old continuation
        h.push_back(101);
        const uint32_t e_old = 4u + 7u;
        pd::filler(h, 50u, uniq);
        h.insert(h.end(), span.begin(), span.end());
        const uint32_t e_new = uint32_t(h.size() - 1u);
        h.push_back(200);  // recent continuation
        h.push_back(201);
        pd::filler(h, 20u, uniq);
        h.insert(h.end(), span.begin(), span.end());
        const size_t N0 = h.size();
        Qwen4P28Copy c  = pd::look(h, {}, 15u, 0u, out);
        CHECK(c.match_end == e_new && c.n >= 2u && out[0] == 200 && out[1] == 201);
        // window: occurrence ends e are scanned in [N0 - 1 - window, N0 - 2]
        const size_t w_new = N0 - 1u - e_new;  // smallest window that still sees the recent occurrence
        c = pd::look(h, {}, 15u, w_new, out);
        CHECK(c.match_end == e_new && out[0] == 200);
        c = pd::look(h, {}, 15u, w_new - 1u, out);  // recent occurrence just outside, old one far outside => miss
        CHECK(c.n == 0u && c.match_len == 0u);
        // only the old occurrence: remove the recent one, then window boundary on it
        std::vector<int32_t> h2 = h;
        h2[e_new]               = 998;
        const size_t w_old      = N0 - 1u - e_old;
        c = pd::look(h2, {}, 15u, w_old, out);
        CHECK(c.match_end == e_old && out[0] == 100 && out[1] == 101);
        c = pd::look(h2, {}, 15u, w_old - 1u, out);
        CHECK(c.n == 0u);
        c = pd::look(h2, {}, 15u, kQ4P28DefWindow, out);
        CHECK(c.match_end == e_old);
    }

    // ---- LOOKUP: EOS truncation, stop in the suffix, out-of-vocab guard ----------------------------------------------------
    {
        const std::vector<int32_t> span = {60, 61, 62, 63, 64, 65, 66, 67};
        std::vector<int32_t>       h;
        pd::filler(h, 2u, uniq);
        h.insert(h.end(), span.begin(), span.end());
        const size_t c0 = h.size();
        for (int32_t i = 0; i < 12; ++i) h.push_back(300 + i);
        pd::filler(h, 4u, uniq);
        h.insert(h.end(), span.begin(), span.end());
        std::vector<int32_t> he = h;
        he[c0 + 3u]             = kTokImEnd;  // EOS at continuation offset 3 => exactly 3 tokens, the EOS never drafted
        Qwen4P28Copy c          = pd::look(he, {}, 15u, 0u, out);
        CHECK(c.n == 3u && c.match_len == 8u && out[0] == 300 && out[2] == 302);
        he[c0] = kTokEndOfText;  // EOS first => a matched miss
        c      = pd::look(he, {}, 15u, 0u, out);
        CHECK(c.n == 0u && c.match_len == 8u);
        std::vector<int32_t> hs = h;
        hs[hs.size() - 4u]      = kTokImEnd;  // a stop inside the current suffix => never matches
        hs[c0 - 4u]             = kTokImEnd;  // (even though the earlier occurrence holds it too)
        CHECK(pd::look(hs, {}, 15u, 0u, out).n == 0u && pd::look(hs, {}, 15u, 0u, out).match_len == 0u);
        std::vector<int32_t> ho = h;
        ho[c0 + 5u]             = int32_t(pd::kV);  // id == vocab => cut before it
        CHECK(pd::look(ho, {}, 15u, 0u, out).n == 5u);
        ho[c0 + 2u] = -7;  // negative id => cut before it
        CHECK(pd::look(ho, {}, 15u, 0u, out).n == 2u);
        CHECK(pd::look(h, {}, 15u, 0u, out, 305u).n == 5u);  // a smaller vocab cuts at the first id >= vocab
    }

    // ---- LOOKUP: tail mode (hist ++ d), match spanning the anchor ----------------------------------------------------------
    {
        // earlier: ... 70 71 72 73 74 | 80 81 82 | 90 .. 104 ; now: ... 70 71 72 73 74 (anchor 74), DFlash2 d = 80 81 82
        std::vector<int32_t> h;
        pd::filler(h, 3u, uniq);
        for (int32_t t : {70, 71, 72, 73, 74, 80, 81, 82}) h.push_back(t);
        for (int32_t t = 90; t < 105; ++t) h.push_back(t);
        pd::filler(h, 6u, uniq);
        for (int32_t t : {70, 71, 72, 73, 74}) h.push_back(t);
        const std::vector<int32_t> d = {80, 81, 82};
        // at the anchor alone only 5 tokens match => no copy
        CHECK(pd::look(h, {}, 15u, 0u, out).n == 0u);
        Qwen4P28Copy c = pd::look(h, d, 12u, 0u, out);  // hist ++ d ends with an 8-token match
        CHECK(c.n == 12u && c.match_len == 8u && out[0] == 90 && out[11] == 101);
        // a d that diverges => no tail
        CHECK(pd::look(h, std::vector<int32_t>{80, 81, 83}, 12u, 0u, out).n == 0u);
    }

    // ---- LOOKUP: random streams == brute-force reference -------------------------------------------------------------------
    {
        pd::Rng  rng{0x28C0FFEEull};
        uint32_t hits = 0u, total = 0u, tail_hits = 0u;
        bool     ok   = true;
        for (uint32_t iter = 0u; iter < 3000u; ++iter) {
            const uint32_t alpha = iter % 3u == 0u ? 3u : (iter % 3u == 1u ? 6u : 5000u);
            const uint32_t len   = rng.below(400u);
            std::vector<int32_t> h(len);
            for (int32_t& t : h) {
                const uint32_t r = rng.below(1000u);
                t = r == 0u ? kTokImEnd : (r == 1u ? int32_t(pd::kV) + 3 : (r == 2u ? -1 : int32_t(rng.below(alpha))));
            }
            // plant copies of earlier spans so long matches exist in the large-alphabet streams too
            if (len > 60u && rng.below(2u) == 0u) {
                const uint32_t src = rng.below(len / 2u), n = 8u + rng.below(20u);
                for (uint32_t i = 0u; i < n && src + i < len / 2u; ++i) {
                    const int32_t t = h[src + i];
                    h.push_back(t);
                }
            }
            // tail: none (whole-copy mode), random, or a span copied from the history (tail-mode hits)
            std::vector<int32_t> tail;
            const uint32_t       tmode = rng.below(3u);
            if (tmode == 0u) {
                const uint32_t nt = rng.below(16u);
                for (uint32_t i = 0u; i < nt; ++i) tail.push_back(int32_t(rng.below(alpha)));
            } else if (tmode == 1u && h.size() > 24u) {
                const uint32_t nt = 8u + rng.below(8u);
                const uint32_t p  = rng.below(uint32_t(h.size()) - nt - 1u);
                for (uint32_t i = 0u; i < nt; ++i) tail.push_back(h[p + i]);
            }
            const uint32_t cap    = rng.below(20u);
            const size_t   window = rng.below(4u) == 0u ? size_t(0) : size_t(1u + rng.below(300u));
            const uint32_t vocab  = rng.below(8u) == 0u ? 4u : pd::kV;
            out.fill(-12345);
            const Qwen4P28Copy c    = pd::look(h, tail, cap, window, out, vocab);
            std::array<int32_t, kMaxDraftTokens> out2{};
            const Qwen4P28Copy c2   = pd::look(h, tail, cap, window, out2, vocab);
            const pd::RefCopy  ref  = pd::ref_lookup(h, tail, cap, vocab, window);
            ++total;
            bool same = c.n == uint32_t(ref.ids.size()) && (c.match_len > 0u) == ref.found && (!ref.found || c.match_end == ref.e);
            for (uint32_t i = 0u; i < c.n && same; ++i) same = out[i] == ref.ids[i];
            // determinism, bounds, guards
            same = same && c.n == c2.n && c.match_end == c2.match_end && c.match_len == c2.match_len;
            for (uint32_t i = 0u; i < c.n && same; ++i) same = out[i] == out2[i];
            same = same && c.n <= std::min<uint32_t>(cap, 15u);
            for (uint32_t i = 0u; i < c.n && same; ++i) same = out[i] >= 0 && uint32_t(out[i]) < vocab && !pd::is_stop(out[i]);
            for (uint32_t i = c.n; i < kMaxDraftTokens && same; ++i) same = out[i] == -12345;  // nothing past n written
            if (c.match_len > 0u) {
                // a hit is a real >= 8-token match of V's suffix, and match_len never overstates it
                std::vector<int32_t> v(h);
                v.insert(v.end(), tail.begin(), tail.end());
                for (uint32_t j = 0u; j < c.match_len && same; ++j) same = h[c.match_end - j] == v[v.size() - 1u - j];
                same = same && c.match_len >= kQ4P28MinMatch && c.match_len <= kQ4P28MaxMatchLen;
            }
            if (!same) {
                std::fprintf(stderr, "  FAIL p28 lookup iter %u: n %u ref %zu e %u ref %u\n", iter, c.n, ref.ids.size(),
                             c.match_end, ref.e);
            }
            ok = ok && same;
            hits += c.n > 0u ? 1u : 0u;
            tail_hits += (c.n > 0u && !tail.empty()) ? 1u : 0u;
        }
        CHECK(ok);
        CHECK(hits >= 100u && tail_hits >= 30u);
        std::printf("  lookup == reference over %u random streams (%u hits, %u tail hits): %s\n", total, hits, tail_hits,
                    ok ? "PASS" : "FAIL");
    }

    // ---- MERGE -----------------------------------------------------------------------------------------------------------
    {
        std::array<int32_t, 15> c{}, d{}, t{};
        for (uint32_t i = 0u; i < 15u; ++i) {
            c[i] = int32_t(100u + i);
            d[i] = int32_t(100u + i);
            t[i] = int32_t(500u + i);
        }
        d[3] = 7;  // DFlash2 diverges from the copy after 3 tokens
        // agree + |c| >= 8: whole copy, 15 rows past a k = 3 ramp
        Qwen4P28Merge mg = qwen4_p28_agree_copy_merge(d.data(), 3u, c.data(), 15u, nullptr, 0u, 15u);
        CHECK(mg.kind == Qwen4P28Kind::Whole && mg.count == 15u && mg.ids[0] == 100 && mg.ids[14] == 114 && mg.tail_from == 0u);
        // capped by h_cap and by |c|
        mg = qwen4_p28_agree_copy_merge(d.data(), 3u, c.data(), 15u, nullptr, 0u, 9u);
        CHECK(mg.kind == Qwen4P28Kind::Whole && mg.count == 9u);
        mg = qwen4_p28_agree_copy_merge(d.data(), 7u, c.data(), 11u, nullptr, 0u, 15u);
        CHECK(mg.kind == Qwen4P28Kind::Whole && mg.count == 11u && mg.ids[3] == 103);
        CHECK(qwen4_p28_agree_copy_merge(d.data(), 3u, c.data(), 15u, nullptr, 0u, 40u).count == 15u);  // never > 15
        // |c| >= 8 replaces even a longer DFlash2 draft (the copy is the window)
        mg = qwen4_p28_agree_copy_merge(d.data(), 15u, c.data(), 8u, nullptr, 0u, 15u);
        CHECK(mg.kind == Qwen4P28Kind::Whole && mg.count == 8u && mg.ids[3] == 103);
        // |c| < 8: agrees only when it extends strictly past n
        mg = qwen4_p28_agree_copy_merge(d.data(), 3u, c.data(), 5u, nullptr, 0u, 15u);
        CHECK(mg.kind == Qwen4P28Kind::Whole && mg.count == 5u);
        mg = qwen4_p28_agree_copy_merge(d.data(), 5u, c.data(), 5u, nullptr, 0u, 15u);
        CHECK(mg.kind == Qwen4P28Kind::None && mg.count == 5u && mg.ids[3] == 7);
        mg = qwen4_p28_agree_copy_merge(d.data(), 7u, c.data(), 7u, nullptr, 0u, 15u);
        CHECK(mg.kind == Qwen4P28Kind::None && mg.count == 7u);
        // mismatch c[0] != d[0]: DFlash2's draft untouched ...
        std::array<int32_t, 15> d2 = d;
        d2[0]                      = 55;
        mg = qwen4_p28_agree_copy_merge(d2.data(), 7u, c.data(), 15u, nullptr, 0u, 15u);
        CHECK(mg.kind == Qwen4P28Kind::None && mg.count == 7u && mg.ids[0] == 55 && mg.ids[6] == d2[6]);
        // ... unless the copy tail applies: rows n .. min(15, h_cap) - 1
        mg = qwen4_p28_agree_copy_merge(d2.data(), 8u, c.data(), 15u, t.data(), 15u, 15u);
        CHECK(mg.kind == Qwen4P28Kind::Tail && mg.count == 15u && mg.tail_from == 8u && mg.ids[7] == d2[7] && mg.ids[8] == 500 &&
              mg.ids[14] == 506);
        mg = qwen4_p28_agree_copy_merge(d2.data(), 8u, nullptr, 0u, t.data(), 3u, 15u);
        CHECK(mg.kind == Qwen4P28Kind::Tail && mg.count == 11u);
        mg = qwen4_p28_agree_copy_merge(d2.data(), 3u, nullptr, 0u, t.data(), 15u, 7u);
        CHECK(mg.kind == Qwen4P28Kind::Tail && mg.count == 7u && mg.ids[3] == 500);
        // no tail when DFlash2 already fills the window, abstained, or no tail copy exists
        mg = qwen4_p28_agree_copy_merge(d2.data(), 15u, nullptr, 0u, t.data(), 15u, 15u);
        CHECK(mg.kind == Qwen4P28Kind::None && mg.count == 15u);
        mg = qwen4_p28_agree_copy_merge(d2.data(), 7u, nullptr, 0u, t.data(), 15u, 7u);
        CHECK(mg.kind == Qwen4P28Kind::None && mg.count == 7u);
        mg = qwen4_p28_agree_copy_merge(d2.data(), 0u, c.data(), 15u, t.data(), 15u, 15u);
        CHECK(mg.kind == Qwen4P28Kind::None && mg.count == 0u);
        mg = qwen4_p28_agree_copy_merge(d2.data(), 5u, nullptr, 0u, nullptr, 9u, 15u);
        CHECK(mg.kind == Qwen4P28Kind::None && mg.count == 5u);
        CHECK(qwen4_p28_agree_copy_merge(d.data(), 3u, c.data(), 15u, t.data(), 15u, 0u).count == 0u);
        CHECK(!qwen4_p28_copy_agrees(nullptr, 3u, c.data(), 15u) && !qwen4_p28_copy_agrees(d.data(), 3u, nullptr, 15u));
        // random sweep: K <= min(15, cap), structure of each kind
        pd::Rng rng{0x28ABCDull};
        bool    ok = true;
        for (uint32_t it = 0u; it < 20000u; ++it) {
            std::array<int32_t, 15> rc{}, rd{}, rt{};
            for (uint32_t i = 0u; i < 15u; ++i) {
                rc[i] = int32_t(rng.below(3u));
                rd[i] = int32_t(rng.below(3u));
                rt[i] = int32_t(rng.below(3u));
            }
            const uint32_t nd = rng.below(16u), nc = rng.below(16u), nt = rng.below(16u), cap = rng.below(20u);
            const Qwen4P28Merge m = qwen4_p28_agree_copy_merge(rd.data(), nd, rc.data(), nc, rt.data(), nt, cap);
            const uint32_t      cp = std::min<uint32_t>(cap, 15u);
            bool                g  = m.count <= cp;
            const bool          ag = qwen4_p28_copy_agrees(rd.data(), nd, rc.data(), nc);
            if (cp == 0u) {
                g = g && m.count == 0u && m.kind == Qwen4P28Kind::None;
            } else if (ag) {
                g = g && m.kind == Qwen4P28Kind::Whole && m.count == std::min(nc, cp);
                for (uint32_t i = 0u; i < m.count && g; ++i) g = m.ids[i] == rc[i];
            } else {
                const uint32_t keep = std::min(nd, cp);
                for (uint32_t i = 0u; i < keep && g; ++i) g = m.ids[i] == rd[i];
                if (nd > 0u && nd < cp && nt > 0u) {
                    g = g && m.kind == Qwen4P28Kind::Tail && m.tail_from == nd && m.count == nd + std::min(nt, cp - nd);
                    for (uint32_t i = nd; i < m.count && g; ++i) g = m.ids[i] == rt[i - nd];
                } else {
                    g = g && m.kind == Qwen4P28Kind::None && m.count == keep;
                }
            }
            ok = ok && g;
        }
        CHECK(ok);
    }

    // ---- HOLD ------------------------------------------------------------------------------------------------------------
    {
        using K = Qwen4P28Kind;
        Qwen4P28Hold h{};
        CHECK(!qwen4_p28_hold_try(h, true, 7u));
        qwen4_p28_hold_record(h, K::Whole, 5u, 5u);  // clean but < 6 => no engage (h_cap / |c| capped at 5)
        CHECK(!h.on);
        qwen4_p28_hold_record(h, K::Whole, 15u, 10u);  // >= 6 accepted but a miss => no engage
        CHECK(!h.on);
        qwen4_p28_hold_record(h, K::Tail, 15u, 15u);  // a tail step is not an agreeing copy
        CHECK(!h.on);
        qwen4_p28_hold_record(h, K::None, 15u, 15u);
        CHECK(!h.on);
        qwen4_p28_hold_record(h, K::Whole, 6u, 6u);  // engage
        CHECK(h.on);
        CHECK(qwen4_p28_hold_try(h, true, 3u) && !qwen4_p28_hold_try(h, false, 3u) && !qwen4_p28_hold_try(h, true, 0u));
        qwen4_p28_hold_record(h, K::Hold, 15u, 15u);
        CHECK(h.on);
        qwen4_p28_hold_record(h, K::Hold, 4u, 4u);  // keep: >= 4, no miss (capped window)
        CHECK(h.on);
        qwen4_p28_hold_record(h, K::Hold, 5u, 5u);
        CHECK(h.on);
        qwen4_p28_hold_record(h, K::Hold, 3u, 3u);  // < 4 accepted => drop
        CHECK(!h.on);
        qwen4_p28_hold_record(h, K::Whole, 15u, 15u);
        CHECK(h.on);
        qwen4_p28_hold_record(h, K::Hold, 15u, 14u);  // any miss => drop
        CHECK(!h.on);
        qwen4_p28_hold_record(h, K::Whole, 8u, 8u);
        qwen4_p28_hold_record(h, K::Hold, 15u, 0u);
        CHECK(!h.on);
        qwen4_p28_hold_record(h, K::Whole, 8u, 8u);
        qwen4_p28_hold_record(h, K::Tail, 15u, 15u);  // non-copy step => drop
        CHECK(!h.on);
        qwen4_p28_hold_record(h, K::Whole, 8u, 8u);
        qwen4_p28_hold_record(h, K::Hold, 0u, 0u);  // unverified (budget-truncated to 0) => drop
        CHECK(!h.on);
        // exhaustive: on' == copy && a == K && a >= (on ? 4 : 6)
        bool ok = true;
        for (uint32_t on = 0u; on < 2u; ++on) {
            for (uint32_t kd = 0u; kd < 4u; ++kd) {
                for (uint32_t kk = 0u; kk <= 15u; ++kk) {
                    for (uint32_t a = 0u; a <= kk; ++a) {
                        Qwen4P28Hold x{};
                        x.on = on != 0u;
                        const K kind = K(kd);
                        qwen4_p28_hold_record(x, kind, kk, a);
                        const bool copy = kind == K::Whole || kind == K::Hold;
                        ok = ok && x.on == (copy && kk > 0u && a == kk && a >= (on != 0u ? 4u : 6u));
                    }
                }
            }
        }
        CHECK(ok);
        Qwen4P28Hold fresh{};  // value-initialized with every new request (`Seq{}`)
        CHECK(!fresh.on);
    }

    // ---- PARITY: toy file-edit decode loop ---------------------------------------------------------------------------------
    {
        pd::SimStats st{};
        bool         ok    = true;
        uint32_t     seeds = 0u;
        for (uint64_t seed = 1u; seed <= 60u; ++seed) {
            const bool r = pd::run_sim(seed, 160u + uint32_t(seed % 7u) * 20u, st);
            if (!r) std::fprintf(stderr, "  FAIL p28 parity seed %llu\n", static_cast<unsigned long long>(seed));
            ok = ok && r;
            ++seeds;
        }
        CHECK(ok);
        // every P28 path actually ran
        CHECK(st.whole > 0u && st.tail > 0u && st.hold > 0u && st.engages > 0u && st.hold_drops > 0u && st.expanded > 0u &&
              st.misses_in_copy > 0u);
        std::printf("  spec=off == P28 over %u seeds / %u steps (whole %u, tail %u, hold %u, engages %u, drops %u, expanded %u, "
                    "copy misses %u): %s\n",
                    seeds, st.steps, st.whole, st.tail, st.hold, st.engages, st.hold_drops, st.expanded, st.misses_in_copy,
                    ok ? "PASS" : "FAIL");
    }

    const bool pass = g_fail == fail0;
    std::printf("[p28] %s\n", pass ? "PASS" : "FAIL");
    return pass;
}
