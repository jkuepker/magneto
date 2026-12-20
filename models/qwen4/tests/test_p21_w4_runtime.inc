// models/qwen4/tests/test_p21_w4_runtime.inc -- [p21-w4] TP=2 concurrent paired launch (MAGNETO_Q4_TP2_LAUNCH_SYNC_P21) + fused DFlash2
// conv kernel projection + dyn_conv -> Q8_0 (MAGNETO_Q4_DFLASH_FUSE_P21).
//
// NOT a standalone TU. Included INSIDE the anonymous namespace of `test_qwen4_kernels_gpu.cpp` (like every other .inc there), AFTER
// the harness helpers (gpu, sync, dalloc, dup, dl, upload_bytes, f2b, Rng, rand_bf16, CHECK, CHECK_OK) and
// `#include "../src/qwen4_dflash.hpp"` (k_dflash_q8 launchers). Like test_p20_w4_p2p_df.inc it briefly CLOSES that anonymous
// namespace to (a) #include the standard headers the TU does not include itself (<atomic>, <chrono>, <initializer_list>, <thread>;
// at file scope, never inside the anonymous namespace) and (b) forward-declare the external-linkage P21 hooks (verbatim copies of
// `models/qwen4/kernels/qwen4_dflash_q8.hpp`; a mismatch is a link / redeclaration error, never a silent ABI break), then reopens
// it. Wire it up (coordinator):
//
//     #include "test_p21_w4_runtime.inc"
//     ...
//     test_p21_w4_runtime_gpu();   // in main()
//
// Every helper lives in the inner namespace `p21_w4_test`; every override is reset to -1 and every launcher owner released by an
// RAII guard (also on early exit).
//
// Asserts:
//   KNOB.   Both knobs: override -1 == env default (unset / anything but a leading '0' => on), 0 => off, 1 => on; counters monotonic.
//   FUSE.   launch_dflash_kp_dyn_conv_q8_p21 == launch_linear_q{4,8}_0 + launch_dflash_dyn_conv_q8 (branch 0), 0-bit-diff on dyn (BF16),
//           c (BF16), the Q8_0 activation int8 [Mpad, H] incl. zeroed padded rows and its f32 scales, for H in {512, 1024, 2048}
//           (Qwen4: H 2048, G 128, Kc 2 -> N 512, kW 8), Kc in {1, 2}, Q4_0 (kW 8 and 4) and Q8_0 weights, T in {1, 4, 8, 12, 16, 20}
//           (20 = two M tiles), seq_len = T and a wrapping seq_len, non-zero (256 B) buffer offsets, reference with
//           MAGNETO_Q4_DFLASH_W13 = 0 and 1; the fused launch never modifies its input activation; one counted launch each; the
//           invalid-argument contract (aliasing / Kc = 3 / H % 512 / G mismatch / misalignment) launches nothing.
//   GRAPH.  the fused launch captured once and replayed x4 with fresh inputs (activation re-quantized eagerly between replays), eager
//           fused calls interleaved: every replay / eager call == the eager unfused reference, bitwise.
//   TP2.    qwen4_tp2_launch_graph_pair with REAL graphs (quantize_act + Q8_0 linear per rank): 2 GPUs when HipDevice::create(1) works,
//           else rank 1 = device 0's transfer stream. 64+ iterations alternating 4 input sets, knob on (concurrent) / off (serial),
//           outputs == the eager per-rank reference every iteration; launch / serial counters exact; device 1 current afterwards.
//   CONC.   Host-only fake device / stream / exec (no HIP calls): the knob-on pair really overlaps (rank 0 waits inside its launch until
//           rank 1's launch started on ANOTHER thread, and vice versa), the knob-off pair runs rank 1 on the caller after rank 0, a
//           failing / throwing rank-1 or rank-0 launch is reported (worker survives), 2 host threads x 2 owners concurrently, release
//           joins (owner inactive afterwards, release idempotent).
// Not covered here (needs tatooine + the real drafter / target): the end-to-end `spec=off == spec=dflash` T = 0 parity, HipGraph hit
// rate and the TP2_DF rocprofv3 skew with both knobs at 0 / 1.

} // namespace
// Standard headers this file needs beyond test_qwen4_kernels_gpu.cpp's own list (included at FILE scope, outside the anonymous
// namespace; idempotent if already pulled in transitively).
#include <atomic>
#include <chrono>
#include <initializer_list>
#include <thread>
namespace magneto::qwen4 {
void     qwen4_dflash_set_fuse_p21_override_for_test(int mode);
bool     q4_dflash_fuse_p21_enabled() noexcept;
uint64_t q4_dflash_fuse_p21_launches_for_test() noexcept;
void     q4_dflash_reset_fuse_p21_launches_for_test() noexcept;
namespace k_dflash_p21 {
int32_t launch_dflash_kp_dyn_conv_q8_p21(void* hip_stream, const void* a8, const void* a_scales_f32, const void* w_kp,
                                         const void* w_kp_scales_f16, uint32_t w_bits, const void* x_bf16,
                                         const void* base_k_bf16, void* dyn_out_bf16, void* c_out_bf16, void* a8_out,
                                         void* a_scales_out_f32, uint32_t T, uint32_t H, uint32_t G, uint32_t K_conv,
                                         uint32_t seq_len);
} // namespace k_dflash_p21
void     qwen4_set_tp2_launch_sync_p21_override_for_test(int mode);
bool     qwen4_tp2_launch_sync_p21_enabled() noexcept;
uint64_t qwen4_tp2_launch_sync_p21_launches_for_test() noexcept;
uint64_t qwen4_tp2_launch_sync_p21_serial_for_test() noexcept;
uint64_t qwen4_tp2_launch_sync_p21_activations_for_test() noexcept;
uint64_t qwen4_tp2_launch_sync_p21_prewakes_for_test() noexcept;
uint64_t qwen4_tp2_launch_sync_p21_err_staged_for_test() noexcept;
Status   qwen4_tp2_launch_graph_pair(const void* owner, HipDevice& d0, HipStream& s0, const HipGraphExec& g0, HipDevice& d1,
                                     HipStream& s1, const HipGraphExec& g1);
Status   qwen4_tp2_launcher_prepare(const void* owner);
void     qwen4_tp2_launcher_prewake(const void* owner) noexcept;
void     qwen4_tp2_launcher_release(const void* owner) noexcept;
bool     qwen4_tp2_launcher_active_for_test(const void* owner) noexcept;
uint64_t qwen4_dflash_p21_err_staged_for_test() noexcept;
void     qwen4_dflash_set_w13_override_for_test(int mode);
} // namespace magneto::qwen4
namespace {
namespace p21_w4_test {

namespace q4 = ::magneto::qwen4;

// Launcher owners used by this file (addresses only; never dereferenced).
int g_owner_gpu  = 0;
int g_owner_fake = 0;
int g_owner_t0   = 0;
int g_owner_t1   = 0;

struct Guard {
    ~Guard() {
        q4::qwen4_dflash_set_fuse_p21_override_for_test(-1);
        q4::qwen4_set_tp2_launch_sync_p21_override_for_test(-1);
        q4::qwen4_dflash_set_w13_override_for_test(-1);
        for (const void* o : {static_cast<const void*>(&g_owner_gpu), static_cast<const void*>(&g_owner_fake),
                              static_cast<const void*>(&g_owner_t0), static_cast<const void*>(&g_owner_t1)}) {
            q4::qwen4_tp2_launcher_release(o);
        }
        (void)gpu.dev->set_current();
    }
};

bool env_on_unless_zero(const char* name) {
    const char* e = std::getenv(name);
    return !(e != nullptr && e[0] == '0');
}

template <class T>
bool same_bytes(const std::vector<T>& a, const std::vector<T>& b) {
    return a.size() == b.size() && (a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(T)) == 0);
}

constexpr uint32_t pad16(uint32_t T) { return (T + 15u) / 16u * 16u; }
constexpr uint32_t q4_waves_ref(uint32_t N, uint32_t K) { return ((K / 32u) % 32u == 0u && (N / 16u) * 4u < 1024u) ? 8u : 4u; }

// A device allocation used at a byte offset (keeps 256 B alignment).
struct OffBuf {
    DeviceBuffer b;
    uint64_t     off = 0;
    uint64_t     n   = 0;
    void*        p() const { return static_cast<uint8_t*>(b.dev_ptr()) + off; }
    DeviceView   v() const { return b.view(off, n); }
};
OffBuf obuf(uint64_t n, uint64_t off, uint8_t fill) {
    OffBuf o;
    o.b   = dalloc(n + off, false);
    o.off = off;
    o.n   = n;
    CHECK_OK(gpu.st->memset_async(o.b.view(), fill, n + off));
    return o;
}

// Fixed inputs of one fused-vs-reference case (weights quantized once).
struct FuseSetup {
    uint32_t H = 0, G = 0, Kc = 0, bits = 0, N = 0;
    OffBuf   wq, ws, base;
};
FuseSetup make_setup(Rng& rng, uint32_t H, uint32_t G, uint32_t Kc, uint32_t bits, uint64_t off) {
    FuseSetup s;
    s.H    = H;
    s.G    = G;
    s.Kc   = Kc;
    s.bits = bits;
    s.N    = 2u * Kc * G;
    void* const hs = gpu.st->native_handle();
    const std::vector<uint16_t> wbf = rand_bf16(rng, size_t(s.N) * H, 0.05);
    DeviceBuffer                dwbf = dup(wbf);
    s.wq = obuf(bits == 4u ? uint64_t(s.N) * H / 2u : uint64_t(s.N) * H, off, 0u);
    s.ws = obuf(uint64_t(s.N) * (H / 32u) * 2u, off, 0u);
    const int32_t rc = bits == 4u ? k_dflash_q8::launch_quantize_weight_q4_0(hs, dwbf.dev_ptr(), s.wq.p(), s.ws.p(), s.N, H)
                                  : k_dflash_q8::launch_quantize_weight_q8_0(hs, dwbf.dev_ptr(), s.wq.p(), s.ws.p(), s.N, H);
    CHECK(rc == 0);
    const std::vector<uint16_t> bk = rand_bf16(rng, size_t(2u) * Kc * H, 0.5);
    s.base = obuf(bk.size() * 2u, off, 0u);
    upload_bytes(s.base.v(), bk.data(), bk.size() * 2u);
    sync();
    return s;
}

// Per-call buffers: x, two input activations (reference / fused), outputs (garbage-filled).
struct FuseBufs {
    uint32_t T = 0;
    OffBuf   x, a_ref, as_ref, a_fus, as_fus, dyn_ref, dyn_fus, c_ref, c_fus, a_out, as_out;
};
FuseBufs make_bufs(const FuseSetup& s, uint32_t T, uint64_t off) {
    FuseBufs       b;
    const uint32_t Mp = pad16(T);
    b.T      = T;
    b.x      = obuf(uint64_t(T) * s.H * 2u, off, 0u);
    b.a_ref  = obuf(uint64_t(Mp) * s.H, off, 0x5Au);
    b.as_ref = obuf(uint64_t(Mp) * (s.H / 32u) * 4u, off, 0x5Au);
    b.a_fus  = obuf(uint64_t(Mp) * s.H, off, 0x5Au);
    b.as_fus = obuf(uint64_t(Mp) * (s.H / 32u) * 4u, off, 0x5Au);
    b.dyn_ref = obuf(uint64_t(T) * s.N * 2u, off, 0xCDu);
    b.dyn_fus = obuf(uint64_t(T) * s.N * 2u, off, 0xCDu);
    b.c_ref   = obuf(uint64_t(T) * s.H * 2u, off, 0xCDu);
    b.c_fus   = obuf(uint64_t(T) * s.H * 2u, off, 0xCDu);
    b.a_out   = obuf(uint64_t(Mp) * s.H, off, 0xABu);
    b.as_out  = obuf(uint64_t(Mp) * (s.H / 32u) * 4u, off, 0xABu);
    return b;
}

// New x -> both input activations (same kernel => same bytes).
void load_x(Rng& rng, const FuseSetup& s, const FuseBufs& b) {
    void* const                 hs = gpu.st->native_handle();
    const std::vector<uint16_t> x  = rand_bf16(rng, size_t(b.T) * s.H, 1.0);
    upload_bytes(b.x.v(), x.data(), x.size() * 2u);
    CHECK(k_dflash_q8::launch_quantize_act_q8_0(hs, b.x.p(), b.a_ref.p(), b.as_ref.p(), b.T, s.H) == 0);
    CHECK(k_dflash_q8::launch_quantize_act_q8_0(hs, b.x.p(), b.a_fus.p(), b.as_fus.p(), b.T, s.H) == 0);
}

// The unfused pair, exactly as Qwen4DFlashDrafter::block_body issues it (linear on the activation, then the W15 conv -> q8 in place).
void run_ref(const FuseSetup& s, const FuseBufs& b, uint32_t seq_len) {
    void* const hs = gpu.st->native_handle();
    const int32_t rl = s.bits == 4u
                           ? k_dflash_q8::launch_linear_q4_0(hs, b.a_ref.p(), b.as_ref.p(), s.wq.p(), s.ws.p(), b.dyn_ref.p(),
                                                             b.T, s.N, s.H)
                           : k_dflash_q8::launch_linear_q8_0(hs, b.a_ref.p(), b.as_ref.p(), s.wq.p(), s.ws.p(), b.dyn_ref.p(),
                                                             b.T, s.N, s.H);
    CHECK(rl == 0);
    CHECK(k_dflash_q8::launch_dflash_dyn_conv_q8(hs, b.x.p(), b.dyn_ref.p(), s.base.p(), b.c_ref.p(), b.a_ref.p(), b.as_ref.p(),
                                                 b.T, s.H, s.G, s.Kc, 0u, seq_len) == 0);
}

int32_t run_fused(const FuseSetup& s, const FuseBufs& b, uint32_t seq_len) {
    return q4::k_dflash_p21::launch_dflash_kp_dyn_conv_q8_p21(gpu.st->native_handle(), b.a_fus.p(), b.as_fus.p(), s.wq.p(), s.ws.p(),
                                                              s.bits, b.x.p(), s.base.p(), b.dyn_fus.p(), b.c_fus.p(),
                                                              b.a_out.p(), b.as_out.p(), b.T, s.H, s.G, s.Kc, seq_len);
}

// Reference outputs vs fused outputs, bitwise (dyn incl. untouched garbage rows, c, activation incl. padded rows, scales).
bool compare(const FuseSetup& s, const FuseBufs& b, const std::vector<uint8_t>* a_fus_in) {
    sync();
    const uint32_t Mp = pad16(b.T);
    bool ok = same_bytes(dl<uint8_t>(b.dyn_ref.v(), size_t(b.T) * s.N * 2u), dl<uint8_t>(b.dyn_fus.v(), size_t(b.T) * s.N * 2u));
    ok = ok && same_bytes(dl<uint8_t>(b.c_ref.v(), size_t(b.T) * s.H * 2u), dl<uint8_t>(b.c_fus.v(), size_t(b.T) * s.H * 2u));
    ok = ok && same_bytes(dl<uint8_t>(b.a_ref.v(), size_t(Mp) * s.H), dl<uint8_t>(b.a_out.v(), size_t(Mp) * s.H));
    ok = ok && same_bytes(dl<uint8_t>(b.as_ref.v(), size_t(Mp) * (s.H / 32u) * 4u),
                          dl<uint8_t>(b.as_out.v(), size_t(Mp) * (s.H / 32u) * 4u));
    if (a_fus_in != nullptr) ok = ok && same_bytes(*a_fus_in, dl<uint8_t>(b.a_fus.v(), size_t(Mp) * s.H));  // input untouched
    return ok;
}

// ---- host-only fakes for the concurrency / error-path test (no HIP call is ever made through them) ----
// The exec's identity rides its (never dereferenced) native handle: rank r's graph is handle r + 1 (no RTTI needed).
void* fake_handle(int rank) { return reinterpret_cast<void*>(static_cast<uintptr_t>(rank + 1)); }
class FakeExec final : public HipGraphExec {
public:
    explicit FakeExec(int rank) : rank_(rank) {}
    bool     valid() const noexcept override { return true; }
    uint32_t node_count() const noexcept override { return 0u; }
    void*    native_handle() const noexcept override { return fake_handle(rank_); }
private:
    int rank_;
};

struct FakeShared {
    std::atomic<int>      r0_in{0}, r1_in{0};
    std::atomic<uint64_t> seq{0};
    bool                  wait_peer = false;  // concurrent mode: each rank waits (bounded) for the other to be inside its launch
    int                   fail_rank = -1;     // 0 / 1: that rank's launch returns an error; 10 / 11: it throws
    std::thread::id       tid[2]{};
    uint64_t              order[2] = {0u, 0u};
    bool                  saw_peer[2] = {false, false};
};

class FakeStream final : public HipStream {
public:
    FakeStream(int rank, FakeShared* sh) : rank_(rank), sh_(sh) {}
    void*   native_handle() const noexcept override { return nullptr; }
    int32_t device_id() const noexcept override { return rank_; }
    Status  upload_sync(const void*, const DeviceView&, uint64_t) override { return Status::Ok(); }
    Status  upload_async(const PinnedView&, const DeviceView&, uint64_t) override { return Status::Ok(); }
    Status  download_sync(const DeviceView&, void*, uint64_t) override { return Status::Ok(); }
    Status  download_async(const DeviceView&, const PinnedView&, uint64_t) override { return Status::Ok(); }
    Status  copy_d2d_async(const DeviceView&, const DeviceView&, uint64_t) override { return Status::Ok(); }
    Status  memset_async(const DeviceView&, uint8_t, uint64_t) override { return Status::Ok(); }
    Status  record_event(const HipEvent&) override { return Status::Ok(); }
    Status  wait_event(const HipEvent&) override { return Status::Ok(); }
    Status  synchronize() override { return Status::Ok(); }
    Status  begin_capture() override { return Status::Ok(); }
    Status  end_capture(std::unique_ptr<HipGraphExec>*) override { return Status::Ok(); }
    bool    is_capturing() const noexcept override { return false; }
    Status  launch_graph(const HipGraphExec& exec) override {
        const int r          = rank_;
        sh_->tid[r]          = std::this_thread::get_id();
        sh_->order[r]        = sh_->seq.fetch_add(1u) + 1u;
        std::atomic<int>& me = r == 0 ? sh_->r0_in : sh_->r1_in;
        std::atomic<int>& pe = r == 0 ? sh_->r1_in : sh_->r0_in;
        me.store(1);
        if (sh_->wait_peer) {
            const auto t0 = std::chrono::steady_clock::now();
            while (pe.load() == 0 && std::chrono::steady_clock::now() - t0 < std::chrono::seconds(2)) std::this_thread::yield();
        }
        sh_->saw_peer[r] = pe.load() != 0;
        if (sh_->fail_rank == r) return Status::Err(ErrorCode::BackendError, "fake launch failure");
        if (sh_->fail_rank == 10 + r) throw 21;  // any exception type: the launcher catches (...)
        return exec.native_handle() == fake_handle(r) ? Status::Ok()
                                                      : Status::Err(ErrorCode::InvalidArgument, "fake: wrong exec");
    }
private:
    int         rank_;
    FakeShared* sh_;
};

// Delegates everything to the real device except set_current (counted, no HIP call).
class FakeDevice final : public HipDevice {
public:
    explicit FakeDevice(HipDevice& real) : real_(real) {}
    const HipDeviceCapabilities& caps() const noexcept override { return real_.caps(); }
    Status                       mem_info(HipMemInfo* out) const override { return real_.mem_info(out); }
    Status                       set_current() const override {
        sets_.fetch_add(1u);
        return Status::Ok();
    }
    Status            alloc_device(uint64_t bytes, DeviceBuffer* out) override { return real_.alloc_device(bytes, out); }
    Status            alloc_pinned(uint64_t bytes, PinnedBuffer* out) override { return real_.alloc_pinned(bytes, out); }
    PinnedPool&       pinned_pool() noexcept override { return real_.pinned_pool(); }
    HipStream&        compute_stream() noexcept override { return real_.compute_stream(); }
    HipStream&        transfer_stream() noexcept override { return real_.transfer_stream(); }
    HipBlasLtContext& blaslt() noexcept override { return real_.blaslt(); }
    Status            synchronize_device() override { return Status::Ok(); }
    uint64_t          sets() const noexcept { return sets_.load(); }
private:
    HipDevice&                    real_;
    mutable std::atomic<uint64_t> sets_{0u};
};

// One rank of the real-graph TP2 test: x [16, 512] BF16 -> quantize_act -> Q8_0 linear [16, 64] -> y (BF16).
struct RankCtx {
    HipDevice*                    dev = nullptr;
    HipStream*                    st  = nullptr;
    PinnedBuffer                  pin;
    DeviceBuffer                  x, a8, as, w8, ws, y;
    std::unique_ptr<HipGraphExec> g;
    std::vector<std::vector<uint16_t>> xin, yref;  // 4 input sets + their eager references
};
constexpr uint32_t kTpM = 16u, kTpK = 512u, kTpN = 64u;

bool rank_up(RankCtx& r, const DeviceBuffer& dst, const void* src, uint64_t bytes) {
    if (!r.dev->set_current().ok() || bytes > r.pin.size()) return false;
    std::memcpy(r.pin.host_ptr(), src, bytes);
    return r.st->upload_async(r.pin.view(0, bytes), dst.view(0, bytes), bytes).ok() && r.st->synchronize().ok();
}
bool rank_down(RankCtx& r, const DeviceBuffer& src, void* dst, uint64_t bytes) {
    if (!r.dev->set_current().ok() || bytes > r.pin.size()) return false;
    if (!r.st->download_async(src.view(0, bytes), r.pin.view(0, bytes), bytes).ok() || !r.st->synchronize().ok()) return false;
    std::memcpy(dst, r.pin.host_ptr(), bytes);
    return true;
}
Status rank_body(RankCtx& r) {
    void* const hs = r.st->native_handle();
    if (k_dflash_q8::launch_quantize_act_q8_0(hs, r.x.dev_ptr(), r.a8.dev_ptr(), r.as.dev_ptr(), kTpM, kTpK) != 0 ||
        k_dflash_q8::launch_linear_q8_0(hs, r.a8.dev_ptr(), r.as.dev_ptr(), r.w8.dev_ptr(), r.ws.dev_ptr(), r.y.dev_ptr(), kTpM,
                                        kTpN, kTpK) != 0) {
        return Status::Err(ErrorCode::BackendError, "rank body launch failed");
    }
    return Status::Ok();
}
bool rank_init(RankCtx& r, Rng& rng) {
    bool ok = r.dev->set_current().ok() && r.dev->alloc_pinned(64u << 10, &r.pin).ok();
    ok = ok && r.dev->alloc_device(uint64_t(kTpM) * kTpK * 2u, &r.x).ok() && r.dev->alloc_device(uint64_t(kTpM) * kTpK, &r.a8).ok() &&
         r.dev->alloc_device(uint64_t(kTpM) * (kTpK / 32u) * 4u, &r.as).ok() &&
         r.dev->alloc_device(uint64_t(kTpN) * kTpK, &r.w8).ok() && r.dev->alloc_device(uint64_t(kTpN) * (kTpK / 32u) * 2u, &r.ws).ok() &&
         r.dev->alloc_device(uint64_t(kTpM) * kTpN * 2u, &r.y).ok();
    if (!ok) return false;
    DeviceBuffer                wbf;
    const std::vector<uint16_t> w = rand_bf16(rng, size_t(kTpN) * kTpK, 0.05);
    ok = r.dev->alloc_device(w.size() * 2u, &wbf).ok() && rank_up(r, wbf, w.data(), w.size() * 2u) &&
         k_dflash_q8::launch_quantize_weight_q8_0(r.st->native_handle(), wbf.dev_ptr(), r.w8.dev_ptr(), r.ws.dev_ptr(), kTpN, kTpK) == 0 &&
         r.st->synchronize().ok();
    for (uint32_t i = 0; ok && i < 4u; ++i) {  // eager references
        r.xin.push_back(rand_bf16(rng, size_t(kTpM) * kTpK, 1.0 + 0.5 * i));
        std::vector<uint16_t> y(size_t(kTpM) * kTpN);
        ok = rank_up(r, r.x, r.xin.back().data(), r.xin.back().size() * 2u) && rank_body(r).ok() &&
             rank_down(r, r.y, y.data(), y.size() * 2u);
        r.yref.push_back(std::move(y));
    }
    if (!ok) return false;
    // capture the body once on this rank's stream
    std::unique_ptr<HipGraphExec> g;
    ok = r.dev->set_current().ok() && r.st->begin_capture().ok();
    if (!ok) return false;
    const Status bs = rank_body(r);
    const Status es = r.st->end_capture(&g);
    if (!bs.ok() || !es.ok() || !g || !g->valid()) return false;
    r.g = std::move(g);
    return true;
}

} // namespace p21_w4_test

[[maybe_unused]] void test_p21_w4_runtime_gpu() {
    namespace pt = p21_w4_test;
    namespace q4 = ::magneto::qwen4;
    std::printf("[p21-w4] TP=2 concurrent paired launch (TP2_LAUNCH_SYNC_P21) + fused DFlash2 kp + dyn_conv -> q8 (DFLASH_FUSE_P21)\n");
    pt::Guard guard;
    Rng       rng(21004);

    // ================================================================================================ KNOB
    {
        bool ok = true;
        q4::qwen4_dflash_set_fuse_p21_override_for_test(-1);
        ok = ok && q4::q4_dflash_fuse_p21_enabled() == pt::env_on_unless_zero("MAGNETO_Q4_DFLASH_FUSE_P21");
        q4::qwen4_dflash_set_fuse_p21_override_for_test(0);
        ok = ok && !q4::q4_dflash_fuse_p21_enabled();
        q4::qwen4_dflash_set_fuse_p21_override_for_test(7);
        ok = ok && q4::q4_dflash_fuse_p21_enabled();
        q4::qwen4_dflash_set_fuse_p21_override_for_test(-5);
        ok = ok && q4::q4_dflash_fuse_p21_enabled() == pt::env_on_unless_zero("MAGNETO_Q4_DFLASH_FUSE_P21");
        q4::qwen4_set_tp2_launch_sync_p21_override_for_test(-1);
        ok = ok && q4::qwen4_tp2_launch_sync_p21_enabled() == pt::env_on_unless_zero("MAGNETO_Q4_TP2_LAUNCH_SYNC_P21");
        q4::qwen4_set_tp2_launch_sync_p21_override_for_test(0);
        ok = ok && !q4::qwen4_tp2_launch_sync_p21_enabled();
        q4::qwen4_set_tp2_launch_sync_p21_override_for_test(1);
        ok = ok && q4::qwen4_tp2_launch_sync_p21_enabled();
        q4::qwen4_set_tp2_launch_sync_p21_override_for_test(-1);
        // The error-word staging counters only move on spin-bounded TP=2 engine runs (never in this kernel test): print them.
        std::printf("  info  err-word stagings: graph %llu, dflash %llu; launcher threads started %llu\n",
                    static_cast<unsigned long long>(q4::qwen4_tp2_launch_sync_p21_err_staged_for_test()),
                    static_cast<unsigned long long>(q4::qwen4_dflash_p21_err_staged_for_test()),
                    static_cast<unsigned long long>(q4::qwen4_tp2_launch_sync_p21_activations_for_test()));
        CHECK(ok);
        std::printf("  %s  knob precedence (override -1 == env default, 0 off, else on) for both knobs\n", ok ? "ok  " : "FAIL");
    }

    // ================================================================================================ FUSE
    {
        struct Geo {
            uint32_t H, G, Kc;
        };
        const Geo geos[] = {{2048u, 128u, 2u}, {512u, 32u, 2u}, {1024u, 64u, 1u}, {512u, 32u, 1u}};
        size_t n_ok = 0, n_all = 0;
        bool   saw_kw4 = false, saw_kw8 = false;
        for (const Geo& g : geos) {
            for (const uint32_t bits : {4u, 8u}) {
                const uint32_t N = 2u * g.Kc * g.G;
                if (bits == 4u) (pt::q4_waves_ref(N, g.H) == 8u ? saw_kw8 : saw_kw4) = true;
                const uint64_t   off = (g.H == 512u) ? 256u : 0u;
                const pt::FuseSetup s = pt::make_setup(rng, g.H, g.G, g.Kc, bits, off);
                for (const uint32_t T : {1u, 4u, 8u, 12u, 16u, 20u}) {
                    for (const uint32_t seq_len : {T, 3u}) {
                        for (const int w13 : {0, 1}) {
                            if (bits == 8u && w13 == 1) continue;  // W13 only switches the Q4_0 linear
                            q4::qwen4_dflash_set_w13_override_for_test(w13);
                            pt::FuseBufs b = pt::make_bufs(s, T, off);
                            pt::load_x(rng, s, b);
                            sync();
                            const std::vector<uint8_t> a_in = dl<uint8_t>(b.a_fus.v(), size_t(pt::pad16(T)) * g.H);
                            pt::run_ref(s, b, seq_len);
                            const uint64_t before = q4::q4_dflash_fuse_p21_launches_for_test();
                            const int32_t  rc     = pt::run_fused(s, b, seq_len);
                            const bool     ok     = rc == 0 && pt::compare(s, b, &a_in) &&
                                            q4::q4_dflash_fuse_p21_launches_for_test() == before + 1u;
                            CHECK(ok);
                            if (!ok) {
                                std::fprintf(stderr, "  p21 fuse mismatch: H=%u G=%u Kc=%u bits=%u T=%u seq_len=%u w13=%d rc=%d\n", g.H,
                                             g.G, g.Kc, bits, T, seq_len, w13, rc);
                            }
                            n_ok += ok ? 1u : 0u;
                            ++n_all;
                        }
                    }
                }
            }
        }
        q4::qwen4_dflash_set_w13_override_for_test(-1);
        CHECK(saw_kw4 && saw_kw8);
        std::printf("  %s  fused kp linear + dyn_conv -> q8 == unfused pair, 0-bit-diff in %zu / %zu cases (dyn, c, a8 + pad rows, "
                    "scales; Q4_0 kW 8/4 + Q8_0; T 1..20; W13 0/1; offsets)\n",
                    (n_ok == n_all) ? "ok  " : "FAIL", n_ok, n_all);

        // invalid-argument contract: nothing launched, counter unchanged
        {
            const pt::FuseSetup s = pt::make_setup(rng, 512u, 32u, 2u, 4u, 0u);
            pt::FuseBufs        b = pt::make_bufs(s, 4u, 0u);
            void* const         hs = gpu.st->native_handle();
            const uint64_t      before = q4::q4_dflash_fuse_p21_launches_for_test();
            namespace kp = q4::k_dflash_p21;
            bool bad = true;
            // a8_out aliases the input activation
            bad = bad && kp::launch_dflash_kp_dyn_conv_q8_p21(hs, b.a_fus.p(), b.as_fus.p(), s.wq.p(), s.ws.p(), 4u, b.x.p(), s.base.p(),
                                                              b.dyn_fus.p(), b.c_fus.p(), b.a_fus.p(), b.as_out.p(), 4u, 512u, 32u,
                                                              2u, 4u) != 0;
            // scales alias
            bad = bad && kp::launch_dflash_kp_dyn_conv_q8_p21(hs, b.a_fus.p(), b.as_fus.p(), s.wq.p(), s.ws.p(), 4u, b.x.p(), s.base.p(),
                                                              b.dyn_fus.p(), b.c_fus.p(), b.a_out.p(), b.as_fus.p(), 4u, 512u, 32u,
                                                              2u, 4u) != 0;
            // K_conv = 3, H % 512 != 0, H != 16 G, bits 5, misaligned x
            bad = bad && kp::launch_dflash_kp_dyn_conv_q8_p21(hs, b.a_fus.p(), b.as_fus.p(), s.wq.p(), s.ws.p(), 4u, b.x.p(), s.base.p(),
                                                              b.dyn_fus.p(), b.c_fus.p(), b.a_out.p(), b.as_out.p(), 4u, 512u, 32u,
                                                              3u, 4u) != 0;
            bad = bad && kp::launch_dflash_kp_dyn_conv_q8_p21(hs, b.a_fus.p(), b.as_fus.p(), s.wq.p(), s.ws.p(), 4u, b.x.p(), s.base.p(),
                                                              b.dyn_fus.p(), b.c_fus.p(), b.a_out.p(), b.as_out.p(), 4u, 640u, 40u,
                                                              2u, 4u) != 0;
            bad = bad && kp::launch_dflash_kp_dyn_conv_q8_p21(hs, b.a_fus.p(), b.as_fus.p(), s.wq.p(), s.ws.p(), 4u, b.x.p(), s.base.p(),
                                                              b.dyn_fus.p(), b.c_fus.p(), b.a_out.p(), b.as_out.p(), 4u, 512u, 16u,
                                                              2u, 4u) != 0;
            bad = bad && kp::launch_dflash_kp_dyn_conv_q8_p21(hs, b.a_fus.p(), b.as_fus.p(), s.wq.p(), s.ws.p(), 5u, b.x.p(), s.base.p(),
                                                              b.dyn_fus.p(), b.c_fus.p(), b.a_out.p(), b.as_out.p(), 4u, 512u, 32u,
                                                              2u, 4u) != 0;
            bad = bad && kp::launch_dflash_kp_dyn_conv_q8_p21(hs, b.a_fus.p(), b.as_fus.p(), s.wq.p(), s.ws.p(), 4u,
                                                              static_cast<const uint8_t*>(b.x.p()) + 2, s.base.p(), b.dyn_fus.p(),
                                                              b.c_fus.p(), b.a_out.p(), b.as_out.p(), 4u, 512u, 32u, 2u, 4u) != 0;
            // T == 0: success, no launch
            bad = bad && kp::launch_dflash_kp_dyn_conv_q8_p21(hs, b.a_fus.p(), b.as_fus.p(), s.wq.p(), s.ws.p(), 4u, b.x.p(), s.base.p(),
                                                              b.dyn_fus.p(), b.c_fus.p(), b.a_out.p(), b.as_out.p(), 0u, 512u, 32u,
                                                              2u, 4u) == 0;
            bad = bad && q4::q4_dflash_fuse_p21_launches_for_test() == before;
            CHECK(bad);
            std::printf("  %s  invalid arguments (aliasing / Kc 3 / H 640 / G mismatch / bits 5 / misaligned x) launch nothing\n",
                        bad ? "ok  " : "FAIL");
        }
    }

    // ================================================================================================ GRAPH
    {
        const pt::FuseSetup s = pt::make_setup(rng, 2048u, 128u, 2u, 4u, 0u);
        pt::FuseBufs        b = pt::make_bufs(s, 8u, 0u);
        pt::load_x(rng, s, b);
        sync();
        std::unique_ptr<HipGraphExec> exec;
        const uint64_t                c_before = q4::q4_dflash_fuse_p21_launches_for_test();
        bool                          ok       = gpu.st->begin_capture().ok();
        const int32_t                 rc       = ok ? pt::run_fused(s, b, 8u) : -1;
        const Status                  es       = gpu.st->end_capture(&exec);
        ok = ok && rc == 0 && es.ok() && exec && exec->valid() && q4::q4_dflash_fuse_p21_launches_for_test() == c_before + 1u;
        CHECK(ok);
        size_t n_ok = 0, n_all = 0;
        for (uint32_t rep = 0; ok && rep < 4u; ++rep) {
            for (int eager = 0; eager <= 1; ++eager) {
                pt::load_x(rng, s, b);  // fresh x + activations (eager, outside the graph)
                CHECK_OK(gpu.st->memset_async(b.a_out.v(), 0xABu, b.a_out.n));
                CHECK_OK(gpu.st->memset_async(b.as_out.v(), 0xABu, b.as_out.n));
                CHECK_OK(gpu.st->memset_async(b.c_fus.v(), 0xCDu, b.c_fus.n));
                CHECK_OK(gpu.st->memset_async(b.dyn_fus.v(), 0xCDu, b.dyn_fus.n));
                CHECK_OK(gpu.st->memset_async(b.dyn_ref.v(), 0xCDu, b.dyn_ref.n));
                sync();
                const std::vector<uint8_t> a_in = dl<uint8_t>(b.a_fus.v(), size_t(16u) * s.H);
                pt::run_ref(s, b, 8u);
                bool step_ok = true;
                if (eager != 0) step_ok = pt::run_fused(s, b, 8u) == 0;
                else step_ok = gpu.st->launch_graph(*exec).ok();
                step_ok = step_ok && pt::compare(s, b, &a_in);
                CHECK(step_ok);
                n_ok += step_ok ? 1u : 0u;
                ++n_all;
            }
        }
        std::printf("  %s  captured fused launch: %zu / %zu replays + interleaved eager calls == eager unfused reference (bitwise)\n",
                    (ok && n_ok == n_all) ? "ok  " : "FAIL", n_ok, n_all);
    }

    // ================================================================================================ TP2 (real graphs)
    {
        std::unique_ptr<HipDevice> dev1;
        const bool                 two = HipDevice::create(1, 16ULL << 20, &dev1).ok() && dev1 != nullptr;
        CHECK_OK(gpu.dev->set_current());
        pt::RankCtx r0, r1;
        r0.dev = gpu.dev.get();
        r0.st  = gpu.st;
        r1.dev = two ? dev1.get() : gpu.dev.get();
        r1.st  = two ? &dev1->compute_stream() : &gpu.dev->transfer_stream();
        bool ok = pt::rank_init(r0, rng) && pt::rank_init(r1, rng);
        CHECK(ok);
        const void* const owner = &pt::g_owner_gpu;
        CHECK_OK(q4::qwen4_tp2_launcher_prepare(owner));  // knob on by default (or env "0" => no worker, Ok)
        size_t n_ok = 0, n_all = 0, n_conc = 0, n_ser = 0;
        for (uint32_t it = 0; ok && it < 72u; ++it) {
            const bool conc = (it / 8u) % 2u == 0u;  // 8 concurrent, 8 serial, ...
            q4::qwen4_set_tp2_launch_sync_p21_override_for_test(conc ? 1 : 0);
            const uint32_t set = it % 4u;
            bool step_ok = pt::rank_up(r0, r0.x, r0.xin[set].data(), r0.xin[set].size() * 2u) &&
                           pt::rank_up(r1, r1.x, r1.xin[set].data(), r1.xin[set].size() * 2u);
            // clobber the outputs (stream-ordered before the replays)
            step_ok = step_ok && r0.dev->set_current().ok() && r0.st->memset_async(r0.y.view(), 0xEEu, r0.y.size()).ok() &&
                      r1.dev->set_current().ok() && r1.st->memset_async(r1.y.view(), 0xEEu, r1.y.size()).ok();
            const uint64_t lc = q4::qwen4_tp2_launch_sync_p21_launches_for_test();
            const uint64_t sc = q4::qwen4_tp2_launch_sync_p21_serial_for_test();
            if (conc && (it % 3u) == 0u) q4::qwen4_tp2_launcher_prewake(owner);
            step_ok = step_ok && q4::qwen4_tp2_launch_graph_pair(owner, *r0.dev, *r0.st, *r0.g, *r1.dev, *r1.st, *r1.g).ok();
            step_ok = step_ok && (conc ? (q4::qwen4_tp2_launch_sync_p21_launches_for_test() == lc + 1u &&
                                          q4::qwen4_tp2_launch_sync_p21_serial_for_test() == sc)
                                       : (q4::qwen4_tp2_launch_sync_p21_serial_for_test() == sc + 1u &&
                                          q4::qwen4_tp2_launch_sync_p21_launches_for_test() == lc));
            std::vector<uint16_t> y0(size_t(pt::kTpM) * pt::kTpN), y1(y0.size());
            step_ok = step_ok && pt::rank_down(r0, r0.y, y0.data(), y0.size() * 2u) && pt::rank_down(r1, r1.y, y1.data(), y1.size() * 2u);
            step_ok = step_ok && pt::same_bytes(y0, r0.yref[set]) && pt::same_bytes(y1, r1.yref[set]);
            CHECK(step_ok);
            n_ok += step_ok ? 1u : 0u;
            ++n_all;
            (conc ? n_conc : n_ser) += 1u;
        }
        q4::qwen4_set_tp2_launch_sync_p21_override_for_test(-1);
        CHECK(!ok || q4::qwen4_tp2_launcher_active_for_test(owner));  // created at the first concurrent pair at the latest
        q4::qwen4_tp2_launcher_release(owner);
        q4::qwen4_tp2_launcher_release(owner);  // idempotent
        CHECK(!q4::qwen4_tp2_launcher_active_for_test(owner));
        CHECK_OK(gpu.dev->set_current());
        std::printf("  %s  paired real-graph launches on %s: %zu / %zu iterations (%zu concurrent, %zu serial) == eager per-rank "
                    "reference\n",
                    (ok && n_ok == n_all) ? "ok  " : "FAIL", two ? "2 GPUs" : "1 GPU (rank 1 = transfer stream)", n_ok, n_all,
                    n_conc, n_ser);
    }

    // ================================================================================================ CONC (host-only fakes)
    {
        pt::FakeShared   sh;
        pt::FakeDevice   fd0(*gpu.dev), fd1(*gpu.dev);
        pt::FakeStream   fs0(0, &sh), fs1(1, &sh);
        const pt::FakeExec fe0(0), fe1(1);
        const void* const  owner = &pt::g_owner_fake;
        const auto         reset = [&](bool wait_peer, int fail) {
            sh.r0_in.store(0);
            sh.r1_in.store(0);
            sh.wait_peer   = wait_peer;
            sh.fail_rank   = fail;
            sh.tid[0]      = std::thread::id{};
            sh.tid[1]      = std::thread::id{};
            sh.saw_peer[0] = sh.saw_peer[1] = false;
        };
        const std::thread::id me = std::this_thread::get_id();
        size_t n_ok = 0, n_all = 0;
        for (uint32_t it = 0; it < 64u; ++it) {
            const bool conc = (it % 4u) != 3u;
            q4::qwen4_set_tp2_launch_sync_p21_override_for_test(conc ? 1 : 0);
            reset(conc, -1);
            const uint64_t s1 = fd1.sets();
            const Status   st = q4::qwen4_tp2_launch_graph_pair(owner, fd0, fs0, fe0, fd1, fs1, fe1);
            bool           ok = st.ok() && sh.tid[0] == me && fd1.sets() >= s1 + 1u;  // rank 1 set current (worker) + caller restore
            if (conc) ok = ok && sh.tid[1] != me && sh.saw_peer[0] && sh.saw_peer[1];  // truly overlapped, on another thread
            else ok = ok && sh.tid[1] == me && sh.order[1] > sh.order[0];               // legacy: caller, after rank 0
            CHECK(ok);
            n_ok += ok ? 1u : 0u;
            ++n_all;
        }
        // error propagation (worker survives every case)
        bool errs = true;
        q4::qwen4_set_tp2_launch_sync_p21_override_for_test(1);
        for (const int fail : {1, 0, 11, 10}) {
            reset(false, fail);
            errs = errs && !q4::qwen4_tp2_launch_graph_pair(owner, fd0, fs0, fe0, fd1, fs1, fe1).ok();
            reset(true, -1);
            errs = errs && q4::qwen4_tp2_launch_graph_pair(owner, fd0, fs0, fe0, fd1, fs1, fe1).ok();
        }
        reset(false, -1);
        errs = errs && !q4::qwen4_tp2_launch_graph_pair(owner, fd0, fs0, fe1, fd1, fs1, fe1).ok();  // wrong exec on rank 0
        errs = errs && !q4::qwen4_tp2_launch_graph_pair(owner, fd0, fs0, fe0, fd1, fs1, fe0).ok();  // wrong exec on rank 1
        CHECK(errs);
        // two owners driven from two host threads at once (independent workers, independent fakes)
        bool          thr_ok = true;
        std::atomic<int> bad{0};
        {
            auto body = [&](const void* own) {
                pt::FakeShared   lsh;
                pt::FakeStream   a(0, &lsh), c(1, &lsh);
                pt::FakeDevice   da(*gpu.dev), dc(*gpu.dev);
                lsh.wait_peer = true;
                for (uint32_t i = 0; i < 64u; ++i) {
                    lsh.r0_in.store(0);
                    lsh.r1_in.store(0);
                    if (!q4::qwen4_tp2_launch_graph_pair(own, da, a, fe0, dc, c, fe1).ok() || !lsh.saw_peer[0] || !lsh.saw_peer[1]) {
                        bad.fetch_add(1);
                    }
                }
            };
            std::thread t0(body, static_cast<const void*>(&pt::g_owner_t0));
            std::thread t1(body, static_cast<const void*>(&pt::g_owner_t1));
            t0.join();
            t1.join();
        }
        thr_ok = bad.load() == 0 && q4::qwen4_tp2_launcher_active_for_test(&pt::g_owner_t0) &&
                 q4::qwen4_tp2_launcher_active_for_test(&pt::g_owner_t1);
        q4::qwen4_tp2_launcher_release(&pt::g_owner_t0);
        q4::qwen4_tp2_launcher_release(&pt::g_owner_t1);
        q4::qwen4_tp2_launcher_release(owner);
        thr_ok = thr_ok && !q4::qwen4_tp2_launcher_active_for_test(&pt::g_owner_t0) &&
                 !q4::qwen4_tp2_launcher_active_for_test(&pt::g_owner_t1) && !q4::qwen4_tp2_launcher_active_for_test(owner);
        CHECK(thr_ok);
        q4::qwen4_set_tp2_launch_sync_p21_override_for_test(-1);
        CHECK_OK(gpu.dev->set_current());
        std::printf("  %s  host-only launcher: %zu / %zu pairs (concurrent ones overlap on a 2nd thread, serial ones keep the legacy "
                    "order), errors / throws reported, 2 threads x 2 owners, release joins\n",
                    (n_ok == n_all && errs && thr_ok) ? "ok  " : "FAIL", n_ok, n_all);
    }
}
