// models/qwen4/src/qwen4_graph.cpp — Qwen4 TP=1 / TP=2 forward orchestrator (Slice D1).
//
// PURE C++20 host TU: ZERO <hip/...> headers. Every GPU operation goes through `HipDevice` / `HipStream` /
// `HipBlasLtContext`, the `qwen4_kernels.hpp` launchers and the `p2p_allreduce.hpp` P2P-BAR AllReduce.
// See `qwen4_graph.hpp` for the execution model; the per-layer math mirrors `tools/qwen4_golden.py`
// (`Qwen4RefModel.run_layer`):
//
//   [PLE layer]  h = h + gv + silu(conv_dil(norm_conv(gv)))            (replicated, no collective)
//   mixer        hn, x, inj = hc_read(attn_hc, h);  y = GDN(x) | GQA+QSA(x)  (TP partial, F32)
//                y = AllReduce_F32(y);  h = h + inj * y                (hc_write, F32 y: no extra rounding)
//   MoE          hn, x, inj = hc_read(mlp_hc, h);  y = routed(x) + sigmoid(g.x) * shared(x)  (TP partial, F32)
//                y = bf16(AllReduce_F32(y));  h = h + inj * y           (golden rounds the MoE output to BF16)
//   head         x = hc_mixer(final_hc, h[rows]);  logits_r = x @ lm_head_r^T   (vocab-parallel, F32)
//
// TP=1 runs the identical sequence without collectives (the mixer feeds its F32 GEMM output straight into
// hc_write; the MoE shared-combine rounds once to BF16), so TP=1 and TP=2 share one numeric contract.

#include "qwen4_graph.hpp"

#include "dense_gemv.hpp"
#include "magneto/safetensors.hpp"
#include "qwen4/constants.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <limits>
#include <numeric>
#include <string>
#include <utility>

#define Q4_TRY(expr)                                     \
    do {                                                 \
        if (::magneto::Status q4_s_ = (expr); !q4_s_.ok()) \
            return q4_s_;                                \
    } while (0)

namespace magneto::qwen4 {

namespace {

constexpr uint64_t kPleAllPinnedCapBytes = 40ULL << 20;  // <= 40 MiB/buf contiguous pinned PLE staging (double-buffered)
constexpr uint32_t kBlobAlignInts        = 64;           // 256 B section alignment inside the descriptor blob
constexpr uint32_t kMaxPleHeads          = 64;           // fixed index scratch for the PLE gather
constexpr uint32_t kTopPProbe            = 1024;         // partial-sort probe before a full nucleus sort
constexpr uint32_t kGraphDisabled        = 0xFFFFFFFFu;  // graph_seen_ sentinel after a failed capture
const std::string  kLm                   = "model.language_model.";
// FITQ SIMT split-K partials: >= 2 MiB for Plain8 / Packed dense SIMT split-K (`[kSplits<=4, M<=8, N<=9216]`).
constexpr uint64_t kFitqSplitkBytes      = std::max<uint64_t>(4ULL * 8u * 9216u * 4u, 2ULL << 20);
constexpr uint64_t kP2PTinyMaxElems      = 8192u;        // <= 32 KiB (decode T <= 4, H = 2048) -> 1-block P2P state
constexpr uint64_t kP2PMedMaxElems       = 65536u;       // <= 256 KiB (T <= 32, H = 2048) -> 8-block P2P state
constexpr uint64_t kFitqMoeSplitkBytes   = 5ULL * 8u * 2048u * 4u * 2u; // SIMT split-K w2 (T<=5, topk 8, H 2048, <=4 splits) x2 slack
// Routed MoE: T < min_m SIMT (+fused combine), else grouped INT8 WMMA (bm16_tiled). `MAGNETO_FITQ_MOE_WMMA_MIN_M`
// (default 6, clamped 1..6 so the SIMT branch never sees T > 5, the bound `kFitqMoeSplitkBytes` is sized for).
uint32_t fitq_moe_wmma_min_m() noexcept {
    static const uint32_t v = []() -> uint32_t {
        const char* s = std::getenv("MAGNETO_FITQ_MOE_WMMA_MIN_M");
        if (s == nullptr || s[0] == '\0') return 6u;
        char* end = nullptr;
        const unsigned long x = std::strtoul(s, &end, 10);
        if (end == s) return 6u;
        return static_cast<uint32_t>(std::clamp<unsigned long>(x, 1ul, 6ul));
    }();
    return v;
}

// FITQ INT8 WMMA is integer-exact (0-bit-diff vs the SIMT A8 kernel, per-row independent), so unlike BF16 it may serve
// rows_exact steps. `MAGNETO_FITQ_WMMA_MIN_M` (default 8): rows below stay on SIMT A8; at/above use INT8 WMMA.
// `MAGNETO_FITQ_WMMA_ROWS_EXACT` (default 1; `0` restores the old rule: rows_exact && M <= 16 -> SIMT).
uint32_t fitq_wmma_min_m() noexcept {
    static const uint32_t v = []() -> uint32_t {
        const char* s = std::getenv("MAGNETO_FITQ_WMMA_MIN_M");
        if (s == nullptr || s[0] == '\0') return 8u;
        char* end = nullptr;
        const unsigned long x = std::strtoul(s, &end, 10);
        if (end == s) return 8u;
        return static_cast<uint32_t>(std::clamp<unsigned long>(x, 1ul, 16ul));
    }();
    return v;
}

bool fitq_wmma_rows_exact_enabled() noexcept {
    static const bool enabled = []() {
        const char* v = std::getenv("MAGNETO_FITQ_WMMA_ROWS_EXACT");
        return !(v != nullptr && v[0] == '0');
    }();
    return enabled;
}

bool fitq_tiled_moe_enabled() noexcept {
    static const bool enabled = []() {
        const char* v = std::getenv("MAGNETO_FITQ_TILED_MOE");
        return !(v != nullptr && v[0] == '0');
    }();
    return enabled;
}

bool fitq_moe_atomic_w2_enabled() noexcept {
    static const bool enabled = []() {
        const char* v = std::getenv("MAGNETO_FITQ_MOE_ATOMIC_W2");
        return v != nullptr && v[0] == '1';
    }();
    return enabled;
}

bool fitq_hs_2bit_enabled() noexcept {
    static const bool enabled = []() {
        const char* v = std::getenv("MAGNETO_FITQ_HS_2BIT");
        return v != nullptr && v[0] == '1';
    }();
    return enabled;
}

bool q4_gdn_fused_t1_enabled() noexcept {
    static const bool enabled = []() {
        const char* v = std::getenv("MAGNETO_Q4_GDN_FUSED_T1");
        return !(v != nullptr && v[0] == '0');
    }();
    return enabled;
}

uint32_t q4_ple_threads() noexcept {
    static const uint32_t v = []() -> uint32_t {
        const char* s = std::getenv("MAGNETO_Q4_PLE_THREADS");
        if (s == nullptr || s[0] == '\0') return 4u;
        char* end = nullptr;
        const unsigned long x = std::strtoul(s, &end, 10);
        if (end == s) return 4u;
        return static_cast<uint32_t>(std::clamp<unsigned long>(x, 1ul, 8ul));
    }();
    return v;
}

uint32_t q4_default_prefill_chunk() noexcept {
    static const uint32_t v = []() -> uint32_t {
        const char* s = std::getenv("MAGNETO_Q4_PREFILL_CHUNK");
        if (s == nullptr || s[0] == '\0') return 2048u;
        char* end = nullptr;
        const unsigned long x = std::strtoul(s, &end, 10);
        if (end == s) return 2048u;
        return static_cast<uint32_t>(std::clamp<unsigned long>(x, 64ul, 8192ul));
    }();
    return v;
}
// Dense projections with N below this stay on the SIMT GEMV even when the step is not rows-exact (gdn_in_a / gdn_in_b:
// N = 16 at TP=2, 32 at TP=1). HipBlasLtContext has no m/n/k alignment guard and only fails with Unsupported when
// hipblasLtMatmulAlgoGetHeuristic returns no algo, which a 16-wide output tile cannot rule out without a GPU run.
constexpr uint32_t kBlasLtMinN           = 64;
constexpr uint32_t kFitqSimtChunk        = 16;          // rows_exact: every row takes the same SIMT kernel (M <= 16, one chunk)

Status bad(const std::string& m) { return Status::Err(ErrorCode::InvalidArgument, "qwen4_graph: " + m); }
Status unsupported(const std::string& m) { return Status::Err(ErrorCode::Unsupported, "qwen4_graph: " + m); }
Status wrap(const Status& s, const std::string& what) {
    return Status::Err(s.code, "qwen4_graph: " + what + ": " + s.message);
}
Status poisoned_err() {
    return Status::Err(ErrorCode::HipError,
                       "qwen4_graph: graph is poisoned (an earlier device failure left the TP ranks out of step); "
                       "recreate it");
}

// First `n` rows of a row-major view.
DeviceView rows_of(const DeviceView& v, uint64_t n, uint64_t row_bytes) { return v.slice(0, n * row_bytes); }

// Concatenates the per-rank vocab shards of host logits row `row` into `dst` [tp * vl].
void merge_row(const std::array<std::vector<float>, kQ4MaxTpRanks>& hl, uint32_t tp, uint32_t vl, uint32_t row,
               float* dst) {
    for (uint32_t r = 0; r < tp; ++r) {
        std::memcpy(dst + uint64_t(r) * vl, hl[r].data() + uint64_t(row) * vl, uint64_t(vl) * sizeof(float));
    }
}

uint32_t align_ints(uint32_t n) { return (n + kBlobAlignInts - 1u) / kBlobAlignInts * kBlobAlignInts; }

// FP32 -> BF16, round-to-nearest-even (quiet NaN preserved).
uint16_t f32_to_bf16(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    if ((u & 0x7F800000u) == 0x7F800000u && (u & 0x007FFFFFu) != 0u) return uint16_t((u >> 16) | 0x0040u);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return uint16_t(u >> 16);
}

uint64_t splitmix64(uint64_t* s) {
    uint64_t z = (*s += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}
double uniform01(uint64_t* s) { return double(splitmix64(s) >> 11) * (1.0 / 9007199254740992.0); }

// NaN logits never win and never get sampled.
float sane(float v) { return std::isnan(v) ? -std::numeric_limits<float>::infinity() : v; }

// Every shape constraint of `qwen4_kernels.hpp` / `p2p_allreduce.hpp`, checked before any weight is loaded.
Status check_kernel_geometry(const Qwen4Config& c, uint32_t tp) {
    std::string v;
    auto need = [&](bool ok, const char* rule) {
        if (!ok) v += std::string(v.empty() ? "" : "; ") + rule;
    };
    uint32_t n_linear = 0, n_full = 0;
    for (Qwen4LayerType t : c.layer_types) {
        if (t == Qwen4LayerType::LinearAttention) ++n_linear;
        else ++n_full;
    }
    need(c.layer_types.size() == c.num_hidden_layers, "layer_types.size() == num_hidden_layers");
    need(c.hidden_size % 128u == 0u, "hidden_size % 128 == 0 (FP8 MoE kernel)");
    need(c.hc_count >= 1u && (uint64_t(c.hc_count) * c.hidden_size) % 8u == 0u, "hc_count >= 1, hc * H % 8 == 0");
    need(c.hc_lowrank > 0u && c.hc_lowrank % 8u == 0u, "hc_lowrank % 8 == 0");
    if (n_linear > 0u) {
        need(c.linear_key_head_dim == kQ4GdnHeadDim && c.linear_value_head_dim == kQ4GdnHeadDim,
             "GDN linear_key_head_dim == linear_value_head_dim == 128");
        need(c.linear_conv_kernel_dim == kQ4GdnConvK, "GDN linear_conv_kernel_dim == 4");
    }
    if (n_full > 0u || c.mtp_num_hidden_layers > 0u) {
        need(c.head_dim == kQ4GqaHeadDim, "GQA head_dim == 256");
        need(uint32_t(double(c.head_dim) * c.partial_rotary_factor) == kQ4RotaryDim,
             "GQA rotary_dim = head_dim * partial_rotary_factor == 64");
    }
    if (c.indexer_n_heads > 0u) {
        need(c.indexer_n_heads == kQ4QsaHeads && c.indexer_kv_heads == 1u && c.indexer_head_dim == kQ4QsaHeadDim,
             "QSA indexer 4 heads x 128, 1 kv head");
        need(c.indexer_compress_ratio == kQ4QsaCompress, "QSA indexer_compress_ratio == 4");
        need(c.indexer_budget == 0u || c.indexer_budget == kQ4QsaTopkGroups * kQ4QsaCompress,
             "QSA indexer_budget == 2048");
    }
    need(c.num_experts >= 32u && c.num_experts <= kQ4MoeMaxExperts && c.num_experts % 32u == 0u,
         "num_experts % 32 == 0 in [32, 256] (router top-k kernel)");
    need(c.num_experts_per_tok >= 1u && c.num_experts_per_tok <= c.num_experts, "1 <= num_experts_per_tok <= E");
    if (!c.is_fitq) {  // FITQ: build_qwen4_fitq_plan dry-runs every rank's slicing (16 / rot_out / 32 alignment)
        need(c.fp8_block == kQ4Fp8Block, "routed experts FP8 with 128x128 weight_scale_inv blocks (fp8_block == 128)");
        need(c.moe_intermediate_size % (tp * kQ4Fp8Block) == 0u, "moe_intermediate_size % (tp * 128) == 0");
    }
    need(c.shared_expert_intermediate_size % (tp * 8u) == 0u && c.shared_expert_intermediate_size > 0u,
         "shared_expert_intermediate_size % (tp * 8) == 0");
    need(c.vocab_size % tp == 0u, "vocab_size % tp == 0");
    if (!c.ple_layer_ids.empty()) {
        need(c.ple_embed_dim == c.hidden_size, "ple_embed_dim == hidden_size (ple.key_proj / value_proj [*, H])");
        need(c.ple_conv_kernel_size == kQ4PleConvK, "ple_conv_kernel_size == 4");
        need(c.ple_num_heads() > 0u && c.ple_num_heads() <= kMaxPleHeads, "PLE heads in [1, 64]");
        for (uint32_t l : c.ple_layer_ids) need(l < c.num_hidden_layers, "ple_layer_ids within num_hidden_layers");
    }
    if (v.empty()) return Status::Ok();
    return unsupported("checkpoint geometry is outside the qwen4 gfx1201 kernel contracts: " + v);
}

HipGraphKey make_graph_key(GraphMode mode, uint32_t T, uint32_t S, uint16_t logit_mask, bool want_hc, bool recurrent,
                           bool verify, bool greedy_hs) {
    // Bit layout (Qwen4, D1): num_rows = T; split_k_bucket = logit-row mask (bit t = token row t has a
    // logits row); flags bit0 = verify; extra = {arch Qwen4, ep_rank 0, disc = S | want_hc << 8 | recurrent << 9}.
    HipGraphKey k;
    k.mode           = mode;
    k.num_rows       = uint16_t(T);
    k.split_k_bucket = logit_mask;
    k.head_mode      = 0;
    k.temp_zero      = 0;
    k.kv_dtype       = 0;
    k.flags          = verify ? uint8_t(1u) : uint8_t(0u);
    // bit 10: the logits head is the HeadScreen (argmax ids only) rather than the full-logits GEMV.
    const uint16_t disc = uint16_t(S | (want_hc ? 1u << 8 : 0u) | (recurrent ? 1u << 9 : 0u) |
                                   (greedy_hs ? 1u << 10 : 0u));
    k.extra = make_graph_key_extra(uint8_t(ModelArch::Qwen4), 0u, disc);
    return k;
}

k_p2p::P2PAllReduceArgs ar_args(const DeviceView& in, const DeviceView& out, uint64_t n, k_p2p::P2PDType out_dt) {
    k_p2p::P2PAllReduceArgs a;
    a.input     = in;
    a.output    = out;
    a.residual  = DeviceView{};
    a.num_elems = n;
    a.in_dtype  = k_p2p::P2PDType::F32;
    a.out_dtype = out_dt;
    return a;
}

k_p2p::P2PAllReduceHcWriteArgs ar_hc_args(const DeviceView& in, const DeviceView& h, const DeviceView& inj,
                                          uint32_t T, uint32_t H, uint32_t hc, bool round_bf16,
                                          bool wire_bf16 = false) {
    k_p2p::P2PAllReduceHcWriteArgs a;
    a.input      = in;
    a.h          = h;
    a.inj        = inj;
    a.num_tokens = T;
    a.hidden     = H;
    a.hc         = hc;
    a.round_bf16 = round_bf16;
    a.wire_bf16  = wire_bf16;
    return a;
}

bool p2p_prefill_wire_bf16_enabled() noexcept {
    static const bool enabled = []() {
        const char* v = std::getenv("MAGNETO_Q4_P2P_WIRE_BF16");
        return v == nullptr || v[0] != '0';
    }();
    return enabled;
}

} // namespace

// ============================================================================
// Options
// ============================================================================
Qwen4GraphOptions Qwen4GraphOptions::from_engine(const EngineConfig& e) {
    Qwen4GraphOptions o;
    o.model_dir     = e.model_path;
    o.tp            = e.tp_size == 2u ? 2u : 1u;
    o.device_ids[0] = e.device_id;
    o.device_ids[1] = e.tp_peer_device_id >= 0 ? e.tp_peer_device_id : e.device_id + 1;
    o.max_slots     = std::max<uint32_t>(1u, e.max_num_seqs);
    o.max_model_len = e.max_model_len;
    const uint32_t req_chunk = (e.prefill_chunk == 2048u) ? q4_default_prefill_chunk() : e.prefill_chunk;
    o.max_tokens    = std::max<uint32_t>(kQ4MaxVerifyRows, req_chunk);
    o.max_seqs_per_step = std::max<uint32_t>(1u, e.max_num_seqs);
    o.page_tokens       = e.kv_page_tokens;
    o.kv_budget_bytes   = uint64_t(e.kv_budget_mb) << 20;
    o.spec_rows         = e.spec.mode == SpecMode::Mtp ? std::min<uint32_t>(kQ4MaxSpecRows, e.spec.max_draft_k) : 0u;
    o.logits_rows       = std::max<uint32_t>(64u, o.max_seqs_per_step * (1u + o.spec_rows));
    o.enable_snapshots  = e.enable_ring_snapshots;
    o.use_hip_graphs    = e.use_hip_graphs;
    // The exact NVFP4 HeadScreen overflows its 64-candidate cap on Qwen4's BF16 lm_head and costs 1.2-2.3 ms vs
    // ~0.8 ms dense GEMV + ~15 us device argmax: OFF by default. `MAGNETO_QWEN4_HEAD_SCREEN=1` builds it again
    // (still subject to `--no-head-screen` == !spec.enable_head_screen).
    const char* hs_env = std::getenv("MAGNETO_QWEN4_HEAD_SCREEN");
    o.no_head_screen   = !(hs_env != nullptr && hs_env[0] == '1' && e.spec.enable_head_screen);
    const char* fhs_env     = std::getenv("MAGNETO_FITQ_HEAD_SCREEN");
    o.no_fitq_head_screen   = !e.spec.enable_head_screen || (fhs_env != nullptr && fhs_env[0] == '0');
    // 8 AllReduce blocks (kP2PDefaultBlocks = 32 costs 32 flag round-trips x 80 AllReduces / token).
    // `MAGNETO_P2P_BLOCKS=n` (0 = kP2PDefaultBlocks, <= kP2PMaxBlocks) overrides.
    o.p2p_blocks = 8u;
    if (const char* pb = std::getenv("MAGNETO_P2P_BLOCKS"); pb != nullptr && pb[0] != 0) {
        char*      end = nullptr;
        const long v   = std::strtol(pb, &end, 10);
        if (end != pb && *end == 0 && v >= 0 && v <= long(k_p2p::kP2PMaxBlocks)) o.p2p_blocks = uint32_t(v);
    }
    o.pinned_cap_bytes = uint64_t(e.pinned_staging_mb) << 20;
    // DFlash2 tap point (the tap layers / count are set by the drafter owner, not by EngineConfig).
    if (const char* tm = std::getenv("MAGNETO_Q4_DFLASH_TAP_MODE"); tm != nullptr && tm[0] != 0) {
        const std::string m(tm);
        if (m == "attn_next") o.dflash_tap_mode = Qwen4DFlashTapMode::AttnNext;
        else if (m == "attn_cur") o.dflash_tap_mode = Qwen4DFlashTapMode::AttnCur;
        else if (m == "mean") o.dflash_tap_mode = Qwen4DFlashTapMode::Mean;
        else if (m == "stream0") o.dflash_tap_mode = Qwen4DFlashTapMode::Stream0;
        else if (m == "final_hc") o.dflash_tap_mode = Qwen4DFlashTapMode::FinalHc;
    }
    return o;
}

// ============================================================================
// Lifetime
// ============================================================================
Qwen4Graph::~Qwen4Graph() {
    stop_ple_pool();
    // A poisoned TP=2 graph may have an unmatched AllReduce spinning on one rank: never block on it.
    if (poisoned_) return;
    for (HipDevice* d : devices_) {
        if (d == nullptr) continue;
        (void)d->set_current();
        (void)d->compute_stream().synchronize();
    }
}

void Qwen4Graph::start_ple_pool() {
    if (ple_tables_.empty() || !ple_workers_.empty()) return;
    const uint32_t nthreads = std::min<uint32_t>(q4_ple_threads(), uint32_t(ple_tables_.size()));
    if (nthreads <= 1u) return;
    ple_stop_ = false;
    const uint32_t nw = nthreads - 1u;  // calling thread participates in work too
    ple_workers_.reserve(nw);
    for (uint32_t w = 0; w < nw; ++w) {
        ple_workers_.emplace_back([this]() {
            uint64_t seen_gen = 0u;
            for (;;) {
                const std::function<void(uint32_t)>* fn = nullptr;
                uint32_t total = 0u;
                {
                    std::unique_lock<std::mutex> lk(ple_mu_);
                    ple_cv_work_.wait(lk, [&]() { return ple_stop_ || ple_gen_ != seen_gen; });
                    if (ple_stop_) return;
                    seen_gen = ple_gen_;
                    fn       = ple_fn_;
                    total    = ple_total_tasks_;
                }
                for (;;) {
                    const uint32_t idx = ple_next_idx_.fetch_add(1u, std::memory_order_relaxed);
                    if (idx >= total) break;
                    (*fn)(idx);
                }
                {
                    std::lock_guard<std::mutex> lk(ple_mu_);
                    if (--ple_active_ == 0u) ple_cv_done_.notify_one();
                }
            }
        });
    }
}

void Qwen4Graph::stop_ple_pool() noexcept {
    if (ple_workers_.empty()) return;
    {
        std::lock_guard<std::mutex> lk(ple_mu_);
        ple_stop_ = true;
        ++ple_gen_;
    }
    ple_cv_work_.notify_all();
    for (std::thread& t : ple_workers_) {
        if (t.joinable()) t.join();
    }
    ple_workers_.clear();
}

void Qwen4Graph::ple_parallel_tables(uint32_t num_tables, const std::function<void(uint32_t)>& fn) {
    if (num_tables <= 1u || ple_workers_.empty()) {
        for (uint32_t t = 0u; t < num_tables; ++t) fn(t);
        return;
    }
    {
        std::lock_guard<std::mutex> lk(ple_mu_);
        ple_fn_          = &fn;
        ple_total_tasks_ = num_tables;
        ple_next_idx_.store(0u, std::memory_order_relaxed);
        ple_active_ = uint32_t(ple_workers_.size());
        ++ple_gen_;
    }
    ple_cv_work_.notify_all();
    for (;;) {
        const uint32_t idx = ple_next_idx_.fetch_add(1u, std::memory_order_relaxed);
        if (idx >= num_tables) break;
        fn(idx);
    }
    std::unique_lock<std::mutex> lk(ple_mu_);
    ple_cv_done_.wait(lk, [&]() { return ple_active_ == 0u; });
    ple_fn_ = nullptr;
}

Status Qwen4Graph::mark_poisoned(Status s) {
    poisoned_ = true;
    return Status::Err(s.code, s.message + " [qwen4_graph poisoned: recreate the graph]");
}

Status Qwen4Graph::create(const Qwen4GraphOptions& opts, std::span<HipDevice* const> devices,
                          std::unique_ptr<Qwen4Graph>* out) {
    if (out == nullptr) return bad("create: null out");
    out->reset();
    if (opts.tp != 1u && opts.tp != 2u) return unsupported("tp must be 1 or 2");
    if (opts.max_tokens < kQ4MaxVerifyRows || opts.max_tokens > 65535u) return bad("max_tokens must be in [16, 65535]");
    if (opts.max_seqs_per_step == 0u || opts.max_seqs_per_step > 65535u) return bad("max_seqs_per_step out of range");
    if (opts.max_slots == 0u) return bad("max_slots must be > 0");
    if (opts.spec_rows > kQ4MaxSpecRows) return bad("spec_rows must be <= 15");
    if (opts.logits_rows < std::max<uint32_t>({opts.max_seqs_per_step, kQ4MaxVerifyRows, 1u + opts.spec_rows}))
        return bad("logits_rows must be >= max(max_seqs_per_step, 16, 1 + spec_rows)");
    if (opts.dflash_num_taps > kQ4DFlashMaxTaps) return bad("dflash_num_taps must be <= 8");
    if (opts.p2p_blocks > k_p2p::kP2PMaxBlocks) return bad("p2p_blocks must be <= 64");

    std::unique_ptr<Qwen4Graph> g(new Qwen4Graph());
    g->opts_ = opts;

    // FITQ v1.0 checkpoint (a `.fitq` file or a directory holding exactly one): config comes from the header.
    Qwen4FitqPaths fitq_paths;
    const bool     is_fitq = resolve_qwen4_fitq_paths(opts.model_dir, &fitq_paths).ok();
    if (is_fitq) {
        if (Status s = Qwen4Config::load_fitq(opts.model_dir, &g->cfg_); !s.ok()) return s;
        g->fitq_file_ = fitq_paths.fitq_file;
    } else {
        if (Status s = Qwen4Config::load_file(opts.model_dir + "/config.json", &g->cfg_); !s.ok()) return s;
    }
    const Qwen4Config& c = g->cfg_;
    if (Status s = c.validate_tp(opts.tp); !s.ok()) return s;
    if (Status s = check_kernel_geometry(c, opts.tp); !s.ok()) return s;

    // ---- geometry ----
    const uint32_t tp = opts.tp;
    g->H_ = c.hidden_size;
    g->hc_ = c.hc_count;
    g->C_ = c.hc_count * c.hidden_size;
    g->lowrank_ = c.hc_lowrank;
    g->vocab_ = c.vocab_size;
    g->vocab_local_ = c.vocab_size / tp;
    g->gdn_dims_.num_k_heads = c.linear_num_key_heads / tp;
    g->gdn_dims_.num_v_heads = c.linear_num_value_heads / tp;
    g->gdn_dims_.head_dim    = kQ4GdnHeadDim;
    g->gqa_dims_.num_q_heads  = c.num_attention_heads / tp;
    g->gqa_dims_.num_kv_heads = c.num_key_value_heads / tp;
    g->gqa_dims_.head_dim     = c.head_dim;
    g->gqa_dims_.rotary_dim   = kQ4RotaryDim;
    g->gqa_dims_.rope_theta   = float(c.rope_theta);
    g->has_qsa_ = c.indexer_n_heads > 0u;
    g->qsa_dims_.num_heads  = kQ4QsaHeads;
    g->qsa_dims_.head_dim   = kQ4QsaHeadDim;
    g->qsa_dims_.rotary_dim = kQ4RotaryDim;
    g->qsa_dims_.rope_theta = float(c.rope_theta);
    g->moe_topk_ = c.num_experts_per_tok;
    g->moe_inter_local_ = c.moe_intermediate_size / tp;
    g->shared_inter_local_ = c.shared_expert_intermediate_size / tp;

    // Descriptor blob (I32): cu_seqlens | seq_state_in | tok_state_out | tok_pos | tok_slot (256 B sections).
    const uint32_t S = opts.max_seqs_per_step, MT = opts.max_tokens;
    g->blob_cu_   = 0u;
    g->blob_in_   = align_ints(S + 1u);
    g->blob_out_  = g->blob_in_ + align_ints(S);
    g->blob_pos_  = g->blob_out_ + align_ints(MT);
    g->blob_slot_ = g->blob_pos_ + align_ints(MT);
    g->blob_tok_  = g->blob_slot_ + align_ints(MT);  // token ids (gathered on device: no per-token copies)
    g->blob_ints_ = g->blob_tok_ + align_ints(MT);
    // Exact NVFP4 lm_head HeadScreen: only for shards the pipeline was validated on (V_local >= 4096, H % 64 == 0).
    // (never on FITQ: the lm_head is `plain8`, there is no BF16 shard to build an NVFP4 screen from)
    g->hs_on_ = !c.is_fitq && !opts.no_head_screen && g->vocab_local_ >= 4096u && (g->H_ % 64u) == 0u;

    if (Status s = g->init_devices(devices); !s.ok()) return s;
    if (Status s = g->init_weights(); !s.ok()) return s;
    if (Status s = g->init_p2p(); !s.ok()) return s;
    if (Status s = g->init_workspaces(); !s.ok()) return s;
    if (Status s = g->init_state_pool(); !s.ok()) return s;  // last: KV auto-sizing sees the final free VRAM

    // ---- host scratch: every hot-path container is sized / reserved here ----
    g->segs_.reserve(S);
    g->tok_seq_.assign(MT, 0u);
    g->tok_off_.assign(MT, 0u);
    g->sub_logit_rows_.reserve(MT);
    g->sub_row_ids_.reserve(MT);
    g->result_rows_.reserve(opts.logits_rows);
    g->seq_ctx_.reserve(opts.max_slots);
    g->seq_vrec_.reserve(opts.max_slots);
    g->embed_ids_.assign(MT, 0);
    for (uint32_t r = 0; r < tp; ++r) g->host_logits_[r].assign(uint64_t(opts.logits_rows) * g->vocab_local_, 0.0f);
    for (uint32_t r = 0; r < tp; ++r) {
        g->am_ids_h_[r].assign(opts.logits_rows, 0);
        g->am_vals_h_[r].assign(opts.logits_rows, 0.0f);
    }
    g->row_scratch_.assign(g->vocab_, 0.0f);
    g->idx_scratch_.assign(g->vocab_, 0);
    g->graphs_.reserve(64);
    g->graph_seen_.reserve(64);

    *out = std::move(g);
    return Status::Ok();
}

Status Qwen4Graph::init_devices(std::span<HipDevice* const> devices) {
    const uint32_t tp = opts_.tp;
    if (devices.empty()) {
        const uint64_t cap = opts_.pinned_cap_bytes / tp;
        for (uint32_t r = 0; r < tp; ++r) {
            std::unique_ptr<HipDevice> d;
            if (Status s = HipDevice::create(opts_.device_ids[r], cap, &d); !s.ok()) {
                return wrap(s, "HipDevice::create(rank " + std::to_string(r) + ")");
            }
            devices_.push_back(d.get());
            owned_devices_.push_back(std::move(d));
        }
    } else {
        if (devices.size() != tp) return bad("devices.size() must equal tp");
        for (HipDevice* d : devices) {
            if (d == nullptr) return bad("null device");
            devices_.push_back(d);
        }
    }
    if (tp == 2u && devices_[0]->caps().device_id == devices_[1]->caps().device_id) {
        return bad("TP=2 needs two distinct GPUs");
    }
    return Status::Ok();
}

// ============================================================================
// Weights
// ============================================================================
Status Qwen4Graph::init_weights() {
    const uint32_t tp = opts_.tp;
    SafetensorsIndex index;
    if (cfg_.is_fitq) return init_weights_fitq();
    if (Status s = SafetensorsIndex::load_directory_index(opts_.model_dir, &index); !s.ok()) return s;
    Qwen4LoadPlan plan;
    if (Status s = build_qwen4_load_plan(cfg_, index, tp, &plan); !s.ok()) return s;
    has_mtp_ = cfg_.mtp_num_hidden_layers > 0u;

    {
        std::vector<PinnedBuffer>    staging(tp);
        std::vector<Qwen4RankTarget> targets(tp);
        for (uint32_t r = 0; r < tp; ++r) {
            if (Status s = devices_[r]->set_current(); !s.ok()) return s;
            if (Status s = devices_[r]->pinned_pool().alloc(opts_.loader_staging_bytes, &staging[r]); !s.ok()) {
                return wrap(s, "loader staging (rank " + std::to_string(r) + ")");
            }
            targets[r].device  = devices_[r];
            targets[r].stream  = &stream(r);
            targets[r].staging = staging[r].view();
        }
        Qwen4LoadStats stats;
        if (Status s = load_qwen4_weights(cfg_, index, plan, targets, &weights_, &stats); !s.ok()) return s;
        for (uint32_t r = 0; r < tp; ++r) {
            if (Status s = devices_[r]->set_current(); !s.ok()) return s;
            if (Status s = stream(r).synchronize(); !s.ok()) return s;  // staging is released below
            weight_bytes_[r] = r < stats.rank_vram_bytes.size() ? stats.rank_vram_bytes[r] : 0u;
        }
    }

    // Host-resident PLE n-gram tables (the only model data in host RAM), one per PLE layer.
    for (uint32_t layer : cfg_.ple_layer_ids) {
        std::unique_ptr<PleHostTables> t;
        if (Status s = PleHostTables::load(index, cfg_, layer, &t); !s.ok()) return s;
        if (t->num_heads() > kMaxPleHeads) return unsupported("more than 64 PLE heads");
        const uint64_t bpt = t->bytes_per_token();
        if (bpt != cfg_.ple_embed_dim) return bad("PLE bytes_per_token != ple_embed_dim");
        if (ple_bpt_ != 0u && bpt != ple_bpt_) return bad("PLE tables disagree on bytes_per_token");
        ple_bpt_ = uint32_t(bpt);
        ple_tables_.push_back(std::shared_ptr<const PleHostTables>(std::move(t)));
    }

    converted_.resize(tp);
    views_.resize(tp);
    for (uint32_t r = 0; r < tp; ++r) {
        if (Status s = resolve_views(r); !s.ok()) return s;
    }
    return Status::Ok();
}

// FITQ v1.0: stream every rank's `.fitq` slice to VRAM, share the host PLE tables, resolve the views.
Status Qwen4Graph::init_weights_fitq() {
    const uint32_t tp = opts_.tp;
    Qwen4FitqLoadPlan plan;
    {
        FitqOpenOptions oo{};
        oo.verify_payload_sha256 = false;  // same policy as PleHostTables::get_or_load_fitq (no multi-GiB hash at startup)
        oo.verify_source_files   = false;
        try {
            const FitqFile file = FitqFile::open(fitq_file_, oo);
            if (Status s = build_qwen4_fitq_plan(cfg_, file, tp, &plan); !s.ok()) return s;

            std::vector<PinnedBuffer>    staging(tp);
            std::vector<Qwen4RankTarget> targets(tp);
            for (uint32_t r = 0; r < tp; ++r) {
                if (Status s = devices_[r]->set_current(); !s.ok()) return s;
                if (Status s = devices_[r]->pinned_pool().alloc(opts_.loader_staging_bytes, &staging[r]); !s.ok()) {
                    return wrap(s, "loader staging (rank " + std::to_string(r) + ")");
                }
                targets[r].device  = devices_[r];
                targets[r].stream  = &stream(r);
                targets[r].staging = staging[r].view();
            }
            Qwen4LoadStats stats;
            if (Status s = load_qwen4_fitq_weights(cfg_, file, plan, targets, &fitq_, &stats); !s.ok()) return s;
            for (uint32_t r = 0; r < tp; ++r) {
                if (Status s = devices_[r]->set_current(); !s.ok()) return s;
                if (Status s = stream(r).synchronize(); !s.ok()) return s;  // staging is released below
                weight_bytes_[r] = r < stats.rank_vram_bytes.size() ? stats.rank_vram_bytes[r] : 0u;
            }
        } catch (const std::exception& e) {
            return Status::Err(ErrorCode::FormatError, std::string("qwen4_graph: FITQ open: ") + e.what());
        }
    }
    if (fitq_.size() != tp) return bad("FITQ loader returned the wrong number of ranks");

    // MTP head: only when the `.fitq` actually carries it (an MTP-less quantization is valid).
    has_mtp_ = cfg_.mtp_num_hidden_layers > 0u &&
               fitq_[0].exact("mtp.pre_fc_norm_embedding.weight") != nullptr;
    if (!has_mtp_) cfg_.mtp_num_hidden_layers = 0u;  // state pool / spec must not size for a missing head

    // Host-resident PLE n-gram tables: ONE shared allocation per (file, layer) across DP replicas.
    for (uint32_t layer : cfg_.ple_layer_ids) {
        std::shared_ptr<const PleHostTables> t;
        if (Status s = PleHostTables::get_or_load_fitq(fitq_file_, cfg_, layer, &t); !s.ok()) return s;
        if (t->num_heads() > kMaxPleHeads) return unsupported("more than 64 PLE heads");
        const uint64_t bpt = t->bytes_per_token();
        if (t->storage() != PleStorage::Int8Row || bpt != uint64_t(cfg_.ple_embed_dim) * 2u) {
            return bad("FITQ PLE bytes_per_token != 2 * ple_embed_dim");
        }
        if (ple_bpt_ != 0u && bpt != ple_bpt_) return bad("PLE tables disagree on bytes_per_token");
        ple_bpt_ = uint32_t(bpt);
        ple_tables_.push_back(std::move(t));
    }

    // Largest K any dense launch quantizes (scratch is sized once for every rank).
    fitq_max_k_ = H_;
    for (const Qwen4FitqDeviceWeights& fw : fitq_) {
        for (const auto& kv : fw.linears) fitq_max_k_ = std::max(fitq_max_k_, kv.second.cols);
    }

    converted_.resize(tp);
    views_.resize(tp);
    for (uint32_t r = 0; r < tp; ++r) {
        if (Status s = resolve_views(r); !s.ok()) return s;
    }
    // Exact FITQ Plain8 lm_head HeadScreen v2 (asymmetric 4-bit + 8-segment bound): wins on BOTH 1x/DP=2 and TP=2!
    const char* fhs_env = std::getenv("MAGNETO_FITQ_HEAD_SCREEN");
    bool fhs = !opts_.no_fitq_head_screen && vocab_local_ >= 4096u && (H_ % 32u) == 0u &&
               H_ <= kernels::kFitqPlain8HsMaxK;
    if (fhs_env != nullptr && fhs_env[0] == '0') fhs = false;
    if (fhs_env != nullptr && fhs_env[0] == '1' && !opts_.no_fitq_head_screen &&
        vocab_local_ >= 4096u && (H_ % 32u) == 0u && H_ <= kernels::kFitqPlain8HsMaxK) {
        fhs = true;
    }
    for (uint32_t r = 0; r < tp && fhs; ++r) {
        const auto& lm = views_[r].f_lm_head;
        if (!lm.valid() || lm.kind != FitqStorageKind::Plain8 || lm.rot_out != 1u ||
            lm.rows != vocab_local_ || lm.cols != H_) {
            fhs = false;
        }
    }
    fitq_hs_on_ = fhs;
    return Status::Ok();
}

// FITQ `exact` tensor as a BF16 view (BF16 used in place; F32 converted once, like `bf16_view`).
Status Qwen4Graph::fitq_bf16_view(uint32_t r, const std::string& name, uint64_t min_elems, DeviceView* out) {
    const Qwen4FitqDeviceWeights& fw = fitq_[r];
    const FitqExactTensor*        t  = fw.exact(name);
    if (t == nullptr) {
        if (fw.linear(name) != nullptr) {
            return unsupported("tensor " + name + " is quantized (plain8/packed) in the .fitq but this path needs exact BF16");
        }
        return Status::Err(ErrorCode::FormatError, "qwen4_graph: missing FITQ tensor " + name);
    }
    if (!t->valid()) return Status::Err(ErrorCode::FormatError, "qwen4_graph: empty FITQ tensor " + name);
    if (t->dtype == FitqExactDType::BF16) {
        if (t->data.size / 2u < min_elems) return Status::Err(ErrorCode::FormatError, "qwen4_graph: weight too small: " + name);
        *out = t->data;
        return Status::Ok();
    }
    if (t->dtype != FitqExactDType::F32) {
        return Status::Err(ErrorCode::FormatError, "qwen4_graph: FITQ tensor " + name + " must be exact BF16 or F32");
    }
    const uint64_t n = t->data.size / 4u;
    if (n < min_elems) return Status::Err(ErrorCode::FormatError, "qwen4_graph: weight too small: " + name);
    HipDevice& dev = *devices_[r];
    if (Status s = dev.set_current(); !s.ok()) return s;
    std::vector<float>    f(n);
    std::vector<uint16_t> b(n);
    if (Status s = dev.compute_stream().download_sync(t->data, f.data(), n * 4u); !s.ok()) return s;
    for (uint64_t i = 0; i < n; ++i) b[i] = f32_to_bf16(f[i]);
    DeviceBuffer buf;
    if (Status s = dev.alloc_device(n * 2u, &buf); !s.ok()) return s;
    if (Status s = dev.compute_stream().upload_sync(b.data(), buf.view(), n * 2u); !s.ok()) return s;
    converted_[r].push_back(std::move(buf));
    *out = converted_[r].back().view();
    return Status::Ok();
}

// Any FITQ matrix `[rows, cols]` (LOCAL shape): `plain8` / `packed` -> quantized view, `exact` BF16 -> `Exact` kind.
Status Qwen4Graph::fitq_lin(uint32_t r, const std::string& name, uint64_t rows, uint64_t cols, Qwen4FitqLinear* out) {
    *out = Qwen4FitqLinear{};
    const Qwen4FitqDeviceWeights& fw = fitq_[r];
    const FitqLinearWeight*       l  = fw.linear(name);
    if (l == nullptr) {
        out->kind = FitqStorageKind::Exact;
        out->rows = uint32_t(rows);
        out->cols = uint32_t(cols);
        return fitq_bf16_view(r, name, rows * cols, &out->exact_bf16);
    }
    if (!l->valid()) return Status::Err(ErrorCode::FormatError, "qwen4_graph: empty FITQ linear " + name);
    if (l->rows != rows || l->cols != cols) {
        return Status::Err(ErrorCode::FormatError, "qwen4_graph: FITQ linear " + name + " local shape [" +
                           std::to_string(l->rows) + "," + std::to_string(l->cols) + "] expected [" +
                           std::to_string(rows) + "," + std::to_string(cols) + "]");
    }
    out->kind      = l->kind;
    out->code      = l->code;
    out->unit      = l->unit;
    out->rows      = l->rows;
    out->cols      = l->cols;
    out->rot_in    = l->rot_in;
    out->rot_out   = l->rot_out;
    out->payload   = l->payload;
    out->s_row     = l->s_row;
    out->sign_in   = l->sign_in;
    out->out_signs = l->out_signs;
    return Status::Ok();
}

// BF16 view of a weight (F32 checkpoint tensors are converted once to BF16 and kept in `converted_`).
Status Qwen4Graph::bf16_view(uint32_t r, const std::string& name, uint64_t min_elems, DeviceView* out) {
    if (cfg_.is_fitq) return fitq_bf16_view(r, name, min_elems, out);
    const Qwen4Tensor* t = weights_[r].find(name);
    if (t == nullptr || !t->buf.valid()) return Status::Err(ErrorCode::FormatError, "qwen4_graph: missing weight " + name);
    if (t->dtype == SafetensorsDType::BF16) {
        if (t->buf.size() / 2u < min_elems) return Status::Err(ErrorCode::FormatError, "qwen4_graph: weight too small: " + name);
        *out = t->buf.view();
        return Status::Ok();
    }
    if (t->dtype != SafetensorsDType::F32) {
        return Status::Err(ErrorCode::FormatError, "qwen4_graph: weight " + name + " must be BF16 or F32");
    }
    const uint64_t n = t->buf.size() / 4u;
    if (n < min_elems) return Status::Err(ErrorCode::FormatError, "qwen4_graph: weight too small: " + name);
    HipDevice& dev = *devices_[r];
    if (Status s = dev.set_current(); !s.ok()) return s;
    std::vector<float>    f(n);
    std::vector<uint16_t> b(n);
    if (Status s = dev.compute_stream().download_sync(t->buf.view(), f.data(), n * 4u); !s.ok()) return s;
    for (uint64_t i = 0; i < n; ++i) b[i] = f32_to_bf16(f[i]);
    DeviceBuffer buf;
    if (Status s = dev.alloc_device(n * 2u, &buf); !s.ok()) return s;
    if (Status s = dev.compute_stream().upload_sync(b.data(), buf.view(), n * 2u); !s.ok()) return s;
    converted_[r].push_back(std::move(buf));
    *out = converted_[r].back().view();
    return Status::Ok();
}

Status Qwen4Graph::resolve_views(uint32_t r) {
    if (Status s = devices_[r]->set_current(); !s.ok()) return s;
    Qwen4RankViews& V = views_[r];
    const uint64_t H = H_, C = C_, R = lowrank_;
    auto hc = [&](const std::string& p, bool inj, HcWeights* w) -> Status {
        if (Status s = bf16_view(r, p + "hc_norm.weight", C, &w->norm_w); !s.ok()) return s;
        if (Status s = bf16_view(r, p + "input_mix_weight_down.weight", R * C, &w->w_down); !s.ok()) return s;
        if (Status s = bf16_view(r, p + "input_mix_weight_up.weight", C * R, &w->w_up); !s.ok()) return s;
        if (inj) {
            if (Status s = bf16_view(r, p + "block_inject_weight.weight", uint64_t(hc_) * C, &w->w_inj); !s.ok()) return s;
        }
        w->hidden  = H_;
        w->hc      = hc_;
        w->lowrank = lowrank_;
        return Status::Ok();
    };

    if (cfg_.is_fitq) {
        const FitqInt8RowTable& et = fitq_[r].embed_tokens;
        if (!et.valid() || et.rows != vocab_ || et.cols != H_) {
            return Status::Err(ErrorCode::FormatError, "qwen4_graph: FITQ embed_tokens int8row missing or not [V, H]");
        }
        V.f_embed = et;
        if (fitq_[r].lm_head() == nullptr) {
            return Status::Err(ErrorCode::FormatError, "qwen4_graph: FITQ lm_head.weight must be plain8 (got exact or missing)");
        }
        if (Status s = fitq_lin(r, "lm_head.weight", vocab_local_, H, &V.f_lm_head); !s.ok()) return s;
        if (V.f_lm_head.kind != FitqStorageKind::Plain8) return unsupported("FITQ lm_head must be plain8");
    } else {
        if (Status s = bf16_view(r, kLm + "embed_tokens.weight", uint64_t(vocab_) * H, &V.embed_tokens); !s.ok()) return s;
        if (Status s = bf16_view(r, "lm_head.weight", uint64_t(vocab_local_) * H, &V.lm_head); !s.ok()) return s;
    }
    if (Status s = hc(kLm + "hyper_connection_mixer.", false, &V.final_hc); !s.ok()) return s;

    V.layers.resize(cfg_.num_hidden_layers);
    for (uint32_t l = 0; l < cfg_.num_hidden_layers; ++l) {
        const bool full = cfg_.layer_types[l] == Qwen4LayerType::FullAttention;
        if (Status s = resolve_layer(r, kLm + "layers." + std::to_string(l) + ".", l, full, false, &V.layers[l]); !s.ok()) {
            return s;
        }
    }
    if (cfg_.mtp_num_hidden_layers > 0u && has_mtp_) {
        if (Status s = hc("mtp.hyper_connection_mixer.", false, &V.mtp_final_hc); !s.ok()) return s;
        if (Status s = bf16_view(r, "mtp.pre_fc_norm_embedding.weight", H, &V.mtp_pre_fc_norm_embedding); !s.ok()) return s;
        if (Status s = bf16_view(r, "mtp.fc_embedding.weight", H * H, &V.mtp_fc_embedding); !s.ok()) return s;
        if (Status s = bf16_view(r, "mtp.pre_fc_norm_hidden.weight", C, &V.mtp_pre_fc_norm_hidden); !s.ok()) return s;
        if (Status s = bf16_view(r, "mtp.fc_hidden.weight", H * H, &V.mtp_fc_hidden); !s.ok()) return s;
        V.mtp_layers.resize(cfg_.mtp_num_hidden_layers);
        for (uint32_t j = 0; j < cfg_.mtp_num_hidden_layers; ++j) {
            if (Status s = resolve_layer(r, "mtp.layers." + std::to_string(j) + ".", j, true, true, &V.mtp_layers[j]);
                !s.ok()) {
                return s;
            }
        }
    }
    return build_hc_i8(r);
}

Status Qwen4Graph::build_hc_i8(uint32_t r) {
    const char* env = std::getenv("MAGNETO_Q4_HC_I8");
    if (env != nullptr && std::string_view(env) == "0") return Status::Ok();
    if ((lowrank_ & 7u) != 0u || (C_ & 7u) != 0u) return Status::Ok();
    if (r >= devices_.size() || r >= views_.size()) return bad("build_hc_i8: rank out of range");

    std::vector<HcWeights*> list;
    list.reserve(2u + views_[r].layers.size() * 2u + views_[r].mtp_layers.size() * 2u);
    list.push_back(&views_[r].final_hc);
    for (auto& L : views_[r].layers) {
        list.push_back(&L.attn_hc);
        list.push_back(&L.mlp_hc);
    }
    if (cfg_.mtp_num_hidden_layers > 0u && has_mtp_) {
        list.push_back(&views_[r].mtp_final_hc);
        for (auto& ML : views_[r].mtp_layers) {
            list.push_back(&ML.attn_hc);
            list.push_back(&ML.mlp_hc);
        }
    }

    const uint64_t R = lowrank_, C = C_;
    const uint64_t wd_i8_b = q4_align256(R * C);
    const uint64_t wd_s_b  = q4_align256(R * sizeof(float));
    const uint64_t wu_i8_b = q4_align256(C * R);
    const uint64_t wu_s_b  = q4_align256(C * sizeof(float));
    const uint64_t per_hc  = wd_i8_b + wd_s_b + wu_i8_b + wu_s_b;
    const uint64_t total   = uint64_t(list.size()) * per_hc;
    if (total == 0u) return Status::Ok();

    HipDevice& dev = *devices_[r];
    if (Status s = dev.set_current(); !s.ok()) return s;
    if (hc_i8_slabs_.size() < devices_.size()) hc_i8_slabs_.resize(devices_.size());
    if (Status s = dev.alloc_device(total, &hc_i8_slabs_[r]); !s.ok()) return s;

    const DeviceView slab = hc_i8_slabs_[r].view();
    HipStream&       st   = dev.compute_stream();
    uint64_t         off  = 0u;
    for (HcWeights* hw : list) {
        hw->w_down_i8 = slab.slice(off, R * C);
        off += wd_i8_b;
        hw->w_down_s  = slab.slice(off, R * sizeof(float));
        off += wd_s_b;
        hw->w_up_i8   = slab.slice(off, C * R);
        off += wu_i8_b;
        hw->w_up_s    = slab.slice(off, C * sizeof(float));
        off += wu_s_b;
        if (Status s = launch_hc_quantize_i8(st, hw->w_down, hw->w_down_i8, hw->w_down_s, uint32_t(R), uint32_t(C));
            !s.ok()) {
            return s;
        }
        if (Status s = launch_hc_quantize_i8(st, hw->w_up, hw->w_up_i8, hw->w_up_s, uint32_t(C), uint32_t(R));
            !s.ok()) {
            return s;
        }
    }
    return st.synchronize();
}

Status Qwen4Graph::resolve_layer(uint32_t r, const std::string& p, uint32_t layer, bool full, bool mtp,
                                 Qwen4LayerViews* out) {
    Qwen4LayerViews& L = *out;
    L = Qwen4LayerViews{};
    L.layer = layer;
    L.full  = full;
    L.mtp   = mtp;
    const uint64_t H = H_, C = C_, R = lowrank_;

    // ---- ordinals (state pool: GDN layers in order; kv layers = GQA layers in order, then MTP layers) ----
    if (mtp) {
        uint32_t n_full = 0;
        for (Qwen4LayerType t : cfg_.layer_types) n_full += t == Qwen4LayerType::FullAttention ? 1u : 0u;
        L.kv_ordinal = int32_t(n_full + layer);
    } else {
        uint32_t lin = 0, fa = 0;
        for (uint32_t i = 0; i < layer; ++i) {
            if (cfg_.layer_types[i] == Qwen4LayerType::LinearAttention) ++lin;
            else ++fa;
        }
        if (full) L.kv_ordinal = int32_t(fa);
        else L.linear_ordinal = int32_t(lin);
        for (uint32_t i = 0; i < uint32_t(cfg_.ple_layer_ids.size()); ++i) {
            if (cfg_.ple_layer_ids[i] == layer) L.ple_ordinal = int32_t(i);
        }
    }

    auto hc = [&](const std::string& q, HcWeights* w) -> Status {
        if (Status s = bf16_view(r, q + "hc_norm.weight", C, &w->norm_w); !s.ok()) return s;
        if (Status s = bf16_view(r, q + "input_mix_weight_down.weight", R * C, &w->w_down); !s.ok()) return s;
        if (Status s = bf16_view(r, q + "input_mix_weight_up.weight", C * R, &w->w_up); !s.ok()) return s;
        if (Status s = bf16_view(r, q + "block_inject_weight.weight", uint64_t(hc_) * C, &w->w_inj); !s.ok()) return s;
        w->hidden  = H_;
        w->hc      = hc_;
        w->lowrank = lowrank_;
        return Status::Ok();
    };
    auto raw = [&](const std::string& name, bool fp8, uint64_t min_bytes, DeviceView* v) -> Status {
        const Qwen4Tensor* t = weights_[r].find(name);
        if (t == nullptr || !t->buf.valid()) return Status::Err(ErrorCode::FormatError, "qwen4_graph: missing weight " + name);
        const bool ok_dt = fp8 ? (t->dtype == SafetensorsDType::F8_E4M3 || t->dtype == SafetensorsDType::U8)
                               : t->dtype == SafetensorsDType::F32;
        if (!ok_dt) return Status::Err(ErrorCode::FormatError, "qwen4_graph: unexpected dtype for " + name);
        if (t->buf.size() < min_bytes) return Status::Err(ErrorCode::FormatError, "qwen4_graph: weight too small: " + name);
        *v = t->buf.view();
        return Status::Ok();
    };

    Q4_TRY(hc(p + "attn_hyper_connection.", &L.attn_hc));
    Q4_TRY(hc(p + "mlp_hyper_connection.", &L.mlp_hc));

    if (L.ple_ordinal >= 0) {
        const uint64_t D = cfg_.ple_embed_dim;
        Q4_TRY(bf16_view(r, p + "ple.key_proj.weight", C * D, &L.ple_key_proj));
        Q4_TRY(bf16_view(r, p + "ple.value_proj.weight", H * D, &L.ple_value_proj));
        Q4_TRY(bf16_view(r, p + "ple.conv1d.weight", C * kQ4PleConvK, &L.ple_conv_w));
        Q4_TRY(bf16_view(r, p + "ple.norm_key.weight", C, &L.ple_norm_key));
        Q4_TRY(bf16_view(r, p + "ple.norm_query.weight", C, &L.ple_norm_query));
        Q4_TRY(bf16_view(r, p + "ple.norm_conv.weight", C, &L.ple_norm_conv));
    }

    const bool fq = cfg_.is_fitq;
    if (!full) {
        const uint64_t cc = gdn_dims_.conv_channels(), vd = gdn_dims_.v_dim(), nv = gdn_dims_.num_v_heads;
        const std::string a = p + "linear_attn.";
        if (fq) {  // quantized-or-exact (local shapes: Rows split => rows/tp, out_proj Cols split => K/tp)
            Q4_TRY(fitq_lin(r, a + "in_proj_qkv.weight", cc, H, &L.f_gdn_qkv));
            Q4_TRY(fitq_lin(r, a + "in_proj_z.weight", vd, H, &L.f_gdn_z));
            Q4_TRY(fitq_lin(r, a + "in_proj_a.weight", nv, H, &L.f_gdn_a));
            Q4_TRY(fitq_lin(r, a + "in_proj_b.weight", nv, H, &L.f_gdn_b));
            Q4_TRY(fitq_lin(r, a + "out_proj.weight", H, vd, &L.f_gdn_out));
        } else {
            Q4_TRY(bf16_view(r, a + "in_proj_qkv.weight", cc * H, &L.gdn_in_qkv));
            Q4_TRY(bf16_view(r, a + "in_proj_z.weight", vd * H, &L.gdn_in_z));
            Q4_TRY(bf16_view(r, a + "in_proj_a.weight", nv * H, &L.gdn_in_a));
            Q4_TRY(bf16_view(r, a + "in_proj_b.weight", nv * H, &L.gdn_in_b));
            Q4_TRY(bf16_view(r, a + "out_proj.weight", H * vd, &L.gdn_out_proj));
        }
        Q4_TRY(bf16_view(r, a + "conv1d.weight", cc * kQ4GdnConvK, &L.gdn_conv_w));
        Q4_TRY(bf16_view(r, a + "A_log", nv, &L.gdn_A_log));
        Q4_TRY(bf16_view(r, a + "dt_bias", nv, &L.gdn_dt_bias));
        Q4_TRY(bf16_view(r, a + "norm.weight", kQ4GdnHeadDim, &L.gdn_norm_w));
    } else {
        const uint64_t hd = gqa_dims_.head_dim, nq = gqa_dims_.num_q_heads, nkv = gqa_dims_.num_kv_heads;
        const std::string a = p + "self_attn.";
        const uint64_t iqk_rows = uint64_t(kQ4QsaHeads + 1u) * kQ4QsaHeadDim;
        if (fq) {
            Q4_TRY(fitq_lin(r, a + "q_proj.weight", 2u * nq * hd, H, &L.f_q));
            Q4_TRY(fitq_lin(r, a + "k_proj.weight", nkv * hd, H, &L.f_k));
            Q4_TRY(fitq_lin(r, a + "v_proj.weight", nkv * hd, H, &L.f_v));
            Q4_TRY(fitq_lin(r, a + "o_proj.weight", H, nq * hd, &L.f_o));
            if (has_qsa_) Q4_TRY(fitq_lin(r, a + "indexer.index_qk_proj.weight", iqk_rows, H, &L.f_idx_qk));
        } else {
            Q4_TRY(bf16_view(r, a + "q_proj.weight", 2u * nq * hd * H, &L.q_proj));
            Q4_TRY(bf16_view(r, a + "k_proj.weight", nkv * hd * H, &L.k_proj));
            Q4_TRY(bf16_view(r, a + "v_proj.weight", nkv * hd * H, &L.v_proj));
            Q4_TRY(bf16_view(r, a + "o_proj.weight", H * nq * hd, &L.o_proj));
            if (has_qsa_) Q4_TRY(bf16_view(r, a + "indexer.index_qk_proj.weight", iqk_rows * H, &L.idx_qk_proj));
        }
        Q4_TRY(bf16_view(r, a + "q_norm.weight", hd, &L.q_norm));
        Q4_TRY(bf16_view(r, a + "k_norm.weight", hd, &L.k_norm));
        if (has_qsa_) {
            Q4_TRY(bf16_view(r, a + "indexer.q_layernorm.weight", kQ4QsaHeadDim, &L.idx_q_ln));
            Q4_TRY(bf16_view(r, a + "indexer.k_layernorm.weight", kQ4QsaHeadDim, &L.idx_k_ln));
        }
    }

    // ---- MoE ----
    const uint64_t E = cfg_.num_experts, I = moe_inter_local_, Is = shared_inter_local_, B = kQ4Fp8Block;
    const std::string m = p + "mlp.";
    Q4_TRY(bf16_view(r, m + "gate.weight", E * H, &L.router_w));
    if (fq) {
        auto it = fitq_[r].moe.find(p);
        if (it == fitq_[r].moe.end()) return Status::Err(ErrorCode::FormatError, "qwen4_graph: missing FITQ MoE layer " + p);
        L.fitq_moe = &it->second;
    } else {
        Q4_TRY(raw(m + "experts.gate_proj.weight", true, E * I * H, &L.experts.gate_w));
        Q4_TRY(raw(m + "experts.gate_proj.weight_scale_inv", false, E * (I / B) * (H / B) * 4u, &L.experts.gate_s));
        Q4_TRY(raw(m + "experts.up_proj.weight", true, E * I * H, &L.experts.up_w));
        Q4_TRY(raw(m + "experts.up_proj.weight_scale_inv", false, E * (I / B) * (H / B) * 4u, &L.experts.up_s));
        Q4_TRY(raw(m + "experts.down_proj.weight", true, E * H * I, &L.experts.down_w));
        Q4_TRY(raw(m + "experts.down_proj.weight_scale_inv", false, E * (H / B) * (I / B) * 4u, &L.experts.down_s));
    }
    L.experts.num_experts = cfg_.num_experts;
    L.experts.hidden      = H_;
    L.experts.inter       = moe_inter_local_;
    Q4_TRY(bf16_view(r, m + "shared_expert.gate_proj.weight", Is * H, &L.shared.gate_w));
    Q4_TRY(bf16_view(r, m + "shared_expert.up_proj.weight", Is * H, &L.shared.up_w));
    Q4_TRY(bf16_view(r, m + "shared_expert.down_proj.weight", H * Is, &L.shared.down_w));
    Q4_TRY(bf16_view(r, m + "shared_expert_gate.weight", H, &L.shared.gate_inp));
    L.shared.hidden = H_;
    L.shared.inter  = shared_inter_local_;
    return Status::Ok();
}

// ============================================================================
// P2P AllReduce, workspaces, state pool
// ============================================================================
Status Qwen4Graph::init_p2p() {
    if (opts_.tp != 2u) return Status::Ok();
    const int32_t id0 = devices_[0]->caps().device_id, id1 = devices_[1]->caps().device_id;
    if (Status s = devices_[0]->set_current(); !s.ok()) return s;
    if (Status s = devices_[0]->enable_peer_access(id1); !s.ok()) return wrap(s, "enable_peer_access 0->1");
    if (Status s = devices_[1]->set_current(); !s.ok()) return s;
    if (Status s = devices_[1]->enable_peer_access(id0); !s.ok()) return wrap(s, "enable_peer_access 1->0");

    ar_.resize(2);
    ar_tiny_.resize(2);
    ar_large_.resize(2);
    const uint64_t max_payload   = uint64_t(opts_.max_tokens) * H_ * 4u;  // F32 partials [max_T, H]
    const uint64_t med_payload   = std::min<uint64_t>(max_payload, kP2PMedMaxElems * 4u);
    const uint32_t large_blocks  = std::min<uint32_t>(
        k_p2p::kP2PMaxBlocks,
        std::max<uint32_t>(opts_.p2p_blocks == 0u ? k_p2p::kP2PDefaultBlocks : opts_.p2p_blocks, 64u));
    for (uint32_t r = 0; r < 2u; ++r) {
        if (Status s = devices_[r]->set_current(); !s.ok()) return s;
        if (Status s = k_p2p::p2p_allreduce_create(*devices_[r], int32_t(r), med_payload, opts_.p2p_blocks, &ar_[r]);
            !s.ok()) {
            return wrap(s, "p2p_allreduce_create(rank " + std::to_string(r) + ")");
        }
        ar_[r].spin_limit = opts_.p2p_spin_limit;
        if (Status s = k_p2p::p2p_allreduce_create(*devices_[r], int32_t(r), kP2PTinyMaxElems * 4u, 1u, &ar_tiny_[r]);
            !s.ok()) {
            return wrap(s, "p2p_allreduce_create_tiny(rank " + std::to_string(r) + ")");
        }
        ar_tiny_[r].spin_limit = opts_.p2p_spin_limit;
        if (Status s = k_p2p::p2p_allreduce_create(*devices_[r], int32_t(r), max_payload, large_blocks, &ar_large_[r]);
            !s.ok()) {
            return wrap(s, "p2p_allreduce_create_large(rank " + std::to_string(r) + ")");
        }
        ar_large_[r].spin_limit = opts_.p2p_spin_limit;
    }
    if (Status s = k_p2p::p2p_allreduce_connect(ar_[0], ar_[1]); !s.ok()) return wrap(s, "p2p_allreduce_connect");
    if (Status s = k_p2p::p2p_allreduce_connect(ar_tiny_[0], ar_tiny_[1]); !s.ok()) {
        return wrap(s, "p2p_allreduce_connect_tiny");
    }
    if (Status s = k_p2p::p2p_allreduce_connect(ar_large_[0], ar_large_[1]); !s.ok()) {
        return wrap(s, "p2p_allreduce_connect_large");
    }
    if (Status s = k_p2p::p2p_allreduce_reset(stream(0), ar_[0], stream(1), ar_[1]); !s.ok()) return s;
    if (Status s = k_p2p::p2p_allreduce_reset(stream(0), ar_tiny_[0], stream(1), ar_tiny_[1]); !s.ok()) return s;
    return k_p2p::p2p_allreduce_reset(stream(0), ar_large_[0], stream(1), ar_large_[1]);
}

const k_p2p::P2PAllReduceState& Qwen4Graph::p2p_state(uint32_t r, uint64_t num_elems) const noexcept {
    if (num_elems <= kP2PTinyMaxElems && ar_tiny_.size() == 2u) return ar_tiny_[r];
    if (num_elems <= kP2PMedMaxElems || ar_large_.size() != 2u) return ar_[r];
    return ar_large_[r];
}

// Lays out every per-rank workspace view inside `base` (bump, 256 B aligned). `base` invalid => sizing pass.
Status Qwen4Graph::carve_workspace(uint32_t r, DeviceView base, uint64_t* out_bytes) {
    RankWs&        w  = ws_[r];
    const uint64_t MT = opts_.max_tokens, LR = opts_.logits_rows, H = H_, C = C_;
    uint64_t       off = 0;
    auto take = [&](uint64_t bytes) -> DeviceView {
        bytes = q4_align256(std::max<uint64_t>(bytes, 256u));
        DeviceView v = base.valid() ? base.slice(off, bytes) : DeviceView{};
        off += bytes;
        return v;
    };

    // ---- persistent ----
    w.blob      = take(uint64_t(blob_ints_) * 4u);
    w.x_embed   = take(MT * H * 2u);
    w.h         = take(MT * C * 2u);
    w.x         = take(MT * H * 2u);
    w.inj       = take(MT * hc_ * 4u);
    // hc_read + head mixer: Class X scratch for max(MT, LR) rows, Class F (hipBLASLt hi/lo, prefill) scratch for MT rows.
    w.hc_ws     = take(std::max(hc_workspace_bytes(uint32_t(std::max(MT, LR)), H_, hc_, lowrank_),
                                hc_class_f_workspace_bytes(uint32_t(std::max(MT, LR)), H_, hc_, lowrank_)));
    w.dense_sk_ws = take(q4_linear_bm16_workspace_bytes());
    w.y_part    = take(MT * H * 4u);
    w.y         = take(MT * H * 4u);       // F32 (mixer AllReduce) / BF16 view (MoE output)
    w.hc_states = take(MT * C * 2u);
    w.h_gather  = take(LR * C * 2u);
    w.x_final   = take(LR * H * 2u);
    w.logits    = take(LR * vocab_local_ * 4u);
    w.tok_ids   = base.valid() ? w.blob.slice(uint64_t(blob_tok_) * 4u, MT * 4u) : DeviceView{};
    w.am_ids    = take(LR * 4u);   // per-rank argmax (rank-local id) / value rows: HeadScreen or launch_q4_argmax_f32
    w.am_vals   = take(LR * 4u);
    if (cfg_.is_fitq) {            // FITQ dense scratch: head_rank quantizes up to LR rows, phases up to MT rows
        const uint64_t rows = std::max(MT, LR);
        w.fitq_a_i8   = take(rows * fitq_max_k_);
        w.fitq_amax   = take(rows * 4u);
        w.fitq_suma   = take(rows * 4u);
        w.fitq_splitk = take(kFitqSplitkBytes);
    }
    if (hs_on_) {                  // exact NVFP4 lm_head HeadScreen (Vl x H -> ~0.27 B/elem) + pipeline scratch
        const uint64_t Vl = vocab_local_;
        w.hs_nv     = take(Vl * (H / 2u));
        w.hs_scales = take(Vl * (H / 16u));
        w.hs_gs     = take(Vl * 4u);
        w.hs_beta   = take(Vl * 4u);
        w.hs_abits  = take(uint64_t(kernels::kNvhsMaxRowsHost) * Vl * 4u);
        w.hs_ws     = take(kernels::nvhs_workspace_bytes());
    }
    if (fitq_hs_on_) {             // exact FITQ Plain8 lm_head HeadScreen (Vl x H -> ~0.53 B/elem) + optional 2-bit + ws
        const auto sz = kernels::fitq_plain8_hs_table_sizes(vocab_local_, H_);
        w.fhs_q4     = take(sz.q4_bytes);
        w.fhs_gscale = take(sz.gscale_bytes);
        w.fhs_beta   = take(sz.beta_bytes);
        if (fitq_hs_2bit_enabled()) {
            const auto sz2 = kernels::fitq_plain8_hs2_table_sizes(vocab_local_, H_);
            w.fhs_q2    = take(sz2.q2_bytes);
            w.fhs_beta2 = take(sz2.beta_bytes);
        }
        w.fhs_ws     = take(kernels::fitq_plain8_hs_workspace_bytes(kFitqSimtChunk, vocab_local_));
    }
    w.ple_all = ple_tables_.empty() ? DeviceView{} : take(uint64_t(ple_tables_.size()) * q4_align256(MT * ple_bpt_));

    // ---- union scratch (phases are stream-ordered, never live at the same time) ----
    const uint64_t u0 = off;
    uint64_t       uend = off;
    auto end_union = [&]() { uend = std::max(uend, off); off = u0; };

    if (!ple_tables_.empty()) {
        w.p_e  = take(MT * ple_bpt_ * 2u);
        w.p_k  = take(MT * C * 2u);
        w.p_v  = take(MT * H * 2u);
        w.p_gv = take(MT * C * 2u);
        w.p_ws = take(ple_conv_workspace_bytes(uint32_t(MT), H_, hc_));
    }
    end_union();
    {
        const uint64_t cc = gdn_dims_.conv_channels(), vd = gdn_dims_.v_dim(), nv = gdn_dims_.num_v_heads;
        w.g_qkv  = take(MT * cc * 2u);
        w.g_z    = take(MT * vd * 2u);
        w.g_a    = take(MT * nv * 2u);
        w.g_b    = take(MT * nv * 2u);
        w.g_q    = take(MT * vd * 4u);
        w.g_k    = take(MT * vd * 4u);
        w.g_v    = take(MT * vd * 4u);
        w.g_beta = take(MT * nv * 4u);
        w.g_g    = take(MT * nv * 4u);
        w.g_ws   = take(gdn_conv_workspace_bytes(uint32_t(MT), gdn_dims_));
        w.g_chunk_ws = take(gdn_chunk64_workspace_bytes(uint32_t(MT), gdn_dims_));
        w.g_o    = take(MT * vd * 2u);
        w.g_on   = take(MT * vd * 2u);
    }
    end_union();
    {
        const uint64_t hd = gqa_dims_.head_dim, nq = gqa_dims_.num_q_heads, nkv = gqa_dims_.num_kv_heads;
        w.a_qg   = take(MT * nq * 2u * hd * 2u);
        w.a_k    = take(MT * nkv * hd * 2u);
        w.a_v    = take(MT * nkv * hd * 2u);
        w.a_q    = take(MT * nq * hd * 2u);
        w.a_gate = take(MT * nq * hd * 2u);
        w.a_out  = take(MT * nq * hd * 2u);
        w.a_attn_ws = take(gqa_attn_workspace_bytes(uint32_t(MT), gqa_dims_));
        if (has_qsa_) {
            const uint64_t max_groups = (uint64_t(opts_.max_model_len) + kQ4QsaCompress - 1u) / kQ4QsaCompress;
            w.a_iqk     = take(MT * (kQ4QsaHeads + 1u) * kQ4QsaHeadDim * 2u);
            w.a_iq      = take(MT * kQ4QsaHeads * kQ4QsaHeadDim * 2u);
            w.a_ik      = take(MT * kQ4QsaHeadDim * 2u);
            w.a_scores  = take(MT * max_groups * 4u);
            w.a_sel_idx = take(MT * kQ4QsaMaxSelected * 4u);
            w.a_sel_cnt = take(MT * 4u);
        }
    }
    end_union();
    {
        const uint64_t E = cfg_.num_experts, K = moe_topk_;
        w.m_logits    = take(MT * E * 4u);
        w.m_ids       = take(MT * K * 4u);
        w.m_w         = take(MT * K * 4u);
        w.m_routed    = take(MT * H * 4u);
        w.m_routed_ws = take(moe_routed_workspace_bytes(uint32_t(MT), moe_topk_, moe_inter_local_, H_));
        w.m_shared_ws = take(moe_shared_workspace_bytes(uint32_t(MT), shared_inter_local_, H_));
        if (cfg_.is_fitq) {
            const uint64_t P = MT * K, I = moe_inter_local_;
            w.fitq_moe_mid_bf16      = take(P * I * 2u);
            w.fitq_moe_mid_i8        = take(P * I);
            w.fitq_moe_mid_amax      = take(P * 4u);
            w.fitq_moe_mid_suma      = take(P * 4u);
            w.fitq_moe_a_sorted      = take(P * H);
            w.fitq_moe_amax_sorted   = take(P * 4u);
            w.fitq_moe_suma_sorted   = take(P * 4u);
            w.fitq_moe_wts_sorted    = take(P * 4u);
            w.fitq_moe_pair_pos      = take(P * 4u);
            w.fitq_moe_src_pair      = take(P * 4u);
            w.fitq_moe_exp_cnt       = take(E * 4u);
            w.fitq_moe_exp_off       = take((E + 1u) * 4u);
            const bool compact_ypair = fitq_tiled_moe_enabled() && fitq_moe_atomic_w2_enabled();
            const uint64_t ypair_p   = compact_ypair ? std::min<uint64_t>(P, 16ULL * K) : P;
            w.fitq_moe_ypair         = take(ypair_p * H * 2u);
            w.fitq_moe_splitk        = take(std::max<uint64_t>(
                kFitqMoeSplitkBytes, kernels::fitq_moe_tile_ws_bytes(uint32_t(P), uint32_t(E))));
        }
    }
    end_union();

    *out_bytes = uend;
    return Status::Ok();
}

Status Qwen4Graph::init_workspaces() {
    const uint32_t tp = opts_.tp;
    ws_.resize(tp);
    uint64_t bytes = 0;
    if (Status s = carve_workspace(0, DeviceView{}, &bytes); !s.ok()) return s;  // sizing pass

    const uint64_t max_ple_bytes = uint64_t(ple_tables_.size()) * q4_align256(uint64_t(opts_.max_tokens) * ple_bpt_);
    const uint64_t pin_ple_bytes = ple_tables_.empty()
                                       ? 0u
                                       : std::max<uint64_t>(q4_align256(ple_bpt_),
                                                              std::min<uint64_t>(max_ple_bytes, kPleAllPinnedCapBytes));
    for (uint32_t r = 0; r < tp; ++r) {
        RankWs& w = ws_[r];
        if (Status s = devices_[r]->set_current(); !s.ok()) return s;
        if (Status s = DeviceArena::create(*devices_[r], bytes, &w.arena); !s.ok()) return wrap(s, "workspace arena");
        if (Status s = w.arena->alloc(bytes, kDeviceArenaAlign, &w.base); !s.ok()) return wrap(s, "workspace alloc");
        uint64_t b2 = 0;
        if (Status s = carve_workspace(r, w.base, &b2); !s.ok()) return s;
        if (b2 != bytes) return bad("workspace layout mismatch");
        // Zero once: unused logits rows / scratch never hold garbage NaNs.
        if (Status s = stream(r).memset_async(w.base, 0u, bytes); !s.ok()) return s;

        if (Status s = devices_[r]->pinned_pool().alloc(uint64_t(blob_ints_) * 4u, &w.pin_blob); !s.ok()) {
            return wrap(s, "pinned descriptor blob");
        }
        if (!ple_tables_.empty()) {
            for (uint32_t bi = 0u; bi < 2u; ++bi) {
                if (Status s = devices_[r]->pinned_pool().alloc(pin_ple_bytes, &w.pin_ple_all[bi]); !s.ok()) {
                    return wrap(s, "pinned PLE staging");
                }
            }
        }
        w.batch = Q4Batch{};
        if (hs_on_ || fitq_hs_on_) Q4_TRY(build_head_screen(r));  // stream-ordered after the workspace zero-fill
        if (Status s = stream(r).synchronize(); !s.ok()) return s;
    }
    start_ple_pool();
    workspace_bytes_ = bytes;

    // DFlash2 target taps (rank 0 only): [max_T, num_taps * H] BF16 + [max_T, H] BF16 scratch (FinalHc / tail).
    if (opts_.dflash_num_taps > 0u) {
        for (uint32_t k = 0; k < opts_.dflash_num_taps; ++k) {
            if (opts_.dflash_tap_layers[k] >= cfg_.num_hidden_layers) return bad("dflash_tap_layers: layer out of range");
        }
        const uint64_t taps_b = q4_align256(uint64_t(opts_.max_tokens) * opts_.dflash_num_taps * H_ * 2u);
        const uint64_t tmp_b  = q4_align256(uint64_t(opts_.max_tokens) * H_ * 2u);
        if (Status s = devices_[0]->set_current(); !s.ok()) return s;
        if (Status s = DeviceArena::create(*devices_[0], taps_b + tmp_b, &dflash_arena_); !s.ok()) return wrap(s, "dflash arena");
        if (Status s = dflash_arena_->alloc(taps_b, kDeviceArenaAlign, &dflash_taps_); !s.ok()) return wrap(s, "dflash taps");
        if (Status s = dflash_arena_->alloc(tmp_b, kDeviceArenaAlign, &dflash_tmp_); !s.ok()) return wrap(s, "dflash tmp");
        if (Status s = stream(0).memset_async(dflash_arena_->base_view(), 0u, taps_b + tmp_b); !s.ok()) return s;
        if (Status s = stream(0).synchronize(); !s.ok()) return s;
    }
    return Status::Ok();
}

// Startup: quantize this rank's BF16 lm_head shard [Vl, H] into the exact-screen NVFP4 buffers (same builder the
// inkling2 unembed uses; `QuantKind::None` == dense BF16 exact rescore, SIMT reduction identical to
// `launch_dense_gemv_bf16`, ties -> lowest id, NaN never wins).
Status Qwen4Graph::build_head_screen(uint32_t r) {
    RankWs& w = ws_[r];
    if (fitq_hs_on_) {
        const auto& lm = views_[r].f_lm_head;
        if (!lm.valid() || lm.kind != FitqStorageKind::Plain8 || lm.rows != vocab_local_ || lm.cols != H_) {
            return bad("build_head_screen: FITQ Plain8 lm_head invalid");
        }
        kernels::launch_fitq_plain8_hs_build(stream(r).native_handle(), lm.payload.dev_ptr, lm.s_row.dev_ptr,
                                             w.fhs_q4.dev_ptr, w.fhs_gscale.dev_ptr, w.fhs_beta.dev_ptr, vocab_local_,
                                             H_);
        if (fitq_hs_2bit_enabled() && w.fhs_q2.valid()) {
            kernels::launch_fitq_plain8_hs2_build(stream(r).native_handle(), lm.payload.dev_ptr, w.fhs_gscale.dev_ptr,
                                                  w.fhs_q2.dev_ptr, w.fhs_beta2.dev_ptr, vocab_local_, H_);
        }
        return Status::Ok();
    }
    const DeviceView& lm = views_[r].lm_head;
    if (lm.dev_ptr == nullptr || lm.size < uint64_t(vocab_local_) * H_ * 2u) {
        return bad("build_head_screen: lm_head view too small");
    }
    kernels::launch_nvhs_build(stream(r).native_handle(), QuantKind::None, lm.dev_ptr, nullptr, false, w.hs_nv.dev_ptr,
                               w.hs_scales.dev_ptr, w.hs_gs.dev_ptr, w.hs_beta.dev_ptr, vocab_local_, H_);
    return Status::Ok();
}

Status Qwen4Graph::init_state_pool() {
    Qwen4StateConfig sc;
    sc.num_slots          = opts_.max_slots;
    sc.max_model_len      = opts_.max_model_len;
    sc.page_tokens        = opts_.page_tokens;
    sc.num_pages          = opts_.num_kv_pages;
    sc.kv_budget_bytes    = opts_.kv_budget_bytes;
    sc.vram_reserve_bytes = opts_.vram_reserve_bytes;
    sc.spec_rows          = opts_.spec_rows;
    sc.enable_snapshots   = opts_.enable_snapshots;
    if (Status s = Qwen4StateConfig::from_model(cfg_, opts_.tp, &sc); !s.ok()) return s;
    return Qwen4StatePool::create(sc, std::span<HipDevice* const>(devices_.data(), devices_.size()), &pool_);
}

Qwen4GraphMetrics Qwen4Graph::metrics() const noexcept {
    Qwen4GraphMetrics m = m_;
    m.workspace_bytes_per_rank = workspace_bytes_;
    m.weight_bytes             = weight_bytes_;
    if (pool_) m.state = pool_->metrics();
    return m;
}

// ============================================================================
// Building blocks (all ranks, interleaved, async on the rank compute streams)
// ============================================================================
Status Qwen4Graph::sync_all() {
    if (poisoned_) return poisoned_err();  // an unmatched AllReduce may spin forever: never block on it
    Status first = Status::Ok();
    for (uint32_t r = 0; r < opts_.tp; ++r) {
        Status s = devices_[r]->set_current();
        if (s.ok()) s = stream(r).synchronize();
        if (!s.ok() && first.ok()) first = s;
    }
    return first;
}

Status Qwen4Graph::stage_batch(const Qwen4BatchDesc& d) {
    if (poisoned_) return poisoned_err();
    const uint32_t T = d.num_tokens, S = d.num_seqs;
    if (T == 0u || T > opts_.max_tokens) return bad("stage_batch: num_tokens must be in [1, max_tokens]");
    if (S == 0u || S > opts_.max_seqs_per_step) return bad("stage_batch: num_seqs must be in [1, max_seqs_per_step]");
    if (d.cu_seqlens.size() != S + 1u || d.seq_state_in.size() != S || d.tok_state_out.size() != T ||
        d.tok_pos.size() != T || d.tok_slot.size() != T || (!d.token_ids.empty() && d.token_ids.size() != T)) {
        return bad("stage_batch: descriptor span sizes do not match num_tokens / num_seqs");
    }
    if (d.cu_seqlens[0] != 0 || d.cu_seqlens[S] != int32_t(T)) return bad("stage_batch: cu_seqlens must span [0, T]");
    const int32_t records = int32_t(pool_->config().total_records());
    for (uint32_t s = 0; s < S; ++s) {
        if (d.cu_seqlens[s + 1u] <= d.cu_seqlens[s]) return bad("stage_batch: empty or decreasing cu_seqlens segment");
        if (d.seq_state_in[s] < -1 || d.seq_state_in[s] >= records) return bad("stage_batch: seq_state_in out of range");
    }
    for (uint32_t t = 0; t < T; ++t) {
        // Prewarm rows (slot = pos = -1, state records -1) touch no KV / recurrent state: every state kernel skips them.
        const bool dummy = prewarm_rows_ && d.tok_slot[t] < 0 && d.tok_pos[t] < 0;
        if (!dummy && (d.tok_slot[t] < 0 || uint32_t(d.tok_slot[t]) >= pool_->num_slots())) return bad("stage_batch: tok_slot out of range");
        if (!dummy && (d.tok_pos[t] < 0 || uint32_t(d.tok_pos[t]) >= opts_.max_model_len)) return bad("stage_batch: tok_pos out of range");
        if (d.tok_state_out[t] < -1 || d.tok_state_out[t] >= records) return bad("stage_batch: tok_state_out out of range");
        if (!d.token_ids.empty() && (d.token_ids[t] < 0 || uint32_t(d.token_ids[t]) >= vocab_)) {
            return bad("stage_batch: token id out of range");
        }
    }

    // The pinned blob is reused every step: the previous step's H2D must have drained (no-op when idle).
    if (Status s = sync_all(); !s.ok()) return mark_poisoned(s);
    int32_t* b0  = ws_[0].pin_blob.view().as<int32_t>();
    auto     put = [&](uint32_t off, std::span<const int32_t> src) {
        if (!src.empty() && src.data() != b0 + off) std::memmove(b0 + off, src.data(), src.size_bytes());
    };
    put(blob_cu_, d.cu_seqlens);
    put(blob_in_, d.seq_state_in);
    put(blob_out_, d.tok_state_out);
    put(blob_pos_, d.tok_pos);
    put(blob_slot_, d.tok_slot);
    const bool     has_ids = !d.token_ids.empty();
    if (has_ids) put(blob_tok_, d.token_ids);
    // one contiguous H2D per rank (token ids are the last section: shipped only when present)
    const uint64_t bytes = (uint64_t(has_ids ? blob_tok_ : blob_slot_) + T) * 4u;

    Status s = for_each_rank([&](uint32_t r) -> Status {
        RankWs& w = ws_[r];
        if (r > 0u) std::memcpy(w.pin_blob.host_ptr(), b0, bytes);
        Q4_TRY(stream(r).upload_async(w.pin_blob.view(), w.blob, bytes));
        auto sec = [&](uint32_t off, uint64_t n) { return w.blob.slice(uint64_t(off) * 4u, n * 4u); };
        w.batch.num_tokens    = T;
        w.batch.num_seqs      = S;
        w.batch.cu_seqlens    = sec(blob_cu_, S + 1u);
        w.batch.seq_state_in  = sec(blob_in_, S);
        w.batch.tok_state_out = sec(blob_out_, T);
        w.batch.tok_pos       = sec(blob_pos_, T);
        w.batch.tok_slot      = sec(blob_slot_, T);
        if (has_ids && d.gather_embed) {
            // One gather kernel (ids read from the blob just uploaded) instead of T per-token d2d row copies.
            if (cfg_.is_fitq) Q4_TRY(fitq_embed_lookup(r, T));
            else Q4_TRY(launch_embed_gather(stream(r), views_[r].embed_tokens, w.tok_ids.slice(0, uint64_t(T) * 4u), w.x_embed, T, H_));
        }
        return Status::Ok();
    });
    if (!s.ok()) return mark_poisoned(wrap(s, "stage_batch"));
    m_.step_h2d_bytes += bytes * opts_.tp;
    embed_fused_ = has_ids && !d.gather_embed;  // enter_residual runs the fused gather + enter kernel
    return Status::Ok();
}

Status Qwen4Graph::fitq_embed_lookup(uint32_t r, uint32_t T) {
    const RankWs&           w  = ws_[r];
    const FitqInt8RowTable& et = views_[r].f_embed;
    // Ids were validated < V in stage_batch (dummy / prewarm rows carry token 0): every row is a real int8row row.
    kernels::launch_fitq_embed_lookup(stream(r).native_handle(), w.tok_ids.dev_ptr, et.u8.dev_ptr, et.scale.dev_ptr,
                                      w.x_embed.dev_ptr, T, vocab_, H_, FitqStorageKind::Int8Row, FitqCodeType::Unknown,
                                      1.0f, /*out_is_f32=*/false);
    return Status::Ok();
}

Status Qwen4Graph::enter_residual(uint32_t num_tokens) {
    if (poisoned_) return poisoned_err();
    const uint32_t T = num_tokens;
    if (T == 0u || T > opts_.max_tokens) return bad("enter_residual: num_tokens must be in [1, max_tokens]");
    Status s = for_each_rank([&](uint32_t r) {
        if (embed_fused_ && cfg_.is_fitq) {
            // int8row has no fused gather+enter kernel: GPU lookup (ids from the staged blob) then enter.
            Q4_TRY(fitq_embed_lookup(r, T));
            return launch_hc_enter(stream(r), rows_of(ws_[r].x_embed, T, uint64_t(H_) * 2u),
                                   rows_of(ws_[r].h, T, uint64_t(C_) * 2u), T, H_, hc_);
        }
        if (embed_fused_) {
            return launch_hc_enter_embed(stream(r), views_[r].embed_tokens, ws_[r].tok_ids.slice(0, uint64_t(T) * 4u),
                                         rows_of(ws_[r].x_embed, T, uint64_t(H_) * 2u),
                                         rows_of(ws_[r].h, T, uint64_t(C_) * 2u), T, H_, hc_);
        }
        return launch_hc_enter(stream(r), rows_of(ws_[r].x_embed, T, uint64_t(H_) * 2u),
                               rows_of(ws_[r].h, T, uint64_t(C_) * 2u), T, H_, hc_);
    });
    if (!s.ok()) return stream(0).is_capturing() ? s : mark_poisoned(wrap(s, "enter_residual"));
    return Status::Ok();
}

Status Qwen4Graph::run_decoder_layer(bool mtp, uint32_t index, const Qwen4LayerExec& ex) {
    if (poisoned_) return poisoned_err();
    const std::vector<Qwen4LayerViews>& l0 = mtp ? views_[0].mtp_layers : views_[0].layers;
    if (index >= l0.size()) return bad("run_decoder_layer: layer index out of range");
    if (ex.num_tokens == 0u || ex.num_tokens != ws_[0].batch.num_tokens || ex.num_seqs != ws_[0].batch.num_seqs) {
        return bad("run_decoder_layer: exec shape does not match the staged batch (call stage_batch first)");
    }
    auto lay = [&](uint32_t r) -> const Qwen4LayerViews& {
        return mtp ? views_[r].mtp_layers[index] : views_[r].layers[index];
    };
    // Interleaved per AllReduce segment: enqueue BOTH ranks' compute before either rank hits P2P spin-wait.
    Status s = Status::Ok();
    if (l0[index].ple_ordinal >= 0) s = for_each_rank([&](uint32_t r) { return phase_ple(r, lay(r), ex); });
    if (s.ok()) s = for_each_rank([&](uint32_t r) { return phase_mixer_compute(r, lay(r), ex); });
    if (s.ok()) s = for_each_rank([&](uint32_t r) { return phase_mixer_reduce(r, ex); });
    if (s.ok()) s = for_each_rank([&](uint32_t r) { return phase_moe_compute(r, lay(r), ex); });
    if (s.ok()) s = for_each_rank([&](uint32_t r) { return phase_moe_reduce(r, ex); });
    if (!s.ok()) {
        const Status e = wrap(s, std::string(mtp ? "mtp layer " : "layer ") + std::to_string(index));
        return stream(0).is_capturing() ? e : mark_poisoned(e);
    }
    return Status::Ok();
}

Status Qwen4Graph::run_logits_head(bool mtp, std::span<const uint32_t> rows, uint32_t row_offset, bool rows_exact,
                                   bool greedy_hs, bool hc_rows_exact) {
    if (poisoned_) return poisoned_err();
    if (rows.empty()) return bad("run_logits_head: no rows");
    if (uint64_t(row_offset) + rows.size() > opts_.logits_rows) return bad("run_logits_head: rows exceed logits_rows");
    for (uint32_t r : rows) {
        if (r >= opts_.max_tokens) return bad("run_logits_head: row index >= max_tokens");
    }
    if (mtp && views_[0].mtp_layers.empty()) return bad("run_logits_head: checkpoint has no MTP head");
    Status s = for_each_rank([&](uint32_t r) { return head_rank(r, mtp, rows, row_offset, rows_exact, greedy_hs, hc_rows_exact); });
    if (!s.ok()) return stream(0).is_capturing() ? s : mark_poisoned(wrap(s, "logits head"));
    return Status::Ok();
}

Status Qwen4Graph::allreduce_f32_to_bf16(uint32_t r, const DeviceView& in_f32, const DeviceView& out_bf16,
                                         uint32_t num_tokens) {
    if (poisoned_) return poisoned_err();
    if (opts_.tp != 2u) return unsupported("allreduce_f32_to_bf16 requires tp == 2 (TP=1 has no collective)");
    if (r >= 2u) return bad("allreduce_f32_to_bf16: rank out of range");
    const uint64_t n = uint64_t(num_tokens) * H_;
    if (num_tokens == 0u || num_tokens > opts_.max_tokens) return bad("allreduce_f32_to_bf16: num_tokens out of range");
    if (in_f32.size < n * 4u || out_bf16.size < n * 2u) return bad("allreduce_f32_to_bf16: views too small");
    Status s = devices_[r]->set_current();
    if (s.ok()) {
        s = k_p2p::launch_p2p_allreduce(stream(r), p2p_state(r, n),
                                        ar_args(in_f32.slice(0, n * 4u), out_bf16.slice(0, n * 2u), n, k_p2p::P2PDType::BF16));
    }
    if (!s.ok()) return stream(r).is_capturing() ? s : mark_poisoned(wrap(s, "allreduce_f32_to_bf16"));
    return Status::Ok();
}

Status Qwen4Graph::linear_bf16(uint32_t r, const DeviceView& x, const DeviceView& w, const DeviceView& y, uint32_t m,
                               uint32_t n, uint32_t k, bool f32_out, bool rows_exact, bool allow_wmma) {
    if (r >= devices_.size()) return bad("linear_bf16: rank out of range");
    if (m == 0u || n == 0u || k == 0u) return bad("linear_bf16: empty shape");
    if (rows_exact && (k & 7u) == 0u) {
        const uint64_t ob = f32_out ? 4u : 2u;
        if (x.size < uint64_t(m) * k * 2u || w.size < uint64_t(n) * k * 2u || y.size < uint64_t(m) * n * ob) {
            return bad("linear_bf16: views too small for m/n/k");
        }
        kernels::DenseGemvParams gp{};
        gp.num_rows = m;
        gp.out_rows = n;
        gp.in_cols  = k;
        // k % 8 == 0 (checked above) keeps every row 16-B aligned whenever the base pointer is.
        if ((reinterpret_cast<uintptr_t>(x.dev_ptr) & 15u) == 0u) gp.flags |= 2u;  // x_a16
        if ((reinterpret_cast<uintptr_t>(w.dev_ptr) & 15u) == 0u) gp.flags |= 4u;  // w_a16
        // BF16 WMMA twin: every output element is one fixed-order WMMA chain over K (no split-K, M-tile / wave
        // count only change which tiles a block owns), so a row is bit-identical for any m -- the same
        // decode / verify / MTP parity as the SIMT kernel, at WMMA weight-streaming throughput.
        // The SIMT kernel remains the path for K % 64 != 0 and for the lm_head (HeadScreen parity).
        kernels::launch_dense_gemv_bf16(stream(r).native_handle(), w.dev_ptr, x.dev_ptr, nullptr, y.dev_ptr, f32_out, gp);
        return Status::Ok();
    }
    static const bool kDenseBm16Wmma = []() {
        const char* v = std::getenv("MAGNETO_Q4_DENSE_BM16_WMMA");
        return !(v != nullptr && v[0] == '0');
    }();
    if (!rows_exact && allow_wmma && kDenseBm16Wmma && m == 16u && n <= 4096u && (k & 127u) == 0u &&
        ((reinterpret_cast<uintptr_t>(x.dev_ptr) | reinterpret_cast<uintptr_t>(w.dev_ptr) |
          reinterpret_cast<uintptr_t>(y.dev_ptr)) &
         15u) == 0u &&
        ((n >= 1024u && (n & 31u) == 0u) || (n < 1024u && (n & 15u) == 0u && (k & 511u) == 0u))) {
        return launch_q4_linear_bf16_wmma_bm16(stream(r), x, w, y, ws_[r].dense_sk_ws, m, n, k, f32_out);
    }
    HipBlasLtContext& bl = devices_[r]->blaslt();
    return f32_out ? bl.gemm_bf16_to_f32(stream(r), x, w, y, m, n, k, false, true)
                   : bl.gemm_bf16_to_bf16(stream(r), x, w, y, m, n, k, false, true);
}

// FITQ dense projection: fused R_in + dynamic A8 quantize -> SIMT A8 (M < MAGNETO_FITQ_WMMA_MIN_M, default 4) / INT8 WMMA
// (M >= min_m, incl. rows_exact verify: integer-exact, so 0-bit-diff vs SIMT; BF16 linear_bf16 is unaffected). Output BF16 [m, rows] or F32 (`out_is_f32`: lm_head logits, TP partial sums of Cols-split matrices).
// With MAGNETO_FITQ_WMMA_ROWS_EXACT=0, `rows_exact` instead keeps every row on SIMT (<= kFitqSimtChunk = 16 rows per
// launch). Split-K scratch: splits (4 if N <= 4096 else 2) * m * N * 4 B <= 1 MiB for m <= 16, N <= 8192 (< 2 MiB).
Status Qwen4Graph::linear_fitq(uint32_t r, const DeviceView& x, const Qwen4FitqLinear& w, const DeviceView& y, uint32_t m,
                               bool out_is_f32, bool rows_exact, bool reuse_quant) {
    if (r >= devices_.size()) return bad("linear_fitq: rank out of range");
    if (m == 0u || !w.valid() || w.rows == 0u || w.cols == 0u) return bad("linear_fitq: empty shape / invalid weight");
    if (w.kind == FitqStorageKind::Exact) {
        return linear_bf16(r, x, w.exact_bf16, y, m, w.rows, w.cols, out_is_f32, rows_exact);
    }
    if (w.kind != FitqStorageKind::Plain8 && w.kind != FitqStorageKind::Packed) {
        return unsupported("linear_fitq: only plain8 / packed / exact matrices are dense-launchable");
    }
    RankWs&        ws  = ws_[r];
    const uint64_t cap = std::max<uint64_t>(opts_.max_tokens, opts_.logits_rows);
    const uint64_t ob  = out_is_f32 ? 4u : 2u;
    if (m > cap || w.cols > fitq_max_k_) return bad("linear_fitq: rows / K exceed the FITQ scratch");
    if (x.size < uint64_t(m) * w.cols * 2u || y.size < uint64_t(m) * w.rows * ob) return bad("linear_fitq: views too small");

    void* st = stream(r).native_handle();
    if (!reuse_quant) {
        kernels::launch_fitq_rotate_quant_a8(st, x.dev_ptr, w.rot_in > 1u ? w.sign_in.dev_ptr : nullptr,
                                             ws.fitq_a_i8.dev_ptr, ws.fitq_amax.dev_ptr, ws.fitq_suma.dev_ptr, m,
                                             w.cols, w.rot_in);
    }

    kernels::FitqDenseParams fp{};
    fp.N          = w.rows;
    fp.K          = w.cols;
    fp.rot_in     = w.rot_in;
    fp.rot_out    = w.rot_out;
    fp.unit       = w.unit;
    fp.kind       = w.kind;
    fp.code       = w.code;
    fp.out_is_f32 = out_is_f32;

    const void* out_signs = w.rot_out > 1u ? w.out_signs.dev_ptr : nullptr;
    const bool  simt      = m < fitq_wmma_min_m() || (rows_exact && !fitq_wmma_rows_exact_enabled() && m <= 16u);
    if (!simt) {
        fp.M                     = m;
        const uint32_t sk_splits = (w.rows <= 4096u) ? 4u : 2u;
        void*          sk_ws     = (m <= 16u && w.rows <= 8192u &&
                                    uint64_t(sk_splits) * m * w.rows * sizeof(int32_t) <= ws.fitq_splitk.size)
                                       ? ws.fitq_splitk.dev_ptr
                                       : nullptr;
        kernels::launch_fitq_dense_a8_wmma(st, ws.fitq_a_i8.dev_ptr, ws.fitq_amax.dev_ptr, ws.fitq_suma.dev_ptr,
                                           w.payload.dev_ptr, w.s_row.dev_ptr, out_signs, y.dev_ptr, fp, sk_ws);
        return Status::Ok();
    }
    const uint32_t chunk = rows_exact ? kFitqSimtChunk : m;
    for (uint32_t c0 = 0; c0 < m; c0 += chunk) {
        const uint32_t cm = std::min(chunk, m - c0);
        fp.M              = cm;
        kernels::launch_fitq_dense_a8_simt(
            st, static_cast<const int8_t*>(ws.fitq_a_i8.dev_ptr) + uint64_t(c0) * w.cols,
            static_cast<const float*>(ws.fitq_amax.dev_ptr) + c0, static_cast<const int32_t*>(ws.fitq_suma.dev_ptr) + c0,
            w.payload.dev_ptr, w.s_row.dev_ptr, out_signs, static_cast<uint8_t*>(y.dev_ptr) + uint64_t(c0) * w.rows * ob, fp,
            ws.fitq_splitk.dev_ptr);
    }
    return Status::Ok();
}

Status Qwen4Graph::hc_collapse(uint32_t r, const HcWeights& hw, const DeviceView& h, const DeviceView& x_out,
                               const DeviceView* inj, uint32_t T, float eps, bool rows_exact) {
    if (r >= devices_.size()) return bad("hc_collapse: rank out of range");
    RankWs&    w = ws_[r];
    HipStream& s = stream(r);
    if (!rows_exact && hc_class_f_supported(T, hw.hidden, hw.hc, hw.lowrank)) {
        HipBlasLtContext& bl = devices_[r]->blaslt();
        const DeviceView  ws = w.hc_ws.slice(0, hc_class_f_workspace_bytes(T, hw.hidden, hw.hc, hw.lowrank));
        return inj != nullptr ? launch_hc_read_f(s, bl, hw, h, x_out, *inj, ws, T, eps)
                              : launch_hc_mixer_f(s, bl, hw, h, x_out, ws, T, eps);
    }
    const DeviceView ws = w.hc_ws.slice(0, hc_workspace_bytes(T, hw.hidden, hw.hc, hw.lowrank));
    return inj != nullptr ? launch_hc_read(s, hw, h, x_out, *inj, ws, T, eps) : launch_hc_mixer(s, hw, h, x_out, ws, T, eps);
}

// ============================================================================
// Phases (rank r; the caller interleaves ranks and sets the current device)
// ============================================================================
Status Qwen4Graph::phase_ple(uint32_t r, const Qwen4LayerViews& L, const Qwen4LayerExec& ex) {
    RankWs&            w   = ws_[r];
    HipStream&         s   = stream(r);
    const uint32_t     T   = ex.num_tokens, ord = uint32_t(L.ple_ordinal), D = ple_bpt_;
    const bool         d_exact = qwen4_dense_rows_exact(ex.recurrent, T, ex.num_seqs);
    const uint64_t     H2  = uint64_t(H_) * 2u, C2 = uint64_t(C_) * 2u;
    const float        eps = float(cfg_.rms_norm_eps);
    const DeviceView   e   = rows_of(w.p_e, T, uint64_t(D) * 2u);
    const DeviceView   k   = rows_of(w.p_k, T, C2);
    const DeviceView   v   = rows_of(w.p_v, T, H2);
    const DeviceView   gv  = rows_of(w.p_gv, T, C2);
    const DeviceView   h   = rows_of(w.h, T, C2);

    // e = bf16(fp8(rows) * weight_scale); k = e @ key_proj^T; v = e @ value_proj^T (hipBLASLt, BF16 out).
    // FITQ: the host already dequantized the int8row rows to BF16 (D elements = ple_bpt_ / 2 per token), no GPU convert.
    const uint64_t   t_stride = q4_align256(uint64_t(T) * D);
    const DeviceView ple_tab  = w.ple_all.slice(uint64_t(ord) * t_stride, uint64_t(T) * D);
    if (cfg_.is_fitq) {
        const uint32_t Dm = D / 2u;
        const DeviceView eb = rows_of(ple_tab, T, uint64_t(Dm) * 2u);
        Q4_TRY(linear_bf16(r, eb, L.ple_key_proj, k, T, C_, Dm, false, d_exact));
        Q4_TRY(linear_bf16(r, eb, L.ple_value_proj, v, T, H_, Dm, false, d_exact));
    } else {
        Q4_TRY(launch_ple_fp8_to_bf16(s, rows_of(ple_tab, T, D), e, uint64_t(T) * D, ple_tables_[ord]->weight_scale()));
        Q4_TRY(linear_bf16(r, e, L.ple_key_proj, k, T, C_, D, false, d_exact));
        Q4_TRY(linear_bf16(r, e, L.ple_value_proj, v, T, H_, D, false, d_exact));
    }
    Q4_TRY(launch_ple_gate_gv(s, k, h, v, L.ple_norm_key, L.ple_norm_query, gv, T, H_, hc_, eps));
    return launch_ple_dilated_conv_add(s, w.batch, h, gv, L.ple_norm_conv, L.ple_conv_w, pool_->ple_conv(r, ord),
                                       w.p_ws.slice(0, ple_conv_workspace_bytes(T, H_, hc_)), H_, hc_, eps);
}

Status Qwen4Graph::phase_mixer_compute(uint32_t r, const Qwen4LayerViews& L, const Qwen4LayerExec& ex) {
    RankWs&           w   = ws_[r];
    HipStream&        s   = stream(r);
    const uint32_t    T   = ex.num_tokens;
    // Dense projections only; GDN / GQA / hc_collapse keep `ex.recurrent`.
    const bool        d_exact = qwen4_dense_rows_exact(ex.recurrent, T, ex.num_seqs);
    const uint64_t    H2  = uint64_t(H_) * 2u, C2 = uint64_t(C_) * 2u;
    const float       eps = float(cfg_.rms_norm_eps);
    const DeviceView  h   = rows_of(w.h, T, C2);
    const DeviceView  x   = rows_of(w.x, T, H2);
    const DeviceView  inj = rows_of(w.inj, T, uint64_t(hc_) * 4u);
    const DeviceView  yp = rows_of(w.y_part, T, uint64_t(H_) * 4u);

    Q4_TRY(hc_collapse(r, L.attn_hc, h, x, &inj, T, eps, d_exact));

    // DFlash2 taps on the attn-collapsed activations (rank 0, main trunk only): AttnCur = layer l itself,
    // AttnNext = the collapse of layer l + 1 (== the collapsed residual after tap layer l).
    if (r == 0u && opts_.dflash_num_taps > 0u && !L.mtp &&
        (opts_.dflash_tap_mode == Qwen4DFlashTapMode::AttnCur || opts_.dflash_tap_mode == Qwen4DFlashTapMode::AttnNext)) {
        const uint32_t want = opts_.dflash_tap_mode == Qwen4DFlashTapMode::AttnCur ? L.layer : L.layer - 1u;
        if (opts_.dflash_tap_mode == Qwen4DFlashTapMode::AttnCur || L.layer > 0u) {
            for (uint32_t k = 0; k < opts_.dflash_num_taps; ++k) {
                if (opts_.dflash_tap_layers[k] == want) Q4_TRY(dflash_capture_x(x, T, k));
            }
        }
    }

    if (!L.full) {
        // ---------------- Gated DeltaNet (head-parallel; out_proj column shard -> F32 partial) ----------------
        const GdnDims& d  = gdn_dims_;
        const uint32_t cc = d.conv_channels(), vd = d.v_dim(), nv = d.num_v_heads, lo = uint32_t(L.linear_ordinal);
        const DeviceView qkv = rows_of(w.g_qkv, T, uint64_t(cc) * 2u);
        const DeviceView z   = rows_of(w.g_z, T, uint64_t(vd) * 2u);
        const DeviceView a   = rows_of(w.g_a, T, uint64_t(nv) * 2u);
        const DeviceView b   = rows_of(w.g_b, T, uint64_t(nv) * 2u);
        const DeviceView q   = rows_of(w.g_q, T, uint64_t(vd) * 4u);
        const DeviceView k   = rows_of(w.g_k, T, uint64_t(vd) * 4u);
        const DeviceView v   = rows_of(w.g_v, T, uint64_t(vd) * 4u);
        const DeviceView be  = rows_of(w.g_beta, T, uint64_t(nv) * 4u);
        const DeviceView g   = rows_of(w.g_g, T, uint64_t(nv) * 4u);
        const DeviceView o   = rows_of(w.g_o, T, uint64_t(vd) * 2u);
        const DeviceView on  = rows_of(w.g_on, T, uint64_t(vd) * 2u);
        if (cfg_.is_fitq) {
            bool        have_q    = false;
            const void* q_sign    = nullptr;
            uint32_t    q_rot     = 0;
            uint32_t    q_cols    = 0;
            // reuse_quant: the rotate+A8 quantize of `x` (fitq_a_i8 / fitq_amax / fitq_suma) is shared by every
            // quantized projection with the same sign_in / rot_in / K; both the SIMT and the WMMA launches read it.
            auto        fitq_proj = [&](const Qwen4FitqLinear& wlin, const DeviceView& dst, bool exact) {
                const bool quantized = wlin.kind == FitqStorageKind::Plain8 || wlin.kind == FitqStorageKind::Packed;
                const void* sg       = wlin.rot_in > 1u ? wlin.sign_in.dev_ptr : nullptr;
                const bool  reuse    = quantized && have_q && sg == q_sign && wlin.rot_in == q_rot && wlin.cols == q_cols;
                if (quantized && !reuse) {
                    have_q = true;
                    q_sign = sg;
                    q_rot  = wlin.rot_in;
                    q_cols = wlin.cols;
                }
                return linear_fitq(r, x, wlin, dst, T, false, exact, reuse);
            };
            Q4_TRY(fitq_proj(L.f_gdn_qkv, qkv, d_exact));
            Q4_TRY(fitq_proj(L.f_gdn_z, z, d_exact));
            // gdn_in_a / gdn_in_b (N = 32 / TP): tiny N never goes to hipBLASLt / WMMA (see kBlasLtMinN).
            if (L.f_gdn_a.kind == FitqStorageKind::Exact && L.f_gdn_b.kind == FitqStorageKind::Exact &&
                T <= 16u && (H_ & 7u) == 0u) {
                Q4_TRY(launch_q4_gdn_ab_bf16(s, x, L.f_gdn_a.exact_bf16, L.f_gdn_b.exact_bf16, a, b, T, nv, H_));
            } else {
                Q4_TRY(fitq_proj(L.f_gdn_a, a, d_exact || nv < kBlasLtMinN));  // exact BF16 (tiny) unless quantized
                Q4_TRY(fitq_proj(L.f_gdn_b, b, d_exact || nv < kBlasLtMinN));
            }
        } else if (d_exact && (H_ & 7u) == 0u) {
            // Decode / verify: 4 input projections in ONE launch (same SIMT order as linear_bf16 -> bit-identical).
            const MultiLinearTarget tg[4] = {{L.gdn_in_qkv, qkv, cc}, {L.gdn_in_z, z, vd},
                                                         {L.gdn_in_a, a, nv}, {L.gdn_in_b, b, nv}};
            Q4_TRY(launch_q4_multi_linear_bf16(s, x, tg, 4u, T, H_, false));
        } else {
            Q4_TRY(linear_bf16(r, x, L.gdn_in_qkv, qkv, T, cc, H_, false, d_exact));
            Q4_TRY(linear_bf16(r, x, L.gdn_in_z, z, T, vd, H_, false, d_exact));
            if (T <= 16u && nv < kBlasLtMinN && (H_ & 7u) == 0u) {
                Q4_TRY(launch_q4_gdn_ab_bf16(s, x, L.gdn_in_a, L.gdn_in_b, a, b, T, nv, H_));
            } else {
                // Tiny N (TP=2: 16, TP=1: 32): SIMT GEMV (always valid, <= 128 KiB of weights) instead of a hipBLASLt
                // launch that can fail algo selection and is pure launch overhead at M = 16.
                Q4_TRY(linear_bf16(r, x, L.gdn_in_a, a, T, nv, H_, false, d_exact || nv < kBlasLtMinN));
                Q4_TRY(linear_bf16(r, x, L.gdn_in_b, b, T, nv, H_, false, d_exact || nv < kBlasLtMinN));
            }
        }
        const SlotStateView st = pool_->gdn_state(r, lo);
        if (ex.recurrent && T == ex.num_seqs && q4_gdn_fused_t1_enabled()) {
            Q4_TRY(launch_gdn_fused_t1_step(s, w.batch, d, qkv, a, b, L.gdn_conv_w, L.gdn_A_log, L.gdn_dt_bias,
                                            pool_->gdn_conv(r, lo), st, o));
        } else {
            Q4_TRY(launch_gdn_conv_qk_beta_g(s, w.batch, d, qkv, a, b, L.gdn_conv_w, L.gdn_A_log, L.gdn_dt_bias,
                                             pool_->gdn_conv(r, lo), q, k, v, be, g,
                                             w.g_ws.slice(0, gdn_conv_workspace_bytes(T, d))));
            if (ex.recurrent) Q4_TRY(launch_gdn_recurrent_step(s, w.batch, d, q, k, v, be, g, st, o));
            else Q4_TRY(launch_gdn_chunk64_prefill(s, w.batch, d, q, k, v, be, g, st, o,
                                                   w.g_chunk_ws.slice(0, gdn_chunk64_workspace_bytes(T, d))));
        }
        Q4_TRY(launch_gated_rmsnorm_bf16(s, o, z, L.gdn_norm_w, on, T * nv, kQ4GdnHeadDim, eps));
        if (cfg_.is_fitq) return linear_fitq(r, on, L.f_gdn_out, yp, T, /*out_is_f32=*/true, d_exact);
        return linear_bf16(r, on, L.gdn_out_proj, yp, T, H_, vd, true, d_exact);
    }

    // ---------------- GQA (+ replicated QSA indexer) ----------------
    const GqaDims&    d   = gqa_dims_;
    const uint32_t    hd  = d.head_dim, nq = d.num_q_heads, nkv = d.num_kv_heads, ko = uint32_t(L.kv_ordinal);
    const PagedKvView kv  = pool_->kv(r, ko);
    const DeviceView  qg  = rows_of(w.a_qg, T, uint64_t(nq) * 2u * hd * 2u);
    const DeviceView  kr  = rows_of(w.a_k, T, uint64_t(nkv) * hd * 2u);
    const DeviceView  vr  = rows_of(w.a_v, T, uint64_t(nkv) * hd * 2u);
    const DeviceView  q   = rows_of(w.a_q, T, uint64_t(nq) * hd * 2u);
    const DeviceView  gt  = rows_of(w.a_gate, T, uint64_t(nq) * hd * 2u);
    const DeviceView  out = rows_of(w.a_out, T, uint64_t(nq) * hd * 2u);
    const bool        qsa      = has_qsa_ && (cfg_.is_fitq ? L.f_idx_qk.valid() : L.idx_qk_proj.valid());
    const uint32_t    iqk_dim  = (kQ4QsaHeads + 1u) * kQ4QsaHeadDim;
    const DeviceView  iqk      = qsa ? rows_of(w.a_iqk, T, uint64_t(iqk_dim) * 2u) : DeviceView{};
    if (cfg_.is_fitq) {
        bool        have_q    = false;
        const void* q_sign    = nullptr;
        uint32_t    q_rot     = 0;
        uint32_t    q_cols    = 0;
        auto        fitq_proj = [&](const Qwen4FitqLinear& wlin, const DeviceView& dst) {
            const bool quantized = wlin.kind == FitqStorageKind::Plain8 || wlin.kind == FitqStorageKind::Packed;
            const void* sg       = wlin.rot_in > 1u ? wlin.sign_in.dev_ptr : nullptr;
            const bool  reuse    = quantized && have_q && sg == q_sign && wlin.rot_in == q_rot && wlin.cols == q_cols;
            if (quantized && !reuse) {
                have_q = true;
                q_sign = sg;
                q_rot  = wlin.rot_in;
                q_cols = wlin.cols;
            }
            return linear_fitq(r, x, wlin, dst, T, false, d_exact, reuse);
        };
        Q4_TRY(fitq_proj(L.f_q, qg));
        Q4_TRY(fitq_proj(L.f_k, kr));
        Q4_TRY(fitq_proj(L.f_v, vr));
        if (qsa) Q4_TRY(fitq_proj(L.f_idx_qk, iqk));
    } else if (d_exact && (H_ & 7u) == 0u) {
        // Decode / verify: q/k/v (+ indexer qk) projections in ONE launch (bit-identical to linear_bf16).
        const MultiLinearTarget tg[4] = {{L.q_proj, qg, 2u * nq * hd}, {L.k_proj, kr, nkv * hd},
                                         {L.v_proj, vr, nkv * hd}, {L.idx_qk_proj, iqk, iqk_dim}};
        Q4_TRY(launch_q4_multi_linear_bf16(s, x, tg, qsa ? 4u : 3u, T, H_, false));
    } else {
        Q4_TRY(linear_bf16(r, x, L.q_proj, qg, T, 2u * nq * hd, H_, false, d_exact));
        Q4_TRY(linear_bf16(r, x, L.k_proj, kr, T, nkv * hd, H_, false, d_exact));
        Q4_TRY(linear_bf16(r, x, L.v_proj, vr, T, nkv * hd, H_, false, d_exact));
        if (qsa) Q4_TRY(linear_bf16(r, x, L.idx_qk_proj, iqk, T, iqk_dim, H_, false, d_exact));
    }
    Q4_TRY(launch_gqa_split_q_gate_rope(s, w.batch, d, qg, kr, vr, L.q_norm, L.k_norm, kv, q, gt, eps));

    if (qsa) {
        // Always run: it maintains the per-slot compressed-key groups / pending ring even when the
        // attention below takes the exact-dense entry point.
        const QsaBuffers bufs = pool_->qsa(r, ko);
        Q4_TRY(launch_qsa_index_and_select(s, w.batch, qsa_dims_, iqk, L.idx_q_ln, L.idx_k_ln, bufs,
                                           rows_of(w.a_iq, T, uint64_t(kQ4QsaHeads) * kQ4QsaHeadDim * 2u),
                                           rows_of(w.a_ik, T, uint64_t(kQ4QsaHeadDim) * 2u),
                                           rows_of(w.a_scores, T, uint64_t(bufs.max_groups) * 4u),
                                           rows_of(w.a_sel_idx, T, uint64_t(kQ4QsaMaxSelected) * 4u),
                                           rows_of(w.a_sel_cnt, T, 4u), ex.max_ctx_tokens, eps));
    }
    if (!qsa || ex.dense_attn) {
        Q4_TRY(launch_gqa_dense_attn_gate(s, w.batch, d, q, gt, kv, out,
                                          w.a_attn_ws.slice(0, gqa_attn_workspace_bytes(T, d)), ex.recurrent));
    } else {
        Q4_TRY(launch_gqa_paged_attn_gate(s, w.batch, d, q, gt, kv, rows_of(w.a_sel_idx, T, uint64_t(kQ4QsaMaxSelected) * 4u),
                                          rows_of(w.a_sel_cnt, T, 4u), kQ4QsaMaxSelected, out,
                                          w.a_attn_ws.slice(0, gqa_attn_workspace_bytes(T, d)), ex.recurrent));
    }
    if (cfg_.is_fitq) return linear_fitq(r, out, L.f_o, yp, T, /*out_is_f32=*/true, d_exact);
    return linear_bf16(r, out, L.o_proj, yp, T, H_, nq * hd, true, d_exact);
}

Status Qwen4Graph::phase_mixer_reduce(uint32_t r, const Qwen4LayerExec& ex) {
    RankWs&          w   = ws_[r];
    HipStream&       s   = stream(r);
    const uint32_t   T   = ex.num_tokens;
    const uint64_t   H4  = uint64_t(H_) * 4u, C2 = uint64_t(C_) * 2u;
    const DeviceView h   = rows_of(w.h, T, C2);
    const DeviceView inj = rows_of(w.inj, T, uint64_t(hc_) * 4u);
    const DeviceView yp  = rows_of(w.y_part, T, H4);

    // y = sum over ranks of the F32 partials (kept F32: no extra rounding before hc_write); h += inj * y.
    if (opts_.tp == 2u) {
        const uint64_t ne = uint64_t(T) * H_;
        if ((H_ & 3u) == 0u) {
            const bool wire_bf16 = !ex.recurrent && T >= 64u && (H_ & 7u) == 0u && p2p_prefill_wire_bf16_enabled();
            return k_p2p::launch_p2p_allreduce_hc_write(
                s, p2p_state(r, ne), ar_hc_args(yp, h, inj, T, H_, hc_, /*round_bf16=*/false, wire_bf16));
        }
        DeviceView y = rows_of(w.y, T, H4);
        Q4_TRY(k_p2p::launch_p2p_allreduce(s, p2p_state(r, ne), ar_args(yp, y, ne, k_p2p::P2PDType::F32)));
        return launch_hc_write(s, h, y, Q4DType::F32, inj, T, H_, hc_);
    }
    return launch_hc_write(s, h, yp, Q4DType::F32, inj, T, H_, hc_);
}

// FITQ MoE compute phase: hc_collapse -> BF16 router (F32 logits, top-k softmax) -> routed FITQ experts (F32 `rt`) ->
// BF16 shared expert -> `rt` (TP=2) or `y` (TP=1); paired with `phase_moe_reduce`.
Status Qwen4Graph::fitq_moe_compute(uint32_t r, const Qwen4LayerViews& L, const Qwen4LayerExec& ex) {
    if (L.fitq_moe == nullptr || !L.fitq_moe->gate_up.valid() || !L.fitq_moe->down.valid()) {
        return bad("fitq_moe_dispatch: layer has no FITQ routed-expert slabs");
    }
    RankWs&          w   = ws_[r];
    HipStream&       s   = stream(r);
    const uint32_t   T = ex.num_tokens, E = cfg_.num_experts, K = moe_topk_;
    const uint64_t   H2 = uint64_t(H_) * 2u, C2 = uint64_t(C_) * 2u;
    const float      eps = float(cfg_.rms_norm_eps);
    const DeviceView h   = rows_of(w.h, T, C2);
    const DeviceView x   = rows_of(w.x, T, H2);
    const DeviceView inj = rows_of(w.inj, T, uint64_t(hc_) * 4u);
    const DeviceView lg  = rows_of(w.m_logits, T, uint64_t(E) * 4u);
    const DeviceView ids = rows_of(w.m_ids, T, uint64_t(K) * 4u);
    const DeviceView wt  = rows_of(w.m_w, T, uint64_t(K) * 4u);
    const DeviceView rt  = rows_of(w.m_routed, T, uint64_t(H_) * 4u);  // F32 routed partial
    const DeviceView y   = rows_of(w.y, T, H2);                        // BF16 MoE output
    const uint32_t   Is  = shared_inter_local_;
    const DeviceView sws = w.m_shared_ws.slice(0, moe_shared_workspace_bytes(T, Is, H_));

    const bool d_exact = qwen4_dense_rows_exact(ex.recurrent, T, ex.num_seqs);
    Q4_TRY(hc_collapse(r, L.mlp_hc, h, x, &inj, T, eps, d_exact));
    Q4_TRY(linear_bf16(r, x, L.router_w, lg, T, E, H_, true, d_exact, /*allow_wmma=*/false));
    Q4_TRY(launch_moe_topk_softmax(s, lg, ids, wt, T, E, K, cfg_.norm_topk_prob));

    // ---- routed FITQ experts -> rt (F32 [T, H]) ----
    const FitqMoeGroup& gu = L.fitq_moe->gate_up;
    const FitqMoeGroup& dn = L.fitq_moe->down;
    if (!gu.shared_sign_in && gu.rot_in > 1u) return unsupported("fitq_moe_dispatch: gate_up needs a shared sign_in");
    if (gu.rows_per_expert / 2u != moe_inter_local_ || dn.cols_per_expert != moe_inter_local_ ||
        gu.num_experts != E || dn.num_experts != E) {
        return bad("fitq_moe_dispatch: FITQ MoE group shape mismatch vs config");
    }
    void*          st   = s.native_handle();
    const uint32_t P    = T * K;
    const uint32_t Iloc = moe_inter_local_;
    kernels::launch_fitq_rotate_quant_a8(st, x.dev_ptr, gu.rot_in > 1u ? gu.sign_in.dev_ptr : nullptr,
                                         w.fitq_a_i8.dev_ptr, w.fitq_amax.dev_ptr, w.fitq_suma.dev_ptr, T, H_,
                                         gu.rot_in);

    kernels::FitqMoeParams mp13{};
    mp13.num_rows    = T;
    mp13.num_experts = E;
    mp13.topk        = K;
    mp13.hidden_size = H_;
    mp13.inter_size  = Iloc;
    mp13.rot_in      = gu.rot_in;
    mp13.rot_out     = gu.rot_out;
    mp13.gate_cap    = 0.0f;
    mp13.up_cap      = 0.0f;
    mp13.activation  = kernels::FitqMoeActivation::SiluSwiglu;
    kernels::FitqMoeParams mp2 = mp13;
    mp2.rot_in  = dn.rot_in;
    mp2.rot_out = dn.rot_out;

    const void* w13_osigns = gu.rot_out > 1u ? gu.out_signs.dev_ptr : nullptr;
    const void* w2_osigns  = dn.rot_out > 1u ? dn.out_signs.dev_ptr : nullptr;
    const void* w2_sign_in = dn.rot_in > 1u ? dn.sign_in.dev_ptr : nullptr;
    const auto* d13 = static_cast<const kernels::FitqExpertDesc*>(gu.desc.dev_ptr);
    const auto* d2  = static_cast<const kernels::FitqExpertDesc*>(dn.desc.dev_ptr);

    if (T < fitq_moe_wmma_min_m()) {
        // Decode / small verify: SIMT w13 (+ fused rotate/quant of mid), then SIMT w2 split-K with the top-k
        // combine fused straight into F32 `rt`.
        if (K != 8u || dn.rot_out != 128u || w2_osigns == nullptr) {
            return unsupported("fitq_moe_dispatch: SIMT combine needs topk 8 and down rot_out 128");
        }
        kernels::launch_fitq_moe_w13_het_a8_simt(
            st, w.fitq_a_i8.dev_ptr, w.fitq_amax.dev_ptr, w.fitq_suma.dev_ptr, ids.dev_ptr, wt.dev_ptr,
            gu.streams.dev_ptr, d13, gu.code_mask, gu.s_row.dev_ptr, w13_osigns, w2_sign_in, dn.rot_in,
            w.fitq_moe_mid_bf16.dev_ptr, w.fitq_moe_mid_i8.dev_ptr, w.fitq_moe_mid_amax.dev_ptr,
            w.fitq_moe_mid_suma.dev_ptr, mp13, w.fitq_moe_splitk.dev_ptr);
        kernels::launch_fitq_moe_w2_het_a8_simt_combine(
            st, w.fitq_moe_mid_i8.dev_ptr, w.fitq_moe_mid_amax.dev_ptr, w.fitq_moe_mid_suma.dev_ptr, ids.dev_ptr,
            dn.streams.dev_ptr, d2, dn.code_mask, dn.s_row.dev_ptr, w2_osigns, w.fitq_moe_splitk.dev_ptr,
            rt.dev_ptr, mp2, /*out_is_f32=*/true);
    } else {
        // Prefill / large verify: deterministic grouped INT8 WMMA (sorted by expert), scatter-combine to F32 `rt`.
        kernels::launch_fitq_moe_group_prep(st, ids.dev_ptr, w.fitq_moe_exp_cnt.dev_ptr, w.fitq_moe_exp_off.dev_ptr,
                                            w.fitq_moe_pair_pos.dev_ptr, w.fitq_moe_src_pair.dev_ptr, T, E, K);
        kernels::launch_fitq_moe_gather_a8(
            st, w.fitq_a_i8.dev_ptr, w.fitq_amax.dev_ptr, w.fitq_suma.dev_ptr, wt.dev_ptr,
            w.fitq_moe_src_pair.dev_ptr, w.fitq_moe_a_sorted.dev_ptr, w.fitq_moe_amax_sorted.dev_ptr,
            w.fitq_moe_suma_sorted.dev_ptr, w.fitq_moe_wts_sorted.dev_ptr, P, K, H_);
        const bool tiled_moe = fitq_tiled_moe_enabled();
        const bool atomic_w2 = tiled_moe && fitq_moe_atomic_w2_enabled();
        if (tiled_moe) {
            kernels::launch_fitq_moe_w13_het_a8_wmma_tiled(
                st, w.fitq_moe_a_sorted.dev_ptr, w.fitq_moe_amax_sorted.dev_ptr, w.fitq_moe_suma_sorted.dev_ptr,
                w.fitq_moe_wts_sorted.dev_ptr, w.fitq_moe_exp_off.dev_ptr, gu.streams.dev_ptr, d13, gu.s_row.dev_ptr,
                w13_osigns, w2_sign_in, dn.rot_in, w.fitq_moe_splitk.dev_ptr, w.fitq_moe_mid_bf16.dev_ptr,
                w.fitq_moe_mid_i8.dev_ptr, w.fitq_moe_mid_amax.dev_ptr, w.fitq_moe_mid_suma.dev_ptr, P, T, mp13);
            if (atomic_w2) {
                Q4_TRY(s.memset_async(rt, 0u, rt.size));
                kernels::launch_fitq_moe_w2_het_a8_wmma_atomic_tiled(
                    st, w.fitq_moe_mid_i8.dev_ptr, w.fitq_moe_mid_amax.dev_ptr, w.fitq_moe_mid_suma.dev_ptr,
                    w.fitq_moe_exp_off.dev_ptr, dn.streams.dev_ptr, d2, dn.s_row.dev_ptr, w2_osigns,
                    w.fitq_moe_src_pair.dev_ptr, w.fitq_moe_splitk.dev_ptr, rt.dev_ptr, P, T, mp2);
            } else {
                kernels::launch_fitq_moe_w2_het_a8_wmma_tiled(
                    st, w.fitq_moe_mid_i8.dev_ptr, w.fitq_moe_mid_amax.dev_ptr, w.fitq_moe_mid_suma.dev_ptr,
                    w.fitq_moe_exp_off.dev_ptr, dn.streams.dev_ptr, d2, dn.s_row.dev_ptr, w2_osigns,
                    w.fitq_moe_splitk.dev_ptr, w.fitq_moe_ypair.dev_ptr, P, T, mp2);
            }
        } else {
            const void* b13[kFitqNumCodeTypes]{};
            const void* b2[kFitqNumCodeTypes]{};
            for (uint32_t ct = 0u; ct < kFitqNumCodeTypes; ++ct) {
                b13[ct] = gu.bucket_eids[ct].dev_ptr;
                b2[ct]  = dn.bucket_eids[ct].dev_ptr;
            }
            kernels::launch_fitq_moe_w13_het_a8_wmma(
                st, w.fitq_moe_a_sorted.dev_ptr, w.fitq_moe_amax_sorted.dev_ptr, w.fitq_moe_suma_sorted.dev_ptr,
                w.fitq_moe_wts_sorted.dev_ptr, w.fitq_moe_exp_off.dev_ptr, gu.streams.dev_ptr, d13, gu.bucket_counts,
                b13, gu.s_row.dev_ptr, w13_osigns, w2_sign_in, dn.rot_in, w.fitq_moe_mid_bf16.dev_ptr,
                w.fitq_moe_mid_i8.dev_ptr, w.fitq_moe_mid_amax.dev_ptr, w.fitq_moe_mid_suma.dev_ptr, P, T, mp13);
            kernels::launch_fitq_moe_w2_het_a8_wmma(
                st, w.fitq_moe_mid_i8.dev_ptr, w.fitq_moe_mid_amax.dev_ptr, w.fitq_moe_mid_suma.dev_ptr,
                w.fitq_moe_exp_off.dev_ptr, dn.streams.dev_ptr, d2, dn.bucket_counts, b2, dn.s_row.dev_ptr, w2_osigns,
                w.fitq_moe_ypair.dev_ptr, T, mp2);
        }
        if (!atomic_w2) {
            kernels::launch_fitq_moe_scatter_combine_bf16(st, w.fitq_moe_ypair.dev_ptr, w.fitq_moe_pair_pos.dev_ptr,
                                                          rt.dev_ptr, T, K, H_, /*out_is_f32=*/true);
        }
    }

    // ---- shared expert (BF16, identical to the FP8 path) ----
    const bool       tp2    = opts_.tp == 2u;
    const DeviceView sh_out = tp2 ? rt : y;
    const Q4DType    sh_dt  = tp2 ? Q4DType::F32 : Q4DType::BF16;
    if (ex.recurrent) {
        Q4_TRY(launch_moe_shared_combine(s, x, L.shared, rt, sh_out, sh_dt, sws, T, d_exact));
    } else {
        const uint64_t   TI4  = uint64_t(T) * Is * 4u;
        const DeviceView gate = sws.slice(moe_shared_ws_off_gate_f32(T, Is), TI4);
        const DeviceView up   = sws.slice(moe_shared_ws_off_up_f32(T, Is), TI4);
        const DeviceView dnv  = sws.slice(moe_shared_ws_off_down_f32(T, Is), uint64_t(T) * H_ * 4u);
        const DeviceView mid  = sws.slice(0, uint64_t(T) * Is * 2u);
        const DeviceView sg   = sws.slice(q4_align256(uint64_t(T) * Is * 2u), uint64_t(T) * 4u);
        Q4_TRY(linear_bf16(r, x, L.shared.gate_w, gate, T, Is, H_, true, false));
        Q4_TRY(linear_bf16(r, x, L.shared.up_w, up, T, Is, H_, true, false));
        Q4_TRY(launch_moe_shared_act(s, gate, up, x, L.shared.gate_inp, mid, sg, T, H_, Is));
        Q4_TRY(linear_bf16(r, mid, L.shared.down_w, dnv, T, H_, Is, true, false));
        Q4_TRY(launch_moe_shared_scale_add(s, rt, dnv, sg, sh_out, sh_dt, T, H_));
    }
    return Status::Ok();
}

Status Qwen4Graph::phase_moe_compute(uint32_t r, const Qwen4LayerViews& L, const Qwen4LayerExec& ex) {
    if (cfg_.is_fitq) return fitq_moe_compute(r, L, ex);
    RankWs&           w   = ws_[r];
    HipStream&        s   = stream(r);
    const uint32_t    T   = ex.num_tokens, E = cfg_.num_experts, K = moe_topk_;
    const uint64_t    H2  = uint64_t(H_) * 2u, C2 = uint64_t(C_) * 2u;
    const float       eps = float(cfg_.rms_norm_eps);
    const DeviceView  h   = rows_of(w.h, T, C2);
    const DeviceView  x   = rows_of(w.x, T, H2);
    const DeviceView  inj = rows_of(w.inj, T, uint64_t(hc_) * 4u);
    const DeviceView  lg  = rows_of(w.m_logits, T, uint64_t(E) * 4u);
    const DeviceView  ids = rows_of(w.m_ids, T, uint64_t(K) * 4u);
    const DeviceView  wt  = rows_of(w.m_w, T, uint64_t(K) * 4u);
    const DeviceView  rt  = rows_of(w.m_routed, T, uint64_t(H_) * 4u);
    const DeviceView  y   = rows_of(w.y, T, H2);  // BF16 MoE output
    const uint32_t    Is  = shared_inter_local_;
    const DeviceView  sws = w.m_shared_ws.slice(0, moe_shared_workspace_bytes(T, Is, H_));

    const bool d_exact = qwen4_dense_rows_exact(ex.recurrent, T, ex.num_seqs);
    Q4_TRY(hc_collapse(r, L.mlp_hc, h, x, &inj, T, eps, d_exact));
    // Replicated router (F32 logits): identical inputs on both ranks => identical top-k.
    Q4_TRY(linear_bf16(r, x, L.router_w, lg, T, E, H_, true, d_exact, /*allow_wmma=*/false));
    const DeviceView rws = w.m_routed_ws.slice(0, moe_routed_workspace_bytes(T, K, moe_inter_local_, H_));
    // Small batches (decode / verify): router + bucketing in ONE launch; the routed launcher then skips its bucket.
    const bool fused_route = T <= kQ4MoeNSplitMaxTokens && K <= 8u && E <= kQ4MoeMaxExperts && (E % 32u) == 0u;
    if (fused_route) {
        Q4_TRY(launch_moe_topk_and_bucket(s, lg, ids, wt, rws, T, E, K, cfg_.norm_topk_prob));
    } else {
        Q4_TRY(launch_moe_topk_softmax(s, lg, ids, wt, T, E, K, cfg_.norm_topk_prob));
    }
    // Class X (rows_exact SIMT) vs Class F (prefill BF16-WMMA / opt-in FP8-WMMA).
    Q4_TRY(launch_moe_fp8_routed(s, x, ids, wt, L.experts, rt, rws, T, K, ex.recurrent, fused_route));
    const bool      tp2 = opts_.tp == 2u;
    const DeviceView sh_out = tp2 ? rt : y;
    const Q4DType   sh_dt  = tp2 ? Q4DType::F32 : Q4DType::BF16;
    if (ex.recurrent) {
        // F32 partial = routed_r + sigmoid(g . x) * shared_r (SIMT when d_exact, Split-K WMMA when !d_exact & T in [9,16]).
        Q4_TRY(launch_moe_shared_combine(s, x, L.shared, rt, sh_out, sh_dt, sws, T, d_exact));
    } else {
        // Prefill: shared gate/up/down on hipBLASLt (F32 outputs), only mid is rounded to BF16.
        const uint64_t  TI4 = uint64_t(T) * Is * 4u;
        const DeviceView gate = sws.slice(moe_shared_ws_off_gate_f32(T, Is), TI4);
        const DeviceView up   = sws.slice(moe_shared_ws_off_up_f32(T, Is), TI4);
        const DeviceView dn   = sws.slice(moe_shared_ws_off_down_f32(T, Is), uint64_t(T) * H_ * 4u);
        const DeviceView mid  = sws.slice(0, uint64_t(T) * Is * 2u);
        const DeviceView sg   = sws.slice(q4_align256(uint64_t(T) * Is * 2u), uint64_t(T) * 4u);
        Q4_TRY(linear_bf16(r, x, L.shared.gate_w, gate, T, Is, H_, true, false));
        Q4_TRY(linear_bf16(r, x, L.shared.up_w, up, T, Is, H_, true, false));
        Q4_TRY(launch_moe_shared_act(s, gate, up, x, L.shared.gate_inp, mid, sg, T, H_, Is));
        Q4_TRY(linear_bf16(r, mid, L.shared.down_w, dn, T, H_, Is, true, false));
        Q4_TRY(launch_moe_shared_scale_add(s, rt, dn, sg, sh_out, sh_dt, T, H_));
    }
    return Status::Ok();
}

Status Qwen4Graph::phase_moe_reduce(uint32_t r, const Qwen4LayerExec& ex) {
    RankWs&          w   = ws_[r];
    HipStream&       s   = stream(r);
    const uint32_t   T   = ex.num_tokens;
    const uint64_t   H2  = uint64_t(H_) * 2u, C2 = uint64_t(C_) * 2u;
    const DeviceView h   = rows_of(w.h, T, C2);
    const DeviceView inj = rows_of(w.inj, T, uint64_t(hc_) * 4u);
    const DeviceView rt  = rows_of(w.m_routed, T, uint64_t(H_) * 4u);
    const DeviceView y   = rows_of(w.y, T, H2);
    if (opts_.tp == 2u) {
        // One AllReduce of the F32 partials, one RNE rounding to BF16 (+ fused h += inj * y).
        const uint64_t ne = uint64_t(T) * H_;
        if ((H_ & 3u) == 0u) {
            const bool wire_bf16 = !ex.recurrent && T >= 64u && (H_ & 7u) == 0u && p2p_prefill_wire_bf16_enabled();
            return k_p2p::launch_p2p_allreduce_hc_write(
                s, p2p_state(r, ne), ar_hc_args(rt, h, inj, T, H_, hc_, /*round_bf16=*/true, wire_bf16));
        }
        Q4_TRY(k_p2p::launch_p2p_allreduce(s, p2p_state(r, ne), ar_args(rt, y, ne, k_p2p::P2PDType::BF16)));
    }
    return launch_hc_write(s, h, y, Q4DType::BF16, inj, T, H_, hc_);
}

Status Qwen4Graph::head_rank(uint32_t r, bool mtp, std::span<const uint32_t> sel, uint32_t row_offset,
                             bool rows_exact, bool greedy_hs, bool hc_rows_exact) {
    RankWs&        w  = ws_[r];
    HipStream&     s  = stream(r);
    const uint32_t n  = uint32_t(sel.size());
    const uint64_t rb = uint64_t(C_) * 2u;

    bool contiguous = true;
    for (uint32_t i = 1; i < n && contiguous; ++i) contiguous = sel[i] == sel[0] + i;
    DeviceView src;
    if (contiguous) {
        src = w.h.slice(uint64_t(sel[0]) * rb, uint64_t(n) * rb);
    } else {
        for (uint32_t i = 0; i < n;) {  // coalesced runs of consecutive rows
            uint32_t j = i;
            while (j + 1u < n && sel[j + 1u] == sel[j] + 1u) ++j;
            const uint64_t len = uint64_t(j - i + 1u) * rb;
            Q4_TRY(s.copy_d2d_async(w.h.slice(uint64_t(sel[i]) * rb, len), w.h_gather.slice(uint64_t(i) * rb, len), len));
            i = j + 1u;
        }
        src = rows_of(w.h_gather, n, rb);
    }
    const HcWeights& hc = mtp ? views_[r].mtp_final_hc : views_[r].final_hc;
    const DeviceView xf = rows_of(w.x_final, n, uint64_t(H_) * 2u);
    // Single-row, MTP and decode / verify heads all share the same exact SIMT reduction order (mixer + lm_head).
    // `head_exact` (dense lm_head + HeadScreen eligibility) follows qwen4_dense_rows_exact; the final hc_collapse keeps
    // the recurrent-step rule (`hc_rows_exact` = ex.recurrent), so c = 16 decode only moves the lm_head GEMM.
    const bool head_exact = rows_exact || mtp || n == 1u;
    const bool hc_exact   = hc_rows_exact || mtp || n == 1u;
    Q4_TRY(hc_collapse(r, hc, src, xf, nullptr, n, float(cfg_.rms_norm_eps), hc_exact));
    if (greedy_hs) {
        // Exact HeadScreen: per-rank argmax of x @ lm_head_r^T without reading the full lm_head shard.
        if (!greedy_hs_eligible(n, head_exact) || uint64_t(row_offset) + n > opts_.logits_rows) {
            return bad("head_rank: greedy HeadScreen not eligible for this head");
        }
        if (fitq_hs_on_) {
            const auto& lm = views_[r].f_lm_head;
            kernels::launch_fitq_rotate_quant_a8(
                s.native_handle(), xf.dev_ptr, lm.rot_in > 1u ? lm.sign_in.dev_ptr : nullptr,
                w.fitq_a_i8.dev_ptr, w.fitq_amax.dev_ptr, w.fitq_suma.dev_ptr, n, H_, lm.rot_in);
            kernels::launch_fitq_plain8_hs_pipeline(
                s.native_handle(), w.fitq_a_i8.dev_ptr, w.fitq_amax.dev_ptr, w.fitq_suma.dev_ptr,
                lm.payload.dev_ptr, lm.s_row.dev_ptr, w.fhs_q4.dev_ptr, w.fhs_gscale.dev_ptr, w.fhs_beta.dev_ptr,
                w.fhs_ws.dev_ptr, w.am_ids.slice(uint64_t(row_offset) * 4u, uint64_t(n) * 4u).dev_ptr,
                w.am_vals.slice(uint64_t(row_offset) * 4u, uint64_t(n) * 4u).dev_ptr, n, vocab_local_, H_,
                n == 1u ? w.fhs_q2.dev_ptr : nullptr, n == 1u ? w.fhs_beta2.dev_ptr : nullptr);
            return Status::Ok();
        }
        const DeviceView& lm = views_[r].lm_head;
        kernels::launch_nvhs_multi_pipeline(
            s.native_handle(), xf.dev_ptr, w.hs_nv.dev_ptr, w.hs_scales.dev_ptr, w.hs_gs.dev_ptr, w.hs_beta.dev_ptr,
            QuantKind::None, lm.dev_ptr, nullptr, false, w.hs_abits.dev_ptr, w.hs_ws.dev_ptr,
            w.am_ids.slice(uint64_t(row_offset) * 4u, uint64_t(n) * 4u).dev_ptr,
            w.am_vals.slice(uint64_t(row_offset) * 4u, uint64_t(n) * 4u).dev_ptr, n, vocab_local_, H_,
            /*ignore_eos=*/false, /*eos_token_id=*/-1, /*force_exact_fallback=*/false);
        return Status::Ok();
    }
    const uint64_t vb = uint64_t(vocab_local_) * 4u;
    if (cfg_.is_fitq) {  // plain8 lm_head, F32 logits; head_exact => per-row-independent SIMT chunks
        return linear_fitq(r, xf, views_[r].f_lm_head, w.logits.slice(uint64_t(row_offset) * vb, n * vb), n,
                           /*out_is_f32=*/true, head_exact);
    }
    // allow_wmma = false only pins the SIMT order when head_exact (HeadScreen exact rescore parity); linear_bf16
    // ignores it otherwise, so a !head_exact head (c = 16 decode, n >= 2) reaches hipBLASLt (F32 out).
    return linear_bf16(r, xf, views_[r].lm_head, w.logits.slice(uint64_t(row_offset) * vb, n * vb), n, vocab_local_, H_,
                       /*f32_out=*/true, head_exact, /*allow_wmma=*/false);
}

// ============================================================================
// forward_tokens
// ============================================================================
Status Qwen4Graph::validate_request(const Qwen4ForwardRequest& req) {
    if (poisoned_) return poisoned_err();
    const uint32_t n = uint32_t(req.seqs.size());
    if (n == 0u) return bad("forward_tokens: empty request");
    if (n > pool_->num_slots()) return bad("forward_tokens: more sequences than slots");
    const uint32_t max_verify = std::min<uint32_t>(kQ4MaxVerifyRows, 1u + opts_.spec_rows);
    uint64_t       logit_rows = 0;
    for (uint32_t i = 0; i < n; ++i) {
        const Qwen4SeqInput& q   = req.seqs[i];
        auto                 err = [&](const char* m) { return bad("forward_tokens: seq " + std::to_string(i) + ": " + m); };
        if (q.slot >= pool_->num_slots() || !pool_->slot_active(q.slot)) return err("slot not allocated");
        if (q.tokens.empty()) return err("no tokens");
        if (q.pos0 != pool_->seq_len(q.slot)) return err("pos0 != state_pool().seq_len(slot)");
        if (uint64_t(q.pos0) + q.tokens.size() > opts_.max_model_len) {
            return Status::Err(ErrorCode::ContextOverflow, "qwen4_graph: forward_tokens: seq exceeds max_model_len");
        }
        if (pool_->verify_open(q.slot)) return err("a verify window is open on the slot (commit_verify first)");
        if (q.verify) {
            if (q.tokens.size() > max_verify) return err("verify window exceeds min(16, 1 + spec_rows) rows");
            if (!pool_->state_valid(q.slot)) return err("verify needs committed state (prefill first)");
        }
        for (int32_t id : q.tokens) {
            if (id < 0 || uint32_t(id) >= vocab_) return err("token id out of range");
        }
        for (uint32_t j = 0; j < i; ++j) {
            if (req.seqs[j].slot == q.slot) return err("slot appears twice in one request");
        }
        logit_rows += q.all_logits ? q.tokens.size() : (q.want_logits ? 1u : 0u);
    }
    if (!req.host_logits && logit_rows > opts_.logits_rows) {
        return bad("forward_tokens: requested logits rows exceed logits_rows (use host_logits for offline gathers)");
    }

    // Side effects only after every check passed: KV pages first (may fail on OOM), then verify windows.
    for (const Qwen4SeqInput& q : req.seqs) {
        if (Status s = pool_->ensure_capacity(q.slot, q.pos0 + uint32_t(q.tokens.size())); !s.ok()) return s;
    }
    seq_ctx_.clear();
    seq_vrec_.clear();
    for (const Qwen4SeqInput& q : req.seqs) {
        seq_ctx_.push_back(pool_->ple_context(q.slot));
        std::array<int32_t, kQ4MaxVerifyRows> rec;
        rec.fill(-1);
        seq_vrec_.push_back(rec);
        if (q.verify) {
            if (Status s = pool_->begin_verify(q.slot, uint32_t(q.tokens.size()), seq_vrec_.back()); !s.ok()) {
                return mark_poisoned(wrap(s, "begin_verify"));
            }
        }
    }
    return Status::Ok();
}

Status Qwen4Graph::stage_sub_batch(const Qwen4ForwardRequest& req, std::span<const Segment> segs, uint32_t T) {
    if (Status s = sync_all(); !s.ok()) return mark_poisoned(s);  // pinned staging reuse
    const uint32_t S   = uint32_t(segs.size());
    int32_t*       b   = ws_[0].pin_blob.view().as<int32_t>();
    int32_t*       cu  = b + blob_cu_;
    int32_t*       sin = b + blob_in_;
    int32_t*       out = b + blob_out_;
    int32_t*       pos = b + blob_pos_;
    int32_t*       slt = b + blob_slot_;
    cu[0]              = 0;
    uint32_t row       = 0;
    for (uint32_t k = 0; k < S; ++k) {
        const Segment&       g   = segs[k];
        const Qwen4SeqInput& q   = req.seqs[g.seq];
        const int32_t        cur = pool_->current_record(q.slot);
        cu[k + 1u] = cu[k] + int32_t(g.count);
        sin[k]     = pool_->state_in_record(q.slot);  // -1 before the first committed token
        for (uint32_t i = 0; i < g.count; ++i, ++row) {
            const uint32_t j = g.offset + i;
            pos[row]         = int32_t(q.pos0 + j);
            slt[row]         = int32_t(q.slot);
            // verify: row r writes version record r; otherwise the segment's last token persists the state.
            out[row]         = q.verify ? seq_vrec_[g.seq][j] : (i + 1u == g.count ? cur : -1);
            embed_ids_[row]  = q.tokens[j];
        }
    }
    Qwen4BatchDesc d;
    d.num_tokens    = T;
    d.num_seqs      = S;
    d.cu_seqlens    = std::span<const int32_t>(cu, S + 1u);
    d.seq_state_in  = std::span<const int32_t>(sin, S);
    d.tok_state_out = std::span<const int32_t>(out, T);
    d.tok_pos       = std::span<const int32_t>(pos, T);
    d.tok_slot      = std::span<const int32_t>(slt, T);
    d.token_ids     = std::span<const int32_t>(embed_ids_.data(), T);
    d.gather_embed  = false;  // ids ride the blob; run_body's enter_residual gathers + enters in one kernel
    Q4_TRY(stage_batch(d));

    // ---- PLE rows: host gather (exact I64 hash) -> contiguous pinned staging -> coalesced H2D per rank ----
    if (ple_tables_.empty()) return Status::Ok();
    const int32_t  eos        = cfg_.ple_eos();
    const uint64_t bpt        = ple_bpt_;
    const uint32_t num_tables = uint32_t(ple_tables_.size());
    const uint64_t t_stride   = q4_align256(uint64_t(T) * bpt);
    const uint64_t pin_cap    = ws_[0].pin_ple_all[0].size();

    ple_tok_ctx_.clear();
    ple_tok_ctx_.reserve(T);
    for (const Segment& g : segs) {
        const Qwen4SeqInput& q   = req.seqs[g.seq];
        PleContext           ctx = seq_ctx_[g.seq];
        for (uint32_t i = 0; i < g.count; ++i) {
            const int32_t tok = q.tokens[g.offset + i];
            ple_tok_ctx_.push_back(PleTokCtx{tok, ctx});
            ctx = ctx.advanced(tok, eos);
        }
    }

    auto fill_table_rows = [&](const PleHostTables& tab, uint32_t r0, uint32_t rn, uint8_t* dst) {
        const uint32_t rd = tab.row_dim(), nh = tab.num_heads();
        std::array<int64_t, kMaxPleHeads> idx{};
        for (uint32_t rr = r0; rr < r0 + rn; ++rr) {
            const PleTokCtx& tc = ple_tok_ctx_[rr];
            tab.compute_ngram_indices(tc.ctx, tc.tok, idx.data());
            uint8_t* p = dst + uint64_t(rr - r0) * bpt;
            if (tab.storage() == PleStorage::Int8Row) {
                for (uint32_t hh = 0; hh < nh; ++hh) {
                    const uint64_t gr = uint64_t(idx[hh]);
                    ple_dequant_int8row_bf16(tab.row(gr), tab.scale_f16(gr), rd,
                                             reinterpret_cast<uint16_t*>(p + uint64_t(hh) * rd * 2u));
                }
            } else {
                for (uint32_t hh = 0; hh < nh; ++hh) std::memcpy(p + uint64_t(hh) * rd, tab.row(uint64_t(idx[hh])), rd);
            }
        }
    };

    if (t_stride <= pin_cap) {
        const uint32_t tables_per_chunk = std::max<uint32_t>(1u, uint32_t(pin_cap / t_stride));
        for (uint32_t t0 = 0; t0 < num_tables; t0 += tables_per_chunk) {
            const uint32_t t1  = std::min(num_tables, t0 + tables_per_chunk);
            const uint32_t pbi = ple_pin_idx_ & 1u;
            ple_pin_idx_       = pbi ^ 1u;
            uint8_t* const dst_base = static_cast<uint8_t*>(ws_[0].pin_ple_all[pbi].host_ptr());
            if (t0 > 0u) {
                if (Status s = sync_all(); !s.ok()) return mark_poisoned(s);
            }
            const uint32_t n_tbl = t1 - t0;
            if (T >= 128u && n_tbl > 1u && !ple_workers_.empty()) {
                ple_parallel_tables(n_tbl, [&](uint32_t dt) {
                    fill_table_rows(*ple_tables_[t0 + dt], 0u, T, dst_base + uint64_t(dt) * t_stride);
                });
            } else {
                for (uint32_t dt = 0; dt < n_tbl; ++dt) {
                    fill_table_rows(*ple_tables_[t0 + dt], 0u, T, dst_base + uint64_t(dt) * t_stride);
                }
            }
            const uint64_t bytes = uint64_t(n_tbl) * t_stride;
            Status         s     = for_each_rank([&](uint32_t r) -> Status {
                RankWs& w = ws_[r];
                if (r > 0u && bytes > 0u && bytes <= kPleAllPinnedCapBytes && bytes <= w.pin_ple_all[pbi].size()) {
                    std::memcpy(w.pin_ple_all[pbi].host_ptr(), dst_base, bytes);
                }
                return stream(r).upload_async(w.pin_ple_all[pbi].view(0u, bytes),
                                              w.ple_all.slice(uint64_t(t0) * t_stride, bytes), bytes);
            });
            if (!s.ok()) return mark_poisoned(wrap(s, "PLE upload"));
            m_.ple_h2d_bytes += bytes * opts_.tp;
        }
        return Status::Ok();
    }

    // Fallback when a single table slice exceeds `pin_ple_all` (very large `T * ple_bpt_`).
    const uint32_t piece = std::max<uint32_t>(1u, uint32_t(pin_cap / bpt));
    for (uint32_t t = 0; t < num_tables; ++t) {
        for (uint32_t r0 = 0; r0 < T; r0 += piece) {
            const uint32_t rn  = std::min(piece, T - r0);
            const uint32_t pbi = ple_pin_idx_ & 1u;
            ple_pin_idx_       = pbi ^ 1u;
            uint8_t* const dst_base = static_cast<uint8_t*>(ws_[0].pin_ple_all[pbi].host_ptr());
            if (t > 0u || r0 > 0u) {
                if (Status s = sync_all(); !s.ok()) return mark_poisoned(s);
            }
            fill_table_rows(*ple_tables_[t], r0, rn, dst_base);
            const uint64_t bytes = uint64_t(rn) * bpt;
            const uint64_t d_off = uint64_t(t) * t_stride + uint64_t(r0) * bpt;
            Status         s     = for_each_rank([&](uint32_t r) -> Status {
                RankWs& w = ws_[r];
                if (r > 0u && bytes > 0u && bytes <= kPleAllPinnedCapBytes && bytes <= w.pin_ple_all[pbi].size()) {
                    std::memcpy(w.pin_ple_all[pbi].host_ptr(), dst_base, bytes);
                }
                return stream(r).upload_async(w.pin_ple_all[pbi].view(0u, bytes), w.ple_all.slice(d_off, bytes), bytes);
            });
            if (!s.ok()) return mark_poisoned(wrap(s, "PLE upload"));
            m_.ple_h2d_bytes += bytes * opts_.tp;
        }
    }
    return Status::Ok();
}

// ---------------- DFlash2 tap capture (rank 0; plain stream launches => HipGraph-safe) ----------------
Status Qwen4Graph::dflash_capture_x(const DeviceView& x, uint32_t T, uint32_t k) {
    return launch_q4_capture_tap_bf16(stream(0), x, dflash_taps_, T, H_, hc_, opts_.dflash_num_taps, k, Q4TapSrc::Copy);
}

Status Qwen4Graph::dflash_tap_after_layer(uint32_t l, const BodyParams& bp) {
    const uint32_t n = opts_.dflash_num_taps;
    if (n == 0u) return Status::Ok();
    const Qwen4DFlashTapMode mode = opts_.dflash_tap_mode;
    const uint32_t           T    = bp.ex.num_tokens;
    // AttnNext of the LAST layer has no following attn collapse: use the exit mixer (final_hc).
    const bool tail = mode == Qwen4DFlashTapMode::AttnNext && l + 1u == cfg_.num_hidden_layers;
    if (mode == Qwen4DFlashTapMode::AttnCur || (mode == Qwen4DFlashTapMode::AttnNext && !tail)) return Status::Ok();
    if (Status s = devices_[0]->set_current(); !s.ok()) return s;
    const DeviceView h = rows_of(ws_[0].h, T, uint64_t(C_) * 2u);
    for (uint32_t k = 0; k < n; ++k) {
        if (opts_.dflash_tap_layers[k] != l) continue;
        if (mode == Qwen4DFlashTapMode::Mean || mode == Qwen4DFlashTapMode::Stream0) {
            Q4_TRY(launch_q4_capture_tap_bf16(stream(0), h, dflash_taps_, T, H_, hc_, n, k,
                                              mode == Qwen4DFlashTapMode::Mean ? Q4TapSrc::Mean : Q4TapSrc::Stream0));
        } else {  // FinalHc / AttnNext tail: exit mixer over the residual after layer l
            const DeviceView tmp = rows_of(dflash_tmp_, T, uint64_t(H_) * 2u);
            Q4_TRY(hc_collapse(0, views_[0].final_hc, h, tmp, nullptr, T, float(cfg_.rms_norm_eps),
                               bp.ex.recurrent || T == 1u));
            Q4_TRY(dflash_capture_x(tmp, T, k));
        }
    }
    return Status::Ok();
}

Status Qwen4Graph::embed_tokens_rank0(const DeviceView& token_ids_i32, const DeviceView& out_bf16, uint32_t n) {
    if (poisoned_) return poisoned_err();
    if (n == 0u) return Status::Ok();
    if (token_ids_i32.size < uint64_t(n) * 4u || out_bf16.size < uint64_t(n) * H_ * 2u) {
        return bad("embed_tokens_rank0: views too small");
    }
    if (Status s = devices_[0]->set_current(); !s.ok()) return s;
    if (cfg_.is_fitq) {
        const FitqInt8RowTable& et = views_[0].f_embed;
        kernels::launch_fitq_embed_lookup(stream(0).native_handle(), token_ids_i32.dev_ptr, et.u8.dev_ptr, et.scale.dev_ptr,
                                          out_bf16.dev_ptr, n, vocab_, H_, FitqStorageKind::Int8Row, FitqCodeType::Unknown,
                                          1.0f, /*out_is_f32=*/false);
        return Status::Ok();
    }
    return launch_embed_gather(stream(0), views_[0].embed_tokens, token_ids_i32, out_bf16, n, H_);
}

Status Qwen4Graph::project_lm_head_f32(const DeviceView& hidden_bf16_rank0, uint32_t n,
                                       std::array<DeviceView, kQ4MaxTpRanks>* out_logits_shards, bool exact) {
    if (poisoned_) return poisoned_err();
    if (n == 0u || n > opts_.logits_rows) return bad("project_lm_head_f32: n must be in [1, logits_rows]");
    const uint64_t hb = uint64_t(n) * H_ * 2u;
    if (hidden_bf16_rank0.size < hb) return bad("project_lm_head_f32: hidden too small");
    const bool use_exact = exact && n <= 16u;
    if (opts_.tp == 2u) {
        // Rank 0's producer work must be complete before rank 1's stream pulls the rows over P2P (done BEFORE rank 0's
        // own GEMV is enqueued, so the two vocab-shard GEMVs still overlap).
        if (Status s = devices_[0]->set_current(); !s.ok()) return s;
        if (Status s = stream(0).synchronize(); !s.ok()) return s;
        if (Status s = devices_[1]->set_current(); !s.ok()) return s;
        Q4_TRY(stream(1).copy_peer_async(hidden_bf16_rank0.slice(0, hb), devices_[0]->caps().device_id,
                                         ws_[1].x_final.slice(0, hb), devices_[1]->caps().device_id, hb));
    }
    for (uint32_t r = 0; r < opts_.tp; ++r) {
        if (Status s = devices_[r]->set_current(); !s.ok()) return s;
        const DeviceView hid = r == 0u ? hidden_bf16_rank0.slice(0, hb) : ws_[r].x_final.slice(0, hb);
        const uint64_t vb  = uint64_t(vocab_local_) * 4u;
        const DeviceView lg = ws_[r].logits.slice(0, uint64_t(n) * vb);
        if (cfg_.is_fitq) {
            Q4_TRY(linear_fitq(r, hid, views_[r].f_lm_head, lg, n, /*out_is_f32=*/true, use_exact));
        } else {
            Q4_TRY(linear_bf16(r, hid, views_[r].lm_head, lg, n, vocab_local_, H_, /*f32_out=*/true, use_exact,
                               /*allow_wmma=*/false));
        }
        if (out_logits_shards != nullptr) (*out_logits_shards)[r] = ws_[r].logits;
    }
    return Status::Ok();
}

Status Qwen4Graph::project_lm_head_top16_fitq(const DeviceView& hidden_bf16_rank0, uint32_t k,
                                              std::array<DeviceView, kQ4MaxTpRanks> out_ids,
                                              std::array<DeviceView, kQ4MaxTpRanks> out_vals) {
    if (poisoned_) return poisoned_err();
    if (!fitq_head_screen_top16_ready()) return bad("project_lm_head_top16_fitq: FITQ HeadScreen not built");
    if (!kernels::fitq_plain8_hs_top16_supported(k, vocab_local_, H_)) {
        return bad("project_lm_head_top16_fitq: unsupported k/V/H shape");
    }
    const uint64_t hb = uint64_t(k) * H_ * 2u;
    const uint64_t ob = uint64_t(k) * 16u * 4u;
    if (hidden_bf16_rank0.size < hb) return bad("project_lm_head_top16_fitq: hidden too small");
    for (uint32_t r = 0; r < opts_.tp; ++r) {
        if (out_ids[r].size < ob || out_vals[r].size < ob) return bad("project_lm_head_top16_fitq: out view too small");
    }
    if (opts_.tp == 2u) {
        if (Status s = devices_[0]->set_current(); !s.ok()) return s;
        if (Status s = stream(0).synchronize(); !s.ok()) return s;
        if (Status s = devices_[1]->set_current(); !s.ok()) return s;
        Q4_TRY(stream(1).copy_peer_async(hidden_bf16_rank0.slice(0, hb), devices_[0]->caps().device_id,
                                         ws_[1].x_final.slice(0, hb), devices_[1]->caps().device_id, hb));
    }
    for (uint32_t r = 0; r < opts_.tp; ++r) {
        if (Status s = devices_[r]->set_current(); !s.ok()) return s;
        RankWs&          w   = ws_[r];
        HipStream&       s   = stream(r);
        const auto&      lm  = views_[r].f_lm_head;
        const DeviceView hid = (r == 0u) ? hidden_bf16_rank0.slice(0, hb) : w.x_final.slice(0, hb);
        kernels::launch_fitq_rotate_quant_a8(s.native_handle(), hid.dev_ptr,
                                             lm.rot_in > 1u ? lm.sign_in.dev_ptr : nullptr, w.fitq_a_i8.dev_ptr,
                                             w.fitq_amax.dev_ptr, w.fitq_suma.dev_ptr, k, H_, lm.rot_in);
        kernels::launch_fitq_plain8_hs_top16_wmma(s.native_handle(), w.fitq_a_i8.dev_ptr, w.fitq_amax.dev_ptr,
                                                  w.fitq_suma.dev_ptr, lm.payload.dev_ptr, lm.s_row.dev_ptr,
                                                  w.fhs_q4.dev_ptr, w.fhs_gscale.dev_ptr, w.fhs_ws.dev_ptr,
                                                  out_ids[r].dev_ptr, out_vals[r].dev_ptr, k, vocab_local_, H_);
    }
    return Status::Ok();
}

Status Qwen4Graph::run_body(const BodyParams& bp, std::span<const uint32_t> logit_rows, uint32_t logit_offset) {
    const uint32_t T = bp.ex.num_tokens;
    Q4_TRY(enter_residual(T));
    for (uint32_t l = 0; l < cfg_.num_hidden_layers; ++l) {
        Q4_TRY(run_decoder_layer(false, l, bp.ex));
        if (opts_.dflash_num_taps > 0u) Q4_TRY(dflash_tap_after_layer(l, bp));
        if (bp.allow_hook && bp.hook != nullptr && *bp.hook) {
            // Both ranks are enqueued through layer l (AllReduces balanced): the hook may sync stream0.
            if (Status s = devices_[0]->set_current(); !s.ok()) return mark_poisoned(s);
            const Status hs = (*bp.hook)(l, rows_of(ws_[0].h, T, uint64_t(C_) * 2u), T, stream(0));
            if (!hs.ok()) return wrap(hs, "layer_hook(layer " + std::to_string(l) + ")");
        }
    }
    if (bp.want_hc_states) {
        const uint64_t bytes = uint64_t(T) * C_ * 2u;
        Status s = for_each_rank([&](uint32_t r) {
            return stream(r).copy_d2d_async(ws_[r].h.slice(0, bytes), ws_[r].hc_states.slice(0, bytes), bytes);
        });
        if (!s.ok()) return stream(0).is_capturing() ? s : mark_poisoned(wrap(s, "hc_states copy"));
    }
    if (!logit_rows.empty()) {
        const bool d_exact = qwen4_dense_rows_exact(bp.ex.recurrent, T, bp.ex.num_seqs);
        Q4_TRY(run_logits_head(false, logit_rows, logit_offset, d_exact, bp.greedy_hs, d_exact));
    }
    return Status::Ok();
}

Status Qwen4Graph::execute_sub_batch(const Qwen4ForwardRequest& req, const BodyParams& bp, bool graph_ok, GraphMode mode,
                                     std::span<const uint32_t> logit_rows, uint32_t logit_offset, bool* used_graph) {
    (void)req;
    *used_graph = false;
    auto eager = [&]() -> Status {
        Q4_TRY(run_body(bp, logit_rows, logit_offset));
        ++m_.steps_eager;
        return Status::Ok();
    };
    if (!graph_ok) return eager();

    uint16_t mask = 0;
    for (uint32_t row : logit_rows) mask = uint16_t(mask | (1u << row));
    const HipGraphKey key = make_graph_key(mode, bp.ex.num_tokens, bp.ex.num_seqs, mask, bp.want_hc_states,
                                           bp.ex.recurrent, mode == GraphMode::VerifyChain, bp.greedy_hs);

    // Replay: g0 on s0 and g1 on s1 back-to-back, BEFORE either stream is synchronized (the AllReduce device
    // seq counters / SYSTEM-scope flags are the only cross-rank sync; zero cross-device hipEvent nodes).
    auto replay = [&](const PairedGraph& pg) -> Status {
        Status s = for_each_rank([&](uint32_t r) { return stream(r).launch_graph(*pg.g[r]); });
        if (!s.ok()) return mark_poisoned(wrap(s, "launch_graph"));
        ++m_.steps_graph;
        *used_graph = true;
        return Status::Ok();
    };
    if (auto it = graphs_.find(key); it != graphs_.end()) return replay(it->second);

    // At least one eager execution of the shape first, so hipBLASLt never meets a new shape mid-capture.
    uint32_t&      seen = graph_seen_[key];
    const uint32_t warm = std::max<uint32_t>(1u, opts_.graph_warmup_steps);
    if (seen == kGraphDisabled) return eager();
    if (seen < warm) {
        ++seen;
        return eager();
    }

    // ---- paired capture (interleaved submission; nothing executes, so the P2P spin-waits cannot hang) ----
    BodyParams cbp = bp;
    cbp.allow_hook = false;
    cbp.hook       = nullptr;
    PairedGraph    pg;
    uint32_t       begun = 0;
    Status         cs    = Status::Ok();
    const bool     was_poisoned = poisoned_;
    for (uint32_t r = 0; r < opts_.tp && cs.ok(); ++r) {
        cs = devices_[r]->set_current();
        if (cs.ok()) cs = stream(r).begin_capture();
        if (cs.ok()) ++begun;
    }
    if (cs.ok()) cs = run_body(cbp, logit_rows, logit_offset);
    for (uint32_t r = 0; r < begun; ++r) {
        (void)devices_[r]->set_current();
        const Status es = stream(r).end_capture(&pg.g[r]);
        if (cs.ok() && !es.ok()) cs = es;
        if (cs.ok() && (!pg.g[r] || !pg.g[r]->valid())) cs = Status::Err(ErrorCode::HipError, "invalid graph exec");
    }
    // Nothing ran on the devices during capture, so a capture-time failure can never unbalance the ranks.
    poisoned_ = was_poisoned;
    if (!cs.ok()) {
        ++m_.graph_capture_failures;
        seen = kGraphDisabled;  // both graphs discarded; this shape stays eager (a single graph is never launched)
        return eager();
    }
    ++m_.graph_captures;
    auto ins = graphs_.emplace(key, std::move(pg));
    return replay(ins.first->second);
}

Status Qwen4Graph::argmax_logits_rows(uint32_t n, std::span<int32_t> out_ids) {
    if (poisoned_) return poisoned_err();
    if (n == 0u || n > opts_.logits_rows) return bad("argmax_logits_rows: n must be in [1, logits_rows]");
    if (out_ids.size() < n) return bad("argmax_logits_rows: out_ids too small");
    const uint32_t Vl    = vocab_local_;
    const uint64_t bytes = uint64_t(n) * 4u;
    for (uint32_t r = 0; r < opts_.tp; ++r) {
        Q4_TRY(devices_[r]->set_current());
        RankWs& w = ws_[r];
        Q4_TRY(launch_q4_argmax_f32(stream(r), w.logits, w.am_ids, w.am_vals, n, Vl));
        Q4_TRY(stream(r).download_sync(w.am_ids.slice(0, bytes), am_ids_h_[r].data(), bytes));
        Q4_TRY(stream(r).download_sync(w.am_vals.slice(0, bytes), am_vals_h_[r].data(), bytes));
    }
    for (uint32_t row = 0; row < n; ++row) {
        float   best = -std::numeric_limits<float>::infinity();
        int32_t id   = 0;
        bool    any  = false;
        for (uint32_t r = 0; r < opts_.tp; ++r) {  // ascending rank == ascending global id: strict '>' keeps the lowest id
            const float v   = sane(am_vals_h_[r][row]);
            int32_t     lid = am_ids_h_[r][row];
            if (lid < 0 || uint32_t(lid) >= Vl) lid = 0;
            if (!any || v > best) {
                best = v;
                id   = int32_t(r * Vl) + lid;
                any  = true;
            }
        }
        out_ids[row] = id;
    }
    return Status::Ok();
}

Status Qwen4Graph::run_mtp_draft_graphed(uint32_t B, const std::function<Status()>& body, bool* used_graph) {
    if (poisoned_) return poisoned_err();
    if (used_graph != nullptr) *used_graph = false;
    if (B == 0u || B > kQ4GraphMaxRows || !body) return bad("run_mtp_draft_graphed: bad arguments");
    const bool served = !prewarm_rows_;  // prewarm steps are not served traffic
    auto       eager  = [&]() -> Status {
        Q4_TRY(body());
        if (served) ++m_.mtp_steps_eager;
        return Status::Ok();
    };
    if (!opts_.use_hip_graphs) return eager();

    // MtpDraft is a distinct GraphMode: it can never alias the 40-layer decode / verify keys. Rows = seqs = B; the head
    // always produces one logits row per sequence (mask = rows 0..B-1); no hc taps, recurrent exec, full-logits head.
    const uint16_t     mask = uint16_t((1u << B) - 1u);
    const HipGraphKey  key  = make_graph_key(GraphMode::MtpDraft, B, B, mask, false, true, false, false);

    auto replay = [&](const PairedGraph& pg) -> Status {
        Status s = for_each_rank([&](uint32_t r) { return stream(r).launch_graph(*pg.g[r]); });
        if (!s.ok()) return mark_poisoned(wrap(s, "launch_graph (mtp draft)"));
        if (served) ++m_.mtp_steps_graph;
        if (used_graph != nullptr) *used_graph = true;
        return Status::Ok();
    };
    if (auto it = graphs_.find(key); it != graphs_.end()) return replay(it->second);

    uint32_t&      seen = graph_seen_[key];
    const uint32_t warm = std::max<uint32_t>(1u, opts_.graph_warmup_steps);
    if (seen == kGraphDisabled) return eager();
    if (seen < warm) {
        ++seen;
        return eager();
    }

    PairedGraph    pg;
    uint32_t       begun        = 0;
    Status         cs           = Status::Ok();
    const bool     was_poisoned = poisoned_;
    for (uint32_t r = 0; r < opts_.tp && cs.ok(); ++r) {
        cs = devices_[r]->set_current();
        if (cs.ok()) cs = stream(r).begin_capture();
        if (cs.ok()) ++begun;
    }
    if (cs.ok()) cs = body();
    for (uint32_t r = 0; r < begun; ++r) {
        (void)devices_[r]->set_current();
        const Status es = stream(r).end_capture(&pg.g[r]);
        if (cs.ok() && !es.ok()) cs = es;
        if (cs.ok() && (!pg.g[r] || !pg.g[r]->valid())) cs = Status::Err(ErrorCode::HipError, "invalid graph exec");
    }
    poisoned_ = was_poisoned;  // nothing ran on the devices during capture
    if (!cs.ok()) {
        ++m_.graph_capture_failures;
        seen = kGraphDisabled;
        return eager();
    }
    ++m_.graph_captures;
    auto ins = graphs_.emplace(key, std::move(pg));
    return replay(ins.first->second);
}

Status Qwen4Graph::prewarm_graphs() {
    if (poisoned_) return poisoned_err();
    if (!opts_.use_hip_graphs) return Status::Ok();
    constexpr uint32_t kPrewarmVerifyBatch = 8;  // matches the engine's speculative batch cap
    const uint32_t     cap_rows = std::min<uint32_t>(opts_.max_tokens, kQ4GraphMaxRows);
    const uint32_t     max_b    = std::min<uint32_t>({opts_.max_seqs_per_step, opts_.max_slots, cap_rows});
    const uint32_t     warm     = std::max<uint32_t>(1u, opts_.graph_warmup_steps);
    const bool         spec     = opts_.spec_rows > 0u;

    // Dummy PLE rows must decode to finite values: zero the FP8 staging rows.
    Status zs = for_each_rank([&](uint32_t r) -> Status {
        if (ws_[r].ple_all.valid()) Q4_TRY(stream(r).memset_async(ws_[r].ple_all, 0u, ws_[r].ple_all.size));
        return Status::Ok();
    });
    if (!zs.ok()) return mark_poisoned(wrap(zs, "prewarm_graphs"));

    // Prewarm steps are not served traffic: on every exit path (including early errors) restore the
    // non-capture counters, keeping only the capture counters.
    struct MetricsGuard {
        Qwen4GraphMetrics& m;
        Qwen4GraphMetrics  saved;
        explicit MetricsGuard(Qwen4GraphMetrics& x) : m(x), saved(x) {}
        ~MetricsGuard() {
            Qwen4GraphMetrics restored      = saved;
            restored.graph_captures         = m.graph_captures;
            restored.graph_capture_failures = m.graph_capture_failures;
            m                               = restored;
        }
    } metrics_guard(m_);
    struct RowsGuard {
        bool& f;
        explicit RowsGuard(bool& x) : f(x) { f = true; }
        ~RowsGuard() { f = false; }
    } rows_guard(prewarm_rows_);

    auto shape = [&](uint32_t S, uint32_t R, bool verify, bool want_hc, bool hs) -> Status {
        const uint32_t T = S * R;
        if (S == 0u || T == 0u || T > cap_rows || T > opts_.max_tokens || T > opts_.logits_rows || S > opts_.max_seqs_per_step) return Status::Ok();
        std::vector<int32_t> cu(S + 1u), sin(S, -1), out(T, -1), pos(T, -1), slt(T, -1), ids(T, 0);
        for (uint32_t k = 0; k <= S; ++k) cu[k] = int32_t(k * R);
        Qwen4BatchDesc d;
        d.num_tokens    = T;
        d.num_seqs      = S;
        d.cu_seqlens    = cu;
        d.seq_state_in  = sin;
        d.tok_state_out = out;
        d.tok_pos       = pos;
        d.tok_slot      = slt;
        d.token_ids     = ids;
        d.gather_embed  = false;  // same fused enter as served steps (captured graphs reference the blob ids)
        BodyParams bp;
        bp.ex.num_tokens     = T;
        bp.ex.num_seqs       = S;
        bp.ex.recurrent      = verify || (R <= kQ4RecurrentMaxSegment);
        bp.ex.max_ctx_tokens = opts_.max_model_len;  // graph-eligible shapes always use the slot-capacity QSA grid
        bp.ex.dense_attn     = false;
        bp.want_hc_states    = want_hc;
        // HeadScreen variant (greedy_only forwards): prewarm only the shapes the exact head can serve.
        // Same predicate as forward_tokens / head_rank: the HeadScreen needs the dense-exact head (or a single row).
        if (hs && !greedy_hs_eligible(T, qwen4_dense_rows_exact(bp.ex.recurrent, T, S) || T == 1u)) return Status::Ok();
        bp.greedy_hs = hs;
        std::vector<uint32_t> rows(T);
        uint16_t              mask = 0;
        for (uint32_t i = 0; i < T; ++i) {
            rows[i] = i;
            mask    = uint16_t(mask | (1u << i));
        }
        const GraphMode mode = verify ? GraphMode::VerifyChain
                                      : (R == 1u ? (S == 1u ? GraphMode::Decode : GraphMode::BatchedDecode)
                                                 : GraphMode::Custom);
        const HipGraphKey key = make_graph_key(mode, T, S, mask, want_hc, bp.ex.recurrent, verify, bp.greedy_hs);
        for (uint32_t i = 0; i < warm + 2u; ++i) {  // warmup eager step(s), capture (+ replay), then done
            if (graphs_.count(key) != 0u) break;
            if (auto it = graph_seen_.find(key); it != graph_seen_.end() && it->second == kGraphDisabled) break;
            Q4_TRY(stage_batch(d));
            bool used = false;
            Q4_TRY(execute_sub_batch(Qwen4ForwardRequest{}, bp, true, mode, rows, 0u, &used));
            if (Status e = sync_all(); !e.ok()) return mark_poisoned(e);
        }
        return Status::Ok();
    };

    for (uint32_t hc_taps = 0; hc_taps <= ((spec && has_mtp_) ? 1u : 0u); ++hc_taps) {
        const bool want_hc = hc_taps != 0u;
        for (uint32_t hs = 0; hs <= ((hs_on_ || fitq_hs_on_) ? 1u : 0u); ++hs) {  // full-logits head, then greedy HeadScreen
            for (uint32_t b = 1; b <= max_b; ++b) Q4_TRY(shape(b, 1u, false, want_hc, hs != 0u));
            if (spec) {
                for (uint32_t R = 2; R <= std::min<uint32_t>(kQ4GraphMaxRows, 1u + opts_.spec_rows); ++R) {
                    // B * R <= kQ4GraphMaxRows (R <= 8 => B <= 16 / R)
                    for (uint32_t b = 1; b <= std::min({max_b, kPrewarmVerifyBatch, kQ4GraphMaxRows / R}); ++b) {
                        Q4_TRY(shape(b, R, true, want_hc, hs != 0u));
                    }
                }
            }
        }
    }
    if (Status s = sync_all(); !s.ok()) return mark_poisoned(s);
    if (opts_.tp == 2u && opts_.p2p_spin_limit != 0u) {
        for (uint32_t r = 0; r < 2u; ++r) {
            uint32_t e  = 0;
            uint32_t et = 0;
            uint32_t el = 0;
            Status   es = devices_[r]->set_current();
            if (es.ok()) es = k_p2p::p2p_allreduce_read_error(stream(r), ar_[r], &e);
            if (es.ok() && ar_tiny_.size() == 2u) es = k_p2p::p2p_allreduce_read_error(stream(r), ar_tiny_[r], &et);
            if (es.ok() && ar_large_.size() == 2u) es = k_p2p::p2p_allreduce_read_error(stream(r), ar_large_[r], &el);
            if (!es.ok()) return mark_poisoned(es);
            if (e != 0u || et != 0u || el != 0u) {
                return mark_poisoned(Status::Err(ErrorCode::HipError, "qwen4_graph: P2P AllReduce spin timeout on rank " +
                                                                          std::to_string(r) + " (prewarm)"));
            }
        }
    }
    return Status::Ok();
}

Status Qwen4Graph::run_host_logits(const Qwen4ForwardRequest& req, uint32_t T, bool hc_rows_exact, bool dense_exact) {
    (void)T;
    const uint32_t n = uint32_t(sub_logit_rows_.size()), LR = opts_.logits_rows, Vl = vocab_local_;
    host_rows_valid_ = 0;  // host_logits_ now holds chunk data, not the result's rows
    for (uint32_t c0 = 0; c0 < n; c0 += LR) {
        const uint32_t cn = std::min(LR, n - c0);
        Q4_TRY(run_logits_head(false, std::span<const uint32_t>(sub_logit_rows_).subspan(c0, cn), 0u, dense_exact,
                                /*greedy_hs=*/false, hc_rows_exact));
        if (Status s = sync_all(); !s.ok()) return mark_poisoned(s);
        const uint64_t bytes = uint64_t(cn) * Vl * 4u;
        for (uint32_t r = 0; r < opts_.tp; ++r) {
            Status s = devices_[r]->set_current();
            if (s.ok()) s = stream(r).download_sync(ws_[r].logits.slice(0, bytes), host_logits_[r].data(), bytes);
            if (!s.ok()) return mark_poisoned(wrap(s, "host_logits download"));
        }
        for (uint32_t i = 0; i < cn; ++i) {
            merge_row(host_logits_, opts_.tp, Vl, i, row_scratch_.data());
            if (Status s = req.host_logits(sub_row_ids_[c0 + i], std::span<const float>(row_scratch_.data(), vocab_)); !s.ok()) {
                return wrap(s, "host_logits callback");
            }
        }
    }
    return Status::Ok();
}

Status Qwen4Graph::forward_tokens(const Qwen4ForwardRequest& req, Qwen4ForwardResult* out) {
    if (out == nullptr) return bad("forward_tokens: null out");
    *out = Qwen4ForwardResult{};
    result_rows_.clear();
    last_rows_       = 0;
    host_rows_valid_ = 0;
    last_hs_         = false;
    Q4_TRY(validate_request(req));

    const uint32_t n = uint32_t(req.seqs.size()), MT = opts_.max_tokens, MS = opts_.max_seqs_per_step;
    const uint64_t C2 = uint64_t(C_) * 2u;
    const int32_t  eos = cfg_.ple_eos();
    const bool     graph_req = opts_.use_hip_graphs && !req.force_eager && !req.layer_hook && !req.host_logits;
    uint32_t       seq_i = 0, off = 0, logit_count = 0, total = 0, subs = 0;
    bool           any_graph = false;

    while (seq_i < n) {
        // ---- form one sub-batch: <= max_tokens rows, <= max_seqs_per_step segments ----
        segs_.clear();
        uint32_t T = 0;
        while (seq_i < n && segs_.size() < MS && T < MT) {
            const Qwen4SeqInput& q   = req.seqs[seq_i];
            const uint32_t       rem = uint32_t(q.tokens.size()) - off;
            if (q.verify && rem > MT - T) break;  // a verify window never splits across sub-batches
            const uint32_t cnt = std::min(rem, MT - T);
            Segment        g;
            g.seq    = seq_i;
            g.offset = off;
            g.count  = cnt;
            segs_.push_back(g);
            T += cnt;
            off += cnt;
            if (off == q.tokens.size()) {
                ++seq_i;
                off = 0;
            }
        }
        const uint32_t S = uint32_t(segs_.size());

        // ---- row maps, logits rows, exec shape ----
        sub_logit_rows_.clear();
        sub_row_ids_.clear();
        bool     recurrent = true, verify = false, all_single = true;
        uint32_t max_ctx = 0, row = 0;
        for (const Segment& g : segs_) {
            const Qwen4SeqInput& q    = req.seqs[g.seq];
            const bool           last = g.offset + g.count == q.tokens.size();
            recurrent  = recurrent && (q.verify || g.count <= kQ4RecurrentMaxSegment);
            verify     = verify || q.verify;
            all_single = all_single && g.count == 1u;
            max_ctx    = std::max(max_ctx, q.pos0 + g.offset + g.count);
            for (uint32_t i = 0; i < g.count; ++i, ++row) {
                tok_seq_[row] = g.seq;
                tok_off_[row] = g.offset + i;
                if (q.all_logits || (q.want_logits && last && i + 1u == g.count)) {
                    sub_logit_rows_.push_back(row);
                    Qwen4LogitRow lr;
                    lr.seq   = g.seq;
                    lr.token = g.offset + i;
                    sub_row_ids_.push_back(lr);
                }
            }
        }
        const bool graph_ok = graph_req && subs == 0u && seq_i == n && T <= kQ4GraphMaxRows && logit_count == 0u;
        const GraphMode mode = verify ? GraphMode::VerifyChain
                                      : (all_single ? (S == 1u ? GraphMode::Decode : GraphMode::BatchedDecode)
                                                    : GraphMode::Custom);
        BodyParams bp;
        bp.ex.num_tokens = T;
        bp.ex.num_seqs   = S;
        bp.ex.recurrent  = recurrent;
        // Graph-eligible shapes always take the sparse QSA path with the slot-capacity grid (bit-identical to
        // dense for L <= 2051), so eager warmup runs and replays execute the same body.
        bp.ex.max_ctx_tokens = graph_ok ? opts_.max_model_len : max_ctx;
        bp.ex.dense_attn     = !graph_ok && (!has_qsa_ || max_ctx <= kQ4QsaMaxSelected);
        bp.want_hc_states    = req.want_hc_states;
        // Greedy HeadScreen head: only when this sub-batch is the whole request (logits row offset 0, one result
        // buffer), the exact head path applies (same predicate as head_rank), and <= 16 rows need ids.
        {
            const uint32_t nrows = uint32_t(sub_logit_rows_.size());
            bp.greedy_hs = runtime_hs_.load(std::memory_order_relaxed) && req.greedy_only &&!req.host_logits && subs == 0u && seq_i == n && nrows > 0u &&
                           greedy_hs_eligible(nrows, qwen4_dense_rows_exact(recurrent, T, S) || nrows == 1u);
            last_hs_ = bp.greedy_hs;
        }
        bp.allow_hook        = static_cast<bool>(req.layer_hook);
        bp.hook              = &req.layer_hook;

        // ---- stage (descriptor blob, embeddings, PLE rows) + execute ----
        Q4_TRY(stage_sub_batch(req, segs_, T));
        const std::span<const uint32_t> body_rows =
            req.host_logits ? std::span<const uint32_t>{} : std::span<const uint32_t>(sub_logit_rows_);
        bool   used = false;
        Status s    = execute_sub_batch(req, bp, graph_ok, mode, body_rows, logit_count, &used);
        if (s.ok()) {
            if (Status e = sync_all(); !e.ok()) return mark_poisoned(e);
        } else {
            if (!poisoned_) {
                // Recoverable (layer_hook): both ranks are balanced, so drain them; the touched slots hold
                // partially-updated recurrent state and are reset (kept allocated, length 0).
                (void)sync_all();
                for (const Segment& g : segs_) (void)pool_->reset_slot(req.seqs[g.seq].slot);
            }
            return s;
        }
        if (opts_.tp == 2u && opts_.p2p_spin_limit != 0u) {
            for (uint32_t r = 0; r < 2u; ++r) {
                uint32_t e  = 0;
                uint32_t et = 0;
                uint32_t el = 0;
                Status   es = devices_[r]->set_current();
                if (es.ok()) es = k_p2p::p2p_allreduce_read_error(stream(r), ar_[r], &e);
                if (es.ok() && ar_tiny_.size() == 2u) es = k_p2p::p2p_allreduce_read_error(stream(r), ar_tiny_[r], &et);
                if (es.ok() && ar_large_.size() == 2u) es = k_p2p::p2p_allreduce_read_error(stream(r), ar_large_[r], &el);
                if (!es.ok()) return mark_poisoned(es);
                if (e != 0u || et != 0u || el != 0u) {
                    return mark_poisoned(Status::Err(ErrorCode::HipError, "qwen4_graph: P2P AllReduce spin timeout on rank " +
                                                                              std::to_string(r)));
                }
            }
        }

        // ---- commit BEFORE any callback, so a callback error leaves every slot consistent ----
        for (const Segment& g : segs_) {
            const Qwen4SeqInput& q   = req.seqs[g.seq];
            PleContext           ctx = seq_ctx_[g.seq];
            for (uint32_t i = 0; i < g.count; ++i) {
                ctx = ctx.advanced(q.tokens[g.offset + i], eos);
                if (q.verify) pool_->set_verify_ple(q.slot, g.offset + i, ctx);
            }
            seq_ctx_[g.seq] = ctx;
            if (!q.verify) pool_->commit_tokens(q.slot, q.pos0 + g.offset + g.count, ctx);
        }

        if (req.host_logits) {
            Q4_TRY(run_host_logits(req, T, bp.ex.recurrent, qwen4_dense_rows_exact(bp.ex.recurrent, T, S)));
        } else {
            for (const Qwen4LogitRow& lr : sub_row_ids_) result_rows_.push_back(lr);
            logit_count += uint32_t(sub_row_ids_.size());
        }
        if (req.on_chunk) {
            Qwen4ChunkInfo ci;
            ci.num_tokens   = T;
            ci.seq_index    = std::span<const uint32_t>(tok_seq_.data(), T);
            ci.token_offset = std::span<const uint32_t>(tok_off_.data(), T);
            if (req.want_hc_states) {
                for (uint32_t r = 0; r < opts_.tp; ++r) ci.hc_states[r] = ws_[r].hc_states.slice(0, uint64_t(T) * C2);
            }
            if (Status e = req.on_chunk(ci); !e.ok()) return wrap(e, "on_chunk");
        }
        total += T;
        ++subs;
        any_graph = any_graph || used;
    }

    last_rows_          = logit_count;
    out->num_logit_rows = logit_count;
    out->rows           = std::span<const Qwen4LogitRow>(result_rows_.data(), result_rows_.size());
    out->num_tokens     = total;
    out->sub_batches    = subs;
    out->used_graph     = any_graph;
    for (uint32_t r = 0; r < opts_.tp; ++r) {
        out->vocab_begin[r] = vocab_shard_begin(r);
        out->vocab_end[r]   = vocab_shard_begin(r) + vocab_local_;
        if (logit_count > 0u && !last_hs_) out->logits[r] = ws_[r].logits.slice(0, uint64_t(logit_count) * vocab_local_ * 4u);
    }
    return Status::Ok();
}

// ============================================================================
// Logits / sampling (host merge across the vocab-parallel shards)
// ============================================================================
Status Qwen4Graph::fetch_logits() {
    if (poisoned_) return poisoned_err();
    if (last_rows_ == 0u) return bad("fetch_logits: the last forward produced no device logits rows");
    if (last_hs_) return bad("fetch_logits: the last forward was greedy_only (HeadScreen): no logits were computed");
    const uint64_t bytes = uint64_t(last_rows_) * vocab_local_ * 4u;
    for (uint32_t r = 0; r < opts_.tp; ++r) {
        Q4_TRY(devices_[r]->set_current());
        Q4_TRY(stream(r).download_sync(ws_[r].logits.slice(0, bytes), host_logits_[r].data(), bytes));
    }
    host_rows_valid_ = last_rows_;
    return Status::Ok();
}

Status Qwen4Graph::greedy(std::span<int32_t> out_ids) {
    if (poisoned_) return poisoned_err();
    if (last_rows_ == 0u) return bad("greedy: the last forward produced no device logits rows");
    if (out_ids.size() < last_rows_) return bad("greedy: out_ids smaller than the result's logits rows");
    const uint32_t Vl = vocab_local_;
    if (last_hs_ || host_rows_valid_ != last_rows_) {
        // Device-reduced argmax: the HeadScreen already wrote per-rank (id, value) rows; otherwise reduce the F32
        // logits on device. Only last_rows * 8 B per rank cross PCIe (instead of last_rows * vocab_local * 4 B).
        const uint32_t n     = last_rows_;
        const uint64_t bytes = uint64_t(n) * 4u;
        for (uint32_t r = 0; r < opts_.tp; ++r) {
            Q4_TRY(devices_[r]->set_current());
            RankWs& w = ws_[r];
            if (!last_hs_) Q4_TRY(launch_q4_argmax_f32(stream(r), w.logits, w.am_ids, w.am_vals, n, Vl));
            Q4_TRY(stream(r).download_sync(w.am_ids.slice(0, bytes), am_ids_h_[r].data(), bytes));
            Q4_TRY(stream(r).download_sync(w.am_vals.slice(0, bytes), am_vals_h_[r].data(), bytes));
        }
        for (uint32_t row = 0; row < n; ++row) {
            float   best = -std::numeric_limits<float>::infinity();
            int32_t id   = 0;
            bool    any  = false;
            for (uint32_t r = 0; r < opts_.tp; ++r) {  // ascending rank == ascending global id: strict '>' keeps the lowest id
                const float v   = sane(am_vals_h_[r][row]);
                int32_t     lid = am_ids_h_[r][row];
                if (lid < 0 || uint32_t(lid) >= Vl) lid = 0;
                if (!any || v > best) {
                    best = v;
                    id   = int32_t(r * Vl) + lid;
                    any  = true;
                }
            }
            out_ids[row] = id;
        }
        return Status::Ok();
    }
    for (uint32_t row = 0; row < last_rows_; ++row) {
        float   best = -std::numeric_limits<float>::infinity();
        int32_t id   = 0;
        bool    any  = false;
        for (uint32_t r = 0; r < opts_.tp; ++r) {  // ascending global id: strict '>' keeps the lowest id on ties
            const float* p = host_logits_[r].data() + uint64_t(row) * Vl;
            for (uint32_t j = 0; j < Vl; ++j) {
                const float v = sane(p[j]);
                if (!any || v > best) {
                    best = v;
                    id   = int32_t(r * Vl + j);
                    any  = true;
                }
            }
        }
        out_ids[row] = id;
    }
    return Status::Ok();
}

Status Qwen4Graph::logits_row(uint32_t row, std::span<float> out_full_vocab) {
    if (host_rows_valid_ != last_rows_ || last_rows_ == 0u) Q4_TRY(fetch_logits());
    if (row >= last_rows_) return bad("logits_row: row out of range");
    if (out_full_vocab.size() < vocab_) return bad("logits_row: output smaller than vocab_size");
    merge_row(host_logits_, opts_.tp, vocab_local_, row, out_full_vocab.data());
    return Status::Ok();
}

Status Qwen4Graph::topk_row(uint32_t row, uint32_t k, std::span<int32_t> ids, std::span<float> vals) {
    if (host_rows_valid_ != last_rows_ || last_rows_ == 0u) Q4_TRY(fetch_logits());
    if (row >= last_rows_) return bad("topk_row: row out of range");
    if (k == 0u || k > vocab_) return bad("topk_row: k must be in [1, vocab_size]");
    if (ids.size() < k || vals.size() < k) return bad("topk_row: output spans smaller than k");
    float* x = row_scratch_.data();
    merge_row(host_logits_, opts_.tp, vocab_local_, row, x);
    for (uint32_t i = 0; i < vocab_; ++i) x[i] = sane(x[i]);
    int32_t* ix = idx_scratch_.data();
    std::iota(ix, ix + vocab_, 0);
    std::partial_sort(ix, ix + k, ix + vocab_, [x](int32_t a, int32_t b) { return x[a] > x[b] || (x[a] == x[b] && a < b); });
    for (uint32_t i = 0; i < k; ++i) {
        ids[i]  = ix[i];
        vals[i] = x[ix[i]];
    }
    return Status::Ok();
}

Status Qwen4Graph::sample_row(uint32_t row, const SamplingParams& p, uint64_t* rng_state, int32_t* out_id) {
    if (rng_state == nullptr || out_id == nullptr) return bad("sample_row: null rng_state / out_id");
    if (host_rows_valid_ != last_rows_ || last_rows_ == 0u) Q4_TRY(fetch_logits());
    if (row >= last_rows_) return bad("sample_row: row out of range");
    const uint32_t V = vocab_;
    float*         x = row_scratch_.data();
    merge_row(host_logits_, opts_.tp, vocab_local_, row, x);
    for (uint32_t i = 0; i < V; ++i) x[i] = sane(x[i]);
    for (const auto& [tid, bias] : p.logit_bias) {
        if (tid >= 0 && uint32_t(tid) < V) x[tid] += bias;
    }
    auto argmax = [&]() {
        int32_t id = 0;
        for (uint32_t i = 1; i < V; ++i) {
            if (x[i] > x[id]) id = int32_t(i);
        }
        return id;
    };
    if (!(p.temperature > 0.0f)) {  // temperature == 0 => exact greedy (lowest id on ties)
        *out_id = argmax();
        return Status::Ok();
    }

    const double inv_t = 1.0 / double(p.temperature);
    int32_t*     ix    = idx_scratch_.data();
    uint32_t     n     = V;
    bool         sorted = false;
    auto cmp = [x](int32_t a, int32_t b) { return x[a] > x[b] || (x[a] == x[b] && a < b); };
    std::iota(ix, ix + n, 0);
    if (p.top_k > 0 && uint32_t(p.top_k) < n) {
        std::partial_sort(ix, ix + p.top_k, ix + n, cmp);
        n      = uint32_t(p.top_k);
        sorted = true;
    }
    float mx = x[ix[0]];
    if (!sorted) {
        for (uint32_t i = 1; i < n; ++i) mx = std::max(mx, x[ix[i]]);
    }
    if (std::isinf(mx) && mx < 0.0f) {  // everything masked: fall back to greedy
        *out_id = argmax();
        return Status::Ok();
    }
    auto wgt = [&](int32_t id) { return std::exp(double(x[id] - mx) * inv_t); };  // max weight == 1
    double z = 0.0;
    for (uint32_t i = 0; i < n; ++i) z += wgt(ix[i]);

    if (p.top_p > 0.0f && p.top_p < 1.0f) {
        const double target = double(p.top_p) * z;
        uint32_t     probe  = sorted ? n : std::min(kTopPProbe, n);
        if (!sorted) std::partial_sort(ix, ix + probe, ix + n, cmp);
        double   acc = 0.0;
        uint32_t cut = 0;
        bool     hit = false;
        for (uint32_t i = 0; i < probe; ++i) {
            acc += wgt(ix[i]);
            if (acc >= target) {
                cut = i + 1u;
                hit = true;
                break;
            }
        }
        if (!hit && probe < n) {  // nucleus wider than the probe: exact full sort of the remainder
            std::sort(ix + probe, ix + n, cmp);
            for (uint32_t i = probe; i < n; ++i) {
                acc += wgt(ix[i]);
                if (acc >= target) {
                    cut = i + 1u;
                    hit = true;
                    break;
                }
            }
        }
        n      = hit ? cut : n;
        sorted = true;
        z      = 0.0;
        for (uint32_t i = 0; i < n; ++i) z += wgt(ix[i]);
    }
    if (p.min_p > 0.0f) {  // keep p_i >= min_p * p_max  <=>  weight >= min_p
        uint32_t m = 0;
        for (uint32_t i = 0; i < n; ++i) {
            if (wgt(ix[i]) >= double(p.min_p)) ix[m++] = ix[i];
        }
        n = std::max<uint32_t>(m, 1u);
        z = 0.0;
        for (uint32_t i = 0; i < n; ++i) z += wgt(ix[i]);
    }

    const double u   = uniform01(rng_state) * z;
    double       acc = 0.0;
    for (uint32_t i = 0; i < n; ++i) {
        acc += wgt(ix[i]);
        if (u < acc) {
            *out_id = ix[i];
            return Status::Ok();
        }
    }
    *out_id = ix[n - 1u];
    return Status::Ok();
}

} // namespace magneto::qwen4

#undef Q4_TRY
