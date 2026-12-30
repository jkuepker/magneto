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
#include "../kernels/qwen4_dflash.hpp"

#include "dense_gemv.hpp"
#include "exl3_head_screen.hpp"
#include "exl3_mul1_launchers.hpp"
#include "exl3_w4a8_launchers.hpp"
#include "fitq_p30_decode.hpp"
#include "fitq_p30w2_dense.hpp"
#include "fitq_p30w2_moe.hpp"
#include "fitq_p31_dense.hpp"
#include "fitq_p31_moe.hpp"
#include "fitq_wmma_p30.hpp"
#include "fitq2_head_screen_v3.hpp"
#include "fitq2_hs_v4.hpp"
#include "fitq2_moe_fp8_wmma.hpp"
#include "fitq2_p31_dense.hpp"
#include "fitq2_p31_moe.hpp"
#include "fitq2_p32_decode.hpp"
#include "fitq2_p33_moe_dec.hpp"
#include "fitq2_pf_p33_wmma.hpp"
#include "fitq2_prefill_wmma.hpp"
#include "magneto/safetensors.hpp"
#include "qwen4/constants.hpp"
#include "qwen4_dflash_q8.hpp"  // [P21-W4] declarations of the TP=2 paired-launch hooks defined below
#include "../kernels/qwen4_mhc.hpp"
#include "../kernels/qwen4_router.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <limits>
#include <numeric>
#include <string>
#include <type_traits>
#include <utility>

#define Q4_TRY(expr)                                    \
    do {                                                 \
        if (::magneto::Status q4_s_ = (expr); !q4_s_.ok()) \
            return q4_s_;                                \
    } while (0)

namespace magneto::qwen4 {

namespace {

constexpr uint64_t kPleAllPinnedCapBytes = 40ULL << 20;  // <= 40 MiB/buf contiguous pinned PLE staging (double-buffered)
constexpr uint32_t kBlobAlignInts        = 64;           // 256 B section alignment inside the descriptor blob
constexpr uint32_t kMaxPleHeads          = 64;           // fixed index scratch for the PLE gather
static_assert(kMaxPleHeads == kPleMaxHeads, "graph and PleHostTables PLE head caps must agree");
constexpr unsigned long kPleMaxPoolThreads = 16ul;       // MAGNETO_Q4_PLE_THREADS upper clamp (incl. the calling thread)
// [P16-W11] Same-(tok, ctx) PLE row dedup only runs for T <= kPleDedupMaxT. Row-block parallel fills require
// T > kPleDedupMaxT (every ple_dup_of_[i] == i => blocks are fully independent, no cross-block dst reads).
constexpr uint32_t kPleDedupMaxT         = 64;
constexpr uint32_t kPleRowBlock          = 64;           // rows per PLE fill task
constexpr uint32_t kTopPProbe            = 1024;         // partial-sort probe before a full nucleus sort
constexpr uint32_t kGraphDisabled        = 0xFFFFFFFFu;  // graph_seen_ sentinel after a failed capture
const std::string  kLm                   = "model.language_model.";

// ---- EXL3 (trellis) glue ---------------------------------------------------------------------------------------
// Launcher ABI: core/kernels/exl3_mul1_launchers.hpp (namespace magneto::kernels; `void*` streams, `void` launchers).
// `out_is_f32 == false` writes BF16 for gemv_mr / gemm_bm16 / moe_simt_w2 / moe_wmma_forward. `reconstruct_had_f16`
// and `reconstruct_f16_fast` emit row-major `[K, n_count]` F16 (so the FP16 GEMM uses trans_b = false).
constexpr uint32_t kExl3MaxChunkN     = 16384u;        // N-slice of the reconstruct + GEMM path (multiple of 128)
// SIMT (rows_exact) EXL3 kernels run in chunks of <= 16 rows: `qwen4_dense_rows_exact` can hold for up to
// 4 sequences x 8 recurrent rows = 32 tokens, and a chunked row is bit-identical to its M = 1 result.
constexpr uint32_t kExl3SimtChunk     = 16u;
constexpr uint32_t kExl3WmmaChunk     = 64u;           // fused on-the-fly FP16-WMMA gemm_bm16 max rows per launch

// EXL3 large-M reconstruct mode (`MAGNETO_EXL3_RECON_MODE`, default 1):
//   0 = folded `reconstruct_had_f16` + hipBLASLt
//   1 = activation H128 (`had128_bf16_to_f16`) + `reconstruct_f16_fast` + hipBLASLt + output H128
uint32_t exl3_recon_mode() noexcept {
    static const uint32_t v = []() -> uint32_t {
        const char* s = std::getenv("MAGNETO_EXL3_RECON_MODE");
        if (s == nullptr || s[0] == '\0') return 1u;
        char* end = nullptr;
        const unsigned long x = std::strtoul(s, &end, 10);
        if (end == s) return 1u;
        return x == 0ul ? 0u : 1u;
    }();
    return v;
}

// EXL3 large-M FP8 hipBLASLt prefill (`MAGNETO_EXL3_PREFILL_FP8`, default 0; "1" opts in): uses 383 TF RDNA 4 FP8 WMMA
// on dense prefill projections when `fast_recon` (RECON_MODE != 0) is active; opt-in only because unscaled E4M3
// trellis matmul showed 0.285..0.377 differential KL21 drift at M=512.
bool exl3_prefill_fp8_enabled() noexcept {
    static const bool enabled = []() {
        const char* v = std::getenv("MAGNETO_EXL3_PREFILL_FP8");
        return v != nullptr && v[0] == '1';
    }();
    return enabled;
}

bool exl3_prefill_fp8_qsa_enabled() noexcept {
    static const bool enabled = []() {
        const char* v = std::getenv("MAGNETO_EXL3_PREFILL_FP8_QSA");
        return v != nullptr && v[0] == '1';
    }();
    return enabled;
}

// EXL3 dense fused FP16-WMMA (`launch_exl3_gemm_bm16`) threshold (`MAGNETO_EXL3_WMMA_MIN_M`, default 8, [1, 128]).
// When `!rows_exact && m >= exl3_wmma_min_m() && m <= 64`, `linear_exl3` uses `gemm_bm16` (zero HBM reconstruct).
uint32_t exl3_wmma_min_m() noexcept {
    static const uint32_t v = []() -> uint32_t {
        const char* s = std::getenv("MAGNETO_EXL3_WMMA_MIN_M");
        if (s == nullptr || s[0] == '\0') return 8u;
        char* end = nullptr;
        const unsigned long x = std::strtoul(s, &end, 10);
        if (end == s) return 8u;
        return static_cast<uint32_t>(std::clamp<unsigned long>(x, 1ul, 128ul));
    }();
    return v;
}

// EXL3 routed-MoE grouped FP16-WMMA threshold (`MAGNETO_EXL3_MOE_WMMA_MIN_M`, default 17, [1, 128]).
// Default 17 keeps M = 16 (c = 16 decode) on grouped SIMT unless overridden during A/B tuning.
uint32_t exl3_moe_wmma_min_m() noexcept {
    static const uint32_t v = []() -> uint32_t {
        const char* s = std::getenv("MAGNETO_EXL3_MOE_WMMA_MIN_M");
        if (s == nullptr || s[0] == '\0') return 17u;
        char* end = nullptr;
        const unsigned long x = std::strtoul(s, &end, 10);
        if (end == s) return 17u;
        return static_cast<uint32_t>(std::clamp<unsigned long>(x, 1ul, 128ul));
    }();
    return v;
}

// EXL3 routed-MoE WMMA atomic w2 combine (`MAGNETO_EXL3_MOE_ATOMIC_W2`, default 0 / false = deterministic ypair +
// combine; A/B showed atomicAdd contention slows 4K prefill 4,527 -> 2,525 tok/s).
bool exl3_moe_atomic_w2() noexcept {
    static const bool enabled = []() -> bool {
        const char* s = std::getenv("MAGNETO_EXL3_MOE_ATOMIC_W2");
        if (s == nullptr || s[0] == '\0') return false;
        char* end = nullptr;
        const unsigned long x = std::strtoul(s, &end, 10);
        if (end == s) return false;
        return x != 0ul;
    }();
    return enabled;
}

// EXL3 prefill chunk override (`MAGNETO_EXL3_PREFILL_CHUNK`, default 8192 = +2.9..3.0% at 8K/16K prefill
// verified cleanly with b=16@16K; set `0` to keep opts.max_tokens, or [256, 8192]).
uint32_t exl3_prefill_chunk_override() noexcept {
    static const uint32_t v = []() -> uint32_t {
        const char* s = std::getenv("MAGNETO_EXL3_PREFILL_CHUNK");
        if (s == nullptr || s[0] == '\0') return 8192u;
        char* end = nullptr;
        const unsigned long x = std::strtoul(s, &end, 10);
        if (end == s) return 8192u;
        if (x == 0ul) return 0u;
        return static_cast<uint32_t>(std::clamp<unsigned long>(x, 256ul, 8192ul));
    }();
    return v;
}

// [P22] FITQ TP=2 prefill chunk override (`MAGNETO_FITQ_PREFILL_CHUNK`, default 8192; set `0` to keep opts.max_tokens).
uint32_t fitq_prefill_chunk_override() noexcept {
    static const uint32_t v = []() -> uint32_t {
        const char* s = std::getenv("MAGNETO_FITQ_PREFILL_CHUNK");
        if (s == nullptr || s[0] == '\0') return 8192u;
        char* end = nullptr;
        const unsigned long x = std::strtoul(s, &end, 10);
        if (end == s) return 8192u;
        if (x == 0ul) return 0u;
        return static_cast<uint32_t>(std::clamp<unsigned long>(x, 256ul, 8192ul));
    }();
    return v;
}

bool exl3_hs_enabled() noexcept {
    static const bool enabled = []() {
        const char* v = std::getenv("MAGNETO_EXL3_HEAD_SCREEN");
        return !(v != nullptr && v[0] == '0');
    }();
    return enabled;
}

// [P16-W9] Multi-row (M >= 2 chunk) 2-bit HeadScreen policy (opt-in via `MAGNETO_EXL3_HS_2BIT=1`). Precedence:
// explicit `MAGNETO_EXL3_HS_2BIT` ("1" on, "0"/unset off; read once per process for HipGraph invariance).
bool exl3_hs_2bit_enabled_for_vocab(uint32_t vocab_local) noexcept {
    (void)vocab_local;
    static const bool enabled = []() {
        const char* v = std::getenv("MAGNETO_EXL3_HS_2BIT");
        return v != nullptr && v[0] == '1' && v[1] == '\0';
    }();
    return enabled;
}

bool exl3_w4a8_enabled() noexcept {
    static const bool enabled = []() {
        const char* v = std::getenv("MAGNETO_EXL3_W4A8");
        return !(v != nullptr && v[0] == '0');
    }();
    return enabled;
}

// `MAGNETO_EXL3_MOE_W4A8=0`: routed experts use the FP16 trellis path (SIMT / grouped WMMA) while dense/shared
// W4A8 stays on. Isolates the INT8-activation MoE error (KL21 bisect); default 1 (W4A8 MoE when W4A8 is on).
bool exl3_moe_w4a8_enabled() noexcept {
    static const bool enabled = []() {
        const char* v = std::getenv("MAGNETO_EXL3_MOE_W4A8");
        return exl3_w4a8_enabled() && !(v != nullptr && v[0] == '0');
    }();
    return enabled;
}

// Bitmask for QSA W4A8 projections (`MAGNETO_EXL3_W4A8_QSA_MASK`):
//   bit 0 (1): Q/K/V, bit 1 (2): O, bit 2 (4): idx_qk. `MAGNETO_EXL3_W4A8_QSA=1` maps to 7 for backward compat.
//   Unset default: 7u for EXL3-INT8 (`mul24`, Slot A-3 +5.4% c=16 + better KL21), 0u for `mul1` (`v3` unchanged).
uint32_t exl3_w4a8_qsa_mask(bool mul24_default) noexcept {
    static const int override_mask = []() -> int {
        if (const char* s = std::getenv("MAGNETO_EXL3_W4A8_QSA_MASK"); s != nullptr && s[0] != '\0') {
            char* end = nullptr;
            const unsigned long x = std::strtoul(s, &end, 10);
            if (end != s) return static_cast<int>(x & 7ul);
        }
        if (const char* v = std::getenv("MAGNETO_EXL3_W4A8_QSA"); v != nullptr && v[0] == '1') {
            return 7;
        }
        return -1;
    }();
    return override_mask >= 0 ? static_cast<uint32_t>(override_mask) : (mul24_default ? 7u : 0u);
}

uint32_t exl3_w4a8_dense_max_m() noexcept {
    static const uint32_t v = []() -> uint32_t {
        const char* s = std::getenv("MAGNETO_EXL3_W4A8_DENSE_MAX_M");
        if (s == nullptr || s[0] == '\0') return 8192u;
        char* end = nullptr;
        const unsigned long x = std::strtoul(s, &end, 10);
        if (end == s) return 8192u;
        return static_cast<uint32_t>(std::clamp<unsigned long>(x, 0ul, 65536ul));
    }();
    return v;
}

// [P14b] W4A8 dense workspace for an `(m, K, N)` launch: the PERSISTENT `persistent` (`RankWs::exl3_w4a8_ws`, sized for
// M <= 64) when it is large enough, else the `fallback` scratch (`exl3_w_f16`, sized for the full row count: large
// prefill M > 64). `nullptr` when neither fits (caller takes the non-W4A8 path). Bounds-checked with `.size`.
void* exl3_w4a8_ws_for(const DeviceView& persistent, const DeviceView& fallback, uint32_t m, uint32_t k,
                       uint32_t n) noexcept {
    const uint64_t need = kernels::exl3_w4a8_dense_ws_bytes(m, k, n);
    if (persistent.valid() && persistent.size >= need) return persistent.dev_ptr;
    if (fallback.valid() && fallback.size >= need) return fallback.dev_ptr;
    return nullptr;
}

uint32_t exl3_w4a8_wmma_min_m() noexcept {
    static const uint32_t v = []() -> uint32_t {
        const char* s = std::getenv("MAGNETO_EXL3_W4A8_WMMA_MIN_M");
        if (s == nullptr || s[0] == '\0') return 2u;
        char* end = nullptr;
        const unsigned long x = std::strtoul(s, &end, 10);
        if (end == s) return 2u;
        return static_cast<uint32_t>(std::clamp<unsigned long>(x, 1ul, 128ul));
    }();
    return v;
}

uint32_t exl3_moe_w4a8_wmma_min_m() noexcept {
    static const uint32_t v = []() -> uint32_t {
        const char* s = std::getenv("MAGNETO_EXL3_MOE_W4A8_WMMA_MIN_M");
        if (s == nullptr || s[0] == '\0') return 8u;
        char* end = nullptr;
        const unsigned long x = std::strtoul(s, &end, 10);
        if (end == s) return 8u;
        return static_cast<uint32_t>(std::clamp<unsigned long>(x, 1ul, 128ul));
    }();
    return v;
}

kernels::Exl3LinearView exl3_view(const Qwen4Exl3Linear& w) {
    kernels::Exl3LinearView v{};
    v.trellis_i16 = static_cast<decltype(v.trellis_i16)>(w.trellis.dev_ptr);
    v.suh_f16     = static_cast<decltype(v.suh_f16)>(w.suh.dev_ptr);
    v.svh_f16     = static_cast<decltype(v.svh_f16)>(w.svh.dev_ptr);
    v.K           = w.K;
    v.N           = w.N;
    v.k_bits      = w.k_bits;
    v.codebook    = w.codebook;
    return v;
}

kernels::Exl3MoeGroupView exl3_view(const Qwen4Exl3MoeGroup& g) {
    kernels::Exl3MoeGroupView v{};
    v.trellis_i16 = static_cast<decltype(v.trellis_i16)>(g.trellis.dev_ptr);
    v.suh_f16     = static_cast<decltype(v.suh_f16)>(g.suh.dev_ptr);
    v.svh_f16     = static_cast<decltype(v.svh_f16)>(g.svh.dev_ptr);
    v.E           = g.E;
    v.K           = g.K;
    v.N           = g.N;
    v.k_bits      = g.k_bits;
    v.codebook    = g.codebook;
    return v;
}
// FITQ SIMT split-K partials: >= 2 MiB for Plain8 / Packed dense SIMT split-K (`[kSplits<=4, M<=8, N<=9216]`).
constexpr uint64_t kFitqSplitkBytes      = std::max<uint64_t>(4ULL * 8u * 9216u * 4u, 2ULL << 20);
constexpr uint64_t kP19ErrStageBytes     = 3u * sizeof(uint32_t);  // [P19-W4] ar_ / ar_tiny_ / ar_large_ error words, in `pin_am` after [ids | vals]
constexpr uint64_t kP2PTinyMaxElems      = 16384u;       // <= 64 KiB (decode T <= 8, H = 2048) -> 1-block P2P state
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

// Opt-in `=1` (default OFF after Slot 1 A/B showed -4.8..-11.7 tok/s c=4/c=16 decode from N>4096 split-K halving & +360-720 MiB VRAM).
bool q4_fitq_gdn_qkvz_fuse_p17_enabled() noexcept {
    static const bool enabled = []() {
        const char* v = std::getenv("MAGNETO_Q4_FITQ_GDN_QKVZ_FUSE_P17");
        return v != nullptr && v[0] == '1' && v[1] == '\0';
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
        return static_cast<uint32_t>(std::clamp<unsigned long>(x, 1ul, kPleMaxPoolThreads));
    }();
    return v;
}

// MAGNETO_Q4_PLE_SMALL_INLINE (default 1; "0" = legacy dispatch): PLE gathers of <= 16 tokens always run the fill inline on
// the calling thread (never the PLE worker pool: the wake / join round trip costs more than the gather itself).
// [P16-W11] MAGNETO_Q4_PLE_PIPE (default 1; "0" = gather + H2D inside stage_sub_batch): eager prefill with ONE PLE table
// at layer > 0 defers the host gather + H2D until right before that layer, so the GPUs run layers [0, ple_layer) meanwhile.
bool ple_pipe_enabled() noexcept {
    static const bool enabled = []() {
        const char* v = std::getenv("MAGNETO_Q4_PLE_PIPE");
        return !(v != nullptr && v[0] == '0');
    }();
    return enabled;
}

bool q4_ple_small_inline() noexcept {
    static const bool enabled = []() {
        const char* v = std::getenv("MAGNETO_Q4_PLE_SMALL_INLINE");
        return !(v != nullptr && v[0] == '0');
    }();
    return enabled;
}

// MAGNETO_Q4_GREEDY_ASYNC_PIN (default 1; "0" = legacy serial unpinned download_sync): greedy() argmax rows (ids | vals)
// ride async D2H copies into per-rank pinned staging (`RankWs::pin_am`), queued by forward_tokens() BEFORE its sync_all()
// (HeadScreen forwards) or batched across the ranks with ONE sync_all() (device-argmax path).
bool q4_greedy_async_pin_enabled() noexcept {
    static const bool enabled = []() {
        const char* v = std::getenv("MAGNETO_Q4_GREEDY_ASYNC_PIN");
        return !(v != nullptr && v[0] == '0');
    }();
    return enabled;
}

// [P19-W4] MAGNETO_Q4_DEV_VERIFY_P19 (default 1; "0" = legacy): (a) the TP=2 P2P error words (only read when a spin limit is
// set, i.e. dev / test runs) are D2H-staged into pinned memory BEFORE the step's sync_all() instead of 2 x 3 blocking
// download_sync calls after it; (b) a greedy_only forward whose HeadScreen is ineligible queues its device argmax + D2H before
// sync_all() too, so greedy() does not pay a second host synchronize. Outputs are bit-identical (same kernels, same host
// rank-reduction, strict '>' lowest-id tie-break).
// [P19-W4] MAGNETO_Q4_DEV_VERIFY_P19 (pruned default 0; "1" opts in):
bool p19_dev_verify_enabled() noexcept {
    static const bool enabled = []() {
        const char* e = std::getenv("MAGNETO_Q4_DEV_VERIFY_P19");
        return e != nullptr && e[0] == '1' && e[1] == '\0';
    }();
    return enabled;
}

// [P19-W4] MAGNETO_Q4_PREFILL_INTERLEAVE_P19 (default 1; "0" = the exact pre-P19 inline predicates): TP=2 prefill reduce
// phases (attn / MoE / run_body's defer permit) decide through ONE rank-symmetric routing helper
// (`qwen4_p19_prefill_reduce_route`) and, with MAGNETO_Q4_P19_ROUTE_LOG=1, name the first failing reason once per distinct
// (phase, reason) -- the bulk INT8 / WHT6 route itself is chosen by the P2P predicates, which this build only consults.
bool p19_prefill_route_enabled() noexcept {
    static const bool enabled = qwen4_p19_flag_on(std::getenv("MAGNETO_Q4_PREFILL_INTERLEAVE_P19"));
    return enabled;
}
bool p19_route_log_enabled() noexcept {
    static const bool enabled = []() {
        const char* v = std::getenv("MAGNETO_Q4_P19_ROUTE_LOG");
        return v != nullptr && v[0] == '1' && v[1] == '\0';
    }();
    return enabled;
}

// One stderr line per distinct (phase, reason) -- never per layer / step. `phase`: 0 = attn reduce, 1 = MoE reduce, 2 = run_body permit.
void p19_log_route_once(uint32_t phase, const Qwen4P19ReduceDecision& d, uint32_t T, uint32_t hidden) noexcept {
    if (!p19_route_log_enabled() || phase > 2u) return;
    static std::atomic<uint32_t> seen{0u};
    const uint32_t               bit = 1u << (phase * kQ4P19RouteWhyCount + uint32_t(d.why));
    if ((seen.fetch_or(bit, std::memory_order_relaxed) & bit) != 0u) return;
    static const char* const kPhase[3] = {"attn_reduce", "moe_reduce", "run_body_permit"};
    std::fprintf(stderr, "[qwen4_graph] p19 prefill reduce route: %s T=%u hidden=%u -> %s (%s)\n", kPhase[phase], T, hidden,
                 d.route == Qwen4P19ReduceRoute::HcWrite ? "hc_write"
                                                         : (d.route == Qwen4P19ReduceRoute::Wht6 ? "wht6" : "bulk_i8"),
                 qwen4_p19_route_why_name(d.why));
}

// [P19-W4] MAGNETO_Q4_SKIP_ZERO_P19 (default 1; "0" = legacy): drop the caller-side zero-fill of the EXL3 routed-MoE output `rt`
// when the launcher provably overwrites every element (`qwen4_p19_exl3_moe_fills_output`).
bool p19_skip_zero_enabled() noexcept {
    static const bool enabled = qwen4_p19_flag_on(std::getenv("MAGNETO_Q4_SKIP_ZERO_P19"));
    return enabled;
}

// MAGNETO_Q4_PLE_SHARED_PIN (default 1; "0" = legacy): every TP rank's PLE H2D reads the ONE host-gathered pinned buffer
// of rank 0 (hipHostMalloc memory is host-context / all-device accessible) instead of a per-rank memcpy of up to
// kPleAllPinnedCapBytes first, which delayed rank 1's submission and made rank 0 spin in the first P2P AllReduce.
bool q4_ple_shared_pin_enabled() noexcept {
    static const bool enabled = []() {
        const char* v = std::getenv("MAGNETO_Q4_PLE_SHARED_PIN");
        return !(v != nullptr && v[0] == '0');
    }();
    return enabled;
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
    return Status::Err(ErrorCode::BackendError,
                       "qwen4_graph: graph is poisoned (an earlier device failure left the TP ranks out of step); "
                       "recreate it");
}

// First `n` rows of a row-major view.
DeviceView rows_of(const DeviceView& v, uint64_t n, uint64_t row_bytes) { return v.slice(0, n * row_bytes); }

// ---- [12-3] / [12-7] fused hc_write + next hc_collapse (MAGNETO_Q4_HC_FUSE_WRITE_NORM, default 1; TP=1, T <= 16) --
// A reduce phase that would only launch `hc_write` (TP=1) instead DEFERS it: it records the write operand here and the
// very next `Qwen4Graph::hc_collapse` of the same graph launches `launch_hc_write_read` (mode 1, [12-7]: write +
// RMSNorm computed once in one launch, then the unfused down / up + mix; mode 2, [12-3] legacy: write + RMSNorm + down
// in one kernel; both 0-bit-diff vs the unfused pair) -- or, when that collapse cannot fuse (Class F, exit mixer,
// foreign views), the plain `launch_hc_write` first. Both boundaries use it:
//   attn_reduce -> mlp_collapse       : always adjacent inside `run_decoder_layer`.
//   mlp_reduce  -> next attn_collapse : only when `run_body` grants `permit_owner` for that layer, i.e. it knows the
//                                       next launch is the attn collapse of layer l + 1 (no PLE on l + 1, no residual
//                                       tap / hook between). MTP and every external `run_decoder_layer` caller get no
//                                       permit, so the residual is always fully written when those calls return.
// Host-side bookkeeping only (no device state is read): the launch sequence is a pure function of the static config
// and the step shape, hence identical under HipGraph capture and eager execution. It is thread_local because a
// forward (`run_body`) is enqueued synchronously on one thread and the state must not leak across graphs driven from
// different threads (DP=2); `owner` additionally pins it to one graph. Declared here (not in Qwen4Graph) so the
// frozen class layout in qwen4_graph.hpp is untouched.
struct P32DenseP2PDeferred {
    const void*               a_i8      = nullptr;
    const void*               scale_blk = nullptr;
    const void*               wsuma     = nullptr;
    const void*               w_payload = nullptr;
    const void*               s_row     = nullptr;
    const void*               out_signs = nullptr;
    kernels::Fitq2DenseParams params{};
};

struct HcDeferredWrite {
    const void* owner   = nullptr;  // graph whose rank-0 residual has a pending `h += inj * y` (nullptr: none)
    DeviceView  y;                  // [T, H] write operand (stays valid: nothing runs between defer and consume)
    Q4DType     y_dtype = Q4DType::BF16;
    uint32_t    T       = 0;
    // [P14b] TP=2: the deferred "write" is the whole fused P2P AllReduce + hc_write of this rank (`y` = the local F32
    // partial). `p2p_st` is the rank's AllReduce state for `T * H` elements (stable member storage).
    bool        p2p        = false;
    bool        p2p_pipe   = false;  // [P21] eager TP=2 bulk_i8_out deferred into hc_collapse for 4-chunk SDMA||mHC overlap
    bool        round_bf16 = false;  // p2p only: 1x RNE of the reduced y to BF16 before the write (MoE)
    bool        wire_bf16  = false;  // p2p only: BF16 partials over the PCIe BAR
    DeviceView  p2p_in;              // p2p_pipe only: local F32 partial input (`y` holds y_out)
    const k_p2p::P2PAllReduceState* p2p_st = nullptr;
    // [P32] FITQ 2.0 fused w2_p2_sum / dense decode -> P2P AllReduce + hc_write (+ RMSNorm).
    bool                       p32_w2_p2p    = false;
    kernels::Fitq2P32W2P2PInput w2_p32{};
    bool                       p32_dense_p2p = false;
    P32DenseP2PDeferred        dense_p32{};
};
// One slot per TP rank: TP=1 only ever uses slot 0; TP=2 defers on both ranks identically (a pure function of the
// static config / step shape), so the two ranks' P2P launch sequences stay balanced.
struct HcSpState {
    const void* owner     = nullptr;  // graph whose `h` / `inj` currently hold per-rank row slices
    uint32_t    T         = 0;        // full token count of the split
    bool        h_split   = false;    // true once a write_read_f_rows mutated rank-local `h` rows
    bool        inj_split = false;    // true once a read/write_read_f_rows mutated rank-local `inj` rows
    bool        p30       = false;    // [P30] true when split was computed with q4_hc_sp_split_p30
};

// [SubFrame] Persistent Planar SP2 prefill runtime state (separate from legacy HcSpState P17/P30).
struct HcSp2RuntimeState {
    const void*                   owner          = nullptr;
    bool                          active         = false;
    bool                          has_pending_rs = false;
    bool                          rs_from_moe    = false;
    bool                          rs_round_bf16  = false;
    uint32_t                      T              = 0u;
    std::array<bool, 2>           mixed_ready{false, false};
    std::array<Sp2Partition, 2>   plan{};
};

struct HcFuseTls {
    std::array<HcDeferredWrite, 2>             pend;
    const void*                                permit_owner = nullptr;  // run_body: this graph's current layer may defer its MLP write
    HcSpState                                  sp;
    HcSp2RuntimeState                          sp2;
    const FitqFile*                            fitq_file_view  = nullptr;  // populated in init_weights_fitq around resolve_views
    const Fitq2Checkpoint*                     fitq2_ckpt_view = nullptr;  // populated in init_weights_fitq2 around resolve_views
    std::array<kernels::Fitq2P32W2P2PInput, 2> pending_w2_p32{};
    std::array<bool, 2>                        has_pending_w2_p32{false, false};
    std::array<P32DenseP2PDeferred, 2>         pending_dense_p32{};
    std::array<bool, 2>                        has_pending_dense_p32{false, false};
};
thread_local HcFuseTls tl_hc_fuse;

void hc_defer_write(const void* owner, uint32_t r, const DeviceView& y, Q4DType y_dtype, uint32_t T, bool p2p = false,
                    bool round_bf16 = false, bool wire_bf16 = false,
                    const k_p2p::P2PAllReduceState* p2p_st = nullptr, bool p2p_pipe = false,
                    const DeviceView& p2p_in = DeviceView{}, bool p32_w2_p2p = false,
                    const kernels::Fitq2P32W2P2PInput& w2_p32 = {}, bool p32_dense_p2p = false,
                    const P32DenseP2PDeferred& dense_p32 = {}) noexcept {
    HcDeferredWrite p;
    p.owner                = owner;
    p.y                    = y;
    p.y_dtype              = y_dtype;
    p.T                    = T;
    p.p2p                  = p2p;
    p.p2p_pipe             = p2p_pipe;
    p.round_bf16           = round_bf16;
    p.wire_bf16            = wire_bf16;
    p.p2p_in               = p2p_in;
    p.p2p_st               = p2p_st;
    p.p32_w2_p2p           = p32_w2_p2p;
    p.w2_p32               = w2_p32;
    p.p32_dense_p2p        = p32_dense_p2p;
    p.dense_p32            = dense_p32;
    tl_hc_fuse.pend[r & 1u] = p;
}

// Removes and returns `owner`'s pending write of rank `r` (`.owner == nullptr` when there is none).
HcDeferredWrite hc_take_deferred(const void* owner, uint32_t r) noexcept {
    HcDeferredWrite p{};
    if (owner != nullptr && r < tl_hc_fuse.pend.size() && tl_hc_fuse.pend[r].owner == owner) {
        p                    = tl_hc_fuse.pend[r];
        tl_hc_fuse.pend[r]   = HcDeferredWrite{};
    }
    return p;
}

// Drops every rank's pending write of `owner` without launching it (a new residual / an abandoned forward).
void hc_drop_deferred(const void* owner) noexcept {
    for (uint32_t r = 0; r < tl_hc_fuse.pend.size(); ++r) (void)hc_take_deferred(owner, r);
    if (tl_hc_fuse.sp.owner == owner) tl_hc_fuse.sp = HcSpState{};
    if (tl_hc_fuse.sp2.owner == owner) tl_hc_fuse.sp2 = HcSp2RuntimeState{};
}

// [12-8] Attaches the NATIVE int8_w32 mix weights of mHC module `p` (EXL3-INT8 layers 20..39 + the final mixer:
// `<p>input_mix_weight_{down,up}.int8_w32` + `_scales`) when the loader kept them on this rank
// (`Qwen4Exl3LoadPlan::keep_hc_int8`, i.e. MAGNETO_Q4_HC_INT8_DIRECT != 0): both tensors present with the expected
// `[R, C]` / `[C, R]` shapes, else `w` is left untouched (F16 `.weight` modules: layers 0..19, MTP, v3).
// The tensors are `Replicate`, so every TP rank attaches identical, complete matrices.
void hc_attach_native_int8(const Qwen4Exl3DeviceWeights& ew, const std::string& p, uint64_t R, uint64_t C,
                           HcWeights* w) {
    const Qwen4Exl3Int8W32* dn = ew.native_int8(p + "input_mix_weight_down.weight");
    const Qwen4Exl3Int8W32* up = ew.native_int8(p + "input_mix_weight_up.weight");
    if (dn == nullptr || up == nullptr || !dn->valid() || !up->valid()) return;
    if (dn->rows != R || dn->cols != C || up->rows != C || up->cols != R) return;
    w->w_down_q  = dn->q;
    w->w_down_qs = dn->scales;
    w->w_up_q    = up->q;
    w->w_up_qs   = up->scales;
}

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
    if (!c.is_fitq && !c.is_fitq2 && !c.is_exl3) {  // FITQ / FITQ2: plan dry-runs every rank's slicing (16 / rot_out / 32 alignment)
        need(c.fp8_block == kQ4Fp8Block, "routed experts FP8 with 128x128 weight_scale_inv blocks (fp8_block == 128)");
    }
    if (c.is_exl3) {  // EXL3 H128 rotation: every local trellis N / K must be a multiple of 128
        need(c.hidden_size % 128u == 0u, "EXL3: hidden_size % 128 == 0");
        need(c.moe_intermediate_size % (tp * 128u) == 0u, "EXL3: moe_intermediate_size % (tp * 128) == 0");
    } else if (!c.is_fitq && !c.is_fitq2) {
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
                           bool verify, bool greedy_hs, uint8_t kv_dtype = 0u, bool tree = false,
                           uint32_t max_slots = 0u, bool verify_canon = false) {
    // Bit layout (Qwen4, D1): num_rows = T; split_k_bucket = logit-row mask (bit t = token row t has a
    // logits row); flags bit0 = verify; extra = {arch Qwen4, ep_rank 0, disc = S | want_hc << 8 | recurrent << 9}.
    // [P25] flags bit3 = tree verify (different kernels): MAGNETO_Q4_DF_TREE_P25=0 replays exactly the Phase 24 keys.
    // [SubFrame] MAGNETO_Q4_VERIFY_KEY_CANON=1: when verify && !tree && S >= 3 && T > S, collapses S in [3..pad_S]
    // while preserving exact T, logit_mask, kv_dtype, flags, want_hc, recurrent, greedy_hs, and d_exact (bit 11 tag).
    return q4_make_canonical_graph_key(mode, T, S, logit_mask, want_hc, recurrent, verify, greedy_hs, kv_dtype, tree,
                                       max_slots, verify_canon)
        .key;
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
                                          bool wire_bf16 = false, bool recurrent = false) {
    k_p2p::P2PAllReduceHcWriteArgs a;
    a.input      = in;
    a.h          = h;
    a.inj        = inj;
    a.num_tokens = T;
    a.hidden     = H;
    a.hc         = hc;
    a.round_bf16 = round_bf16;
    a.wire_bf16  = wire_bf16;
    a.recurrent  = recurrent;
    return a;
}
// A deferred (fused write + norm) P2P write is at most kP2PNormMaxTokens rows: below every prefill hc_write mode, so its flush never
// needs the [P20-W4] `recurrent` routing flag.
static_assert(k_p2p::kP2PNormMaxTokens < k_p2p::kP2PPrefillMinTokens, "deferred P2P writes never reach a prefill hc_write mode");

bool p2p_prefill_wire_bf16_enabled() noexcept {
    static const bool enabled = []() {
        const char* v = std::getenv("MAGNETO_Q4_P2P_WIRE_BF16");
        return v == nullptr || v[0] != '0';
    }();
    return enabled;
}

// [P20-W4] test overrides (-1 = env / default, 0 = force off, 1 = force on), defined outside the anonymous namespace below.
std::atomic<int> g_q4_dec_wire_bf16_override{-1};   // MAGNETO_Q4_P2P_DECODE_WIRE_BF16 (the [P14-W3] knob)
std::atomic<int> g_q4_dec_wbf16_p20_override{-1};   // MAGNETO_Q4_P2P_DEC_WBF16_P20

// [P14-W3] `MAGNETO_Q4_P2P_DECODE_WIRE_BF16` as a cached tri-state: -1 = unset / empty (defer to MAGNETO_Q4_P2P_DEC_WBF16_P20),
// 1 = exactly "1" (on), 0 = any other value (off: the pre-P20 parser treated every value but "1" as off, so an explicitly set
// "0" / "true" / ... keeps meaning off).
int p2p_decode_wire_bf16_env() noexcept {
    static const int v = []() {
        const char* e = std::getenv("MAGNETO_Q4_P2P_DECODE_WIRE_BF16");
        if (e == nullptr || e[0] == '\0') return -1;
        return (e[0] == '1' && e[1] == '\0') ? 1 : 0;
    }();
    return v;
}

// [P20-W4] `MAGNETO_Q4_P2P_DEC_WBF16_P20` (pruned default 0; "1" opts in):
bool p2p_dec_wbf16_p20_enabled() noexcept {
    const int ov = g_q4_dec_wbf16_p20_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool enabled = []() {
        const char* v = std::getenv("MAGNETO_Q4_P2P_DEC_WBF16_P20");
        return v != nullptr && v[0] == '1' && v[1] == '\0';
    }();
    return enabled;
}

// [P14-W3] decode / verify (`ex.recurrent`) AllReduces send BF16 partials over the PCIe BAR. Precedence (pure function of cached env /
// test overrides, identical on both ranks and HipGraph-invariant):
//   1. MAGNETO_Q4_P2P_DECODE_WIRE_BF16 test override (0 / 1), else its env when SET ("1" on, any other value off);
//   2. otherwise [P20-W4] MAGNETO_Q4_P2P_DEC_WBF16_P20 (default on).
// MAGNETO_Q4_P2P_DEC_WBF16_P20=0 with the legacy knob unset == the exact pre-P20 default (F32 decode wire).
bool p2p_decode_wire_bf16_enabled() noexcept {
    const int ov     = g_q4_dec_wire_bf16_override.load(std::memory_order_relaxed);
    const int legacy = ov >= 0 ? ov : p2p_decode_wire_bf16_env();
    if (legacy >= 0) return legacy != 0;
    return p2p_dec_wbf16_p20_enabled();
}

// [P20-W4] `P2PAllReduceHcWriteArgs::recurrent` of a reduce phase: set (never take a prefill hc_write mode, at any T) for recurrent
// steps whenever P20 is on; with P20 off the pre-P20 dispatch (recurrent == false) is kept bit for bit.
bool p2p_hc_write_recurrent_flag(bool recurrent) noexcept { return recurrent && p2p_dec_wbf16_p20_enabled(); }

// The wire of a TP=2 reduce phase (phase_mixer_reduce / phase_moe_reduce share it): BF16 for prefill T >= 64 (MAGNETO_Q4_P2P_WIRE_BF16)
// and for recurrent steps per `p2p_decode_wire_bf16_enabled`; needs hidden % 8 == 0 (16 B BF16 vectors).
bool p2p_reduce_wire_bf16(bool recurrent, uint32_t T, uint32_t hidden) noexcept {
    return (hidden & 7u) == 0u &&
           ((!recurrent && T >= 64u && p2p_prefill_wire_bf16_enabled()) || (recurrent && p2p_decode_wire_bf16_enabled()));
}

// [P14b] / [P15-W4] `MAGNETO_Q4_P2P_FUSE_WRITE_NORM`: when enabled for a step, TP=2 reduce phases defer their fused P2P
// AllReduce + hc_write into the next hc_collapse (`launch_p2p_allreduce_hc_write_norm` + `launch_hc_read_from_hn`).
//   unset (default): on exactly when the 1-WG-per-token kernel serves the step (`p2p_hc_write_norm_uses_1wg(T)`: knob
//                    `MAGNETO_Q4_P2P_1WG` on, 1 <= T <= kP2P1wgMaxTokens) and the geometry is the kernel's (H == 2048, hc == 4);
//   "0":             off (every reduce phase launches its AllReduce + hc_write immediately);
//   "1":             legacy opt-in, on for every T <= kP2PNormMaxTokens (multi-block fused kernel above T = 16).
// The env is read once; the 1wg predicate is evaluated per call (a pure function of the cached knob / test override and
// T), so every site below (attn reduce, MLP reduce, `run_body`'s permit) decides identically for the same step shape.
// A deferred write whose consumer collapse cannot take the fused launch (see `hc_collapse`) still launches the plain
// fused AllReduce + hc_write there, so a mismatch between the defer decision and the collapse is never a hang.
bool p2p_fuse_write_norm_enabled(uint32_t T, uint32_t H, uint32_t hc) noexcept {
    static const char mode = []() -> char {
        const char* v = std::getenv("MAGNETO_Q4_P2P_FUSE_WRITE_NORM");
        return (v != nullptr && (v[0] == '0' || v[0] == '1') && v[1] == '\0') ? v[0] : 'd';
    }();
    if (mode == '0' || T == 0u || T > k_p2p::kP2PNormMaxTokens) return false;
    if (mode == '1') return true;
    return H == k_p2p::kP2PNormHidden && hc == k_p2p::kP2PNormHc && k_p2p::p2p_hc_write_norm_uses_1wg(T);
}

// Launches `owner`'s pending write of rank `r`, if any, on `s` (`h_all` / `inj_all` = the rank's full residual / gain
// views). Safety net for every consumer of the residual other than the fusing hc_collapse; a no-op by construction.
// A TP=2 pending write is the rank's complete fused P2P AllReduce + hc_write (both ranks flush identically).
Status hc_flush_deferred(const void* owner, uint32_t r, HipStream& s, const DeviceView& h_all, const DeviceView& inj_all,
                         uint32_t hidden, uint32_t hc) {
    const HcDeferredWrite p = hc_take_deferred(owner, r);
    if (p.owner == nullptr) return Status::Ok();
    const DeviceView h_w   = rows_of(h_all, p.T, uint64_t(hc) * hidden * 2u);
    const DeviceView inj_w = rows_of(inj_all, p.T, uint64_t(hc) * 4u);
    if (p.p2p) {
        if (p.p2p_st == nullptr) return bad("hc_flush_deferred: p2p write without a state");
        if (p.p32_w2_p2p) {
            const auto ha = ar_hc_args(p.y, h_w, inj_w, p.T, hidden, hc, p.round_bf16, p.wire_bf16);
            if (!kernels::launch_fitq2_p32_w2_p2p_hc_write(s.native_handle(), *p.p2p_st, ha, p.w2_p32)) {
                return bad("hc_flush_deferred: launch_fitq2_p32_w2_p2p_hc_write failed");
            }
            return Status::Ok();
        }
        if (p.p32_dense_p2p) {
            if (!kernels::launch_fitq2_p31_dense_dec(s.native_handle(), p.dense_p32.a_i8, p.dense_p32.scale_blk,
                                                     p.dense_p32.wsuma, p.dense_p32.w_payload, p.dense_p32.s_row,
                                                     p.dense_p32.out_signs, p.y.dev_ptr, p.dense_p32.params)) {
                kernels::launch_fitq2_dense_a8_simt(s.native_handle(), p.dense_p32.a_i8, p.dense_p32.scale_blk,
                                                    p.dense_p32.wsuma, p.dense_p32.w_payload, p.dense_p32.s_row,
                                                    p.dense_p32.out_signs, p.y.dev_ptr, p.dense_p32.params, nullptr);
            }
        }
        return k_p2p::launch_p2p_allreduce_hc_write(s, *p.p2p_st,
                                                    ar_hc_args(p.y, h_w, inj_w, p.T, hidden, hc, p.round_bf16, p.wire_bf16));
    }
    if (p.p2p_pipe) {
        if (p.p2p_st == nullptr) return bad("hc_flush_deferred: p2p_pipe write without a state");
        k_p2p::P2PAllReduceBulkOutArgs ba;
        ba.input      = p.p2p_in;
        ba.y_out      = p.y;
        ba.num_tokens = p.T;
        ba.hidden     = hidden;
        ba.round_bf16 = p.round_bf16;
        Q4_TRY(k_p2p::launch_p2p_allreduce_bulk_i8_out(s, *p.p2p_st, ba));
    }
    return launch_hc_write(s, h_w, p.y, p.y_dtype, inj_w, p.T, hidden, hc);
}

// Router top-k: the [P14-W2] one-wave-per-row kernel (E == 256, K <= 8; bit-identical ids / weights, so selecting it never
// changes routing) when `MAGNETO_Q4_TOPK_FAST` ([P15-W2], default 1) is on. Independent of `MAGNETO_Q4_ROUTER_FAST`.
Status router_topk_softmax(HipStream& s, const DeviceView& lg, const DeviceView& ids, const DeviceView& wt, uint32_t T,
                           uint32_t E, uint32_t K, bool norm_topk_prob) {
    if (q4_topk_fast_enabled() && E == 256u && K >= 1u && K <= 8u) {
        return launch_q4_topk_softmax_fast(s, lg, ids, wt, T, E, K, norm_topk_prob);
    }
    return launch_moe_topk_softmax(s, lg, ids, wt, T, E, K, norm_topk_prob);
}

// =====================================================================================================================
// [P21-W4] MAGNETO_Q4_TP2_LAUNCH_SYNC_P21 (default 1; "0" = the exact legacy serial launch order). Read ONCE per process
// (HipGraph-invariant: it never changes a captured graph, only HOW the host submits the two replays); host test override.
//
// ROOT CAUSE of the TP=2 launch skew (rocprofv3 TP2_DF: GPU 0 starts `k_embed_rows` at 195.5 us, GPU 1 at 336.7 us => GPU 0
// spins 158 us inside layer 0's `k_p2p_allreduce_hc_write_norm_1wg`): every host-side input of a TP=2 decode / verify step is
// ALREADY staged for both ranks before the first launch (`stage_sub_batch`: descriptor blob H2D rank 0 + rank 1, PLE gather +
// PLE H2D rank 0 + rank 1; graph lookup / key are host-only). The only thing left between rank 0's and rank 1's GPU start is
// the replay itself: `for_each_rank(launch_graph)` = hipSetDevice(0) -> hipGraphLaunch(g0) -> hipSetDevice(1) ->
// hipGraphLaunch(g1), and hipGraphLaunch of a ~40-layer paired-AllReduce graph spends ~141 us of HOST time submitting its
// nodes, during which g1 has not been submitted at all. Pre-staging cannot help (it is already done); only submitting g1
// CONCURRENTLY removes the skew.
//
// Fix: one persistent per-graph rank-1 launcher thread (`Tp2RankWorker`). The caller posts rank 1's job (hipSetDevice(dev1) +
// hipGraphLaunch(g1)) FIRST, then submits g0 itself; the worker picks the job up within ~1 us when spinning (it is pre-woken at
// the top of `forward_tokens`, so its futex wake-up latency overlaps the host staging) and both graphs are submitted in
// parallel. The caller returns only after BOTH hipGraphLaunch calls returned on the host (not GPU completion): every later
// rank-1 enqueue (pinned argmax / error-word D2H, sync_all) is therefore still stream-ordered after g1, exactly like before.
//   * Rank-disjoint: rank 1's stream / graph exec / device context are only touched by the worker during a job, rank 0's
//     only by the caller; the job's context lives on the caller's stack for the duration of `run_pair` (synchronous).
//   * Capture is NOT parallelized: begin_capture / run_body / end_capture stay serial + interleaved on the caller thread (the
//     worker is idle), so no HIP call ever overlaps a (global-mode) stream capture.
//   * Device-current contract: after a paired launch the caller's current device is rank 1's, exactly like the legacy
//     `for_each_rank` replay left it.
//   * Failure: a failing launch on EITHER rank returns its status and the caller poisons the graph exactly as before. New
//     corner: rank 1's g1 is posted before g0's launch is attempted, so "g0 failed, g1 launched" can leave rank 1 spinning in
//     its first AllReduce (the legacy order had the mirror case "g0 launched, g1 failed"). The graph is poisoned either way and
//     neither sync_all nor the destructor ever blocks on a poisoned graph.
//   * Lifetime: the worker is keyed by the owning `Qwen4Graph*` in a TU-private registry (no process-global GPU state: one
//     worker per graph, DP=2 / multi-instance safe), created in `Qwen4Graph::create` (TP=2 + HipGraphs) so the hot path never
//     spawns a thread, and joined in `~Qwen4Graph` before anything else is torn down. No job is ever in flight at destruction
//     (jobs are synchronous on the owner's thread).
//   * Not verifiable from this host: if ROCm serializes hipGraphLaunch across devices behind a runtime-global lock, the
//     concurrent path stays correct (same graphs, same streams) but the skew reduction shrinks to the lock-free part.
// =====================================================================================================================
std::atomic<int>      g_q4_tp2_ls_p21_override{-1};
std::atomic<uint64_t> g_q4_tp2_ls_p21_launches{0};     // paired launches submitted concurrently through a worker
std::atomic<uint64_t> g_q4_tp2_ls_p21_serial{0};       // paired launches on the legacy serial path (knob off / no worker)
std::atomic<uint64_t> g_q4_tp2_ls_p21_activations{0};  // worker threads started
std::atomic<uint64_t> g_q4_tp2_ls_p21_prewakes{0};     // pre-wake requests delivered to a worker
std::atomic<uint64_t> g_q4_tp2_ls_p21_err_staged{0};   // [P21-W4] forward_tokens P2P error words staged behind the body

bool tp2_launch_sync_p21_enabled_impl() noexcept {
    const int ov = g_q4_tp2_ls_p21_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool enabled = []() {
        const char* e = std::getenv("MAGNETO_Q4_TP2_LAUNCH_SYNC_P21");
        return !(e != nullptr && e[0] == '0');
    }();
    return enabled;
}

inline void tp2_cpu_relax() noexcept {
#if defined(__x86_64__) || defined(__i386__)
    __builtin_ia32_pause();
#elif defined(__aarch64__)
    asm volatile("yield" ::: "memory");
#endif
}

// One persistent host thread that runs ONE job at a time for a caller that waits for it (`run_pair`). Wake-up: an atomic
// sequence number polled in a bounded spin (after a job / a pre-wake), with a condition-variable sleep as the fallback, so an
// idle worker costs no CPU and a pre-woken one picks a job up without a futex round-trip. Every shared field is written under
// `mu_`; the atomics only make the lock-free spin reads well-defined.
class Tp2RankWorker {
public:
    using JobFn = Status (*)(void* ctx);

    Tp2RankWorker() = default;
    ~Tp2RankWorker() { stop(); }
    Tp2RankWorker(const Tp2RankWorker&)            = delete;
    Tp2RankWorker& operator=(const Tp2RankWorker&) = delete;

    Status start() {
        try {
            th_ = std::thread([this]() { loop(); });
        } catch (...) {
            return Status::Err(ErrorCode::BackendError, "qwen4_graph: [P21] TP=2 rank-1 launcher thread could not be started");
        }
        g_q4_tp2_ls_p21_activations.fetch_add(1u, std::memory_order_relaxed);
        return Status::Ok();
    }

    void stop() noexcept {
        if (!th_.joinable()) return;
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_.store(true, std::memory_order_relaxed);
        }
        cv_.notify_all();
        th_.join();
    }

    // Asks an idle worker to leave its futex sleep and spin for up to kPrewakeSpin (the next job is imminent).
    void prewake() noexcept {
        {
            std::lock_guard<std::mutex> lk(mu_);
            ++wake_;
        }
        cv_.notify_one();
    }

    // fn1(ctx1) on the worker and fn0(ctx0) on the calling thread, concurrently. Returns after BOTH returned.
    void run_pair(JobFn fn0, void* ctx0, JobFn fn1, void* ctx1, Status* st0, Status* st1) noexcept {
        uint64_t seq = 0;
        {
            std::lock_guard<std::mutex> lk(mu_);
            fn_  = fn1;
            ctx_ = ctx1;
            seq  = posted_.load(std::memory_order_relaxed) + 1u;
            posted_.store(seq, std::memory_order_release);
        }
        cv_.notify_one();
        *st0 = run_job(fn0, ctx0);
        // Rank 0's own hipGraphLaunch is normally the longer one: the worker is usually done already.
        const auto deadline = std::chrono::steady_clock::now() + kCallerSpin;
        while (done_.load(std::memory_order_acquire) < seq && std::chrono::steady_clock::now() < deadline) {
            for (int i = 0; i < 32; ++i) tp2_cpu_relax();
        }
        std::unique_lock<std::mutex> lk(mu_);
        cv_done_.wait(lk, [&]() { return done_.load(std::memory_order_relaxed) >= seq; });
        *st1 = result_;
    }

private:
    static constexpr std::chrono::microseconds kPrewakeSpin{2000};  // pre-woken: spin up to 2 ms for the job
    static constexpr std::chrono::microseconds kAfterJobSpin{100};  // after a job: brief spin (MTP draft steps come in bursts)
    static constexpr std::chrono::microseconds kCallerSpin{200};    // caller: spin for the worker's completion first

    static Status run_job(JobFn fn, void* ctx) noexcept {
        if (fn == nullptr) return Status::Ok();
        try {
            return fn(ctx);
        } catch (...) {
            return Status::Err(ErrorCode::BackendError, "qwen4_graph: [P21] TP=2 launcher job threw");
        }
    }

    void loop() noexcept {
        uint64_t seen = 0u, seen_wake = 0u;
        auto     spin_until = std::chrono::steady_clock::now();
        for (;;) {
            while (posted_.load(std::memory_order_acquire) == seen && !stop_.load(std::memory_order_relaxed) &&
                   std::chrono::steady_clock::now() < spin_until) {
                for (int i = 0; i < 64; ++i) tp2_cpu_relax();
            }
            JobFn    fn  = nullptr;
            void*    ctx = nullptr;
            uint64_t job = 0u;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait(lk, [&]() {
                    return stop_.load(std::memory_order_relaxed) || posted_.load(std::memory_order_relaxed) != seen ||
                           wake_ != seen_wake;
                });
                if (posted_.load(std::memory_order_relaxed) == seen) {
                    if (stop_.load(std::memory_order_relaxed)) return;
                    seen_wake  = wake_;  // pre-wake: spin for the imminent job instead of sleeping again
                    spin_until = std::chrono::steady_clock::now() + kPrewakeSpin;
                    continue;
                }
                job = posted_.load(std::memory_order_relaxed);
                fn  = fn_;
                ctx = ctx_;
            }
            Status st = run_job(fn, ctx);
            {
                std::lock_guard<std::mutex> lk(mu_);
                result_ = std::move(st);
                fn_     = nullptr;
                ctx_    = nullptr;
                done_.store(job, std::memory_order_release);
            }
            cv_done_.notify_one();
            seen       = job;
            spin_until = std::chrono::steady_clock::now() + kAfterJobSpin;
        }
    }

    std::thread             th_;
    std::mutex              mu_;
    std::condition_variable cv_;       // worker wake-up (job / pre-wake / stop)
    std::condition_variable cv_done_;  // caller wake-up (job done)
    std::atomic<uint64_t>   posted_{0u};
    std::atomic<uint64_t>   done_{0u};
    std::atomic<bool>       stop_{false};
    uint64_t                wake_ = 0u;  // guarded by mu_
    JobFn                   fn_   = nullptr;
    void*                   ctx_  = nullptr;
    Status                  result_ = Status::Ok();
};

// Per-owner registry (owner = the Qwen4Graph, or a test handle). Intentionally leaked so a graph destroyed during static
// destruction never touches a destroyed registry; the workers themselves are always joined by their owner.
struct Tp2WorkerRegistry {
    std::mutex                                                              mu;
    std::vector<std::pair<const void*, std::unique_ptr<Tp2RankWorker>>> v;
};
Tp2WorkerRegistry& tp2_registry() {
    static Tp2WorkerRegistry* r = new Tp2WorkerRegistry();
    return *r;
}

// The returned worker stays valid until `tp2_worker_release(owner)` (only the owner itself releases it).
Tp2RankWorker* tp2_worker_get(const void* owner, bool create) noexcept {
    if (owner == nullptr) return nullptr;
    Tp2WorkerRegistry&          reg = tp2_registry();
    std::lock_guard<std::mutex> lk(reg.mu);
    for (auto& e : reg.v) {
        if (e.first == owner) return e.second.get();
    }
    if (!create) return nullptr;
    try {
        auto w = std::make_unique<Tp2RankWorker>();
        if (!w->start().ok()) return nullptr;
        reg.v.emplace_back(owner, std::move(w));
        return reg.v.back().second.get();
    } catch (...) {
        return nullptr;
    }
}

void tp2_worker_release(const void* owner) noexcept {
    std::unique_ptr<Tp2RankWorker> dead;
    {
        Tp2WorkerRegistry&          reg = tp2_registry();
        std::lock_guard<std::mutex> lk(reg.mu);
        for (size_t i = 0; i < reg.v.size(); ++i) {
            if (reg.v[i].first == owner) {
                dead = std::move(reg.v[i].second);
                reg.v.erase(reg.v.begin() + std::ptrdiff_t(i));
                break;
            }
        }
    }
    dead.reset();  // joins the thread outside the registry lock
}

struct Tp2LaunchJob {
    HipDevice*          dev  = nullptr;
    HipStream*          st   = nullptr;
    const HipGraphExec* exec = nullptr;
};
Status tp2_launch_job(void* p) {
    const auto* j = static_cast<const Tp2LaunchJob*>(p);
    if (Status s = j->dev->set_current(); !s.ok()) return s;
    return j->st->launch_graph(*j->exec);
}

} // namespace

// ---- [P21-W4] TP=2 paired launch + test hooks (external linkage; declared in kernels/qwen4_dflash_q8.hpp) ------------------------
void qwen4_set_tp2_launch_sync_p21_override_for_test(int mode) {
    g_q4_tp2_ls_p21_override.store(mode < 0 ? -1 : (mode != 0 ? 1 : 0), std::memory_order_relaxed);
}
bool     qwen4_tp2_launch_sync_p21_enabled() noexcept { return tp2_launch_sync_p21_enabled_impl(); }
uint64_t qwen4_tp2_launch_sync_p21_launches_for_test() noexcept {
    return g_q4_tp2_ls_p21_launches.load(std::memory_order_relaxed);
}
uint64_t qwen4_tp2_launch_sync_p21_serial_for_test() noexcept { return g_q4_tp2_ls_p21_serial.load(std::memory_order_relaxed); }
uint64_t qwen4_tp2_launch_sync_p21_activations_for_test() noexcept {
    return g_q4_tp2_ls_p21_activations.load(std::memory_order_relaxed);
}
uint64_t qwen4_tp2_launch_sync_p21_prewakes_for_test() noexcept {
    return g_q4_tp2_ls_p21_prewakes.load(std::memory_order_relaxed);
}
uint64_t qwen4_tp2_launch_sync_p21_err_staged_for_test() noexcept {
    return g_q4_tp2_ls_p21_err_staged.load(std::memory_order_relaxed);
}

Status qwen4_tp2_launch_graph_pair(const void* owner, HipDevice& d0, HipStream& s0, const HipGraphExec& g0, HipDevice& d1,
                                   HipStream& s1, const HipGraphExec& g1) {
    Tp2RankWorker* w = tp2_launch_sync_p21_enabled_impl() ? tp2_worker_get(owner, /*create=*/true) : nullptr;
    if (w == nullptr) {  // legacy order: rank 0 first, rank 1 only if rank 0's launch succeeded; device 1 left current
        g_q4_tp2_ls_p21_serial.fetch_add(1u, std::memory_order_relaxed);
        Status s = d0.set_current();
        if (s.ok()) s = s0.launch_graph(g0);
        if (!s.ok()) return s;
        s = d1.set_current();
        if (s.ok()) s = s1.launch_graph(g1);
        return s;
    }
    Tp2LaunchJob j0{&d0, &s0, &g0};
    Tp2LaunchJob j1{&d1, &s1, &g1};
    Status       st0 = Status::Ok(), st1 = Status::Ok();
    w->run_pair(tp2_launch_job, &j0, tp2_launch_job, &j1, &st0, &st1);
    const Status sd = d1.set_current();  // legacy device-current contract (rank 1 current after a paired replay)
    if (!st0.ok()) return st0;
    if (!st1.ok()) return st1;
    if (sd.ok()) g_q4_tp2_ls_p21_launches.fetch_add(1u, std::memory_order_relaxed);
    return sd;
}

Status qwen4_tp2_launcher_prepare(const void* owner) {
    if (!tp2_launch_sync_p21_enabled_impl()) return Status::Ok();
    return tp2_worker_get(owner, /*create=*/true) != nullptr
               ? Status::Ok()
               : Status::Err(ErrorCode::BackendError, "qwen4_graph: [P21] TP=2 rank-1 launcher unavailable (serial launches)");
}

void qwen4_tp2_launcher_prewake(const void* owner) noexcept {
    if (!tp2_launch_sync_p21_enabled_impl()) return;
    if (Tp2RankWorker* w = tp2_worker_get(owner, /*create=*/false); w != nullptr) {
        w->prewake();
        g_q4_tp2_ls_p21_prewakes.fetch_add(1u, std::memory_order_relaxed);
    }
}

void qwen4_tp2_launcher_release(const void* owner) noexcept { tp2_worker_release(owner); }

bool qwen4_tp2_launcher_active_for_test(const void* owner) noexcept { return tp2_worker_get(owner, /*create=*/false) != nullptr; }

// ---- [P20-W4] test hooks (external linkage in magneto::qwen4; declared by the tests that use them) -------------------------------
// -1 = env / default, 0 = force off, any other value = force on. Host only; a captured HipGraph keeps the wire it was captured with.
void qwen4_p2p_set_dec_wbf16_p20_override_for_test(int v) {
    g_q4_dec_wbf16_p20_override.store(v < 0 ? -1 : (v != 0 ? 1 : 0), std::memory_order_relaxed);
}
// The [P14-W3] MAGNETO_Q4_P2P_DECODE_WIRE_BF16 knob (an override >= 0 has the precedence of an explicitly SET env value).
void qwen4_p2p_set_decode_wire_bf16_override_for_test(int v) {
    g_q4_dec_wire_bf16_override.store(v < 0 ? -1 : (v != 0 ? 1 : 0), std::memory_order_relaxed);
}
// Resolved wire of a TP=2 reduce phase (exactly the `wire_bf16` expression of phase_mixer_reduce / phase_moe_reduce).
bool qwen4_p2p_reduce_wire_bf16_for_test(bool recurrent, uint32_t num_tokens, uint32_t hidden) {
    return p2p_reduce_wire_bf16(recurrent, num_tokens, hidden);
}
// The `P2PAllReduceHcWriteArgs::recurrent` value the reduce phases pass for a step with `ex.recurrent == recurrent`.
bool qwen4_p2p_hc_write_recurrent_flag_for_test(bool recurrent) { return p2p_hc_write_recurrent_flag(recurrent); }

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
    if (const char* kv_env = std::getenv("MAGNETO_Q4_KV_FP8"); kv_env != nullptr && kv_env[0] == '1') {
        o.kv_fp8 = true;
    }
    if (const char* q8_env = std::getenv("MAGNETO_Q4_KV_Q8"); q8_env != nullptr && q8_env[0] == '1') {
        // Q8 KV wins over FP8 KV when both are requested (mutually exclusive KV layouts).
        if (o.kv_fp8) {
            std::fprintf(stderr, "qwen4: MAGNETO_Q4_KV_Q8=1 and MAGNETO_Q4_KV_FP8=1 both set; using Q8 KV\n");
        }
        o.kv_q8  = true;
        o.kv_fp8 = false;
    }
    if (const char* wht_env = std::getenv("MAGNETO_Q4_KV_WHT_Q4");
        (wht_env != nullptr && wht_env[0] == '1') || e.kv_dtype == KVDtype::WHT_KQ8B16_VQ4B32) {
        o.kv_wht_q4 = true;
        o.kv_q8     = false;
        o.kv_fp8    = false;
    } else if (e.kv_dtype == KVDtype::WHT_KQ8B16_VQ8B32) {
        std::fprintf(stderr, "qwen4: WHT-Q8 KV (--kv-dtype wht-q8) is not implemented for qwen4; using %s KV\n",
                     o.kv_q8 ? "q8" : (o.kv_fp8 ? "fp8" : "bf16"));
    }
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
    // [P21-W4] join this graph's TP=2 rank-1 launcher first (no job can be in flight: jobs are synchronous on the owner's
    // thread), before the poisoned early-out so a poisoned graph never leaks its thread.
    qwen4_tp2_launcher_release(this);
    stop_ple_pool();
    // A poisoned TP=2 graph may have an unmatched AllReduce spinning on one rank: never block on it.
    if (poisoned_) return;
    for (uint32_t r = 0; r < devices_.size(); ++r) {
        HipDevice* d = devices_[r];
        if (d == nullptr) continue;
        (void)d->set_current();
        if (r < pf_aux_q_.size() && pf_aux_q_[r].stream != nullptr) (void)pf_aux_q_[r].stream->synchronize();
        (void)d->compute_stream().synchronize();
    }
}

void Qwen4Graph::start_ple_pool() {
    if (ple_tables_.empty() || !ple_workers_.empty()) return;
    // [P16-W11] NOT clamped by ple_tables_.size(): a single PLE table (Qwen4-35B-A3B: ple_layer_ids = [2]) still
    // fills in parallel by row blocks. MAGNETO_Q4_PLE_W11=0 restores the legacy per-table clamp.
    const uint32_t nthreads = ple_w11_enabled()
                                  ? std::min<uint32_t>(q4_ple_threads(), uint32_t(kPleMaxPoolThreads))
                                  : std::min<uint32_t>(q4_ple_threads(), uint32_t(ple_tables_.size()));
    if (nthreads <= 1u) return;
    ple_stop_ = false;
    const uint32_t nw = nthreads - 1u;  // calling thread participates in work too
    ple_workers_.reserve(nw);
    for (uint32_t w = 0; w < nw; ++w) {
        ple_workers_.emplace_back([this]() {
            uint64_t seen_gen = 0u;
            for (;;) {
                PleTaskFn fn    = nullptr;
                void*     fctx  = nullptr;
                uint32_t  total = 0u;
                {
                    std::unique_lock<std::mutex> lk(ple_mu_);
                    ple_cv_work_.wait(lk, [&]() { return ple_stop_ || ple_gen_ != seen_gen; });
                    if (ple_stop_) return;
                    seen_gen = ple_gen_;
                    fn       = ple_fn_;
                    fctx     = ple_fn_ctx_;
                    total    = ple_total_tasks_;
                }
                for (;;) {
                    const uint32_t idx = ple_next_idx_.fetch_add(1u, std::memory_order_relaxed);
                    if (idx >= total) break;
                    fn(fctx, idx);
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

void Qwen4Graph::ple_parallel_tasks(uint32_t num_tasks, PleTaskFn fn, void* ctx) {
    if (num_tasks <= 1u || ple_workers_.empty()) {
        for (uint32_t t = 0u; t < num_tasks; ++t) fn(ctx, t);
        return;
    }
    {
        std::lock_guard<std::mutex> lk(ple_mu_);
        ple_fn_          = fn;
        ple_fn_ctx_      = ctx;
        ple_total_tasks_ = num_tasks;
        ple_next_idx_.store(0u, std::memory_order_relaxed);
        ple_active_ = uint32_t(ple_workers_.size());
        ++ple_gen_;
    }
    ple_cv_work_.notify_all();
    for (;;) {
        const uint32_t idx = ple_next_idx_.fetch_add(1u, std::memory_order_relaxed);
        if (idx >= num_tasks) break;
        fn(ctx, idx);
    }
    std::unique_lock<std::mutex> lk(ple_mu_);
    ple_cv_done_.wait(lk, [&]() { return ple_active_ == 0u; });
    ple_fn_     = nullptr;
    ple_fn_ctx_ = nullptr;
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

    // FITQ 2.0 (`fitq_manifest.json` + sharded safetensors) or FITQ v1.0 (`.fitq` file) or HF safetensors.
    Qwen4Fitq2Paths fitq2_paths;
    Qwen4FitqPaths  fitq_paths;
    const bool      is_fitq2 = resolve_qwen4_fitq2_paths(opts.model_dir, &fitq2_paths).ok();
    const bool      is_fitq  = !is_fitq2 && resolve_qwen4_fitq_paths(opts.model_dir, &fitq_paths).ok();
    if (is_fitq2) {
        if (Status s = Qwen4Config::load_fitq2(opts.model_dir, &g->cfg_); !s.ok()) return s;
        g->fitq2_dir_ = fitq2_paths.dir;
    } else if (is_fitq) {
        if (Status s = Qwen4Config::load_fitq(opts.model_dir, &g->cfg_); !s.ok()) return s;
        g->fitq_file_ = fitq_paths.fitq_file;
    } else {
        if (Status s = Qwen4Config::load_file(opts.model_dir + "/config.json", &g->cfg_); !s.ok()) return s;
    }
    if (g->cfg_.is_exl3 && g->opts_.max_tokens == 2048u && exl3_prefill_chunk_override() > 0u) {
        g->opts_.max_tokens = std::max<uint32_t>(kQ4MaxVerifyRows, exl3_prefill_chunk_override());
    }
    if ((g->cfg_.is_fitq || g->cfg_.is_fitq2) && g->opts_.tp == 2u && g->opts_.max_tokens == 2048u &&
        fitq_prefill_chunk_override() > 0u) {
        g->opts_.max_tokens = std::max<uint32_t>(kQ4MaxVerifyRows, fitq_prefill_chunk_override());
    }
    const Qwen4Config& c = g->cfg_;
    if (Status s = c.validate_tp(g->opts_.tp); !s.ok()) return s;
    if (Status s = check_kernel_geometry(c, g->opts_.tp); !s.ok()) return s;

    // ---- geometry ----
    const uint32_t tp = g->opts_.tp;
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
    const uint32_t S = g->opts_.max_seqs_per_step, MT = g->opts_.max_tokens;
    g->blob_cu_   = 0u;
    g->blob_in_   = align_ints(S + 1u);
    g->blob_out_  = g->blob_in_ + align_ints(S);
    g->blob_pos_  = g->blob_out_ + align_ints(MT);
    g->blob_slot_ = g->blob_pos_ + align_ints(MT);
    // [P25] tree descriptor (kQ4TreeDescInts I32) BEFORE the token ids: every step's ONE H2D ([0, blob_tok_ + T)) ships it.
    g->blob_tree_ = g->blob_slot_ + align_ints(MT);
    g->blob_tok_  = g->blob_tree_ + align_ints(kQ4TreeDescInts);  // token ids (gathered on device: no per-token copies)
    g->blob_ints_ = g->blob_tok_ + align_ints(MT);
    // Exact NVFP4 lm_head HeadScreen: only for shards the pipeline was validated on (V_local >= 4096, H % 64 == 0).
    // (never on FITQ: the lm_head is `plain8`, there is no BF16 shard to build an NVFP4 screen from)
    // (never on EXL3 either: the lm_head is a trellis matrix, `views_.lm_head` stays empty)
    g->hs_on_ = !c.is_fitq && !c.is_fitq2 && !c.is_exl3 && !g->opts_.no_head_screen && g->vocab_local_ >= 4096u && (g->H_ % 64u) == 0u;
    g->embed_host_ = g->opts_.embed_host || qwen4_embed_host_enabled();

    if (Status s = g->init_devices(devices); !s.ok()) return s;
    if (Status s = g->init_weights(); !s.ok()) return s;
    if (Status s = g->init_p2p(); !s.ok()) return s;
    if (Status s = g->init_workspaces(); !s.ok()) return s;
    if (Status s = g->init_pf_aux_queues(); !s.ok()) return s;
    g->init_fitq_p31_blaslt();
    g->init_fitq2_pf_blaslt();
    if (Status s = g->init_state_pool(); !s.ok()) return s;  // last: KV auto-sizing sees the final free VRAM

    // ---- host scratch: every hot-path container is sized / reserved here ----
    g->segs_.reserve(S);
    g->tok_seq_.assign(MT, 0u);
    g->tok_off_.assign(MT, 0u);
    g->sub_logit_rows_.reserve(MT);
    g->sub_row_ids_.reserve(MT);
    g->result_rows_.reserve(g->opts_.logits_rows);
    g->seq_ctx_.reserve(g->opts_.max_slots);
    g->seq_vrec_.reserve(g->opts_.max_slots);
    g->embed_ids_.assign(MT, 0);
    for (uint32_t r = 0; r < tp; ++r) g->host_logits_[r].assign(uint64_t(g->opts_.logits_rows) * g->vocab_local_, 0.0f);
    for (uint32_t r = 0; r < tp; ++r) {
        g->am_ids_h_[r].assign(g->opts_.logits_rows, 0);
        g->am_vals_h_[r].assign(g->opts_.logits_rows, 0.0f);
    }
    g->row_scratch_.assign(g->vocab_, 0.0f);
    g->idx_scratch_.assign(g->vocab_, 0);
    g->graphs_.reserve(64);
    g->graph_seen_.reserve(64);
    // [P21-W4] TP=2 + HipGraphs: start the rank-1 launcher now (never on the hot path). Best effort: without it every paired
    // replay keeps the legacy serial order (`qwen4_tp2_launch_graph_pair` falls back), so a failure here is not fatal.
    if (tp == 2u && g->opts_.use_hip_graphs) {
        if (Status s = qwen4_tp2_launcher_prepare(g.get()); !s.ok()) std::fprintf(stderr, "%s\n", s.message.c_str());
    }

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
    if (cfg_.is_fitq2) return init_weights_fitq2();
    if (cfg_.is_fitq) return init_weights_fitq();
    if (cfg_.is_exl3) return init_weights_exl3();
    if (Status s = SafetensorsIndex::load_directory_index(opts_.model_dir, &index); !s.ok()) return s;
    Qwen4LoadPlan plan;
    if (Status s = build_qwen4_load_plan(cfg_, index, tp, &plan); !s.ok()) return s;
    has_mtp_ = cfg_.mtp_num_hidden_layers > 0u;
    if (embed_host_) {
        const std::string            ename = kLm + "embed_tokens.weight";
        const SafetensorsTensorInfo* einfo = index.find(ename);
        if (einfo == nullptr) return Status::Err(ErrorCode::FormatError, "qwen4_graph: missing " + ename);
        host_embed_.kind        = Qwen4HostEmbedTable::Kind::Bf16;
        host_embed_.vocab_size  = vocab_;
        host_embed_.hidden_size = H_;
        host_embed_.bf16.resize(uint64_t(vocab_) * H_);
        if (Status s = index.pread_tensor(*einfo, host_embed_.bf16.data(), uint64_t(vocab_) * H_ * 2u, 0u); !s.ok()) return s;
        plan.entries.erase(std::remove_if(plan.entries.begin(), plan.entries.end(),
                                          [&](const Qwen4PlanEntry& e) { return e.name == ename; }),
                           plan.entries.end());
        std::fprintf(stderr,
                     "[qwen4_graph] MAGNETO_Q4_EMBED_HOST=1: embed_tokens in host RAM (%.1f MiB, saved %.1f MiB/card VRAM)\n",
                     double(host_embed_.host_bytes()) / (1024.0 * 1024.0),
                     double(host_embed_.host_bytes()) / (1024.0 * 1024.0));
    }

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
        if (Status s = build_fitq_gdn_qkvz(r); !s.ok()) return s;
    }
    return Status::Ok();
}

// EXL3: stream every rank's trellis / exact tensors to VRAM (`pread` -> pinned staging -> H2D, like the safetensors
// loader), share the host PLE tables, resolve the views. Loader API (qwen4/weights_exl3.hpp):
// open_qwen4_exl3_shards -> build_qwen4_exl3_plan -> load_qwen4_exl3_weights; `Qwen4Exl3DeviceWeights::linear(base)`
// (trellis, keyed WITHOUT `.weight`), `exact(name)` (BF16 / F32 tensors), `moe_layer(...)` / `moe[prefix]`.
Status Qwen4Graph::init_weights_exl3() {
    const uint32_t tp = opts_.tp;
    Qwen4Exl3ShardIndex index;
    if (Status s = open_qwen4_exl3_shards(opts_.model_dir, &index); !s.ok()) return s;
    Qwen4Exl3LoadPlan plan;
    if (Status s = build_qwen4_exl3_plan(cfg_, index, tp, &plan); !s.ok()) return s;
    // [12-8] Keep the native I8 + F16 group-32 scales of the int8_w32 mHC mix weights on every rank (Class X then
    // runs on the checkpoint's own bytes). MAGNETO_Q4_HC_INT8_DIRECT=0: BF16 dequantization only, as before.
    plan.keep_hc_int8 = hc_int8_direct_enabled();
    if (embed_host_) {
        const std::string ename = kLm + "embed_tokens.weight";
        auto              it    = std::find_if(plan.plains.begin(), plan.plains.end(),
                                               [&](const Qwen4Exl3PlainEntry& e) { return e.key == ename; });
        if (it == plan.plains.end()) return Status::Err(ErrorCode::FormatError, "qwen4_graph: missing EXL3 " + ename);
        const Qwen4Exl3PlainEntry pe = *it;
        plan.plains.erase(it);
        host_embed_.kind        = Qwen4HostEmbedTable::Kind::Bf16;
        host_embed_.vocab_size  = vocab_;
        host_embed_.hidden_size = H_;
        const uint64_t nel      = uint64_t(vocab_) * H_;
        host_embed_.bf16.resize(nel);
        Qwen4Exl3ShardIndex::Ref er{};
        if (!index.find(pe.ref.name, &er)) return Status::Err(ErrorCode::FormatError, "qwen4_graph: EXL3 embed vanished");
        const SafetensorsIndex& sidx = index.shard(er.shard);
        if (pe.int8_w32) {
            Qwen4Exl3ShardIndex::Ref sr{};
            if (!index.find(pe.scales.name, &sr)) {
                return Status::Err(ErrorCode::FormatError, "qwen4_graph: EXL3 embed scales vanished");
            }
            const uint64_t        groups = nel / kExl3Int8GroupSize;
            std::vector<int8_t>   qbuf(nel);
            std::vector<uint16_t> sbuf(groups);
            if (Status s = sidx.pread_tensor(*er.info, qbuf.data(), nel, 0u); !s.ok()) return s;
            if (Status s = index.shard(sr.shard).pread_tensor(*sr.info, sbuf.data(), groups * 2u, 0u); !s.ok()) return s;
            exl3_int8_w32_dequant_bf16(qbuf.data(), sbuf.data(), groups, host_embed_.bf16.data());
        } else if (er.info->dtype == SafetensorsDType::BF16) {
            if (Status s = sidx.pread_tensor(*er.info, host_embed_.bf16.data(), nel * 2u, 0u); !s.ok()) return s;
        } else if (er.info->dtype == SafetensorsDType::F16) {
            std::vector<uint16_t> f16(nel);
            if (Status s = sidx.pread_tensor(*er.info, f16.data(), nel * 2u, 0u); !s.ok()) return s;
            for (uint64_t i = 0u; i < nel; ++i) host_embed_.bf16[i] = exl3_f16_to_bf16_rne(f16[i]);
        } else if (er.info->dtype == SafetensorsDType::F32) {
            std::vector<float> f32(nel);
            if (Status s = sidx.pread_tensor(*er.info, f32.data(), nel * 4u, 0u); !s.ok()) return s;
            for (uint64_t i = 0u; i < nel; ++i) host_embed_.bf16[i] = detail::q4_eh_f32_to_bf16_rne(f32[i]);
        } else {
            return Status::Err(ErrorCode::FormatError, "qwen4_graph: unsupported EXL3 embed_tokens dtype");
        }
        std::fprintf(stderr,
                     "[qwen4_graph] MAGNETO_Q4_EMBED_HOST=1: EXL3 embed_tokens in host RAM (%.1f MiB, saved %.1f MiB/card VRAM)\n",
                     double(host_embed_.host_bytes()) / (1024.0 * 1024.0),
                     double(host_embed_.host_bytes()) / (1024.0 * 1024.0));
    }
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
        if (Status s = load_qwen4_exl3_weights(cfg_, index, plan, targets, &exl3_, &stats); !s.ok()) return s;
        for (uint32_t r = 0; r < tp; ++r) {
            if (Status s = devices_[r]->set_current(); !s.ok()) return s;
            if (Status s = stream(r).synchronize(); !s.ok()) return s;  // staging is released below
            weight_bytes_[r] = r < stats.rank_vram_bytes.size() ? stats.rank_vram_bytes[r] : 0u;
        }
    }
    if (exl3_.size() != tp) return bad("EXL3 loader returned the wrong number of ranks");

    // MTP head: the EXL3 checkpoint carries `mtp.*` (BF16 norms + trellis fc / layer projections); drop it when absent.
    has_mtp_ = cfg_.mtp_num_hidden_layers > 0u && exl3_[0].exact("mtp.pre_fc_norm_embedding.weight").valid();
    if (!has_mtp_) cfg_.mtp_num_hidden_layers = 0u;  // state pool / spec must not size for a missing head

    // Host-resident PLE n-gram tables (the only model data in host RAM): FP8 rows (GPU converts) or int8row (host BF16).
    for (uint32_t layer : cfg_.ple_layer_ids) {
        std::shared_ptr<const PleHostTables> t;
        if (Status s = PleHostTables::get_or_load_exl3(opts_.model_dir, cfg_, layer, &t); !s.ok()) return s;
        if (t->num_heads() > kMaxPleHeads) return unsupported("more than 64 PLE heads");
        const bool     int8 = t->storage() != PleStorage::Fp8E4M3;
        const uint64_t bpt  = t->bytes_per_token();
        if (bpt != uint64_t(cfg_.ple_embed_dim) * (int8 ? 2u : 1u)) return bad("EXL3 PLE bytes_per_token mismatch");
        if (ple_bpt_ != 0u && (bpt != ple_bpt_ || int8 != ple_int8_)) return bad("PLE tables disagree on bytes_per_token");
        ple_int8_ = int8;
        ple_bpt_  = uint32_t(bpt);
        ple_tables_.push_back(std::move(t));
    }

    converted_.resize(tp);
    views_.resize(tp);
    for (uint32_t r = 0; r < tp; ++r) {
        if (Status s = resolve_views(r); !s.ok()) return s;
        if (Status s = build_fitq_gdn_qkvz(r); !s.ok()) return s;
    }
    scan_exl3_dims();
    bool ehs = exl3_hs_enabled() && !opts_.no_fitq_head_screen && vocab_local_ >= 4096u &&
               (H_ % 128u) == 0u && (vocab_local_ % 128u) == 0u && H_ <= kernels::kExl3HsMaxK;
    for (uint32_t r = 0; r < tp && ehs; ++r) {
        const auto& lm = views_[r].e_lm_head;
        if (lm.exact || !lm.valid() || lm.K != H_ || lm.N != vocab_local_) ehs = false;
    }
    exl3_hs_on_ = ehs;
    return Status::Ok();
}

// `exacts` are always BF16 on device: the EXL3 loader converts every F16 / F32 small tensor to BF16 during staging.
Status Qwen4Graph::exl3_bf16_view(uint32_t r, const std::string& name, uint64_t min_elems, DeviceView* out) {
    const DeviceView v = exl3_[r].exact(name);
    if (!v.valid()) return Status::Err(ErrorCode::FormatError, "qwen4_graph: missing EXL3 tensor " + name);
    if (v.size / 2u < min_elems) return Status::Err(ErrorCode::FormatError, "qwen4_graph: weight too small: " + name);
    *out = v;
    return Status::Ok();
}

Status Qwen4Graph::exl3_lin(uint32_t r, const std::string& name, uint64_t rows, uint64_t cols, Qwen4Exl3Linear* out) {
    *out = Qwen4Exl3Linear{};
    // Loader keys trellis linears by module base (no `.weight`); unquantized tensors live in `exact()` by full name.
    const std::string base = name.size() > 7u && name.compare(name.size() - 7u, 7u, ".weight") == 0
                                 ? name.substr(0, name.size() - 7u)
                                 : name;
    const Qwen4Exl3Linear* l = exl3_[r].linear(base);
    if (l == nullptr) {  // unquantized BF16 / F32 tensor: executed through linear_bf16
        out->exact = true;
        out->N     = uint32_t(rows);
        out->K     = uint32_t(cols);
        return bf16_view(r, name, rows * cols, &out->exact_bf16);
    }
    if (l->exact ? !l->exact_bf16.valid() : !l->trellis.valid()) {
        return Status::Err(ErrorCode::FormatError, "qwen4_graph: empty EXL3 linear " + name);
    }
    if (l->N != rows || l->K != cols) {
        return Status::Err(ErrorCode::FormatError, "qwen4_graph: EXL3 linear " + name + " local shape [N=" +
                           std::to_string(l->N) + ",K=" + std::to_string(l->K) + "] expected [" +
                           std::to_string(rows) + "," + std::to_string(cols) + "]");
    }
    if (!l->exact && (l->N % 128u != 0u || l->K % 128u != 0u)) {
        return Status::Err(ErrorCode::FormatError, "qwen4_graph: EXL3 linear " + name + " needs N, K % 128 == 0");
    }
    *out = *l;
    return Status::Ok();
}

// One-time BF16 dequantization of a trellis matrix (MTP fc weights: `qwen4_mtp` drives them through linear_bf16).
Status Qwen4Graph::exl3_dequant_bf16(uint32_t r, const Qwen4Exl3Linear& w, DeviceView* out) {
    if (w.exact) {
        *out = w.exact_bf16;
        return Status::Ok();
    }
    HipDevice& dev = *devices_[r];
    if (Status s = dev.set_current(); !s.ok()) return s;
    const uint64_t K = w.K, N = w.N, n = N * K;
    DeviceBuffer   tmp, buf;
    if (Status s = dev.alloc_device(n * 2u, &tmp); !s.ok()) return s;
    if (Status s = dev.alloc_device(n * 2u, &buf); !s.ok()) return s;
    void*                         st = stream(r).native_handle();
    const kernels::Exl3LinearView v  = exl3_view(w);
    // reconstruct_had_f16 emits W_eff row-major [K, N]; linear_bf16 wants [N, K]: transpose + F16 -> BF16 on the host
    // (init only, H * H elements).
    kernels::launch_exl3_reconstruct_had_f16(st, v, tmp.view().dev_ptr, 0u, w.N);
    if (Status s = stream(r).synchronize(); !s.ok()) return s;
    std::vector<uint16_t> f(n), b(n);
    if (Status s = dev.compute_stream().download_sync(tmp.view(), f.data(), n * 2u); !s.ok()) return s;
    for (uint64_t k = 0; k < K; ++k) {
        for (uint64_t c = 0; c < N; ++c) b[c * K + k] = exl3_f16_to_bf16_rne(f[k * N + c]);
    }
    if (Status s = dev.compute_stream().upload_sync(b.data(), buf.view(), n * 2u); !s.ok()) return s;
    converted_[r].push_back(std::move(buf));
    *out = converted_[r].back().view();
    return Status::Ok();
}

void Qwen4Graph::scan_exl3_dims() {
    exl3_max_k_    = H_;
    exl3_max_n_    = 128u;
    exl3_max_wf16_ = 0u;
    auto acc = [&](const Qwen4Exl3Linear& w, bool head) {
        if (w.exact || !w.trellis.valid()) return;
        exl3_max_k_ = std::max(exl3_max_k_, w.K);
        if (!head) exl3_max_n_ = std::max(exl3_max_n_, w.N);
        exl3_max_wf16_ = std::max<uint64_t>(exl3_max_wf16_, uint64_t(w.K) * std::min(w.N, kExl3MaxChunkN));
    };
    const Qwen4RankViews& V = views_[0];
    acc(V.e_lm_head, true);
    auto layer = [&](const Qwen4LayerViews& L) {
        for (const Qwen4Exl3Linear* w : {&L.e_gdn_qkv, &L.e_gdn_z, &L.e_gdn_a, &L.e_gdn_b, &L.e_gdn_out, &L.e_q, &L.e_k,
                                         &L.e_v, &L.e_o, &L.e_idx_qk, &L.e_shared_gate, &L.e_shared_up,
                                         &L.e_shared_down}) {
            acc(*w, false);
        }
    };
    for (const Qwen4LayerViews& L : V.layers) layer(L);
    for (const Qwen4LayerViews& L : V.mtp_layers) layer(L);
}

// FITQ v1.0: stream every rank's `.fitq` slice to VRAM, share the host PLE tables, resolve the views.
Status Qwen4Graph::init_weights_fitq() {
    const uint32_t tp = opts_.tp;
    Qwen4FitqLoadPlan plan;
    std::unique_ptr<FitqFile> opened_file;
    {
        FitqOpenOptions oo{};
        oo.verify_payload_sha256 = false;  // same policy as PleHostTables::get_or_load_fitq (no multi-GiB hash at startup)
        oo.verify_source_files   = false;
        try {
            opened_file = std::make_unique<FitqFile>(FitqFile::open(fitq_file_, oo));
            if (Status s = build_qwen4_fitq_plan(cfg_, *opened_file, tp, &plan); !s.ok()) return s;
            if (embed_host_) {
                const std::string       ename = kLm + "embed_tokens.weight";
                const FitqTensorRecord* rec   = opened_file->find_tensor(ename);
                if (rec == nullptr) return Status::Err(ErrorCode::FormatError, "qwen4_graph: missing FITQ " + ename);
                host_embed_.kind        = Qwen4HostEmbedTable::Kind::FitqInt8Row;
                host_embed_.vocab_size  = vocab_;
                host_embed_.hidden_size = H_;
                host_embed_.u8.resize(uint64_t(vocab_) * H_);
                host_embed_.scale_f16.resize(vocab_);
                opened_file->read_part(*rec, "u8", host_embed_.u8.data());
                opened_file->read_part(*rec, "scale", host_embed_.scale_f16.data());
                plan.entries.erase(std::remove_if(plan.entries.begin(), plan.entries.end(),
                                                  [&](const Qwen4FitqPlanEntry& e) { return e.name == ename; }),
                                   plan.entries.end());
                std::fprintf(stderr,
                             "[qwen4_graph] MAGNETO_Q4_EMBED_HOST=1: FITQ embed_tokens in host RAM (%.1f MiB, saved %.1f MiB/card VRAM)\n",
                             double(host_embed_.host_bytes()) / (1024.0 * 1024.0),
                             double(host_embed_.host_bytes()) / (1024.0 * 1024.0));
            }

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
            if (Status s = load_qwen4_fitq_weights(cfg_, *opened_file, plan, targets, &fitq_, &stats); !s.ok()) return s;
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
        if ((t->storage() != PleStorage::Int8Row && t->storage() != PleStorage::PackedRow) ||
            bpt != uint64_t(cfg_.ple_embed_dim) * 2u) {
            return bad("FITQ PLE bytes_per_token != 2 * ple_embed_dim");
        }
        if (ple_bpt_ != 0u && bpt != ple_bpt_) return bad("PLE tables disagree on bytes_per_token");
        ple_bpt_ = uint32_t(bpt);
        ple_int8_ = true;
        ple_tables_.push_back(std::move(t));
    }

    // Largest K any dense launch quantizes (scratch is sized once for every rank).
    fitq_max_k_ = H_;
    for (const Qwen4FitqDeviceWeights& fw : fitq_) {
        for (const auto& kv : fw.linears) fitq_max_k_ = std::max(fitq_max_k_, kv.second.cols);
    }

    struct FitqFileScope {
        ~FitqFileScope() { tl_hc_fuse.fitq_file_view = nullptr; }
    } fitq_file_scope;
    tl_hc_fuse.fitq_file_view = opened_file.get();
    converted_.resize(tp);
    views_.resize(tp);
    for (uint32_t r = 0; r < tp; ++r) {
        if (Status s = resolve_views(r); !s.ok()) return s;
        if (Status s = build_fitq_gdn_qkvz(r); !s.ok()) return s;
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

// [P31W3] Optional startup-only signed INT8 cache (`w_s8 = w_u8 ^ 0x80`) + 128 MiB workspace for
// `MAGNETO_FITQ_P8_BLASLT_PF_P31` (`HIPBLAS_COMPUTE_32I`). Skips any rank without >= 4 GiB post-alloc headroom
// (zero OOM risk on 1x; always fits on TP=2). Zero runtime allocations in `linear_fitq`.
void Qwen4Graph::init_fitq_p31_blaslt() {
    if (!cfg_.is_fitq || !kernels::fitq_p31_dense_blaslt_pf_enabled()) return;
    constexpr uint64_t kSafetyBytes = 4ULL << 30;
    const uint64_t     ws_bytes     = kernels::kFitqP31BlasltWsBytesDefault;
    for (uint32_t r = 0; r < opts_.tp; ++r) {
        if (!devices_[r]->set_current().ok()) continue;
        std::vector<const Qwen4FitqLinear*> mats;
        uint64_t                            need_bytes = ws_bytes;
        auto consider = [&](const Qwen4FitqLinear& lw) {
            if (!lw.valid()) return;
            kernels::FitqDenseParams q{};
            q.M       = kernels::kFitqP31BlasltMinM;
            q.N       = lw.rows;
            q.K       = lw.cols;
            q.rot_out = lw.rot_out;
            q.kind    = lw.kind;
            if (!kernels::fitq_p31_dense_blaslt_pf_eligible(q)) return;
            for (const Qwen4FitqLinear* prev : mats) {
                if (prev->payload.dev_ptr == lw.payload.dev_ptr) return;
            }
            mats.push_back(&lw);
            need_bytes += uint64_t(lw.rows) * lw.cols;
        };
        for (const Qwen4LayerViews& L : views_[r].layers) {
            for (const Qwen4FitqLinear* lw : {&L.f_gdn_qkv, &L.f_gdn_z, &L.f_gdn_qkvz, &L.f_gdn_a, &L.f_gdn_b,
                                              &L.f_gdn_out, &L.f_q, &L.f_k, &L.f_v, &L.f_o, &L.f_idx_qk,
                                              &L.f_shared_gate, &L.f_shared_up, &L.f_shared_down}) {
                consider(*lw);
            }
        }
        if (mats.empty()) continue;
        HipMemInfo mi{};
        if (!devices_[r]->mem_info(&mi).ok() || mi.free_bytes < need_bytes + kSafetyBytes) {
            std::fprintf(stderr,
                         "[qwen4_graph] fitq_p31_blaslt rank=%u skipped (free=%.1f MiB need=%.1f MiB + 4096 MiB)\n",
                         r, double(mi.free_bytes) / (1024.0 * 1024.0), double(need_bytes) / (1024.0 * 1024.0));
            continue;
        }
        RankWs& ws = ws_[r];
        if (!devices_[r]->alloc_device(ws_bytes, &ws.fitq_p31_ws).ok()) {
            ws.fitq_p31_ws.reset();
            continue;
        }
        void* st = stream(r).native_handle();
        bool  ok = true;
        std::vector<std::pair<uint32_t, uint32_t>> shapes;
        for (const Qwen4FitqLinear* lw : mats) {
            const uint64_t bytes = uint64_t(lw->rows) * lw->cols;
            DeviceBuffer   buf;
            if (!devices_[r]->alloc_device(bytes, &buf).ok()) {
                ok = false;
                break;
            }
            kernels::launch_fitq_p31_dense_p8_to_s8(st, lw->payload.dev_ptr, buf.dev_ptr(), bytes);
            ws.fitq_p31_w_s8.emplace(lw->payload.dev_ptr, std::move(buf));
            const std::pair<uint32_t, uint32_t> sh{lw->rows, lw->cols};
            if (std::find(shapes.begin(), shapes.end(), sh) == shapes.end()) shapes.push_back(sh);
        }
        if (!ok || !stream(r).synchronize().ok()) {
            ws.fitq_p31_w_s8.clear();
            ws.fitq_p31_ws.reset();
            std::fprintf(stderr, "[qwen4_graph] fitq_p31_blaslt rank=%u alloc/convert failed; falling back\n", r);
            continue;
        }
        for (const auto& sh : shapes) {
            for (const uint32_t mp : {256u, 512u, 1024u, 2048u}) {
                (void)kernels::fitq_p31_dense_blaslt_prepare(st, mp, sh.first, sh.second, ws.fitq_p31_ws.size());
            }
        }
        (void)stream(r).synchronize();
        std::fprintf(stderr, "[qwen4_graph] fitq_p31_blaslt rank=%u mats=%zu bytes=%.1f MiB shapes=%zu algos=%llu\n",
                     r, ws.fitq_p31_w_s8.size(), double(need_bytes) / (1024.0 * 1024.0), shapes.size(),
                     static_cast<unsigned long long>(kernels::fitq_p31_dense_blaslt_cached_algos()));
    }
}

// Optional FITQ 2.0 startup-only GPU dequantization of dense + shared weights to un-rotated FP8 E4M3FN
// (`383 TFLOPS` hipBLASLt for `K > 512`) or BF16 (`191 TFLOPS` for `K <= 512` or `MAGNETO_FITQ2_PF_BLASLT_FP8=0`)
// so compute-bound prefill (`M >= 128`) skips `rotate_quant` and `R_out^{-1}` epilogue completely, while decode
// (`M <= 16`) keeps the compressed FITQ 2.0 weights for minimal HBM bandwidth.
// Skips any rank without >= 4 GiB post-alloc headroom (zero OOM risk on 1x; always fits on TP=2).
void Qwen4Graph::init_fitq2_pf_blaslt() {
    static const bool enabled = []() {
        const char* v = std::getenv("MAGNETO_FITQ2_PF_BLASLT_BF16");
        return !(v != nullptr && v[0] == '0' && v[1] == '\0');
    }();
    static const bool use_fp8 = []() {
        const char* v = std::getenv("MAGNETO_FITQ2_PF_BLASLT_FP8");
        return !(v != nullptr && v[0] == '0' && v[1] == '\0');
    }();
    if (!cfg_.is_fitq2 || !enabled) return;
    constexpr uint64_t kSafetyBytes = 4ULL << 30;
    for (uint32_t r = 0; r < opts_.tp; ++r) {
        if (!devices_[r]->set_current().ok()) continue;
        std::vector<const Qwen4Fitq2Linear*> mats;
        uint64_t                             need_bytes = 0u;
        uint64_t                             max_elems  = 0u;
        auto want_fp8_mat = [&](const Qwen4Fitq2Linear& lw) noexcept -> bool {
            return use_fp8 && lw.cols > 512u && (lw.rows & 3u) == 0u;
        };
        auto consider = [&](const Qwen4Fitq2Linear& lw) {
            if (!lw.valid()) return;
            if (lw.kind != FitqStorageKind::Plain8 && lw.kind != FitqStorageKind::Packed) return;
            if ((lw.rows & 15u) != 0u || (lw.cols & 15u) != 0u || lw.rows > 16384u) return;
            if (lw.rot_in > 128u || lw.rot_out > 128u) return;
            for (const Qwen4Fitq2Linear* prev : mats) {
                if (prev->payload.dev_ptr == lw.payload.dev_ptr) return;
            }
            mats.push_back(&lw);
            const uint64_t elems = uint64_t(lw.rows) * lw.cols;
            need_bytes += want_fp8_mat(lw) ? (elems + uint64_t(lw.rows) * 4u) : (elems * 2u);
            if (elems > max_elems) max_elems = elems;
        };
        for (const Qwen4LayerViews& L : views_[r].layers) {
            for (const Qwen4Fitq2Linear* lw : {&L.f2_gdn_qkv, &L.f2_gdn_z, &L.f2_gdn_a, &L.f2_gdn_b,
                                               &L.f2_gdn_out, &L.f2_q, &L.f2_k, &L.f2_v, &L.f2_o, &L.f2_idx_qk,
                                               &L.f2_ple_key, &L.f2_ple_value,
                                               &L.f2_shared_gate, &L.f2_shared_up, &L.f2_shared_down}) {
                consider(*lw);
            }
        }
        if (mats.empty() || max_elems == 0u) continue;
        const uint64_t tmp_bytes = max_elems * 4u;
        HipMemInfo     mi{};
        if (!devices_[r]->mem_info(&mi).ok() || mi.free_bytes < need_bytes + tmp_bytes + kSafetyBytes) {
            std::fprintf(stderr,
                         "[qwen4_graph] fitq2_pf_blaslt rank=%u skipped (free=%.1f MiB need=%.1f MiB + 4096 MiB)\n",
                         r, double(mi.free_bytes) / (1024.0 * 1024.0),
                         double(need_bytes + tmp_bytes) / (1024.0 * 1024.0));
            continue;
        }
        DeviceBuffer tmp_f32;
        if (!devices_[r]->alloc_device(tmp_bytes, &tmp_f32).ok()) continue;
        RankWs& ws = ws_[r];
        if (use_fp8) {
            if (!devices_[r]->alloc_device(sizeof(float), &ws.fitq2_pf_one_f32).ok()) continue;
            const float one = 1.0f;
            if (!stream(r).upload_sync(&one, ws.fitq2_pf_one_f32.view(), sizeof(float)).ok()) {
                ws.fitq2_pf_one_f32.reset();
                continue;
            }
        }
        void* st = stream(r).native_handle();
        bool  ok = true;
        for (const Qwen4Fitq2Linear* lw : mats) {
            const void* sin_p = (lw->rot_in > 1u) ? lw->sign_in.dev_ptr : nullptr;
            const void* os_p  = (lw->rot_out > 1u) ? lw->out_signs.dev_ptr : nullptr;
            if (want_fp8_mat(*lw)) {
                RankWs::Fitq2PfFp8Weight fw{};
                if (!devices_[r]->alloc_device(uint64_t(lw->rows) * lw->cols, &fw.w_fp8).ok() ||
                    !devices_[r]->alloc_device(uint64_t(lw->rows) * sizeof(float), &fw.w_scale).ok()) {
                    ok = false;
                    break;
                }
                if (!kernels::launch_fitq2_dequant_orig_fp8(
                        st, lw->payload.dev_ptr, lw->s_row.dev_ptr, sin_p, os_p, tmp_f32.dev_ptr(),
                        fw.w_fp8.dev_ptr(), fw.w_scale.dev_ptr(), lw->rows, lw->cols, lw->rot_in, lw->rot_out,
                        lw->unit, lw->kind, lw->code)) {
                    ok = false;
                    break;
                }
                ws.fitq2_pf_w_fp8.emplace(lw->payload.dev_ptr, std::move(fw));
            } else {
                const uint64_t bytes = uint64_t(lw->rows) * lw->cols * 2u;
                DeviceBuffer   buf;
                if (!devices_[r]->alloc_device(bytes, &buf).ok()) {
                    ok = false;
                    break;
                }
                if (!kernels::launch_fitq2_dequant_orig_bf16(
                        st, lw->payload.dev_ptr, lw->s_row.dev_ptr, sin_p, os_p, tmp_f32.dev_ptr(), buf.dev_ptr(),
                        lw->rows, lw->cols, lw->rot_in, lw->rot_out, lw->unit, lw->kind, lw->code)) {
                    ok = false;
                    break;
                }
                ws.fitq2_pf_w_bf16.emplace(lw->payload.dev_ptr, std::move(buf));
            }
        }
        if (!ok || !stream(r).synchronize().ok()) {
            ws.fitq2_pf_w_bf16.clear();
            ws.fitq2_pf_w_fp8.clear();
            ws.fitq2_pf_one_f32.reset();
            std::fprintf(stderr, "[qwen4_graph] fitq2_pf_blaslt rank=%u alloc/dequant failed; falling back\n", r);
            continue;
        }
        std::fprintf(stderr,
                     "[qwen4_graph] fitq2_pf_blaslt rank=%u fp8=%zu bf16=%zu bytes=%.1f MiB ready\n",
                     r, ws.fitq2_pf_w_fp8.size(), ws.fitq2_pf_w_bf16.size(),
                     double(need_bytes) / (1024.0 * 1024.0));
    }
}

// FITQ `exact` tensor as a BF16 view (BF16 used in place; F32 converted once, like `bf16_view`).
// Replicated quantized matrices (Launch80 v1.0.3 hyper-connection mixers / MTP fc) are decoded once at init to BF16.
Status Qwen4Graph::fitq_bf16_view(uint32_t r, const std::string& name, uint64_t min_elems, DeviceView* out) {
    const Qwen4FitqDeviceWeights& fw = fitq_[r];
    const FitqExactTensor*        t  = fw.exact(name);
    if (t == nullptr) {
        if (const FitqLinearWeight* lw = fw.linear(name); lw != nullptr) {
            if (tl_hc_fuse.fitq_file_view != nullptr &&
                (lw->kind == FitqStorageKind::Plain8 || lw->kind == FitqStorageKind::Packed)) {
                const FitqTensorRecord* rec = tl_hc_fuse.fitq_file_view->find_tensor(name);
                if (rec != nullptr && rec->shape.size() == 2u && rec->shape[0] == lw->rows &&
                    rec->shape[1] == lw->cols && uint64_t(lw->rows) * lw->cols >= min_elems) {
                    const std::vector<float> f = (lw->kind == FitqStorageKind::Plain8)
                                                     ? tl_hc_fuse.fitq_file_view->decode_plain8_original_f32(name)
                                                     : tl_hc_fuse.fitq_file_view->decode_packed_original_f32(name);
                    if (f.size() == uint64_t(lw->rows) * lw->cols) {
                        std::vector<uint16_t> b(f.size());
                        for (size_t i = 0; i < f.size(); ++i) b[i] = f32_to_bf16(f[i]);
                        HipDevice& dev = *devices_[r];
                        if (Status s = dev.set_current(); !s.ok()) return s;
                        DeviceBuffer buf;
                        if (Status s = dev.alloc_device(b.size() * 2u, &buf); !s.ok()) return s;
                        if (Status s = dev.compute_stream().upload_sync(b.data(), buf.view(), b.size() * 2u); !s.ok()) {
                            return s;
                        }
                        converted_[r].push_back(std::move(buf));
                        *out = converted_[r].back().view();
                        return Status::Ok();
                    }
                }
            }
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

// FITQ 2.0: open `fitq_manifest.json` + sharded safetensors, stream per-rank slices to VRAM, load host PLE tables
// (with per-shard `POSIX_FADV_DONTNEED`), and resolve device views.
Status Qwen4Graph::init_weights_fitq2() {
    const uint32_t tp = opts_.tp;
    Fitq2Checkpoint ckpt;
    {
        Fitq2OpenOptions oo{};
        oo.verify_signature      = true;
        oo.verify_weights_sha256 = true;
        oo.verify_tensor_sha256  = false;  // no multi-GiB full payload hash at startup
        oo.verify_source_files   = false;
        if (Status s = Fitq2Checkpoint::open(fitq2_dir_, &ckpt, oo); !s.ok()) return s;
    }

    Qwen4Fitq2LoadPlan plan;
    if (Status s = build_qwen4_fitq2_plan(cfg_, ckpt, tp, &plan); !s.ok()) return s;
    if (plan.visual_skipped > 0u || plan.mtp_skipped > 0u) {
        std::fprintf(stderr, "[qwen4_fitq2] skipped %llu visual tensors, %llu MTP tensors\n",
                     static_cast<unsigned long long>(plan.visual_skipped),
                     static_cast<unsigned long long>(plan.mtp_skipped));
    }

    if (embed_host_) {
        const std::string        ename = kLm + "embed_tokens.weight";
        const Fitq2TensorRecord* rec   = ckpt.find_tensor(ename);
        if (rec == nullptr) return Status::Err(ErrorCode::FormatError, "qwen4_graph: missing FITQ2 " + ename);
        host_embed_.vocab_size  = vocab_;
        host_embed_.hidden_size = H_;
        if (rec->kind == FitqStorageKind::Int8Row) {
            host_embed_.kind = Qwen4HostEmbedTable::Kind::FitqInt8Row;
            host_embed_.u8.resize(uint64_t(vocab_) * H_);
            host_embed_.scale_f16.resize(vocab_);
            if (Status s = ckpt.read_part(*rec, "u8", host_embed_.u8.data()); !s.ok()) return s;
            if (Status s = ckpt.read_part(*rec, "scale", host_embed_.scale_f16.data()); !s.ok()) return s;
        } else if (rec->kind == FitqStorageKind::Exact && rec->exact_dtype == FitqExactDType::BF16) {
            host_embed_.kind = Qwen4HostEmbedTable::Kind::Bf16;
            host_embed_.bf16.resize(uint64_t(vocab_) * H_);
            if (Status s = ckpt.read_part(*rec, "data", host_embed_.bf16.data()); !s.ok()) return s;
        } else {
            return Status::Err(ErrorCode::FormatError,
                               "qwen4_graph: MAGNETO_Q4_EMBED_HOST unsupported for FITQ2 embed kind " + rec->kind_raw);
        }
        plan.entries.erase(std::remove_if(plan.entries.begin(), plan.entries.end(),
                                          [&](const Qwen4FitqPlanEntry& e) { return e.name == ename; }),
                           plan.entries.end());
        std::fprintf(stderr,
                     "[qwen4_graph] MAGNETO_Q4_EMBED_HOST=1: FITQ2 embed_tokens in host RAM (%.1f MiB, saved %.1f MiB/card VRAM)\n",
                     double(host_embed_.host_bytes()) / (1024.0 * 1024.0),
                     double(host_embed_.host_bytes()) / (1024.0 * 1024.0));
    }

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
        if (Status s = load_qwen4_fitq2_weights(cfg_, ckpt, plan, targets, &fitq2_, &stats); !s.ok()) return s;
        for (uint32_t r = 0; r < tp; ++r) {
            if (Status s = devices_[r]->set_current(); !s.ok()) return s;
            if (Status s = stream(r).synchronize(); !s.ok()) return s;  // staging is released below
            weight_bytes_[r] = r < stats.rank_vram_bytes.size() ? stats.rank_vram_bytes[r] : 0u;
        }
    }
    if (fitq2_.size() != tp) return bad("FITQ2 loader returned the wrong number of ranks");

    // Base target loader skips MTP records cleanly (`--spec dflash` works seamlessly via rank-0 BF16 taps).
    has_mtp_                   = false;
    cfg_.mtp_num_hidden_layers = 0u;

    // Host-resident PLE n-gram tables: shared across DP replicas, per-shard `POSIX_FADV_DONTNEED`.
    for (uint32_t layer : cfg_.ple_layer_ids) {
        std::shared_ptr<const PleHostTables> t;
        if (Status s = PleHostTables::get_or_load_fitq2(ckpt, cfg_, layer, &t); !s.ok()) return s;
        if (t->num_heads() > kMaxPleHeads) return unsupported("more than 64 PLE heads");
        const uint64_t bpt = t->bytes_per_token();
        if ((t->storage() != PleStorage::Bf16 && t->storage() != PleStorage::Int8Row &&
             t->storage() != PleStorage::Fitq2PackedRow) ||
            bpt != uint64_t(cfg_.ple_embed_dim) * 2u) {
            return bad("FITQ2 PLE bytes_per_token != 2 * ple_embed_dim");
        }
        if (ple_bpt_ != 0u && bpt != ple_bpt_) return bad("PLE tables disagree on bytes_per_token");
        ple_bpt_  = uint32_t(bpt);
        ple_int8_ = true;  // host emits BF16 rows (exact BF16 memcpy or int8row / packedrow host dequant)
        ple_tables_.push_back(std::move(t));
    }

    // Largest K and largest block-128 A8 block count across all quantized matrices.
    fitq_max_k_     = H_;
    fitq2_max_blks_ = 1u;
    auto acc_k = [&](uint32_t k) {
        if (k == 0u) return;
        fitq_max_k_      = std::max(fitq_max_k_, k);
        const uint32_t b = fitq2_effective_a8_block(k, cfg_.fitq2_a8_block_size);
        if (b > 0u) fitq2_max_blks_ = std::max(fitq2_max_blks_, k / b);
    };
    acc_k(H_);
    acc_k(moe_inter_local_);
    acc_k(shared_inter_local_);
    for (const Qwen4Fitq2DeviceWeights& fw : fitq2_) {
        for (const auto& kv : fw.linears) acc_k(kv.second.cols);
    }

    struct Fitq2CkptScope {
        ~Fitq2CkptScope() { tl_hc_fuse.fitq2_ckpt_view = nullptr; }
    } fitq2_ckpt_scope;
    tl_hc_fuse.fitq2_ckpt_view = &ckpt;
    converted_.resize(tp);
    views_.resize(tp);
    for (uint32_t r = 0; r < tp; ++r) {
        if (Status s = resolve_views(r); !s.ok()) return s;
    }
    // Exact FITQ 2.0 lm_head HeadScreen (supports both Packed `fq0p5..fq6` and Plain8 with `rot_out == 1`, block-128 A8).
    const char* fhs_env = std::getenv("MAGNETO_FITQ_HEAD_SCREEN");
    bool fhs = !opts_.no_fitq_head_screen && vocab_local_ >= 4096u && (H_ % 32u) == 0u &&
               H_ <= kernels::kFitqPlain8HsMaxK;
    if (fhs_env != nullptr && fhs_env[0] == '0') fhs = false;
    if (fhs_env != nullptr && fhs_env[0] == '1' && !opts_.no_fitq_head_screen &&
        vocab_local_ >= 4096u && (H_ % 32u) == 0u && H_ <= kernels::kFitqPlain8HsMaxK) {
        fhs = true;
    }
    for (uint32_t r = 0; r < tp && fhs; ++r) {
        const auto& lm = views_[r].f2_lm_head;
        if (!lm.valid() || (lm.kind != FitqStorageKind::Plain8 && lm.kind != FitqStorageKind::Packed) ||
            lm.rot_out != 1u || lm.rows != vocab_local_ || lm.cols != H_) {
            fhs = false;
        }
    }
    fitq_hs_on_ = fhs;
    return Status::Ok();
}

// FITQ 2.0 `exact` tensor as a BF16 view (BF16 in place; F32/F16 converted once; quantized mHC mix matrices decoded
// once at init to BF16 so both Class X + INT8 shadow and Class F mHC paths run seamlessly).
Status Qwen4Graph::fitq2_bf16_view(uint32_t r, const std::string& name, uint64_t min_elems, DeviceView* out) {
    const Qwen4Fitq2DeviceWeights& fw = fitq2_[r];
    const FitqExactTensor*         t  = fw.exact(name);
    if (t == nullptr) {
        if (const Fitq2LinearWeight* lw = fw.linear(name); lw != nullptr) {
            if (tl_hc_fuse.fitq2_ckpt_view != nullptr &&
                (lw->kind == FitqStorageKind::Plain8 || lw->kind == FitqStorageKind::Packed)) {
                const Fitq2TensorRecord* rec = tl_hc_fuse.fitq2_ckpt_view->find_tensor(name);
                if (rec != nullptr && rec->shape.size() == 2u && rec->shape[0] == lw->rows &&
                    rec->shape[1] == lw->cols && uint64_t(lw->rows) * lw->cols >= min_elems) {
                    std::vector<float> f;
                    Status             ds = (lw->kind == FitqStorageKind::Plain8)
                                                ? tl_hc_fuse.fitq2_ckpt_view->decode_plain8_original_f32(name, &f)
                                                : tl_hc_fuse.fitq2_ckpt_view->decode_packed_original_f32(name, &f);
                    if (!ds.ok()) return ds;
                    if (f.size() == uint64_t(lw->rows) * lw->cols) {
                        std::vector<uint16_t> b(f.size());
                        for (size_t i = 0; i < f.size(); ++i) b[i] = f32_to_bf16(f[i]);
                        HipDevice& dev = *devices_[r];
                        if (Status s = dev.set_current(); !s.ok()) return s;
                        DeviceBuffer buf;
                        if (Status s = dev.alloc_device(b.size() * 2u, &buf); !s.ok()) return s;
                        if (Status s = dev.compute_stream().upload_sync(b.data(), buf.view(), b.size() * 2u); !s.ok()) {
                            return s;
                        }
                        converted_[r].push_back(std::move(buf));
                        *out = converted_[r].back().view();
                        return Status::Ok();
                    }
                }
            }
            return unsupported("tensor " + name + " is quantized (plain8/packed) in FITQ2 but this path needs exact BF16");
        }
        return Status::Err(ErrorCode::FormatError, "qwen4_graph: missing FITQ2 tensor " + name);
    }
    if (!t->valid()) return Status::Err(ErrorCode::FormatError, "qwen4_graph: empty FITQ2 tensor " + name);
    if (t->dtype == FitqExactDType::BF16) {
        if (t->data.size / 2u < min_elems) return Status::Err(ErrorCode::FormatError, "qwen4_graph: weight too small: " + name);
        *out = t->data;
        return Status::Ok();
    }
    if (t->dtype != FitqExactDType::F32 && t->dtype != FitqExactDType::F16) {
        return Status::Err(ErrorCode::FormatError, "qwen4_graph: FITQ2 tensor " + name + " must be exact BF16, F16 or F32");
    }
    const uint64_t esz = (t->dtype == FitqExactDType::F32) ? 4u : 2u;
    const uint64_t n   = t->data.size / esz;
    if (n < min_elems) return Status::Err(ErrorCode::FormatError, "qwen4_graph: weight too small: " + name);
    HipDevice& dev = *devices_[r];
    if (Status s = dev.set_current(); !s.ok()) return s;
    std::vector<uint16_t> b(n);
    if (t->dtype == FitqExactDType::F32) {
        std::vector<float> f(n);
        if (Status s = dev.compute_stream().download_sync(t->data, f.data(), n * 4u); !s.ok()) return s;
        for (uint64_t i = 0; i < n; ++i) b[i] = f32_to_bf16(f[i]);
    } else {
        std::vector<uint16_t> h(n);
        if (Status s = dev.compute_stream().download_sync(t->data, h.data(), n * 2u); !s.ok()) return s;
        for (uint64_t i = 0; i < n; ++i) b[i] = f32_to_bf16(fitq_f16_to_f32(h[i]));
    }
    DeviceBuffer buf;
    if (Status s = dev.alloc_device(n * 2u, &buf); !s.ok()) return s;
    if (Status s = dev.compute_stream().upload_sync(b.data(), buf.view(), n * 2u); !s.ok()) return s;
    converted_[r].push_back(std::move(buf));
    *out = converted_[r].back().view();
    return Status::Ok();
}

// Any FITQ 2.0 matrix `[rows, cols]` (LOCAL shape): `packed` / `plain8` -> quantized view, `exact` BF16 -> `Exact`.
Status Qwen4Graph::fitq2_lin(uint32_t r, const std::string& name, uint64_t rows, uint64_t cols, Qwen4Fitq2Linear* out) {
    *out = Qwen4Fitq2Linear{};
    const Qwen4Fitq2DeviceWeights& fw = fitq2_[r];
    const Fitq2LinearWeight*       l  = fw.linear(name);
    if (l == nullptr) {
        out->kind = FitqStorageKind::Exact;
        out->rows = uint32_t(rows);
        out->cols = uint32_t(cols);
        return fitq2_bf16_view(r, name, rows * cols, &out->exact_bf16);
    }
    if (!l->valid()) return Status::Err(ErrorCode::FormatError, "qwen4_graph: empty FITQ2 linear " + name);
    if (l->rows != rows || l->cols != cols) {
        return Status::Err(ErrorCode::FormatError, "qwen4_graph: FITQ2 linear " + name + " local shape [" +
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
    if (cfg_.is_fitq2) return fitq2_bf16_view(r, name, min_elems, out);
    if (cfg_.is_fitq) return fitq_bf16_view(r, name, min_elems, out);
    if (cfg_.is_exl3) return exl3_bf16_view(r, name, min_elems, out);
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
        if (cfg_.is_exl3) hc_attach_native_int8(exl3_[r], p, R, C, w);  // [12-8] native int8_w32 (when kept)
        return Status::Ok();
    };

    if (cfg_.is_fitq2) {
        if (!embed_host_) {
            const FitqInt8RowTable& et = fitq2_[r].embed_tokens;
            if (et.valid()) {
                if (et.rows != vocab_ || et.cols != H_) {
                    return Status::Err(ErrorCode::FormatError, "qwen4_graph: FITQ2 embed_tokens int8row shape mismatch");
                }
                V.f_embed = et;
            } else {
                if (Status s = bf16_view(r, kLm + "embed_tokens.weight", uint64_t(vocab_) * H, &V.embed_tokens); !s.ok()) {
                    return s;
                }
            }
        }
        if (Status s = fitq2_lin(r, "lm_head.weight", vocab_local_, H, &V.f2_lm_head); !s.ok()) return s;
        if (V.f2_lm_head.kind != FitqStorageKind::Exact && V.f2_lm_head.rot_out != 1u) {
            return unsupported("FITQ2 lm_head must have rot_out == 1");
        }
    } else if (cfg_.is_fitq) {
        if (!embed_host_) {
            const FitqInt8RowTable& et = fitq_[r].embed_tokens;
            if (!et.valid() || et.rows != vocab_ || et.cols != H_) {
                return Status::Err(ErrorCode::FormatError, "qwen4_graph: FITQ embed_tokens int8row missing or not [V, H]");
            }
            V.f_embed = et;
        }
        if (fitq_[r].lm_head() == nullptr) {
            return Status::Err(ErrorCode::FormatError, "qwen4_graph: FITQ lm_head.weight must be plain8 (got exact or missing)");
        }
        if (Status s = fitq_lin(r, "lm_head.weight", vocab_local_, H, &V.f_lm_head); !s.ok()) return s;
        if (V.f_lm_head.kind != FitqStorageKind::Plain8) return unsupported("FITQ lm_head must be plain8");
    } else if (cfg_.is_exl3) {
        // embed_tokens stays BF16 (embed_fused_ gather + hc_enter); lm_head is a vocab-parallel trellis matrix.
        if (!embed_host_) {
            if (Status s = bf16_view(r, kLm + "embed_tokens.weight", uint64_t(vocab_) * H, &V.embed_tokens); !s.ok()) return s;
        }
        if (Status s = exl3_lin(r, "lm_head.weight", vocab_local_, H, &V.e_lm_head); !s.ok()) return s;
    } else {
        if (!embed_host_) {
            if (Status s = bf16_view(r, kLm + "embed_tokens.weight", uint64_t(vocab_) * H, &V.embed_tokens); !s.ok()) return s;
        }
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
        if (cfg_.is_exl3) {
            // qwen4_mtp runs these two through linear_bf16: dequantize once (drafter-only; the verifier is unaffected).
            if (Status s = exl3_lin(r, "mtp.fc_embedding.weight", H, H, &V.e_mtp_fc_emb); !s.ok()) return s;
            if (Status s = exl3_dequant_bf16(r, V.e_mtp_fc_emb, &V.mtp_fc_embedding); !s.ok()) return s;
        } else if (Status s = bf16_view(r, "mtp.fc_embedding.weight", H * H, &V.mtp_fc_embedding); !s.ok()) {
            return s;
        }
        if (Status s = bf16_view(r, "mtp.pre_fc_norm_hidden.weight", C, &V.mtp_pre_fc_norm_hidden); !s.ok()) return s;
        if (cfg_.is_exl3) {
            if (Status s = exl3_lin(r, "mtp.fc_hidden.weight", H, H, &V.e_mtp_fc_hid); !s.ok()) return s;
            if (Status s = exl3_dequant_bf16(r, V.e_mtp_fc_hid, &V.mtp_fc_hidden); !s.ok()) return s;
        } else if (Status s = bf16_view(r, "mtp.fc_hidden.weight", H * H, &V.mtp_fc_hidden); !s.ok()) {
            return s;
        }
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

// Per-rank INT8 forms of the mHC mix weights for Class X (decode / verify / MTP). Per module, first match:
//   1. NATIVE int8_w32 from the checkpoint (attached by `hc_attach_native_int8`, `hc_w32_supported`): nothing to
//      build -- the `sudot4` kernels read the checkpoint bytes, so no per-row shadow is allocated for it either.
//   2. MAGNETO_Q4_HC_QUANT_Q8=1 (opt-in, needs MAGNETO_Q4_HC_INT8_DIRECT != 0 and the production geometry): quantize
//      the BF16 tensors to int8_w32 (`launch_hc_quantize_w32`, group-32 + F16 scales) and run the native kernels on
//      the whole model. LOSSY vs the default for these modules (they are F16 / BF16 in the checkpoint).
//   3. MAGNETO_Q4_HC_I8 != 0 (default): the per-row symmetric INT8 shadow, exactly as before [12-8].
// With MAGNETO_Q4_HC_INT8_DIRECT=0 the loader keeps no native tensor, so every module takes branch 3 (pre-[12-8]).
Status Qwen4Graph::build_hc_i8(uint32_t r) {
    const char* env        = std::getenv("MAGNETO_Q4_HC_I8");
    const bool  shadows_on = !(env != nullptr && std::string_view(env) == "0");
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
    // [12-8] MAGNETO_Q4_HC_QUANT_Q8=1: int8_w32 (I8 + F16 group-32 scales) instead of the per-row shadow.
    const bool     q8 = hc_int8_direct_enabled() && hc_quant_q8_enabled() && hc_ == 4u && H_ == 2048u &&
                        lowrank_ == 256u;
    const uint64_t wd_qs_b = q4_align256(R * (C / kQ4HcW32Group) * 2u);
    const uint64_t wu_qs_b = q4_align256(C * (R / kQ4HcW32Group) * 2u);
    const uint64_t per_q8  = wd_i8_b + wd_qs_b + wu_i8_b + wu_qs_b;
    enum class Kind : uint8_t { None, Shadow, QuantW32 };
    std::vector<Kind> kinds(list.size(), Kind::None);
    uint64_t          total = 0u;
    for (size_t i = 0; i < list.size(); ++i) {
        if (hc_w32_supported(*list[i], /*with_inj=*/false)) continue;  // native int8_w32 from the checkpoint
        if (q8) {
            kinds[i] = Kind::QuantW32;
            total += per_q8;
        } else if (shadows_on) {
            kinds[i] = Kind::Shadow;
            total += per_hc;
        }
    }
    if (total == 0u) return Status::Ok();

    HipDevice& dev = *devices_[r];
    if (Status s = dev.set_current(); !s.ok()) return s;
    if (hc_i8_slabs_.size() < devices_.size()) hc_i8_slabs_.resize(devices_.size());
    if (Status s = dev.alloc_device(total, &hc_i8_slabs_[r]); !s.ok()) return s;

    const DeviceView slab = hc_i8_slabs_[r].view();
    HipStream&       st   = dev.compute_stream();
    uint64_t         off  = 0u;
    for (size_t i = 0; i < list.size(); ++i) {
        HcWeights* hw = list[i];
        if (kinds[i] == Kind::None) continue;
        if (kinds[i] == Kind::QuantW32) {
            hw->w_down_q  = slab.slice(off, R * C);
            off += wd_i8_b;
            hw->w_down_qs = slab.slice(off, R * (C / kQ4HcW32Group) * 2u);
            off += wd_qs_b;
            hw->w_up_q    = slab.slice(off, C * R);
            off += wu_i8_b;
            hw->w_up_qs   = slab.slice(off, C * (R / kQ4HcW32Group) * 2u);
            off += wu_qs_b;
            if (Status s = launch_hc_quantize_w32(st, hw->w_down, hw->w_down_q, hw->w_down_qs, uint32_t(R), uint32_t(C));
                !s.ok()) {
                return s;
            }
            if (Status s = launch_hc_quantize_w32(st, hw->w_up, hw->w_up_q, hw->w_up_qs, uint32_t(C), uint32_t(R));
                !s.ok()) {
                return s;
            }
            continue;
        }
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

// Concatenate FITQ Plain8 GDN `in_proj_qkv` + `in_proj_z` along rows when they share `sign_in` (`rot_out == 128`,
// row counts multiples of 128), turning 2 separate dense GEMV/WMMA launches per GDN layer into 1 split-output launch.
Status Qwen4Graph::build_fitq_gdn_qkvz(uint32_t r) {
    if (!cfg_.is_fitq || !q4_fitq_gdn_qkvz_fuse_p17_enabled()) return Status::Ok();
    if (r >= devices_.size() || r >= views_.size()) return bad("build_fitq_gdn_qkvz: rank out of range");

    auto eligible = [&](const Qwen4LayerViews& L) -> bool {
        if (L.full) return false;
        const Qwen4FitqLinear& a = L.f_gdn_qkv;
        const Qwen4FitqLinear& b = L.f_gdn_z;
        if (!a.valid() || !b.valid()) return false;
        if (a.kind != FitqStorageKind::Plain8 || b.kind != FitqStorageKind::Plain8) return false;
        if (a.cols != b.cols || a.cols != H_ || a.rot_in != b.rot_in || a.rot_out != 128u || b.rot_out != 128u) {
            return false;
        }
        if ((a.rows & 127u) != 0u || (b.rows & 127u) != 0u) return false;
        if (a.rot_in > 1u && (!a.sign_in.valid() || a.sign_in.dev_ptr != b.sign_in.dev_ptr)) return false;
        const uint64_t pay_a = uint64_t(a.rows) * a.cols;
        const uint64_t pay_b = uint64_t(b.rows) * b.cols;
        const uint64_t sr_a  = uint64_t(a.rows) * 2u;
        const uint64_t sr_b  = uint64_t(b.rows) * 2u;
        const uint64_t os_a  = (uint64_t(a.rows) / 32u) * 4u;
        const uint64_t os_b  = (uint64_t(b.rows) / 32u) * 4u;
        return a.payload.size >= pay_a && b.payload.size >= pay_b && a.s_row.size >= sr_a && b.s_row.size >= sr_b &&
               a.out_signs.size >= os_a && b.out_signs.size >= os_b;
    };

    uint64_t total = 0u;
    for (const auto& L : views_[r].layers) {
        if (!eligible(L)) continue;
        const uint64_t rows = uint64_t(L.f_gdn_qkv.rows) + uint64_t(L.f_gdn_z.rows);
        total += q4_align256(rows * H_) + q4_align256(rows * 2u) + q4_align256((rows / 32u) * 4u);
    }
    if (total == 0u) return Status::Ok();

    HipDevice& dev = *devices_[r];
    if (Status s = dev.set_current(); !s.ok()) return s;
    if (fitq_fused_slabs_.size() < devices_.size()) fitq_fused_slabs_.resize(devices_.size());
    if (Status s = dev.alloc_device(total, &fitq_fused_slabs_[r]); !s.ok()) return s;
    if (r < weight_bytes_.size()) weight_bytes_[r] += total;

    const DeviceView slab = fitq_fused_slabs_[r].view();
    HipStream&       st   = dev.compute_stream();
    uint64_t         off  = 0u;
    for (auto& L : views_[r].layers) {
        if (!eligible(L)) continue;
        const Qwen4FitqLinear& a = L.f_gdn_qkv;
        const Qwen4FitqLinear& b = L.f_gdn_z;
        const uint64_t pay_a = uint64_t(a.rows) * H_, pay_b = uint64_t(b.rows) * H_;
        const uint64_t sr_a  = uint64_t(a.rows) * 2u, sr_b  = uint64_t(b.rows) * 2u;
        const uint64_t os_a  = (uint64_t(a.rows) / 32u) * 4u, os_b = (uint64_t(b.rows) / 32u) * 4u;

        const DeviceView pay_v = slab.slice(off, pay_a + pay_b);
        off += q4_align256(pay_a + pay_b);
        const DeviceView sr_v = slab.slice(off, sr_a + sr_b);
        off += q4_align256(sr_a + sr_b);
        const DeviceView os_v = slab.slice(off, os_a + os_b);
        off += q4_align256(os_a + os_b);

        Q4_TRY(st.copy_d2d_async(a.payload.slice(0u, pay_a), pay_v.slice(0u, pay_a), pay_a));
        Q4_TRY(st.copy_d2d_async(b.payload.slice(0u, pay_b), pay_v.slice(pay_a, pay_b), pay_b));
        Q4_TRY(st.copy_d2d_async(a.s_row.slice(0u, sr_a), sr_v.slice(0u, sr_a), sr_a));
        Q4_TRY(st.copy_d2d_async(b.s_row.slice(0u, sr_b), sr_v.slice(sr_a, sr_b), sr_b));
        Q4_TRY(st.copy_d2d_async(a.out_signs.slice(0u, os_a), os_v.slice(0u, os_a), os_a));
        Q4_TRY(st.copy_d2d_async(b.out_signs.slice(0u, os_b), os_v.slice(os_a, os_b), os_b));

        Qwen4FitqLinear& f = L.f_gdn_qkvz;
        f.kind      = FitqStorageKind::Plain8;
        f.code      = a.code;
        f.unit      = a.unit;
        f.rows      = a.rows + b.rows;
        f.cols      = H_;
        f.rot_in    = a.rot_in;
        f.rot_out   = 128u;
        f.payload   = pay_v;
        f.s_row     = sr_v;
        f.sign_in   = a.sign_in;
        f.out_signs = os_v;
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
        if (cfg_.is_exl3) hc_attach_native_int8(exl3_[r], q, R, C, w);  // [12-8] native int8_w32 (when kept)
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
        if (cfg_.is_fitq2) {
            Q4_TRY(fitq2_lin(r, p + "ple.key_proj.weight", C, D, &L.f2_ple_key));
            Q4_TRY(fitq2_lin(r, p + "ple.value_proj.weight", H, D, &L.f2_ple_value));
        } else {
            Q4_TRY(bf16_view(r, p + "ple.key_proj.weight", C * D, &L.ple_key_proj));
            Q4_TRY(bf16_view(r, p + "ple.value_proj.weight", H * D, &L.ple_value_proj));
        }
        Q4_TRY(bf16_view(r, p + "ple.conv1d.weight", C * kQ4PleConvK, &L.ple_conv_w));
        Q4_TRY(bf16_view(r, p + "ple.norm_key.weight", C, &L.ple_norm_key));
        Q4_TRY(bf16_view(r, p + "ple.norm_query.weight", C, &L.ple_norm_query));
        Q4_TRY(bf16_view(r, p + "ple.norm_conv.weight", C, &L.ple_norm_conv));
    }

    const bool fq  = cfg_.is_fitq;
    const bool fq2 = cfg_.is_fitq2;
    const bool el  = cfg_.is_exl3;
    if (!full) {
        const uint64_t cc = gdn_dims_.conv_channels(), vd = gdn_dims_.v_dim(), nv = gdn_dims_.num_v_heads;
        const std::string a = p + "linear_attn.";
        if (el) {  // trellis-or-exact (local shapes: Rows split => rows/tp, out_proj Cols split => K/tp)
            Q4_TRY(exl3_lin(r, a + "in_proj_qkv.weight", cc, H, &L.e_gdn_qkv));
            Q4_TRY(exl3_lin(r, a + "in_proj_z.weight", vd, H, &L.e_gdn_z));
            Q4_TRY(exl3_lin(r, a + "in_proj_a.weight", nv, H, &L.e_gdn_a));
            Q4_TRY(exl3_lin(r, a + "in_proj_b.weight", nv, H, &L.e_gdn_b));
            Q4_TRY(exl3_lin(r, a + "out_proj.weight", H, vd, &L.e_gdn_out));
        } else if (fq2) {
            Q4_TRY(fitq2_lin(r, a + "in_proj_qkv.weight", cc, H, &L.f2_gdn_qkv));
            Q4_TRY(fitq2_lin(r, a + "in_proj_z.weight", vd, H, &L.f2_gdn_z));
            Q4_TRY(fitq2_lin(r, a + "in_proj_a.weight", nv, H, &L.f2_gdn_a));
            Q4_TRY(fitq2_lin(r, a + "in_proj_b.weight", nv, H, &L.f2_gdn_b));
            Q4_TRY(fitq2_lin(r, a + "out_proj.weight", H, vd, &L.f2_gdn_out));
        } else if (fq) {  // quantized-or-exact (local shapes: Rows split => rows/tp, out_proj Cols split => K/tp)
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
        if (el) {
            Q4_TRY(exl3_lin(r, a + "q_proj.weight", 2u * nq * hd, H, &L.e_q));
            Q4_TRY(exl3_lin(r, a + "k_proj.weight", nkv * hd, H, &L.e_k));
            Q4_TRY(exl3_lin(r, a + "v_proj.weight", nkv * hd, H, &L.e_v));
            Q4_TRY(exl3_lin(r, a + "o_proj.weight", H, nq * hd, &L.e_o));
            if (has_qsa_) Q4_TRY(exl3_lin(r, a + "indexer.index_qk_proj.weight", iqk_rows, H, &L.e_idx_qk));
        } else if (fq2) {
            Q4_TRY(fitq2_lin(r, a + "q_proj.weight", 2u * nq * hd, H, &L.f2_q));
            Q4_TRY(fitq2_lin(r, a + "k_proj.weight", nkv * hd, H, &L.f2_k));
            Q4_TRY(fitq2_lin(r, a + "v_proj.weight", nkv * hd, H, &L.f2_v));
            Q4_TRY(fitq2_lin(r, a + "o_proj.weight", H, nq * hd, &L.f2_o));
            if (has_qsa_) Q4_TRY(fitq2_lin(r, a + "indexer.index_qk_proj.weight", iqk_rows, H, &L.f2_idx_qk));
        } else if (fq) {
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
    if (fq2) {
        auto it = fitq2_[r].moe.find(p);
        if (it == fitq2_[r].moe.end()) return Status::Err(ErrorCode::FormatError, "qwen4_graph: missing FITQ2 MoE layer " + p);
        L.fitq2_moe = &it->second;
    } else if (fq) {
        auto it = fitq_[r].moe.find(p);
        if (it == fitq_[r].moe.end()) return Status::Err(ErrorCode::FormatError, "qwen4_graph: missing FITQ MoE layer " + p);
        L.fitq_moe = &it->second;
    } else if (el) {
        auto it = exl3_[r].moe.find(p);
        if (it == exl3_[r].moe.end()) return Status::Err(ErrorCode::FormatError, "qwen4_graph: missing EXL3 MoE layer " + p);
        L.exl3_moe = &it->second;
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
    if (el) {  // shared expert is trellis-quantized (or exact) too; only `gate_inp` stays BF16
        Q4_TRY(exl3_lin(r, m + "shared_expert.gate_proj.weight", Is, H, &L.e_shared_gate));
        Q4_TRY(exl3_lin(r, m + "shared_expert.up_proj.weight", Is, H, &L.e_shared_up));
        Q4_TRY(exl3_lin(r, m + "shared_expert.down_proj.weight", H, Is, &L.e_shared_down));
    } else if (fq2 && (fitq2_[r].linear(m + "shared_expert.gate_proj.weight") != nullptr ||
                       fitq2_[r].linear(m + "shared_expert.up_proj.weight") != nullptr ||
                       fitq2_[r].linear(m + "shared_expert.down_proj.weight") != nullptr)) {
        Q4_TRY(fitq2_lin(r, m + "shared_expert.gate_proj.weight", Is, H, &L.f2_shared_gate));
        Q4_TRY(fitq2_lin(r, m + "shared_expert.up_proj.weight", Is, H, &L.f2_shared_up));
        Q4_TRY(fitq2_lin(r, m + "shared_expert.down_proj.weight", H, Is, &L.f2_shared_down));
    } else if (fq && (fitq_[r].linear(m + "shared_expert.gate_proj.weight") != nullptr ||
                      fitq_[r].linear(m + "shared_expert.up_proj.weight") != nullptr ||
                      fitq_[r].linear(m + "shared_expert.down_proj.weight") != nullptr)) {
        Q4_TRY(fitq_lin(r, m + "shared_expert.gate_proj.weight", Is, H, &L.f_shared_gate));
        Q4_TRY(fitq_lin(r, m + "shared_expert.up_proj.weight", Is, H, &L.f_shared_up));
        Q4_TRY(fitq_lin(r, m + "shared_expert.down_proj.weight", H, Is, &L.f_shared_down));
    } else {
        Q4_TRY(bf16_view(r, m + "shared_expert.gate_proj.weight", Is * H, &L.shared.gate_w));
        Q4_TRY(bf16_view(r, m + "shared_expert.up_proj.weight", Is * H, &L.shared.up_w));
        Q4_TRY(bf16_view(r, m + "shared_expert.down_proj.weight", H * Is, &L.shared.down_w));
    }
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
    const uint64_t p2p_spin_limit = []() -> uint64_t {
        const char* e = std::getenv("MAGNETO_Q4_P2P_SPIN_LIMIT");
        if (e == nullptr || e[0] == '\0') return 0ULL;
        char* end = nullptr;
        const unsigned long long v = std::strtoull(e, &end, 10);
        return (end == e) ? 0ULL : static_cast<uint64_t>(v);
    }();
    const uint64_t spin_limit = (opts_.p2p_spin_limit != 0u) ? opts_.p2p_spin_limit : p2p_spin_limit;
    opts_.p2p_spin_limit      = spin_limit;
    for (uint32_t r = 0; r < 2u; ++r) {
        if (Status s = devices_[r]->set_current(); !s.ok()) return s;
        if (Status s = k_p2p::p2p_allreduce_create(*devices_[r], int32_t(r), med_payload, opts_.p2p_blocks, &ar_[r]);
            !s.ok()) {
            return wrap(s, "p2p_allreduce_create(rank " + std::to_string(r) + ")");
        }
        ar_[r].spin_limit = spin_limit;
        if (Status s = k_p2p::p2p_allreduce_create(*devices_[r], int32_t(r), kP2PTinyMaxElems * 4u, 1u, &ar_tiny_[r]);
            !s.ok()) {
            return wrap(s, "p2p_allreduce_create_tiny(rank " + std::to_string(r) + ")");
        }
        ar_tiny_[r].spin_limit = spin_limit;
        if (Status s = k_p2p::p2p_allreduce_create(*devices_[r], int32_t(r), max_payload, large_blocks, &ar_large_[r]);
            !s.ok()) {
            return wrap(s, "p2p_allreduce_create_large(rank " + std::to_string(r) + ")");
        }
        ar_large_[r].spin_limit = spin_limit;
        // [SubFrame] Ensure disjoint single-flag receive ring is allocated when SP2 or SINGLE_FLAG is enabled
        // (covers both env vars and test overrides; non-fatal: symmetric `sf_connected` gates runtime dispatch).
        if (q4_pf_sp2_enabled() || k_p2p::p2p_single_flag_enabled()) {
            (void)k_p2p::p2p_allreduce_alloc_sf_channel(*devices_[r], ar_[r]);
            (void)k_p2p::p2p_allreduce_alloc_sf_channel(*devices_[r], ar_tiny_[r]);
            (void)k_p2p::p2p_allreduce_alloc_sf_channel(*devices_[r], ar_large_[r]);
        }
    }
    if (Status s = k_p2p::p2p_allreduce_connect(ar_[0], ar_[1]); !s.ok()) return wrap(s, "p2p_allreduce_connect");
    if (Status s = k_p2p::p2p_allreduce_connect(ar_tiny_[0], ar_tiny_[1]); !s.ok()) {
        return wrap(s, "p2p_allreduce_connect_tiny");
    }
    if (Status s = k_p2p::p2p_allreduce_connect(ar_large_[0], ar_large_[1]); !s.ok()) {
        return wrap(s, "p2p_allreduce_connect_large");
    }
    // [P20-W4] p2p_allreduce_create degrades SILENTLY to "no bulk channel" when either rank's 3 x slot fine-grained recv + slot
    // local_send allocation fails. Every large prefill AllReduce of such a graph loses the copy-engine routes (INT8 / BF16 bulk,
    // [P19-W2] bulk F32, bulk_i8_out / WHT6 deferral) and runs the main-channel BAR-push kernels instead -- say so once at startup.
    if (k_p2p::p2p_prefill_mode() >= 2 && ar_large_[0].slot_bytes >= k_p2p::kP2PBulkMinSlotBytes && !ar_large_[0].bulk_connected) {
        std::fprintf(stderr,
                     "[qwen4_graph] TP=2 large P2P state (slot %llu B) has NO copy-engine bulk channel (rank0 %s, rank1 %s): large "
                     "prefill AllReduces fall back to main-channel BAR-push kernels\n",
                     static_cast<unsigned long long>(ar_large_[0].slot_bytes),
                     ar_large_[0].bulk_capable() ? "allocated" : "allocation failed",
                     ar_large_[1].bulk_capable() ? "allocated" : "allocation failed");
    }
    if (Status s = k_p2p::p2p_allreduce_reset(stream(0), ar_[0], stream(1), ar_[1]); !s.ok()) return s;
    if (Status s = k_p2p::p2p_allreduce_reset(stream(0), ar_tiny_[0], stream(1), ar_tiny_[1]); !s.ok()) return s;
    if (Status s = k_p2p::p2p_allreduce_reset(stream(0), ar_large_[0], stream(1), ar_large_[1]); !s.ok()) return s;
    if (exl3_hs_on_ || fitq_hs_on_) {
        Q4_TRY(init_hs_p2p_seed_pair(hs_seed_tgt_bufs_));
        Q4_TRY(init_hs_p2p_seed_pair(hs_seed_df_bufs_));
        for (uint32_t r = 0; r < 2u; ++r) {
            if (Status s = devices_[r]->set_current(); !s.ok()) return s;
            if (Status s = stream(r).synchronize(); !s.ok()) return s;
        }
    }
    return Status::Ok();
}

Status Qwen4Graph::init_hs_p2p_seed_pair(std::array<HsP2PSeedBufs, kQ4MaxTpRanks>& bufs) {
    const uint64_t seed_bytes = uint64_t(2u) * kernels::kExl3HsMaxRows * sizeof(uint32_t);
    const uint64_t flag_bytes = uint64_t(2u) * sizeof(uint64_t);
    const uint64_t seq_bytes  = sizeof(uint64_t);
    for (uint32_t r = 0; r < 2u; ++r) {
        if (Status s = devices_[r]->set_current(); !s.ok()) return s;
        if (Status s = devices_[r]->alloc_finegrained(seed_bytes, &bufs[r].seed_buf); !s.ok()) {
            return wrap(s, "hs_p2p_seed alloc seed_buf");
        }
        if (Status s = devices_[r]->alloc_finegrained(flag_bytes, &bufs[r].flag); !s.ok()) {
            return wrap(s, "hs_p2p_seed alloc flag");
        }
        if (Status s = devices_[r]->alloc_device(seq_bytes, &bufs[r].seq); !s.ok()) {
            return wrap(s, "hs_p2p_seed alloc seq");
        }
        if (Status s = stream(r).memset_async(bufs[r].seed_buf.view(), 0, seed_bytes); !s.ok()) return s;
        if (Status s = stream(r).memset_async(bufs[r].flag.view(), 0, flag_bytes); !s.ok()) return s;
        if (Status s = stream(r).memset_async(bufs[r].seq.view(), 0, seq_bytes); !s.ok()) return s;
        bufs[r].ready = true;
    }
    return Status::Ok();
}

const kernels::Exl3HsP2PSeed* Qwen4Graph::hs_p2p_seed(const std::array<HsP2PSeedBufs, kQ4MaxTpRanks>& bufs, uint32_t r,
                                                        kernels::Exl3HsP2PSeed* out) const noexcept {
    if (opts_.tp != 2u || r >= 2u || out == nullptr) return nullptr;
    const HsP2PSeedBufs& loc  = bufs[r];
    const HsP2PSeedBufs& peer = bufs[1u - r];
    if (!loc.ready || !peer.ready) return nullptr;
    out->local_seed_buf = static_cast<uint32_t*>(loc.seed_buf.dev_ptr());
    out->peer_seed_buf  = static_cast<uint32_t*>(peer.seed_buf.dev_ptr());
    out->local_flag     = static_cast<uint64_t*>(loc.flag.dev_ptr());
    out->peer_flag      = static_cast<uint64_t*>(peer.flag.dev_ptr());
    out->seq_dev        = static_cast<uint64_t*>(loc.seq.dev_ptr());
    out->rank           = r;
    out->max_rows       = kernels::kExl3HsMaxRows;
    out->spin_limit     = opts_.p2p_spin_limit;
    return out;
}

const kernels::FitqHsP2PSeed* Qwen4Graph::hs_p2p_seed_fitq(const std::array<HsP2PSeedBufs, kQ4MaxTpRanks>& bufs,
                                                            uint32_t r, kernels::FitqHsP2PSeed* out) const noexcept {
    kernels::Exl3HsP2PSeed e{};
    if (out == nullptr || hs_p2p_seed(bufs, r, &e) == nullptr) return nullptr;
    out->local_seed_buf = e.local_seed_buf;
    out->peer_seed_buf  = e.peer_seed_buf;
    out->local_flag     = e.local_flag;
    out->peer_flag      = e.peer_flag;
    out->seq_dev        = e.seq_dev;
    out->rank           = e.rank;
    out->max_rows       = kernels::kFitqPlain8HsMaxRows;
    out->spin_limit     = e.spin_limit;
    return out;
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
    // [12-3] The fused hc_write + hc_read (T <= 16) appends its residual / gain staging to the Class X scratch.
    const uint32_t hc_fuse_rows = uint32_t(std::min<uint64_t>(MT, kQ4HcWriteReadMaxTokens));
    w.hc_ws     = take(std::max({hc_workspace_bytes(uint32_t(std::max(MT, LR)), H_, hc_, lowrank_),
                                 hc_class_f_workspace_bytes(uint32_t(std::max(MT, LR)), H_, hc_, lowrank_),
                                 hc_write_read_workspace_bytes(hc_fuse_rows, H_, hc_, lowrank_)}));
    w.dense_sk_ws      = take(q4_linear_bm16_workspace_bytes());
    w.router_w15_ws    = take(q4_router_wmma_fused_w15_ws_bytes());
    w.hc_router_p28_ws  = take(q4_hc_router_p28_ws_bytes(8u));
    w.hc_quant_p30w2_ws = take(q4_hc_quant1_p30w2_ws_bytes());
    w.gdn_p28_ticket   = take(uint64_t(std::max<uint64_t>(MT, 64u)) * 4u);
    w.y_part        = take(MT * H * 4u);
    w.y         = take(MT * H * 4u);       // F32 (mixer AllReduce) / BF16 view (MoE output)
    w.hc_states = take(MT * C * 2u);
    w.h_gather  = take(LR * C * 2u);
    w.x_final   = take(LR * H * 2u);
    w.logits    = take(LR * vocab_local_ * 4u);
    w.tok_ids   = base.valid() ? w.blob.slice(uint64_t(blob_tok_) * 4u, MT * 4u) : DeviceView{};
    w.tree_desc = base.valid() ? w.blob.slice(uint64_t(blob_tree_) * 4u, uint64_t(kQ4TreeDescInts) * 4u) : DeviceView{};  // [P25]
    w.am_ids    = take(LR * 4u);   // per-rank argmax (rank-local id) / value rows: HeadScreen or launch_q4_argmax_f32
    w.am_vals   = take(LR * 4u);
    if (q4_pf_sp2_enabled() && opts_.tp == 2u) {
        const uint64_t half_cap = (MT + 1u) >> 1u;
        w.sp2_h_planar = take(sp2_planar_h_bytes(uint32_t(MT)));
        w.sp2_rinv     = take(half_cap * hc_ * 4u);
        w.sp2_inj      = take(half_cap * hc_ * 4u);
        w.sp2_y_local  = take(half_cap * H * 4u);
        w.sp2_q_local  = take(half_cap * H + (half_cap * H) / 32u);
    }
    if (cfg_.is_fitq) {            // FITQ dense scratch: head_rank quantizes up to LR rows, phases up to MT rows
        const uint64_t rows = std::max(MT, LR);
        w.fitq_a_i8   = take(rows * fitq_max_k_);
        w.fitq_amax   = take(rows * 4u);
        w.fitq_suma   = take(rows * 4u);
        w.fitq_splitk = take(kFitqSplitkBytes);
    }
    if (cfg_.is_fitq2) {           // FITQ 2.0 dense block-128 A8 scratch
        const uint64_t rows = std::max(MT, LR);
        w.fitq_a_i8       = take(rows * fitq_max_k_);
        w.fitq2_scale_blk = take(rows * fitq2_max_blks_ * 4u);
        w.fitq2_wsuma     = take(rows * 4u);
        w.fitq_splitk     = take(kFitqSplitkBytes);
    }
    uint64_t exl3_bytes = 0;
    if (cfg_.is_exl3) {            // EXL3 dense scratch: PERSISTENT (linear_exl3 runs while a phase union is live)
        const uint64_t rows = std::max(MT, LR);
        // x_f16: had128 / BF16 -> F16 activations (GEMM path) / rotated x (gemv_mr & gemm_bm16); never overlap => one buffer.
        const uint64_t x_b = rows * std::max<uint64_t>(exl3_max_k_, exl3_max_n_) * 2u;
        // w_f16: one reconstructed N-slice (<= 16384 cols) of the LARGEST single matrix (K * min(N, 16384)), floored at
        // gemv_mr's deterministic split-K F32 scratch bound and W4A8 dense workspace so `w_f16` safely aliases both.
        const uint64_t w4_dense_b = exl3_w4a8_enabled()
                                        ? kernels::exl3_w4a8_dense_ws_bytes(uint32_t(rows), exl3_max_k_, exl3_max_n_)
                                        : 0u;
        const uint64_t w_b = std::max<uint64_t>({exl3_max_wf16_ * 2u,
                                                 kernels::exl3_gemv_splitk_ws_bytes(kExl3SimtChunk, 4096u),
                                                 w4_dense_b});
        // c_f16: full-width F16 GEMM output [rows, max_n] (BF16-out linears only; F32-out writes straight into y).
        const uint64_t c_b = rows * exl3_max_n_ * 2u;
        w.exl3_x_f16 = take(x_b);
        w.exl3_x_rot = w.exl3_x_f16;
        w.exl3_w_f16   = take(w_b);
        w.exl3_c_f16   = take(c_b);
        w.exl3_one_f32 = take(uint64_t(kExl3MaxChunkN) * 4u);
        w.exl3_w_scale = take(uint64_t(kExl3MaxChunkN) * 8u);
        exl3_bytes += q4_align256(std::max<uint64_t>(x_b, 256u)) + q4_align256(std::max<uint64_t>(w_b, 256u)) +
                      q4_align256(std::max<uint64_t>(c_b, 256u)) + q4_align256(uint64_t(kExl3MaxChunkN) * 4u) +
                      q4_align256(uint64_t(kExl3MaxChunkN) * 8u);

        // [P14b] PERSISTENT W4A8 MoE workspace for M <= 64 (~4.2 MiB): its fixed header (`done[256]` | `counts` |
        // `acc_i64[64][H]`) is left zero by every W4A8 MoE call and must NOT be clobbered by union phases (zeroed once
        // with the whole workspace in `init_workspaces`). Full-MT `exl3_moe_ws` stays in the union to preserve KV VRAM.
        if (exl3_w4a8_enabled()) {
            const uint64_t w4m_b = kernels::exl3_w4a8_moe_ws_bytes(64u, uint32_t(moe_topk_), uint32_t(cfg_.num_experts),
                                                                   H_, moe_inter_local_, H_);
            w.exl3_w4a8_moe_ws = take(w4m_b);
            exl3_bytes += q4_align256(std::max<uint64_t>(w4m_b, 256u));
        }
        // [P14b] PERSISTENT W4A8 dense workspace for M <= 64 (decode / verify / short prefill): max K / N over every
        // W4A8 dense, multi-projection and shared gate+up caller:
        //   K: hidden (qkv / z / q / k / v / idx_qk / shared gate+up / router-side), GDN v_dim (gdn_out), nq * hd (o_proj),
        //      shared_inter_local_ (shared down), every EXL3 matrix (`exl3_max_k_`);
        //   N: every non-lm_head EXL3 matrix (`exl3_max_n_`), GDN conv_channels (qkv) / v_dim (z), 2 * nq * hd (q + gate),
        //      the QSA idx_qk width, shared_inter_local_ (shared gate / up), hidden (gdn_out / o / shared down).
        // M > 64 W4A8 dense (large prefill) keeps using the (larger) `exl3_w_f16` scratch sized above.
        if (exl3_w4a8_enabled()) {
            const uint64_t hd = gqa_dims_.head_dim, nq = gqa_dims_.num_q_heads;
            const uint64_t cc = gdn_dims_.conv_channels(), vd = gdn_dims_.v_dim();
            const uint64_t iqk_dim = has_qsa_ ? uint64_t(kQ4QsaHeads + 1u) * kQ4QsaHeadDim : 0u;
            const uint64_t max_k = std::max<uint64_t>({exl3_max_k_, H, vd, nq * hd, shared_inter_local_});
            const uint64_t max_n = std::max<uint64_t>({exl3_max_n_, cc + vd, 2u * nq * hd, iqk_dim, shared_inter_local_, H});
            // [P15-W1] The fused shared-expert MLP (`launch_exl3_w4a8_shared_mlp`, M <= 16 incl. its unfused fallback) runs on
            // this same persistent workspace: its layout (dense `(M, K, I)` / `(M, I, N)` union + published down input and
            // chunk amaxes) is >= the dense bound above for the shared-expert shapes, so take the max.
            const uint64_t w4_mlp_b = kernels::exl3_w4a8_shared_mlp_ws_bytes(16u, uint32_t(H), uint32_t(shared_inter_local_),
                                                                             uint32_t(H));
            const uint64_t w4_b = std::max<uint64_t>(kernels::exl3_w4a8_dense_ws_bytes(64u, uint32_t(max_k), uint32_t(max_n)),
                                                     w4_mlp_b);
            w.exl3_w4a8_ws = take(w4_b);
            exl3_bytes += q4_align256(std::max<uint64_t>(w4_b, 256u));
        }
    }
    if (hs_on_) {               // exact NVFP4 lm_head HeadScreen (Vl x H -> ~0.27 B/elem) + pipeline scratch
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
    if (exl3_hs_on_) {             // exact EXL3 lm_head HeadScreen (group-32 4-bit + optional 2-bit for M=1) + ws
        const auto sz = kernels::exl3_hs_table_sizes(vocab_local_, H_);
        w.ehs_q4     = take(sz.q4_bytes);
        w.ehs_gscale = take(sz.gscale_bytes);
        w.ehs_beta   = take(sz.beta_bytes);
        w.ehs_srow   = take(sz.srow_bytes);
        w.ehs_wl2    = take(sz.wl2_bytes);
        // [P16-W7] vocab-aware: q2 tables are built by default only for the 1x shard (V >= 200000); TP=2 keeps them null.
        if (exl3_hs_2bit_enabled_for_vocab(vocab_local_) || kernels::exl3_hs_top16_2bit_for_vocab(vocab_local_)) {
            const auto sz2 = kernels::exl3_hs2_table_sizes(vocab_local_, H_);
            w.ehs_q2    = take(sz2.q2_bytes);
            w.ehs_beta2 = take(sz2.beta_bytes);
        }
        w.ehs_ws     = take(kernels::exl3_hs_workspace_bytes(kExl3SimtChunk, vocab_local_));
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
        // EXL3 / FITQ2 never call launch_moe_fp8_routed: skip its FP8 bucket workspace to keep the union tight.
        w.m_routed_ws = take((cfg_.is_exl3 || cfg_.is_fitq2)
                                 ? 0u
                                 : moe_routed_workspace_bytes(uint32_t(MT), moe_topk_, moe_inter_local_, H_));
        w.m_shared_ws = take(moe_shared_workspace_bytes(uint32_t(MT), shared_inter_local_, H_));
        if (cfg_.is_exl3) {
            // mid_rot F16 [P, I] + kernel workspace (MT up to prefill chunks; M <= 64 W4A8 uses persistent `exl3_w4a8_moe_ws`).
            const uint64_t mid_b = uint64_t(kExl3SimtChunk) * K * moe_inter_local_ * 2u;  // SIMT chunk only (WMMA owns its ws)
            const uint64_t ws_b  = std::max<uint64_t>({
                kernels::exl3_moe_simt_ws_bytes(kExl3SimtChunk, uint32_t(K), H_, moe_inter_local_, uint32_t(E)),
                kernels::exl3_moe_wmma_ws_bytes(uint32_t(MT), uint32_t(K), uint32_t(E), H_, moe_inter_local_, H_,
                                                exl3_moe_atomic_w2()),
                exl3_w4a8_enabled()
                    ? kernels::exl3_w4a8_moe_ws_bytes(uint32_t(MT), uint32_t(K), uint32_t(E), H_, moe_inter_local_, H_)
                    : 0u});
            w.exl3_moe_mid_rot = take(mid_b);
            w.exl3_moe_ws      = take(ws_b);
            exl3_bytes += q4_align256(std::max<uint64_t>(mid_b, 256u)) + q4_align256(std::max<uint64_t>(ws_b, 256u));
        }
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
        if (cfg_.is_fitq2) {
            const uint64_t P      = MT * K;
            const uint64_t I      = moe_inter_local_;
            const uint64_t h_blks = H / fitq2_effective_a8_block(H_, cfg_.fitq2_a8_block_size);
            const uint64_t i_blks = I / fitq2_effective_a8_block(uint32_t(I), cfg_.fitq2_a8_block_size);
            w.fitq_moe_mid_bf16          = take(P * I * 2u);
            w.fitq_moe_mid_i8            = take(P * I);
            w.fitq2_moe_mid_scale_blk    = take(P * i_blks * 4u);
            w.fitq2_moe_mid_wsuma        = take(P * 4u);
            w.fitq_moe_a_sorted          = take(P * H);
            w.fitq2_moe_scale_blk_sorted = take(P * h_blks * 4u);
            w.fitq2_moe_wsuma_sorted     = take(P * 4u);
            w.fitq_moe_wts_sorted        = take(P * 4u);
            w.fitq_moe_pair_pos          = take(P * 4u);
            w.fitq_moe_src_pair          = take(P * 4u);
            w.fitq_moe_exp_cnt           = take(E * 4u);
            w.fitq_moe_exp_off           = take((E + 1u) * 4u);
            w.fitq_moe_ypair             = take(P * H * 2u);
            w.fitq_moe_splitk            = take(std::max<uint64_t>({
                kFitqMoeSplitkBytes,
                16ULL * K * H * 4u,
                kernels::fitq_moe_tile_ws_bytes(uint32_t(P), uint32_t(E)),
            }));
        }
    }
    end_union();

    exl3_scratch_bytes_ = exl3_bytes;  // reported via metrics()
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
        if (w.exl3_one_f32.size >= 4u) {
            const uint64_t fill_b = (std::min(w.pin_blob.view().size, w.exl3_one_f32.size) / 4u) * 4u;
            auto*          dst    = static_cast<float*>(w.pin_blob.view().host_ptr);
            std::fill_n(dst, fill_b / sizeof(float), 1.0f);
            for (uint64_t off_b = 0; off_b < w.exl3_one_f32.size; off_b += fill_b) {
                const uint64_t chunk = std::min(fill_b, w.exl3_one_f32.size - off_b);
                Q4_TRY(stream(r).upload_async(w.pin_blob.view().slice(0, chunk), w.exl3_one_f32.slice(off_b, chunk),
                                              chunk));
            }
        }
        // [P16-W8] MAGNETO_Q4_PLE_SHARED_PIN: ranks > 0 DMA from rank 0's gathered buffers, so they need no staging of their own.
        if (!ple_tables_.empty() && !(r > 0u && q4_ple_shared_pin_enabled())) {
            for (uint32_t bi = 0u; bi < 2u; ++bi) {
                if (Status s = devices_[r]->pinned_pool().alloc(pin_ple_bytes, &w.pin_ple_all[bi]); !s.ok()) {
                    return wrap(s, "pinned PLE staging");
                }
            }
        }
        if (embed_host_) {
            const uint64_t pin_eb = q4_align256(uint64_t(opts_.max_tokens) * H_ * 2u);
            if (Status s = devices_[r]->pinned_pool().alloc(pin_eb, &w.pin_embed); !s.ok()) {
                return wrap(s, "pinned embed_host staging");
            }
        }
        // Greedy argmax D2H staging (< 4 KiB/rank: 2 * align256(logits_rows * 4 B); logits_rows is the exact capacity of
        // am_ids / am_vals). Allocated LAST and best-effort: a pool too tight for it must never fail startup or starve the
        // required pin_blob / pin_ple_all above. On failure pin_am stays invalid and every consumer (forward_tokens,
        // greedy, argmax_logits_rows) falls back to the legacy serial download_sync path.
        if (q4_greedy_async_pin_enabled()) {
            // [P19-W4] + one 256 B line after [ids | vals] for the staged P2P error words (TP=2 dev runs; harmless otherwise).
            const uint64_t err_line = (p19_dev_verify_enabled() && tp == 2u) ? q4_align256(kP19ErrStageBytes) : 0u;
            (void)devices_[r]->pinned_pool().alloc(2u * q4_align256(uint64_t(opts_.logits_rows) * sizeof(uint32_t)) + err_line,
                                                   &w.pin_am);
        }
        w.batch = Q4Batch{};
        if (hs_on_ || fitq_hs_on_ || exl3_hs_on_) Q4_TRY(build_head_screen(r));  // stream-ordered after the workspace zero-fill
        if (Status s = stream(r).synchronize(); !s.ok()) return s;
    }
    start_ple_pool();
    if (!ple_tables_.empty()) {  // [P16-W11] PLE pipe: per-rank transfer stream + one event each (allocated once)
        for (uint32_t r = 0; r < opts_.tp; ++r) {
            ple_streams_[r] = &devices_[r]->transfer_stream();
            Q4_TRY(ple_streams_[r]->create_event(false, &ple_events_[r]));
        }
    }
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

    // [P25] Tree verify scratch (startup only): per rank BF16 [GQA layers][16][128] = the indexer keys of the tree nodes, the
    // source of the post-commit QSA pending / compress replay (the forward's union scratch `a_ik` is gone by then). The tree
    // kernels need the QSA selection buffers on every GQA layer, so tree verify is only enabled when each one has the indexer.
    {
        uint32_t nfull   = 0u;
        bool     all_qsa = has_qsa_;
        for (const Qwen4LayerViews& L : views_[0].layers) {
            if (!L.full || L.kv_ordinal < 0) continue;
            nfull = std::max<uint32_t>(nfull, uint32_t(L.kv_ordinal) + 1u);
            const bool idx = cfg_.is_fitq2 ? L.f2_idx_qk.valid()
                             : cfg_.is_fitq ? L.f_idx_qk.valid()
                                            : (cfg_.is_exl3 ? L.e_idx_qk.valid() : L.idx_qk_proj.valid());
            all_qsa = all_qsa && idx;
        }
        all_gqa_qsa_ = all_qsa && nfull > 0u && nfull <= kQ4TreeMaxKvLayers;
        if (all_gqa_qsa_) {
            const uint64_t bytes = q4_align256(uint64_t(nfull) * kQ4TreeMaxNodes * kQ4QsaHeadDim * 2u);
            for (uint32_t r = 0; r < opts_.tp; ++r) {
                if (Status s = devices_[r]->set_current(); !s.ok()) return s;
                if (Status s = DeviceArena::create(*devices_[r], bytes, &tree_arena_[r]); !s.ok()) return wrap(s, "tree arena");
                if (Status s = tree_arena_[r]->alloc(bytes, kDeviceArenaAlign, &ws_[r].tree_ik); !s.ok()) return wrap(s, "tree ik");
                if (Status s = stream(r).memset_async(ws_[r].tree_ik, 0u, bytes); !s.ok()) return s;
                if (Status s = stream(r).synchronize(); !s.ok()) return s;
            }
            if (Status s = devices_[0]->set_current(); !s.ok()) return s;
        }
    }
    return Status::Ok();
}

// Startup: quantize this rank's BF16 lm_head shard [Vl, H] into the exact-screen NVFP4 buffers (same builder the
// inkling2 unembed uses; `QuantKind::None` == dense BF16 exact rescore, SIMT reduction identical to
// `launch_dense_gemv_bf16`, ties -> lowest id, NaN never wins).
Status Qwen4Graph::build_head_screen(uint32_t r) {
    RankWs& w = ws_[r];
    if (fitq_hs_on_) {
        if (cfg_.is_fitq2) {
            const auto& lm = views_[r].f2_lm_head;
            if (!lm.valid() || (lm.kind != FitqStorageKind::Plain8 && lm.kind != FitqStorageKind::Packed) ||
                lm.rows != vocab_local_ || lm.cols != H_) {
                return bad("build_head_screen: FITQ 2.0 lm_head invalid");
            }
            const bool build_q2 = fitq_hs_2bit_enabled() && w.fhs_q2.valid();
            kernels::launch_fitq2_hs_build(stream(r).native_handle(), lm.payload.dev_ptr, lm.s_row.dev_ptr, lm.kind,
                                           lm.code, w.fhs_q4.dev_ptr, w.fhs_gscale.dev_ptr, w.fhs_beta.dev_ptr,
                                           build_q2 ? w.fhs_q2.dev_ptr : nullptr,
                                           build_q2 ? w.fhs_beta2.dev_ptr : nullptr, vocab_local_, H_);
            return Status::Ok();
        }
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
    if (exl3_hs_on_) {
        const auto& lm = views_[r].e_lm_head;
        if (lm.exact || !lm.valid() || lm.N != vocab_local_ || lm.K != H_) {
            return bad("build_head_screen: EXL3 lm_head invalid");
        }
        const uint32_t chunk_n = std::min<uint32_t>(vocab_local_, kExl3MaxChunkN);
        const bool     build_q2 = exl3_hs_2bit_enabled_for_vocab(vocab_local_) || kernels::exl3_hs_top16_2bit_for_vocab(vocab_local_);
        kernels::launch_exl3_hs_build(
            stream(r).native_handle(), exl3_view(lm), w.exl3_w_f16.dev_ptr, chunk_n, w.ehs_q4.dev_ptr,
            w.ehs_gscale.dev_ptr, w.ehs_beta.dev_ptr, w.ehs_srow.dev_ptr, w.ehs_wl2.dev_ptr,
            (build_q2 && w.ehs_q2.valid()) ? w.ehs_q2.dev_ptr : nullptr,
            (build_q2 && w.ehs_beta2.valid()) ? w.ehs_beta2.dev_ptr : nullptr);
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
    sc.kv_fp8             = opts_.kv_fp8;
    sc.kv_q8              = opts_.kv_q8;
    sc.kv_wht_q4          = opts_.kv_wht_q4;
    sc.dev_snapshots      = qwen4_dev_snapshots_from_env(std::getenv("MAGNETO_Q4_DEV_SNAP_LRU"), sc.dev_snapshots);
    if (Status s = Qwen4StateConfig::from_model(cfg_, opts_.tp, &sc); !s.ok()) return s;
    return Qwen4StatePool::create(sc, std::span<HipDevice* const>(devices_.data(), devices_.size()), &pool_);
}

Qwen4GraphMetrics Qwen4Graph::metrics() const noexcept {
    Qwen4GraphMetrics m = m_;
    m.workspace_bytes_per_rank = workspace_bytes_;
    m.exl3_scratch_bytes_per_rank = exl3_scratch_bytes_;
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
        if (s.ok() && r < pf_aux_q_.size() && pf_aux_q_[r].stream != nullptr) s = pf_aux_q_[r].stream->synchronize();
        if (s.ok() && ple_pipe_inflight_ && ple_streams_[r] != nullptr) s = ple_streams_[r]->synchronize();  // [P16-W11] pipe H2D
        if (!s.ok() && first.ok()) first = s;
    }
    ple_pipe_pending_ = false;
    if (first.ok()) {
        staging_inflight_  = false;
        ple_pipe_inflight_ = false;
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
    if (staging_inflight_) {
        if (Status s = sync_all(); !s.ok()) return mark_poisoned(s);
    }
    int32_t* b0  = ws_[0].pin_blob.view().as<int32_t>();
    auto     put = [&](uint32_t off, std::span<const int32_t> src) {
        if (!src.empty() && src.data() != b0 + off) std::memmove(b0 + off, src.data(), src.size_bytes());
    };
    put(blob_cu_, d.cu_seqlens);
    put(blob_in_, d.seq_state_in);
    // [SubFrame] MAGNETO_Q4_VERIFY_KEY_CANON=1: pad trailing unused sequence metadata slots so a canonicalized
    // verify HipGraph launched with `exec_num_seqs > S` safely sees empty segments (`t0 == t1 == T`, `seq_in == -1`).
    if (q4_verify_key_canon_enabled() && S < opts_.max_seqs_per_step) {
        for (uint32_t s = S; s < opts_.max_seqs_per_step; ++s) {
            b0[blob_cu_ + s + 1u] = int32_t(T);
            b0[blob_in_ + s]      = -1;
        }
    }
    put(blob_out_, d.tok_state_out);
    put(blob_pos_, d.tok_pos);
    put(blob_slot_, d.tok_slot);
    // [P25] tree descriptor: rides the same H2D (its section precedes the token ids). A non-tree step only clears the active
    // word (no tree kernel runs then; the word just keeps the staged blob self-describing).
    if (!d.tree_desc.empty()) {
        if (d.tree_desc.size() != kQ4TreeDescInts) return bad("stage_batch: tree descriptor must hold kQ4TreeDescInts words");
        put(blob_tree_, d.tree_desc);
    } else {
        b0[blob_tree_ + kQ4TreeOffActive] = 0;
    }
    const bool     has_ids = !d.token_ids.empty();
    if (has_ids && !embed_host_) put(blob_tok_, d.token_ids);
    const uint64_t embed_bytes = (has_ids && embed_host_) ? uint64_t(T) * H_ * 2u : 0u;
    if (embed_bytes > 0u) {
        host_embed_.gather_rows(d.token_ids, ws_[0].pin_embed.view().as<uint16_t>());
    }
    // one contiguous H2D per rank (token ids are the last section: shipped only when present on device)
    uint64_t bytes = (uint64_t((has_ids && !embed_host_) ? blob_tok_ : blob_slot_) + T) * 4u;
    if (!d.tree_desc.empty()) bytes = std::max<uint64_t>(bytes, (uint64_t(blob_tree_) + kQ4TreeDescInts) * 4u);

    staging_inflight_ = true;
    Status s = for_each_rank([&](uint32_t r) -> Status {
        RankWs& w = ws_[r];
        if (r > 0u) std::memcpy(w.pin_blob.host_ptr(), b0, bytes);
        Q4_TRY(stream(r).upload_async(w.pin_blob.view(), w.blob, bytes));
        if (embed_bytes > 0u) {
            if (r > 0u) std::memcpy(w.pin_embed.host_ptr(), ws_[0].pin_embed.host_ptr(), embed_bytes);
            Q4_TRY(stream(r).upload_async(w.pin_embed.view(0, embed_bytes), w.x_embed.slice(0, embed_bytes), embed_bytes));
        }
        auto sec = [&](uint32_t off, uint64_t n) { return w.blob.slice(uint64_t(off) * 4u, n * 4u); };
        w.batch.num_tokens    = T;
        w.batch.num_seqs      = S;
        w.batch.cu_seqlens    = sec(blob_cu_, S + 1u);
        w.batch.seq_state_in  = sec(blob_in_, S);
        w.batch.tok_state_out = sec(blob_out_, T);
        w.batch.tok_pos       = sec(blob_pos_, T);
        w.batch.tok_slot      = sec(blob_slot_, T);
        if (has_ids && !embed_host_ && d.gather_embed) {
            // One gather kernel (ids read from the blob just uploaded) instead of T per-token d2d row copies.
            if (cfg_.is_fitq || (cfg_.is_fitq2 && views_[r].f_embed.valid())) Q4_TRY(fitq_embed_lookup(r, T));
            else Q4_TRY(launch_embed_gather(stream(r), views_[r].embed_tokens, w.tok_ids.slice(0, uint64_t(T) * 4u), w.x_embed, T, H_));
        }
        return Status::Ok();
    });
    if (!s.ok()) return mark_poisoned(wrap(s, "stage_batch"));
    m_.step_h2d_bytes += (bytes + embed_bytes) * opts_.tp;
    embed_fused_ = has_ids && !d.gather_embed && !embed_host_;  // enter_residual runs the fused gather + enter kernel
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
    // [12-3] A new residual: a write left pending by an aborted forward / capture refers to the old one. Drop it.
    hc_drop_deferred(this);
    Status s = for_each_rank([&](uint32_t r) {
        if (embed_fused_ && (cfg_.is_fitq || (cfg_.is_fitq2 && views_[r].f_embed.valid()))) {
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
    // [12-3] TP=1, T <= 16: phase_mixer_reduce defers its hc_write into the MLP hc_collapse of phase_moe_compute, and
    // (only with run_body's permit) phase_moe_reduce defers its hc_write into the attn hc_collapse of the next layer.
    // The permit is consumed here so it can never outlive this call; a write deferred by the previous layer is
    // consumed by phase_mixer_compute's hc_collapse (PLE layers flush it first, see phase_ple).
    const bool defer_mlp_write = tl_hc_fuse.permit_owner == this;
    tl_hc_fuse.permit_owner    = nullptr;
    Status s = Status::Ok();
    // Synchronous SP-HC boundary helper: when rank-local `h` / `inj` slices diverge across TP=2 ranks,
    // exchange the updated halves so both ranks see identical full `[T, C]` `h` and `[T, hc]` `inj`.
    auto sync_sp_h_inj = [&](uint32_t T_sp) -> Status {
        if (tl_hc_fuse.sp.owner != this || (!tl_hc_fuse.sp.h_split && !tl_hc_fuse.sp.inj_split)) return Status::Ok();
        if (opts_.tp != 2u || T_sp != tl_hc_fuse.sp.T) {
            tl_hc_fuse.sp = HcSpState{};
            return Status::Ok();
        }
        const bool need_inj = tl_hc_fuse.sp.inj_split;
        const bool need_h   = tl_hc_fuse.sp.h_split;
        uint32_t off0 = 0, cnt0 = 0, off1 = 0, cnt1 = 0;
        if (tl_hc_fuse.sp.p30) {
            (void)q4_hc_sp_split_p30(T_sp, 0u, &off0, &cnt0);
            (void)q4_hc_sp_split_p30(T_sp, 1u, &off1, &cnt1);
        } else {
            (void)q4_hc_sp_split(T_sp, 0u, &off0, &cnt0);
            (void)q4_hc_sp_split(T_sp, 1u, &off1, &cnt1);
        }
        const uint64_t C2 = uint64_t(C_) * 2u;
        const uint64_t I4 = uint64_t(hc_) * 4u;
        const uint64_t max_cnt = std::max(cnt0, cnt1);
        const k_p2p::P2PAllReduceState& st0 = p2p_state(0u, (max_cnt * C_ + 1u) / 2u);
        const k_p2p::P2PAllReduceState& st1 = p2p_state(1u, (max_cnt * C_ + 1u) / 2u);
        Status es = Status::Ok();
        if (need_inj) {
            es = for_each_rank([&](uint32_t r) {
                const uint32_t s_off = r == 0u ? off0 : off1;
                const uint32_t s_cnt = r == 0u ? cnt0 : cnt1;
                const uint32_t p_off = r == 0u ? off1 : off0;
                const uint32_t p_cnt = r == 0u ? cnt1 : cnt0;
                k_p2p::P2PRowExchangeArgs ia;
                ia.send       = ws_[r].inj.slice(uint64_t(s_off) * I4, uint64_t(s_cnt) * I4);
                ia.recv_dst   = ws_[r].inj.slice(uint64_t(p_off) * I4, uint64_t(p_cnt) * I4);
                ia.send_bytes = uint64_t(s_cnt) * I4;
                ia.recv_bytes = uint64_t(p_cnt) * I4;
                return k_p2p::launch_p2p_exchange_rows_bf16(stream(r), r == 0u ? st0 : st1, ia);
            });
            if (!es.ok()) return es;
        }
        if (need_h) {
            es = for_each_rank([&](uint32_t r) {
                const uint32_t s_off = r == 0u ? off0 : off1;
                const uint32_t s_cnt = r == 0u ? cnt0 : cnt1;
                const uint32_t p_off = r == 0u ? off1 : off0;
                const uint32_t p_cnt = r == 0u ? cnt1 : cnt0;
                k_p2p::P2PRowExchangeArgs ha;
                ha.send       = ws_[r].h.slice(uint64_t(s_off) * C2, uint64_t(s_cnt) * C2);
                ha.recv_dst   = ws_[r].h.slice(uint64_t(p_off) * C2, uint64_t(p_cnt) * C2);
                ha.send_bytes = uint64_t(s_cnt) * C2;
                ha.recv_bytes = uint64_t(p_cnt) * C2;
                return k_p2p::launch_p2p_exchange_rows_bf16(stream(r), r == 0u ? st0 : st1, ha);
            });
        }
        tl_hc_fuse.sp = HcSpState{};
        return es;
    };

    // [P16-W11] deferred PLE gather + H2D (eager prefill only: stage_sub_batch never defers a graphed sub-batch).
    if (l0[index].ple_ordinal >= 0) s = sync_sp_h_inj(ex.num_tokens);
    if (s.ok() && l0[index].ple_ordinal >= 0 && ple_pipe_pending_ && !stream(0).is_capturing()) s = ple_pipe_flush();
    if (s.ok() && l0[index].ple_ordinal >= 0) s = for_each_rank([&](uint32_t r) { return phase_ple(r, lay(r), ex); });
    // [SubFrame] SP2 activation boundary right after the final PLE layer.
    if (s.ok() && !mtp && tl_hc_fuse.sp2.owner == this && !tl_hc_fuse.sp2.active &&
        sp2_should_activate_after_ple(tl_hc_fuse.sp2.plan[0], index)) {
        s = sp2_activate_chunk(ex.num_tokens, tl_hc_fuse.sp2.plan[0].ple_activate_after_layer);
    }
    // [SubFrame] SP2 persistent planar attn HC (RS pending MoE -> half-row planar HC -> AG mixed).
    if (s.ok() && !mtp && tl_hc_fuse.sp2.owner == this && tl_hc_fuse.sp2.active) {
        s = sp2_rs_and_collapse(ex.num_tokens, lay(0).attn_hc, lay(1).attn_hc, tl_hc_fuse.sp2.has_pending_rs,
                                tl_hc_fuse.sp2.rs_from_moe, tl_hc_fuse.sp2.rs_round_bf16, /*want_inj_out=*/true,
                                /*do_ag=*/true);
    }
    if (s.ok()) s = for_each_rank([&](uint32_t r) { return phase_mixer_compute(r, lay(r), ex); });
    if (s.ok()) s = for_each_rank([&](uint32_t r) { return phase_mixer_reduce(r, ex); });
    // [SubFrame] SP2 persistent planar MoE HC (RS pending mixer -> half-row planar HC -> AG mixed).
    if (s.ok() && !mtp && tl_hc_fuse.sp2.owner == this && tl_hc_fuse.sp2.active) {
        s = sp2_rs_and_collapse(ex.num_tokens, lay(0).mlp_hc, lay(1).mlp_hc, tl_hc_fuse.sp2.has_pending_rs,
                                tl_hc_fuse.sp2.rs_from_moe, tl_hc_fuse.sp2.rs_round_bf16, /*want_inj_out=*/true,
                                /*do_ag=*/true);
    }
    if (s.ok()) s = for_each_rank([&](uint32_t r) { return phase_moe_compute(r, lay(r), ex); });
    if (s.ok() && !mtp && hessian_calib_ != nullptr && !ex.recurrent) {
        s = record_hessian_calib(index, ex);
    }
    if (s.ok() && !defer_mlp_write) s = sync_sp_h_inj(ex.num_tokens);
    if (s.ok()) {
        if (defer_mlp_write) tl_hc_fuse.permit_owner = this;  // read (and cleared again) by phase_moe_reduce
        s = for_each_rank([&](uint32_t r) { return phase_moe_reduce(r, ex); });
        tl_hc_fuse.permit_owner = nullptr;
    }
    if (!s.ok()) hc_drop_deferred(this);  // the forward is abandoned: never leave a stale pending write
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

Status Qwen4Graph::router_bf16(uint32_t r, const DeviceView& x, const DeviceView& w, const DeviceView& y_f32, uint32_t m,
                               uint32_t n, uint32_t k, bool rows_exact) {
    if (r >= devices_.size()) return bad("router_bf16: rank out of range");
    if (q4_router_wmma_enabled() && (rows_exact || m <= 16u) && m >= 1u && n >= 16u && n <= 4096u &&
        (n & 15u) == 0u && k == kQ4Hidden &&
        ((reinterpret_cast<uintptr_t>(x.dev_ptr) | reinterpret_cast<uintptr_t>(w.dev_ptr) |
          reinterpret_cast<uintptr_t>(y_f32.dev_ptr)) &
         15u) == 0u) {
        if (m <= 16u) return launch_q4_router_bf16_wmma(stream(r), x, w, y_f32, m, n, k);
        for (uint32_t m0 = 0; m0 < m; m0 += 16u) {
            const uint32_t cm = std::min(16u, m - m0);
            Q4_TRY(launch_q4_router_bf16_wmma(stream(r), x.slice(uint64_t(m0) * k * 2u, uint64_t(cm) * k * 2u), w,
                                              y_f32.slice(uint64_t(m0) * n * 4u, uint64_t(cm) * n * 4u), cm, n, k));
        }
        return Status::Ok();
    }
    // [P14-W2] rows_exact split-K SIMT router: <= 16 rows per launch; rows_exact steps with m > 16 (up to 32 tokens) run
    // in chunks of 16 (row t is 0-bit-diff for every chunking). Chunk offsets m0 * k * 2 / m0 * n * 4 keep 16 B alignment.
    if (q4_router_fast_enabled() && (rows_exact || m <= 16u) && m >= 1u && n >= 4u && (n & 3u) == 0u &&
        k == kQ4Hidden &&
        ((reinterpret_cast<uintptr_t>(x.dev_ptr) | reinterpret_cast<uintptr_t>(w.dev_ptr) |
          reinterpret_cast<uintptr_t>(y_f32.dev_ptr)) &
         15u) == 0u) {
        if (m <= 16u) return launch_q4_router_bf16_fast(stream(r), x, w, y_f32, m, n, k);
        for (uint32_t m0 = 0; m0 < m; m0 += 16u) {
            const uint32_t cm = std::min(16u, m - m0);
            Q4_TRY(launch_q4_router_bf16_fast(stream(r), x.slice(uint64_t(m0) * k * 2u, uint64_t(cm) * k * 2u), w,
                                              y_f32.slice(uint64_t(m0) * n * 4u, uint64_t(cm) * n * 4u), cm, n, k));
        }
        return Status::Ok();
    }
    // [P15-W2] High-CU split-K SIMT router with the EXACT FP32 K-order of `launch_dense_gemv_bf16`: logits are 0-bit-diff vs
    // the rows_exact `linear_bf16` fallback below, so it replaces ONLY that fallback (`rows_exact`; the !rows_exact fallback
    // is hipBLASLt, whose order differs). `MAGNETO_Q4_ROUTER_EXACT_FAST` (default 1); <= 16 rows per launch, chunked above.
    if (q4_router_exact_fast_enabled() && rows_exact && m >= 1u && n >= 4u && (n & 3u) == 0u && n <= 65536u &&
        k == kQ4Hidden &&
        ((reinterpret_cast<uintptr_t>(x.dev_ptr) | reinterpret_cast<uintptr_t>(w.dev_ptr) |
          reinterpret_cast<uintptr_t>(y_f32.dev_ptr)) &
         15u) == 0u &&
        x.size >= uint64_t(m) * k * 2u && w.size >= uint64_t(n) * k * 2u && y_f32.size >= uint64_t(m) * n * 4u) {
        if (m <= 16u) return launch_q4_router_bf16_exact_fast(stream(r), x, w, y_f32, m, n, k);
        for (uint32_t m0 = 0; m0 < m; m0 += 16u) {
            const uint32_t cm = std::min(16u, m - m0);
            Q4_TRY(launch_q4_router_bf16_exact_fast(stream(r), x.slice(uint64_t(m0) * k * 2u, uint64_t(cm) * k * 2u), w,
                                                    y_f32.slice(uint64_t(m0) * n * 4u, uint64_t(cm) * n * 4u), cm, n, k));
        }
        return Status::Ok();
    }
    return linear_bf16(r, x, w, y_f32, m, n, k, true, rows_exact, /*allow_wmma=*/false);
}

Status Qwen4Graph::router_and_topk(uint32_t r, const DeviceView& x, const DeviceView& w, const DeviceView& lg,
                                   const DeviceView& ids, const DeviceView& wt, uint32_t T, uint32_t E, uint32_t K,
                                   bool rows_exact, bool norm_topk_prob, uint32_t moe_dedup_tile,
                                   bool* out_dedup_done) {
    if (out_dedup_done != nullptr) *out_dedup_done = false;
    if (r >= devices_.size()) return bad("router_and_topk: rank out of range");
    const bool aligned = ((reinterpret_cast<uintptr_t>(x.dev_ptr) | reinterpret_cast<uintptr_t>(w.dev_ptr)) & 15u) == 0u &&
                         ((reinterpret_cast<uintptr_t>(lg.dev_ptr) | reinterpret_cast<uintptr_t>(ids.dev_ptr) |
                           reinterpret_cast<uintptr_t>(wt.dev_ptr)) &
                          3u) == 0u;
    if (aligned && moe_dedup_tile != 0u && out_dedup_done != nullptr && q4_router_wmma_fused_w15_enabled() &&
        ws_[r].router_w15_ws.valid() && ws_[r].exl3_w4a8_moe_ws.valid() && rows_exact && q4_topk_fast_enabled() &&
        T >= 2u && T <= 16u && E == kQ4MoeMaxExperts && H_ == kQ4Hidden && K >= 1u && K <= 8u &&
        !q4_router_wmma_enabled() && !q4_router_fast_enabled()) {
        const Q4RouterDedupP22Moe moe{ws_[r].exl3_w4a8_moe_ws, H_, moe_dedup_tile};
        return launch_q4_router_topk_dedup_p22(stream(r), x, w, lg, ids, wt, ws_[r].router_w15_ws, T, E, H_, K,
                                               norm_topk_prob, moe, out_dedup_done);
    }
    if (aligned && q4_router_wmma_fused_w15_enabled() && ws_[r].router_w15_ws.valid() && rows_exact &&
        q4_topk_fast_enabled() && T >= 1u && T <= 16u && E == kQ4MoeMaxExperts && H_ == kQ4Hidden && K >= 1u &&
        K <= 8u && !q4_router_wmma_enabled() && !q4_router_fast_enabled()) {
        return launch_q4_router_topk_bf16_wmma_w15(stream(r), x, w, lg, ids, wt, ws_[r].router_w15_ws, T, E, H_, K,
                                                   norm_topk_prob);
    }
    if (aligned && q4_router_topk_fused_enabled() && q4_router_exact_fast_enabled() && q4_topk_fast_enabled() &&
        rows_exact && T >= 1u && T <= 16u && E == kQ4MoeMaxExperts && H_ == kQ4Hidden && K >= 1u && K <= 8u &&
        !q4_router_wmma_enabled() && !q4_router_fast_enabled()) {
        return launch_q4_router_topk_bf16_exact(stream(r), x, w, lg, ids, wt, T, E, H_, K, norm_topk_prob);
    }
    // [SubFrame] Opt-in 1-term FP16 WMMA 64x256x32 + wave32 DPP top-8 prefill router (bypassed when strict or T < 64).
    if (aligned && q4_pf_router_wmma_supported(T, E, H_, K, rows_exact)) {
        return launch_q4_pf_router_f16_wmma(stream(r), x, w, ids, wt, T, E, H_, K, norm_topk_prob);
    }
    Q4_TRY(router_bf16(r, x, w, lg, T, E, H_, rows_exact));
    return router_topk_softmax(stream(r), lg, ids, wt, T, E, K, norm_topk_prob);
}

// FITQ dense projection: fused R_in + dynamic A8 quantize -> SIMT A8 (M < MAGNETO_FITQ_WMMA_MIN_M, default 4) / INT8 WMMA
// (M >= min_m, incl. rows_exact verify: integer-exact, so 0-bit-diff vs SIMT; BF16 linear_bf16 is unaffected). Output BF16 [m, rows] or F32 (`out_is_f32`: lm_head logits, TP partial sums of Cols-split matrices).
// With MAGNETO_FITQ_WMMA_ROWS_EXACT=0, `rows_exact` instead keeps every row on SIMT (<= kFitqSimtChunk = 16 rows per
// launch). Split-K scratch: splits (4 if N <= 4096 else 2) * m * N * 4 B <= 1 MiB for m <= 16, N <= 8192 (< 2 MiB).
Status Qwen4Graph::linear_fitq(uint32_t r, const DeviceView& x, const Qwen4FitqLinear& w, const DeviceView& y, uint32_t m,
                               bool out_is_f32, bool rows_exact, bool reuse_quant, const DeviceView* y2,
                               uint32_t split_n) {
    if (r >= devices_.size()) return bad("linear_fitq: rank out of range");
    if (m == 0u || !w.valid() || w.rows == 0u || w.cols == 0u) return bad("linear_fitq: empty shape / invalid weight");
    const bool split2 = !out_is_f32 && y2 != nullptr && y2->valid() && split_n > 0u && split_n < w.rows &&
                        (split_n & 127u) == 0u && w.kind == FitqStorageKind::Plain8 && w.rot_out == 128u;
    if (w.kind == FitqStorageKind::Exact) {
        if (y2 != nullptr && split_n > 0u) return bad("linear_fitq: split output requires plain8");
        return linear_bf16(r, x, w.exact_bf16, y, m, w.rows, w.cols, out_is_f32, rows_exact);
    }
    if (w.kind != FitqStorageKind::Plain8 && w.kind != FitqStorageKind::Packed) {
        return unsupported("linear_fitq: only plain8 / packed / exact matrices are dense-launchable");
    }
    RankWs&        ws  = ws_[r];
    const uint64_t cap = std::max<uint64_t>(opts_.max_tokens, opts_.logits_rows);
    const uint64_t ob  = out_is_f32 ? 4u : 2u;
    if (m > cap || w.cols > fitq_max_k_) return bad("linear_fitq: rows / K exceed the FITQ scratch");
    if (x.size < uint64_t(m) * w.cols * 2u) return bad("linear_fitq: input view too small");
    if (split2) {
        if (y.size < uint64_t(m) * split_n * ob || y2->size < uint64_t(m) * (w.rows - split_n) * ob) {
            return bad("linear_fitq: split views too small");
        }
    } else if (y.size < uint64_t(m) * w.rows * ob) {
        return bad("linear_fitq: views too small");
    }

    void* st = stream(r).native_handle();
    const bool simt = m < fitq_wmma_min_m() || (rows_exact && !fitq_wmma_rows_exact_enabled() && m <= 16u);
    // [P30] Fused Plain8 rot_in==128 decode: in-WG rot128 A8 quant + NT weight streaming (writes A8 scratch for reuse_quant).
    if (simt && !reuse_quant && !split2 && w.kind == FitqStorageKind::Plain8 && w.rot_in == 128u &&
        w.rot_out <= 1u && m <= 8u && (w.cols & 127u) == 0u && w.cols <= 4096u &&
        kernels::fitq_t46_dec_opt_p30_enabled()) {
        kernels::FitqDenseParams fp{};
        fp.M                   = m;
        fp.N                   = w.rows;
        fp.K                   = w.cols;
        fp.rot_in              = w.rot_in;
        fp.rot_out             = w.rot_out;
        fp.unit                = w.unit;
        fp.kind                = w.kind;
        fp.code                = w.code;
        fp.out_is_f32          = out_is_f32;
        fp.splitk_has_counters = (ws.fitq_splitk.size >= kernels::kFitqDenseSplitkScratchBytes);
        kernels::launch_fitq_dense_p8_r128_dec_p30(
            st, x.dev_ptr, w.sign_in.dev_ptr, ws.fitq_a_i8.dev_ptr, ws.fitq_amax.dev_ptr, ws.fitq_suma.dev_ptr,
            w.payload.dev_ptr, w.s_row.dev_ptr, nullptr, y.dev_ptr, fp, ws.fitq_splitk.dev_ptr);
        return Status::Ok();
    }
    if (!reuse_quant) {
        kernels::launch_fitq_rotate_quant_a8(st, x.dev_ptr, w.rot_in > 1u ? w.sign_in.dev_ptr : nullptr,
                                             ws.fitq_a_i8.dev_ptr, ws.fitq_amax.dev_ptr, ws.fitq_suma.dev_ptr, m,
                                             w.cols, w.rot_in);
    }

    kernels::FitqDenseParams fp{};
    fp.N                   = w.rows;
    fp.K                   = w.cols;
    fp.rot_in              = w.rot_in;
    fp.rot_out             = w.rot_out;
    fp.unit                = w.unit;
    fp.kind                = w.kind;
    fp.code                = w.code;
    fp.out_is_f32          = out_is_f32;
    fp.splitk_has_counters = (ws.fitq_splitk.size >= kernels::kFitqDenseSplitkScratchBytes);
    if (split2) {
        fp.y_out2  = y2->dev_ptr;
        fp.split_n = split_n;
    }

    const void* out_signs = w.rot_out > 1u ? w.out_signs.dev_ptr : nullptr;
    if (!simt) {
        fp.M                     = m;
        const uint32_t sk_splits = (w.rows <= 4096u) ? 4u : 2u;
        void*          sk_ws     = (m <= 16u && w.rows <= 8192u &&
                                    uint64_t(sk_splits) * m * w.rows * sizeof(int32_t) <= ws.fitq_splitk.size)
                                       ? ws.fitq_splitk.dev_ptr
                                       : nullptr;
        kernels::FitqP31DenseBlasltArgs  bl{};
        kernels::FitqP31DenseBlasltArgs* blp = nullptr;
        if (m >= kernels::kFitqP31BlasltMinM && ws.fitq_p31_ws.size() != 0u && !ws.fitq_p31_w_s8.empty()) {
            if (const auto it = ws.fitq_p31_w_s8.find(w.payload.dev_ptr); it != ws.fitq_p31_w_s8.end()) {
                bl  = {it->second.dev_ptr(), ws.fitq_p31_ws.dev_ptr(), ws.fitq_p31_ws.size()};
                blp = &bl;
            }
        }
        kernels::launch_fitq_p31_dense_wmma(st, ws.fitq_a_i8.dev_ptr, ws.fitq_amax.dev_ptr, ws.fitq_suma.dev_ptr,
                                            w.payload.dev_ptr, w.s_row.dev_ptr, out_signs, y.dev_ptr, fp, sk_ws, blp);
        return Status::Ok();
    }
    const uint32_t chunk = rows_exact ? kFitqSimtChunk : m;
    for (uint32_t c0 = 0; c0 < m; c0 += chunk) {
        const uint32_t cm = std::min(chunk, m - c0);
        fp.M              = cm;
        if (split2) fp.y_out2 = static_cast<uint8_t*>(y2->dev_ptr) + uint64_t(c0) * (w.rows - split_n) * ob;
        kernels::launch_fitq_p31_dense_simt(
            st, static_cast<const int8_t*>(ws.fitq_a_i8.dev_ptr) + uint64_t(c0) * w.cols,
            static_cast<const float*>(ws.fitq_amax.dev_ptr) + c0, static_cast<const int32_t*>(ws.fitq_suma.dev_ptr) + c0,
            w.payload.dev_ptr, w.s_row.dev_ptr, out_signs,
            static_cast<uint8_t*>(y.dev_ptr) + uint64_t(c0) * (split2 ? split_n : w.rows) * ob, fp,
            ws.fitq_splitk.dev_ptr);
    }
    return Status::Ok();
}

// FITQ 2.0 dense projection: fused R_in + block-128 dynamic A8 quantize -> SIMT A8 (M < min_m or unaligned) /
// INT8 WMMA (`v_wmma_i32_16x16x16_iu8`, native `input_major` tiles, FP32 `s_row`, fused `R_out^{-1}`).
Status Qwen4Graph::linear_fitq2(uint32_t r, const DeviceView& x, const Qwen4Fitq2Linear& w, const DeviceView& y,
                                uint32_t m, bool out_is_f32, bool rows_exact, bool reuse_quant, const DeviceView* y2,
                                uint32_t split_n) {
    if (r >= devices_.size()) return bad("linear_fitq2: rank out of range");
    if (m == 0u || !w.valid() || w.rows == 0u || w.cols == 0u) return bad("linear_fitq2: empty shape / invalid weight");
    const bool split2 = !out_is_f32 && y2 != nullptr && y2->valid() && split_n > 0u && split_n < w.rows &&
                        (split_n & 127u) == 0u && w.kind != FitqStorageKind::Exact && w.rot_out == 128u;
    if (w.kind == FitqStorageKind::Exact) {
        if (y2 != nullptr && split_n > 0u) return bad("linear_fitq2: split output requires quantized matrix");
        return linear_bf16(r, x, w.exact_bf16, y, m, w.rows, w.cols, out_is_f32, rows_exact);
    }
    if (w.kind != FitqStorageKind::Plain8 && w.kind != FitqStorageKind::Packed) {
        return unsupported("linear_fitq2: only packed / plain8 / exact matrices are dense-launchable");
    }
    RankWs&        ws  = ws_[r];
    const uint64_t cap = std::max<uint64_t>(opts_.max_tokens, opts_.logits_rows);
    const uint64_t ob  = out_is_f32 ? 4u : 2u;
    if (m > cap || w.cols > fitq_max_k_) return bad("linear_fitq2: rows / K exceed the FITQ2 scratch");
    if (x.size < uint64_t(m) * w.cols * 2u) return bad("linear_fitq2: input view too small");
    if (split2) {
        if (y.size < uint64_t(m) * split_n * ob || y2->size < uint64_t(m) * (w.rows - split_n) * ob) {
            return bad("linear_fitq2: split views too small");
        }
    } else if (y.size < uint64_t(m) * w.rows * ob) {
        return bad("linear_fitq2: output view too small");
    }

    void* const    st       = stream(r).native_handle();
    const uint32_t a8_b     = cfg_.fitq2_a8_block_size;
    const uint32_t b_eff    = fitq2_effective_a8_block(w.cols, a8_b);
    const uint32_t num_blks = (b_eff > 0u) ? (w.cols / b_eff) : 1u;

    const void* out_signs = w.rot_out > 1u ? w.out_signs.dev_ptr : nullptr;
    const bool  wmma_ok   = (w.rows & 15u) == 0u && (w.cols & 15u) == 0u;
    const bool  simt      = !wmma_ok || rows_exact || m < fitq_wmma_min_m();

    // High-TFLOPS `hipBLASLt` FP8 (383 TF) / BF16 (191 TF) prefill (`M >= 128`) using startup-dequantized
    // un-rotated `W_orig`. Always chunked at `kFitq2BlasltChunkM = 4096` so `M=8192` (`batch=4 ctx=4096` spec=off)
    // executes exact `2 x M=4096` GEMMs identical to `spec=dflash` (`100%` T=0 bitwise parity!).
    constexpr uint32_t kFitq2BlasltChunkM = 4096u;
    constexpr uint32_t kFitq2BlasltMinM   = 256u;
    if (!simt && m >= kFitq2BlasltMinM && !ws.fitq2_pf_w_fp8.empty()) {
        if (const auto it = ws.fitq2_pf_w_fp8.find(w.payload.dev_ptr); it != ws.fitq2_pf_w_fp8.end()) {
            if (!reuse_quant) {
                kernels::launch_fitq2_bf16_to_fp8_rowwise(st, x.dev_ptr, ws.fitq_a_i8.dev_ptr,
                                                          ws.fitq2_scale_blk.dev_ptr, m, w.cols);
            }
            HipBlasLtContext& bl     = devices_[r]->blaslt();
            const DeviceView  w_fp8  = it->second.w_fp8.view();
            const DeviceView  w_sc   = it->second.w_scale.view();
            const DeviceView  one_sc = ws.fitq2_pf_one_f32.view();
            for (uint32_t c0 = 0u; c0 < m; c0 += kFitq2BlasltChunkM) {
                const uint32_t   cm   = std::min(kFitq2BlasltChunkM, m - c0);
                const DeviceView a_c  = ws.fitq_a_i8.slice(uint64_t(c0) * w.cols, uint64_t(cm) * w.cols);
                const DeviceView as_c = ws.fitq2_scale_blk.slice(uint64_t(c0) * 4u, uint64_t(cm) * 4u);
                if (!split2) {
                    const DeviceView y_c = y.slice(uint64_t(c0) * w.rows * ob, uint64_t(cm) * w.rows * ob);
                    if (out_is_f32) {
                        if (Status s = bl.gemm_fp8_to_f32(stream(r), a_c, w_fp8, one_sc, one_sc, y_c, cm, w.rows,
                                                          w.cols, false, true, 1.0f, 0.0f);
                            !s.ok()) {
                            return s;
                        }
                        kernels::launch_fitq2_scale_f32_outer_inplace(st, y_c.dev_ptr, as_c.dev_ptr, w_sc.dev_ptr, cm,
                                                                      w.rows);
                    } else {
                        if (Status s = bl.gemm_fp8_to_bf16(stream(r), a_c, w_fp8, as_c, w_sc, y_c, cm, w.rows, w.cols,
                                                           false, true, 1.0f, 0.0f);
                            !s.ok()) {
                            return s;
                        }
                    }
                } else {
                    const uint32_t   n1   = w.rows - split_n;
                    const uint64_t   b0   = uint64_t(split_n) * w.cols;
                    const uint64_t   b1   = uint64_t(n1) * w.cols;
                    const DeviceView y0_c = y.slice(uint64_t(c0) * split_n * 2u, uint64_t(cm) * split_n * 2u);
                    const DeviceView y1_c = y2->slice(uint64_t(c0) * n1 * 2u, uint64_t(cm) * n1 * 2u);
                    if (Status s = bl.gemm_fp8_to_bf16(stream(r), a_c, w_fp8.slice(0u, b0), as_c,
                                                       w_sc.slice(0u, uint64_t(split_n) * 4u), y0_c, cm, split_n,
                                                       w.cols, false, true, 1.0f, 0.0f);
                        !s.ok()) {
                        return s;
                    }
                    if (Status s = bl.gemm_fp8_to_bf16(stream(r), a_c, w_fp8.slice(b0, b1), as_c,
                                                       w_sc.slice(uint64_t(split_n) * 4u, uint64_t(n1) * 4u), y1_c, cm,
                                                       n1, w.cols, false, true, 1.0f, 0.0f);
                        !s.ok()) {
                        return s;
                    }
                }
            }
            return Status::Ok();
        }
    }
    if (!simt && m >= kFitq2BlasltMinM && !ws.fitq2_pf_w_bf16.empty()) {
        if (const auto it = ws.fitq2_pf_w_bf16.find(w.payload.dev_ptr); it != ws.fitq2_pf_w_bf16.end()) {
            const DeviceView wb = it->second.view();
            for (uint32_t c0 = 0u; c0 < m; c0 += kFitq2BlasltChunkM) {
                const uint32_t   cm  = std::min(kFitq2BlasltChunkM, m - c0);
                const DeviceView x_c = x.slice(uint64_t(c0) * w.cols * 2u, uint64_t(cm) * w.cols * 2u);
                if (!split2) {
                    const DeviceView y_c = y.slice(uint64_t(c0) * w.rows * ob, uint64_t(cm) * w.rows * ob);
                    if (Status s = linear_bf16(r, x_c, wb, y_c, cm, w.rows, w.cols, out_is_f32, /*rows_exact=*/false);
                        !s.ok()) {
                        return s;
                    }
                } else {
                    const uint32_t   n1   = w.rows - split_n;
                    const uint64_t   b0   = uint64_t(split_n) * w.cols * 2u;
                    const uint64_t   b1   = uint64_t(n1) * w.cols * 2u;
                    const DeviceView y0_c = y.slice(uint64_t(c0) * split_n * 2u, uint64_t(cm) * split_n * 2u);
                    const DeviceView y1_c = y2->slice(uint64_t(c0) * n1 * 2u, uint64_t(cm) * n1 * 2u);
                    if (Status s = linear_bf16(r, x_c, wb.slice(0u, b0), y0_c, cm, split_n, w.cols, false, false);
                        !s.ok()) {
                        return s;
                    }
                    if (Status s = linear_bf16(r, x_c, wb.slice(b0, b1), y1_c, cm, n1, w.cols, false, false); !s.ok()) {
                        return s;
                    }
                }
            }
            return Status::Ok();
        }
    }

    // Fused 1-launch Plain8 `rot_in == 128` decode squeeze (writes A8 scratch for any following `reuse_quant`).
    // Skip when P31 dense decode is ON so BOTH M=1..3 and M=4..16 execute the exact same 4-way interleaved
    // K-wave FP32 reduction order (`0-bit-diff` M=1 == M=8 `rows_exact` T=0 parity!).
    if (!kernels::fitq2_p31_dense_dec_enabled() && simt && !reuse_quant && !split2 &&
        w.kind == FitqStorageKind::Plain8 && w.rot_in == 128u && a8_b == 128u && m <= 8u &&
        (w.cols & 127u) == 0u && w.cols <= 4096u && w.sign_in.valid()) {
        kernels::Fitq2DenseParams fp{};
        fp.M             = m;
        fp.N             = w.rows;
        fp.K             = w.cols;
        fp.rot_in        = w.rot_in;
        fp.rot_out       = w.rot_out;
        fp.a8_block_size = a8_b;
        fp.unit          = w.unit;
        fp.kind          = w.kind;
        fp.code          = w.code;
        fp.out_is_f32    = out_is_f32;
        if (kernels::launch_fitq2_dense_p8_r128_dec(
                st, x.dev_ptr, w.sign_in.dev_ptr, ws.fitq_a_i8.dev_ptr, ws.fitq2_scale_blk.dev_ptr,
                ws.fitq2_wsuma.dev_ptr, w.payload.dev_ptr, w.s_row.dev_ptr, out_signs, y.dev_ptr, fp,
                ws.fitq_splitk.dev_ptr, ws.fitq_splitk.size)) {
            return Status::Ok();
        }
    }

    if (!reuse_quant) {
        kernels::launch_fitq2_rotate_quant_a8_b128(
            st, x.dev_ptr, w.rot_in > 1u ? w.sign_in.dev_ptr : nullptr, ws.fitq_a_i8.dev_ptr,
            ws.fitq2_scale_blk.dev_ptr, ws.fitq2_wsuma.dev_ptr, m, w.cols, w.rot_in, a8_b);
    }

    kernels::Fitq2DenseParams fp{};
    fp.N             = w.rows;
    fp.K             = w.cols;
    fp.rot_in        = w.rot_in;
    fp.rot_out       = w.rot_out;
    fp.a8_block_size = a8_b;
    fp.unit          = w.unit;
    fp.kind          = w.kind;
    fp.code          = w.code;
    fp.out_is_f32    = out_is_f32;
    if (split2) {
        fp.y_out2  = y2->dev_ptr;
        fp.split_n = split_n;
    }

    if (simt && !split2 && out_is_f32 && w.rows > kernels::kFitq2P31DecMaxN && m <= kernels::kFitq2HsV4MaxRows) {
        fp.M = m;
        if (kernels::launch_fitq2_lm_head_f32_wmma(st, ws.fitq_a_i8.dev_ptr, ws.fitq2_scale_blk.dev_ptr,
                                                   ws.fitq2_wsuma.dev_ptr, w.payload.dev_ptr, w.s_row.dev_ptr,
                                                   y.dev_ptr, fp)) {
            return Status::Ok();
        }
    }

    if (!simt) {
        fp.M = m;
        static const bool c16_p31_dense = []() {
            const char* v = std::getenv("MAGNETO_FITQ2_C16_P31_DENSE");
            return !(v != nullptr && v[0] == '0' && v[1] == '\0');
        }();
        if (c16_p31_dense && m <= kernels::fitq2_p31_dense_dec_max_m() &&
            kernels::launch_fitq2_p31_dense_dec(st, ws.fitq_a_i8.dev_ptr, ws.fitq2_scale_blk.dev_ptr,
                                                ws.fitq2_wsuma.dev_ptr, w.payload.dev_ptr, w.s_row.dev_ptr,
                                                out_signs, y.dev_ptr, fp)) {
            return Status::Ok();
        }
        if (kernels::launch_fitq2_dense_pf_w2(
                st, ws.fitq_a_i8.dev_ptr, ws.fitq2_scale_blk.dev_ptr, ws.fitq2_wsuma.dev_ptr, w.payload.dev_ptr,
                w.s_row.dev_ptr, out_signs, y.dev_ptr, fp)) {
            return Status::Ok();
        }
        kernels::launch_fitq2_dense_a8_wmma(
            st, ws.fitq_a_i8.dev_ptr, ws.fitq2_scale_blk.dev_ptr, ws.fitq2_wsuma.dev_ptr, w.payload.dev_ptr,
            w.s_row.dev_ptr, out_signs, y.dev_ptr, fp, ws.fitq_splitk.dev_ptr, ws.fitq_splitk.size);
        return Status::Ok();
    }

    // FITQ2 P31 zero-atomic LDS K-wave decode (0-bit-diff M=1..3 SIMT == M=4..16 WMMA!), falling back to
    // chunked-8 Split-K SIMT when ineligible or gated off (`MAGNETO_FITQ2_DENSE_DEC_P31=0`).
    const uint32_t p31_max_m = kernels::fitq2_p31_dense_dec_max_m();
    const uint32_t chunk     = (kernels::fitq2_p31_dense_dec_enabled() && p31_max_m >= 1u)
                                   ? (rows_exact ? std::min<uint32_t>(p31_max_m, 16u) : p31_max_m)
                                   : (rows_exact ? 8u : kFitqSimtChunk);
    for (uint32_t c0 = 0; c0 < m; c0 += chunk) {
        const uint32_t cm = std::min(chunk, m - c0);
        fp.M              = cm;
        if (split2) fp.y_out2 = static_cast<uint8_t*>(y2->dev_ptr) + uint64_t(c0) * (w.rows - split_n) * ob;
        const int8_t* a_ptr  = static_cast<const int8_t*>(ws.fitq_a_i8.dev_ptr) + uint64_t(c0) * w.cols;
        const float*  sc_ptr = static_cast<const float*>(ws.fitq2_scale_blk.dev_ptr) + uint64_t(c0) * num_blks;
        const float*  ws_ptr = static_cast<const float*>(ws.fitq2_wsuma.dev_ptr) + c0;
        void*         y_ptr  = static_cast<uint8_t*>(y.dev_ptr) + uint64_t(c0) * (split2 ? split_n : w.rows) * ob;
        if (kernels::launch_fitq2_p31_dense_dec(st, a_ptr, sc_ptr, ws_ptr, w.payload.dev_ptr, w.s_row.dev_ptr,
                                                out_signs, y_ptr, fp)) {
            continue;
        }
        // Fallback chunking at <= 8 rows if P31 returned false and `cm > 8` under `rows_exact`.
        const uint32_t fb_step = rows_exact ? 8u : cm;
        for (uint32_t f0 = 0u; f0 < cm; f0 += fb_step) {
            const uint32_t fm = std::min(fb_step, cm - f0);
            fp.M              = fm;
            if (split2) fp.y_out2 = static_cast<uint8_t*>(y2->dev_ptr) + uint64_t(c0 + f0) * (w.rows - split_n) * ob;
            kernels::launch_fitq2_dense_a8_simt(
                st, a_ptr + uint64_t(f0) * w.cols, sc_ptr + uint64_t(f0) * num_blks, ws_ptr + f0,
                w.payload.dev_ptr, w.s_row.dev_ptr, out_signs,
                static_cast<uint8_t*>(y_ptr) + uint64_t(f0) * (split2 ? split_n : w.rows) * ob, fp,
                ws.fitq_splitk.dev_ptr, ws.fitq_splitk.size);
        }
    }
    return Status::Ok();
}

Status Qwen4Graph::hc_collapse(uint32_t r, const HcWeights& hw, const DeviceView& h, const DeviceView& x_out,
                               const DeviceView* inj, uint32_t T, float eps, bool rows_exact) {
    if (r >= devices_.size()) return bad("hc_collapse: rank out of range");
    // [SubFrame] SP2 persistent planar collapse already computed and AllGathered `mixed` into `w.x` for this phase.
    if (tl_hc_fuse.sp2.owner == this && tl_hc_fuse.sp2.active && tl_hc_fuse.sp2.mixed_ready[r & 1u] &&
        T == tl_hc_fuse.sp2.T && x_out.dev_ptr == rows_of(ws_[r].x, T, uint64_t(H_) * 2u).dev_ptr) {
        tl_hc_fuse.sp2.mixed_ready[r & 1u] = false;
        return Status::Ok();
    }
    RankWs&    w = ws_[r];
    HipStream& s = stream(r);
    const bool class_f = !rows_exact && hc_class_f_supported(T, hw.hidden, hw.hc, hw.lowrank);
    // [12-3] A reduce phase deferred `h += inj * y` (TP=1 => rank 0). Fuse it into this collapse when this is the
    // Class X read (with inj) of exactly those residual rows -- launch_hc_write_read is 0-bit-diff vs write + read and
    // itself falls back to that pair for unsupported geometry / MAGNETO_Q4_HC_FUSE_WRITE_NORM=0. Any other collapse
    // (Class F, exit mixer, gathered rows) gets the plain write launched first, exactly as before [12-3].
    if (const HcDeferredWrite pend = hc_take_deferred(this, r); pend.owner != nullptr) {
        const DeviceView h_w   = rows_of(w.h, pend.T, uint64_t(C_) * 2u);
        const DeviceView inj_w = rows_of(w.inj, pend.T, uint64_t(hc_) * 4u);
        if (pend.p2p) {
            // [P14b] TP=2: the deferred write is this rank's fused P2P AllReduce + hc_write. When this collapse is the
            // Class X read (with inj) of exactly those rows, run AllReduce + write + RMSNorm in ONE launch and finish
            // with the post-norm half of the collapse (0-bit-diff vs the unfused chain); otherwise launch the plain
            // fused AllReduce + write first (identical to the pre-deferral phase_*_reduce launch).
            if (!class_f && inj != nullptr && T == pend.T && hw.hidden == H_ && hw.hc == hc_ &&
                hc_p2p_write_norm_supported(hw, h, x_out, T) && h.dev_ptr == h_w.dev_ptr &&
                inj->dev_ptr == inj_w.dev_ptr) {
                k_p2p::P2PHcWriteNormArgs a;
                a.input      = pend.y;
                a.h          = h;
                a.inj        = *inj;
                a.norm_w     = hw.norm_w;
                a.hn         = w.hc_ws.slice(0, uint64_t(T) * hc_ * H_ * 4u);
                a.num_tokens = T;
                a.hidden     = H_;
                a.hc         = hc_;
                a.eps        = eps;
                a.round_bf16 = pend.round_bf16;
                a.wire_bf16  = pend.wire_bf16;
                a.done_buf   = hc_wmma_exact_enabled()
                                   ? static_cast<void*>(static_cast<uint8_t*>(w.hc_ws.dev_ptr) +
                                                        hc_wmma_done_offset_bytes(T, H_, hc_, lowrank_))
                                   : nullptr;
                // [P23-W2] Optional idle-CU L2 warm-up for W_down / W_up read by the immediately following collapse.
                const DeviceView& wd = hw.w_down_i8.dev_ptr != nullptr ? hw.w_down_i8 : hw.w_down_q;
                const DeviceView& wu = hw.w_up_i8.dev_ptr != nullptr ? hw.w_up_i8 : hw.w_up_q;
                a.l2_warm0           = wd.dev_ptr;
                a.l2_warm0_bytes     = wd.size;
                a.l2_warm1           = wu.dev_ptr;
                a.l2_warm1_bytes     = wu.size;
                const auto& st_p2p   = p2p_state(r, uint64_t(T) * H_);
                bool p32_done        = false;
                if (pend.p32_dense_p2p) {
                    p32_done = kernels::launch_fitq2_p32_dense_p2p_dec(
                        s.native_handle(), pend.dense_p32.a_i8, pend.dense_p32.scale_blk, pend.dense_p32.wsuma,
                        pend.dense_p32.w_payload, pend.dense_p32.s_row, pend.dense_p32.out_signs,
                        pend.dense_p32.params, st_p2p, a, w.fitq_splitk.dev_ptr, w.fitq_splitk.size);
                    if (!p32_done) {
                        if (!kernels::launch_fitq2_p31_dense_dec(s.native_handle(), pend.dense_p32.a_i8,
                                                                 pend.dense_p32.scale_blk, pend.dense_p32.wsuma,
                                                                 pend.dense_p32.w_payload, pend.dense_p32.s_row,
                                                                 pend.dense_p32.out_signs, pend.y.dev_ptr,
                                                                 pend.dense_p32.params)) {
                            kernels::launch_fitq2_dense_a8_simt(s.native_handle(), pend.dense_p32.a_i8,
                                                                pend.dense_p32.scale_blk, pend.dense_p32.wsuma,
                                                                pend.dense_p32.w_payload, pend.dense_p32.s_row,
                                                                pend.dense_p32.out_signs, pend.y.dev_ptr,
                                                                pend.dense_p32.params, nullptr);
                        }
                    }
                } else if (pend.p32_w2_p2p) {
                    p32_done = kernels::launch_fitq2_p32_w2_p2p_hc_write_norm(s.native_handle(), st_p2p, a, pend.w2_p32);
                }
                if (!p32_done) {
                    Q4_TRY(k_p2p::launch_p2p_allreduce_hc_write_norm(s, st_p2p, a));
                }
                return launch_hc_read_from_hn(s, hw, x_out, *inj, w.hc_ws, T);
            }
            if (pend.p32_w2_p2p) {
                const auto ha = ar_hc_args(pend.y, h_w, inj_w, pend.T, H_, hc_, pend.round_bf16, pend.wire_bf16);
                if (!kernels::launch_fitq2_p32_w2_p2p_hc_write(s.native_handle(), p2p_state(r, uint64_t(pend.T) * H_),
                                                               ha, pend.w2_p32)) {
                    return bad("hc_collapse: launch_fitq2_p32_w2_p2p_hc_write fallback failed");
                }
            } else {
                if (pend.p32_dense_p2p) {
                    if (!kernels::launch_fitq2_p31_dense_dec(s.native_handle(), pend.dense_p32.a_i8,
                                                             pend.dense_p32.scale_blk, pend.dense_p32.wsuma,
                                                             pend.dense_p32.w_payload, pend.dense_p32.s_row,
                                                             pend.dense_p32.out_signs, pend.y.dev_ptr,
                                                             pend.dense_p32.params)) {
                        kernels::launch_fitq2_dense_a8_simt(s.native_handle(), pend.dense_p32.a_i8,
                                                            pend.dense_p32.scale_blk, pend.dense_p32.wsuma,
                                                            pend.dense_p32.w_payload, pend.dense_p32.s_row,
                                                            pend.dense_p32.out_signs, pend.y.dev_ptr,
                                                            pend.dense_p32.params, nullptr);
                    }
                }
                Q4_TRY(k_p2p::launch_p2p_allreduce_hc_write(
                    s, p2p_state(r, uint64_t(pend.T) * H_),
                    ar_hc_args(pend.y, h_w, inj_w, pend.T, H_, hc_, pend.round_bf16, pend.wire_bf16)));
            }
        } else {
            if (pend.p2p_pipe) {
                const k_p2p::P2PAllReduceState& pipe_st =
                    pend.p2p_st != nullptr ? *pend.p2p_st : p2p_state(r, uint64_t(pend.T) * H_);
                k_p2p::P2PAllReduceBulkOutArgs ba;
                ba.input      = pend.p2p_in;
                ba.y_out      = pend.y;
                ba.num_tokens = pend.T;
                ba.hidden     = H_;
                ba.round_bf16 = pend.round_bf16;
                if (class_f && inj != nullptr && T == pend.T && hw.hidden == H_ && hw.hc == hc_ &&
                    h.dev_ptr == h_w.dev_ptr && inj->dev_ptr == inj_w.dev_ptr && !q4_pf_hc_sp_p17_enabled()) {
                    const DeviceView ws = w.hc_ws.slice(0, hc_class_f_workspace_bytes(T, hw.hidden, hw.hc, hw.lowrank));
                    const uint32_t   c0_cnt = T / k_p2p::kP2PPipeMhcChunks;
                    if (k_p2p::p2p_bulk_i8_pipe_supported(s, pipe_st, T, H_, pend.wire_bf16) &&
                        hc_write_read_f_tokens_p21_supported(hw, h, pend.y, pend.y_dtype, *inj, x_out, ws, T, 0u,
                                                             c0_cnt)) {
                        return k_p2p::launch_p2p_bulk_i8_out_pipe(
                            s, pipe_st, ba, [&](uint32_t /*q*/, uint32_t off, uint32_t cnt) {
                                // [Q4-W10] below the P21 threshold (4K pipe) pick the higher-occupancy down variant.
                                if (T < k_p2p::kP2PPipeMhcMinTokens && q4_w10_mhc_slice_tokens() != 0u) {
                                    return launch_hc_write_read_f_tokens_w10(s, hw, h, pend.y, pend.y_dtype, *inj, x_out,
                                                                             ws, T, off, cnt, eps);
                                }
                                return launch_hc_write_read_f_tokens_p21(s, hw, h, pend.y, pend.y_dtype, *inj, x_out,
                                                                         ws, T, off, cnt, eps);
                            });
                    }
                }
                Q4_TRY(k_p2p::launch_p2p_allreduce_bulk_i8_out(s, pipe_st, ba));
            }
            if (!class_f && inj != nullptr && T == pend.T && hw.hidden == H_ && hw.hc == hc_ &&
                h.dev_ptr == h_w.dev_ptr && inj->dev_ptr == inj_w.dev_ptr) {
                const DeviceView ws = w.hc_ws.slice(0, hc_write_read_workspace_bytes(T, hw.hidden, hw.hc, hw.lowrank));
                return launch_hc_write_read(s, hw, h, pend.y, pend.y_dtype, *inj, x_out, ws, T, eps);
            }
            if (class_f && inj != nullptr && T == pend.T && hw.hidden == H_ && hw.hc == hc_ &&
                h.dev_ptr == h_w.dev_ptr && inj->dev_ptr == inj_w.dev_ptr) {
                if (opts_.tp == 2u && !s.is_capturing() && x_out.dev_ptr == rows_of(w.x, T, uint64_t(H_) * 2u).dev_ptr) {
                    uint32_t off0 = 0, cnt0 = 0, off1 = 0, cnt1 = 0;
                    const uint64_t H2 = uint64_t(H_) * 2u;
                    const uint64_t C2 = uint64_t(C_) * 2u;
                    const uint64_t I4 = uint64_t(hc_) * 4u;
                    if (q4_pf_hc_sp_p30_enabled() && q4_hc_sp_split_p30(T, 0u, &off0, &cnt0) &&
                        q4_hc_sp_split_p30(T, 1u, &off1, &cnt1)) {
                        const uint32_t s_off = r == 0u ? off0 : off1;
                        const uint32_t s_cnt = r == 0u ? cnt0 : cnt1;
                        const uint32_t p_off = r == 0u ? off1 : off0;
                        const uint32_t p_cnt = r == 0u ? cnt1 : cnt0;
                        const uint64_t max_cnt = std::max(cnt0, cnt1);
                        const k_p2p::P2PAllReduceState& st_x = p2p_state(r, uint64_t(T) * H_);
                        const k_p2p::P2PAllReduceState& st_h = p2p_state(r, (max_cnt * C_ + 1u) / 2u);
                        const DeviceView sp_ws = w.hc_ws.slice(0, hc_class_f_workspace_bytes(T, hw.hidden, hw.hc, hw.lowrank));
                        if (hc_write_read_f_sp_p30_supported(hw, h, pend.y, pend.y_dtype, *inj, x_out, sp_ws, T, s_off, s_cnt) &&
                            hc_write_read_f_sp_p30_supported(hw, h, pend.y, pend.y_dtype, *inj, x_out, sp_ws, T, p_off, p_cnt) &&
                            k_p2p::p2p_rows_exchange_supported(s, st_x, uint64_t(s_cnt) * H2, uint64_t(p_cnt) * H2) &&
                            k_p2p::p2p_rows_exchange_supported(s, st_h, max_cnt * I4, max_cnt * I4) &&
                            k_p2p::p2p_rows_exchange_supported(s, st_h, max_cnt * C2, max_cnt * C2)) {
                            Q4_TRY(launch_hc_write_read_f_sp_p30(s, hw, h, pend.y, pend.y_dtype, *inj, x_out, sp_ws,
                                                                 T, s_off, s_cnt, eps));
                            k_p2p::P2PRowExchangeArgs ex_a;
                            ex_a.send       = x_out.slice(uint64_t(s_off) * H2, uint64_t(s_cnt) * H2);
                            ex_a.recv_dst   = x_out.slice(uint64_t(p_off) * H2, uint64_t(p_cnt) * H2);
                            ex_a.send_bytes = uint64_t(s_cnt) * H2;
                            ex_a.recv_bytes = uint64_t(p_cnt) * H2;
                            tl_hc_fuse.sp = HcSpState{this, T, true, true, true};
                            return k_p2p::launch_p2p_exchange_rows_bf16(s, st_x, ex_a);
                        }
                    }
                    if (q4_hc_sp_split(T, 0u, &off0, &cnt0) && q4_hc_sp_split(T, 1u, &off1, &cnt1)) {
                        const uint32_t s_off = r == 0u ? off0 : off1;
                        const uint32_t s_cnt = r == 0u ? cnt0 : cnt1;
                        const uint32_t p_off = r == 0u ? off1 : off0;
                        const uint32_t p_cnt = r == 0u ? cnt1 : cnt0;
                        const uint64_t max_cnt = std::max(cnt0, cnt1);
                        const k_p2p::P2PAllReduceState& st_x = p2p_state(r, uint64_t(T) * H_);
                        const k_p2p::P2PAllReduceState& st_h = p2p_state(r, (max_cnt * C_ + 1u) / 2u);
                        const bool defer_w14_ok =
                            q4_hc_write_down_w14_enabled() &&
                            (k_p2p::p2p_wht6_out_supported(s, st_x, T, H_) ||
                             k_p2p::p2p_bulk_i8_out_supported(s, st_x, T, H_,
                                                              (H_ & 7u) == 0u && p2p_prefill_wire_bf16_enabled()));
                        if (defer_w14_ok &&
                            hc_sp_rows_supported_p17(hw, T, s_off, s_cnt) &&
                            hc_sp_rows_supported_p17(hw, T, p_off, p_cnt) &&
                            k_p2p::p2p_rows_exchange_supported(s, st_x, uint64_t(s_cnt) * H2, uint64_t(p_cnt) * H2) &&
                            k_p2p::p2p_rows_exchange_supported(s, st_h, max_cnt * I4, max_cnt * I4) &&
                            k_p2p::p2p_rows_exchange_supported(s, st_h, max_cnt * C2, max_cnt * C2)) {
                            const DeviceView sp_ws = w.hc_ws.slice(0, hc_class_f_workspace_bytes(s_cnt, hw.hidden, hw.hc, hw.lowrank));
                            Q4_TRY(launch_hc_write_read_f_rows_p17(s, devices_[r]->blaslt(), hw, h, pend.y,
                                                                   pend.y_dtype, *inj, x_out, sp_ws, T, s_off, s_cnt,
                                                                   eps));
                            k_p2p::P2PRowExchangeArgs ex_a;
                            ex_a.send       = x_out.slice(uint64_t(s_off) * H2, uint64_t(s_cnt) * H2);
                            ex_a.recv_dst   = x_out.slice(uint64_t(p_off) * H2, uint64_t(p_cnt) * H2);
                            ex_a.send_bytes = uint64_t(s_cnt) * H2;
                            ex_a.recv_bytes = uint64_t(p_cnt) * H2;
                            tl_hc_fuse.sp = HcSpState{this, T, true, true};
                            return k_p2p::launch_p2p_exchange_rows_bf16(s, st_x, ex_a);
                        }
                    }
                }
                const DeviceView ws = w.hc_ws.slice(0, hc_class_f_workspace_bytes(T, hw.hidden, hw.hc, hw.lowrank));
                return launch_hc_write_read_f_w10(s, devices_[r]->blaslt(), hw, h, pend.y, pend.y_dtype, *inj, x_out, ws,
                                                  T, eps);
            }
            Q4_TRY(launch_hc_write(s, h_w, pend.y, pend.y_dtype, inj_w, pend.T, H_, hc_));
        }
    }
    if (class_f) {
        if (opts_.tp == 2u && !s.is_capturing() && inj != nullptr && T <= 65535u && hw.hidden == H_ && hw.hc == hc_ &&
            h.dev_ptr == rows_of(w.h, T, uint64_t(C_) * 2u).dev_ptr &&
            inj->dev_ptr == rows_of(w.inj, T, uint64_t(hc_) * 4u).dev_ptr &&
            x_out.dev_ptr == rows_of(w.x, T, uint64_t(H_) * 2u).dev_ptr) {
            uint32_t off0 = 0, cnt0 = 0, off1 = 0, cnt1 = 0;
            const uint64_t H2 = uint64_t(H_) * 2u;
            const uint64_t C2 = uint64_t(C_) * 2u;
            const uint64_t I4 = uint64_t(hc_) * 4u;
            if (q4_pf_hc_sp_p30_enabled() && q4_hc_sp_split_p30(T, 0u, &off0, &cnt0) &&
                q4_hc_sp_split_p30(T, 1u, &off1, &cnt1)) {
                const uint32_t s_off = r == 0u ? off0 : off1;
                const uint32_t s_cnt = r == 0u ? cnt0 : cnt1;
                const uint32_t p_off = r == 0u ? off1 : off0;
                const uint32_t p_cnt = r == 0u ? cnt1 : cnt0;
                const uint64_t max_cnt = std::max(cnt0, cnt1);
                const k_p2p::P2PAllReduceState& st_x = p2p_state(r, uint64_t(T) * H_);
                const k_p2p::P2PAllReduceState& st_h = p2p_state(r, (max_cnt * C_ + 1u) / 2u);
                const DeviceView sp_ws = w.hc_ws.slice(0, hc_class_f_workspace_bytes(T, hw.hidden, hw.hc, hw.lowrank));
                if (hc_read_f_sp_p30_supported(hw, h, x_out, inj, sp_ws, T, s_off, s_cnt) &&
                    hc_read_f_sp_p30_supported(hw, h, x_out, inj, sp_ws, T, p_off, p_cnt) &&
                    k_p2p::p2p_rows_exchange_supported(s, st_x, uint64_t(s_cnt) * H2, uint64_t(p_cnt) * H2) &&
                    k_p2p::p2p_rows_exchange_supported(s, st_h, max_cnt * I4, max_cnt * I4) &&
                    k_p2p::p2p_rows_exchange_supported(s, st_h, max_cnt * C2, max_cnt * C2)) {
                    Q4_TRY(launch_hc_read_f_sp_p30(s, hw, h, x_out, inj, sp_ws, T, s_off, s_cnt, eps));
                    k_p2p::P2PRowExchangeArgs ex_a;
                    ex_a.send       = x_out.slice(uint64_t(s_off) * H2, uint64_t(s_cnt) * H2);
                    ex_a.recv_dst   = x_out.slice(uint64_t(p_off) * H2, uint64_t(p_cnt) * H2);
                    ex_a.send_bytes = uint64_t(s_cnt) * H2;
                    ex_a.recv_bytes = uint64_t(p_cnt) * H2;
                    const bool prev_h_split = tl_hc_fuse.sp.owner == this && tl_hc_fuse.sp.h_split;
                    tl_hc_fuse.sp           = HcSpState{this, T, prev_h_split, true, true};
                    return k_p2p::launch_p2p_exchange_rows_bf16(s, st_x, ex_a);
                }
            }
            if (q4_hc_sp_split(T, 0u, &off0, &cnt0) && q4_hc_sp_split(T, 1u, &off1, &cnt1)) {
                const uint32_t s_off = r == 0u ? off0 : off1;
                const uint32_t s_cnt = r == 0u ? cnt0 : cnt1;
                const uint32_t p_off = r == 0u ? off1 : off0;
                const uint32_t p_cnt = r == 0u ? cnt1 : cnt0;
                const uint64_t max_cnt = std::max(cnt0, cnt1);
                const k_p2p::P2PAllReduceState& st_x = p2p_state(r, uint64_t(T) * H_);
                const k_p2p::P2PAllReduceState& st_h = p2p_state(r, (max_cnt * C_ + 1u) / 2u);
                const bool defer_w14_ok =
                    q4_hc_write_down_w14_enabled() &&
                    (k_p2p::p2p_wht6_out_supported(s, st_x, T, H_) ||
                     k_p2p::p2p_bulk_i8_out_supported(s, st_x, T, H_,
                                                      (H_ & 7u) == 0u && p2p_prefill_wire_bf16_enabled()));
                if (defer_w14_ok &&
                    hc_sp_rows_supported_p17(hw, T, s_off, s_cnt) &&
                    hc_sp_rows_supported_p17(hw, T, p_off, p_cnt) &&
                    k_p2p::p2p_rows_exchange_supported(s, st_x, uint64_t(s_cnt) * H2, uint64_t(p_cnt) * H2) &&
                    k_p2p::p2p_rows_exchange_supported(s, st_h, max_cnt * I4, max_cnt * I4) &&
                    k_p2p::p2p_rows_exchange_supported(s, st_h, max_cnt * C2, max_cnt * C2)) {
                    const DeviceView sp_ws = w.hc_ws.slice(0, hc_class_f_workspace_bytes(s_cnt, hw.hidden, hw.hc, hw.lowrank));
                    Q4_TRY(launch_hc_read_f_rows_p17(s, devices_[r]->blaslt(), hw, h, x_out, inj, sp_ws, T, s_off, s_cnt,
                                                     eps));
                    k_p2p::P2PRowExchangeArgs ex_a;
                    ex_a.send       = x_out.slice(uint64_t(s_off) * H2, uint64_t(s_cnt) * H2);
                    ex_a.recv_dst   = x_out.slice(uint64_t(p_off) * H2, uint64_t(p_cnt) * H2);
                    ex_a.send_bytes = uint64_t(s_cnt) * H2;
                    ex_a.recv_bytes = uint64_t(p_cnt) * H2;
                    const bool prev_h_split = tl_hc_fuse.sp.owner == this && tl_hc_fuse.sp.h_split;
                    tl_hc_fuse.sp           = HcSpState{this, T, prev_h_split, true};
                    return k_p2p::launch_p2p_exchange_rows_bf16(s, st_x, ex_a);
                }
            }
        }
        HipBlasLtContext& bl = devices_[r]->blaslt();
        const DeviceView  ws = w.hc_ws.slice(0, hc_class_f_workspace_bytes(T, hw.hidden, hw.hc, hw.lowrank));
        return launch_hc_collapse_f_w10(s, bl, hw, h, x_out, inj, ws, T, eps);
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

    // [12-3] PLE reads and updates the residual: a deferred hc_write must land first. run_body never grants the defer
    // permit in front of a PLE layer, so this is a no-op safety net.
    // TP=2: both ranks flush (their pending P2P AllReduces are balanced).
    Q4_TRY(hc_flush_deferred(this, r, s, w.h, w.inj, H_, hc_));

    // e = bf16(fp8(rows) * weight_scale); k = e @ key_proj^T; v = e @ value_proj^T (hipBLASLt, BF16 out).
    // FITQ: the host already dequantized the int8row rows to BF16 (D elements = ple_bpt_ / 2 per token), no GPU convert.
    const uint64_t   t_stride = q4_align256(uint64_t(T) * D);
    const DeviceView ple_tab  = w.ple_all.slice(uint64_t(ord) * t_stride, uint64_t(T) * D);
    if (cfg_.is_fitq2) {
        const uint32_t   Dm = D / 2u;
        const DeviceView eb = rows_of(ple_tab, T, uint64_t(Dm) * 2u);
        const bool       pk_fp8 = !d_exact && T >= 256u && !w.fitq2_pf_w_fp8.empty() &&
                            w.fitq2_pf_w_fp8.find(L.f2_ple_key.payload.dev_ptr) != w.fitq2_pf_w_fp8.end();
        const bool       pv_fp8 = !d_exact && T >= 256u && !w.fitq2_pf_w_fp8.empty() &&
                            w.fitq2_pf_w_fp8.find(L.f2_ple_value.payload.dev_ptr) != w.fitq2_pf_w_fp8.end();
        const bool       pk_bf16 = !pk_fp8 && !d_exact && T >= 256u && !w.fitq2_pf_w_bf16.empty() &&
                             w.fitq2_pf_w_bf16.find(L.f2_ple_key.payload.dev_ptr) != w.fitq2_pf_w_bf16.end();
        Q4_TRY(linear_fitq2(r, eb, L.f2_ple_key, k, T, /*out_is_f32=*/false, d_exact));
        const bool reuse_v =
            pv_fp8 ? (pk_fp8 && L.f2_ple_value.cols == L.f2_ple_key.cols)
                   : (!pk_fp8 && !pk_bf16 && L.f2_ple_key.kind != FitqStorageKind::Exact &&
                      L.f2_ple_value.kind != FitqStorageKind::Exact &&
                      L.f2_ple_value.rot_in == L.f2_ple_key.rot_in && L.f2_ple_value.cols == L.f2_ple_key.cols &&
                      (L.f2_ple_value.rot_in <= 1u ||
                       L.f2_ple_value.sign_in.dev_ptr == L.f2_ple_key.sign_in.dev_ptr));
        Q4_TRY(linear_fitq2(r, eb, L.f2_ple_value, v, T, /*out_is_f32=*/false, d_exact, reuse_v));
    } else if (ple_int8_) {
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
    if (ex.tree) {
        // [P25] dilated conv over each node's ancestor path (parent's 9-row record), same per-element FP32 expressions.
        return launch_ple_tree_conv_add_p25(s, w.batch, w.tree_desc, h, gv, L.ple_norm_conv, L.ple_conv_w,
                                            pool_->ple_conv(r, ord), w.p_ws.slice(0, ple_conv_workspace_bytes(T, H_, hc_)),
                                            H_, hc_, eps);
    }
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

    // [P30W2] Fuse FITQ / FITQ 2.0 input quantization into attention hc_collapse for T <= 16.
    Q4HcQuant1P30W2Tail aq_p30w2;
    if (cfg_.is_fitq2 && d_exact && T <= 16u && cfg_.fitq2_a8_block_size == 128u) {
        const Qwen4Fitq2Linear* q0 = !L.full ? &L.f2_gdn_qkv : &L.f2_q;
        if (q0 != nullptr && (q0->kind == FitqStorageKind::Plain8 || q0->kind == FitqStorageKind::Packed) &&
            q0->cols == H_ && q0->rot_in == 128u && q0->sign_in.valid()) {
            aq_p30w2.rq.enabled  = true;
            aq_p30w2.rq.is_fitq2 = true;
            aq_p30w2.rq.rot_in   = q0->rot_in;
            aq_p30w2.rq.sign_in  = q0->sign_in;
            aq_p30w2.rq.a_i8     = w.fitq_a_i8;
            aq_p30w2.rq.amax     = w.fitq2_scale_blk;
            aq_p30w2.rq.suma     = w.fitq2_wsuma;
            aq_p30w2.rq.ws_p30w2 = w.hc_quant_p30w2_ws;
            aq_p30w2.x           = x;
            aq_p30w2.num_tokens  = T;
        }
    } else if (cfg_.is_fitq && d_exact && T <= 16u) {
        const Qwen4FitqLinear* q0 = nullptr;
        if (!L.full) {
            const uint32_t cc = gdn_dims_.conv_channels(), vd = gdn_dims_.v_dim();
            q0 = (L.f_gdn_qkvz.valid() && L.f_gdn_qkvz.rows == cc + vd && (cc & 127u) == 0u) ? &L.f_gdn_qkvz
                                                                                              : &L.f_gdn_qkv;
        } else {
            q0 = &L.f_q;
        }
        if (q0 != nullptr && (q0->kind == FitqStorageKind::Plain8 || q0->kind == FitqStorageKind::Packed) &&
            q0->cols == H_) {
            aq_p30w2.rq.enabled  = true;
            aq_p30w2.rq.rot_in   = q0->rot_in;
            aq_p30w2.rq.sign_in  = q0->rot_in > 1u ? q0->sign_in : DeviceView{};
            aq_p30w2.rq.a_i8     = w.fitq_a_i8;
            aq_p30w2.rq.amax     = w.fitq_amax;
            aq_p30w2.rq.suma     = w.fitq_suma;
            aq_p30w2.rq.ws_p30w2 = w.hc_quant_p30w2_ws;
            aq_p30w2.x           = x;
            aq_p30w2.num_tokens  = T;
        }
    }
    {
        const Q4HcQuant1P30W2Scope aq_scope(aq_p30w2);
        Q4_TRY(hc_collapse(r, L.attn_hc, h, x, &inj, T, eps, d_exact));
    }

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
        DeviceView       ab_wa, ab_wb;
        bool             ab_pending = false;
        auto             can_defer_ab = [&](const DeviceView& wa, const DeviceView& wb) noexcept -> bool {
            if (!ex.recurrent || !q4_gdn_ab_mt_p18_enabled()) return false;
            if (T == ex.num_seqs && q4_gdn_fused_t1_enabled()) {
                return gdn_ab_t1_step_p18_supported(w.batch, d, x, wa, wb, H_);
            }
            return q4_gdn_fuse_conv_mt_enabled() && gdn_ab_mt_step_p18_supported(w.batch, d, x, wa, wb, H_);
        };
        if (cfg_.is_fitq2) {
            bool        have_q   = aq_p30w2.fused;
            bool        have_fp8 = false;
            const void* q_sign   = have_q ? (aq_p30w2.rq.rot_in > 1u ? aq_p30w2.rq.sign_in.dev_ptr : nullptr) : nullptr;
            uint32_t    q_rot    = have_q ? aq_p30w2.rq.rot_in : 0u;
            uint32_t    q_cols   = have_q ? H_ : 0u;
            auto fitq2_proj = [&](const Qwen4Fitq2Linear& wlin, const DeviceView& dst, bool exact) {
                const bool quantized = wlin.kind == FitqStorageKind::Plain8 || wlin.kind == FitqStorageKind::Packed;
                const bool fp8_pf    = quantized && !exact && T >= 256u && !w.fitq2_pf_w_fp8.empty() &&
                                    w.fitq2_pf_w_fp8.find(wlin.payload.dev_ptr) != w.fitq2_pf_w_fp8.end();
                const bool bf16_pf   = !fp8_pf && quantized && !exact && T >= 256u && !w.fitq2_pf_w_bf16.empty() &&
                                     w.fitq2_pf_w_bf16.find(wlin.payload.dev_ptr) != w.fitq2_pf_w_bf16.end();
                if (fp8_pf) {
                    const bool reuse = have_fp8 && wlin.cols == q_cols;
                    have_fp8         = true;
                    have_q           = false;
                    q_cols           = wlin.cols;
                    return linear_fitq2(r, x, wlin, dst, T, false, exact, reuse);
                }
                const void* sg    = wlin.rot_in > 1u ? wlin.sign_in.dev_ptr : nullptr;
                const bool  reuse = !bf16_pf && quantized && have_q && sg == q_sign && wlin.rot_in == q_rot && wlin.cols == q_cols;
                if (quantized && !bf16_pf && !reuse) {
                    have_q   = true;
                    have_fp8 = false;
                    q_sign   = sg;
                    q_rot    = wlin.rot_in;
                    q_cols   = wlin.cols;
                }
                return linear_fitq2(r, x, wlin, dst, T, false, exact, reuse);
            };
            // Fused 1-launch `gdn_qkv + gdn_z (+ gdn_a + gdn_b when quantized & compatible)` sharing `x`, `sign_in`,
            // `rot_in`, `kind`, `code` (per-target `rot_out <= qkv.rot_out`; chunked for `rows_exact` 0-bit-diff!).
            static const bool q4_w9_gdn_multi4 = []() {
                const char* v = std::getenv("MAGNETO_NO_Q4_W9_GDN_MULTI4");
                return !(v != nullptr && (std::string_view(v) == "1" || std::string_view(v) == "true" ||
                                          std::string_view(v) == "on" || std::string_view(v) == "TRUE" ||
                                          std::string_view(v) == "ON"));
            }();
            auto same_multi_cfg = [](const Qwen4Fitq2Linear& base, const Qwen4Fitq2Linear& t) {
                return t.valid() && t.kind == base.kind && t.code == base.code && t.rot_in == base.rot_in &&
                       t.cols == base.cols && (base.rot_in <= 1u || t.sign_in.dev_ptr == base.sign_in.dev_ptr) &&
                       t.rot_out >= 1u && t.rot_out <= base.rot_out && (t.rot_out & (t.rot_out - 1u)) == 0u;
            };
            bool       multi_done     = false;
            bool       ab_done_multi4 = false;
            const bool ab_in_multi4 =
                q4_w9_gdn_multi4 && same_multi_cfg(L.f2_gdn_qkv, L.f2_gdn_a) && same_multi_cfg(L.f2_gdn_qkv, L.f2_gdn_b);
            if (d_exact && L.f2_gdn_qkv.valid() && L.f2_gdn_z.valid() &&
                (L.f2_gdn_qkv.kind == FitqStorageKind::Packed || L.f2_gdn_qkv.kind == FitqStorageKind::Plain8) &&
                L.f2_gdn_z.kind == L.f2_gdn_qkv.kind && L.f2_gdn_z.code == L.f2_gdn_qkv.code &&
                L.f2_gdn_z.rot_in == L.f2_gdn_qkv.rot_in && L.f2_gdn_z.rot_out == L.f2_gdn_qkv.rot_out &&
                L.f2_gdn_z.cols == L.f2_gdn_qkv.cols &&
                (L.f2_gdn_qkv.rot_in <= 1u || L.f2_gdn_z.sign_in.dev_ptr == L.f2_gdn_qkv.sign_in.dev_ptr)) {
                const void* sg = L.f2_gdn_qkv.rot_in > 1u ? L.f2_gdn_qkv.sign_in.dev_ptr : nullptr;
                if (!(have_q && sg == q_sign && L.f2_gdn_qkv.rot_in == q_rot && L.f2_gdn_qkv.cols == q_cols)) {
                    kernels::launch_fitq2_rotate_quant_a8_b128(
                        s.native_handle(), x.dev_ptr, sg, w.fitq_a_i8.dev_ptr, w.fitq2_scale_blk.dev_ptr,
                        w.fitq2_wsuma.dev_ptr, T, L.f2_gdn_qkv.cols, L.f2_gdn_qkv.rot_in, cfg_.fitq2_a8_block_size);
                    have_q = true;
                    q_sign = sg;
                    q_rot  = L.f2_gdn_qkv.rot_in;
                    q_cols = L.f2_gdn_qkv.cols;
                }
                const uint32_t b_eff    = fitq2_effective_a8_block(L.f2_gdn_qkv.cols, cfg_.fitq2_a8_block_size);
                const uint32_t num_blks = (b_eff > 0u) ? (L.f2_gdn_qkv.cols / b_eff) : 1u;
                const uint32_t step     = kernels::fitq2_p31_dense_dec_enabled()
                                              ? std::min<uint32_t>(kernels::fitq2_p31_dense_dec_max_m(), 16u)
                                              : 8u;
                const uint32_t nt       = ab_in_multi4 ? 4u : 2u;
                multi_done              = true;
                for (uint32_t c0 = 0u; c0 < T; c0 += step) {
                    const uint32_t               cm    = std::min(step, T - c0);
                    kernels::Fitq2DenseMultiTarget tg[4] = {
                        {L.f2_gdn_qkv.payload.dev_ptr, L.f2_gdn_qkv.s_row.dev_ptr,
                         L.f2_gdn_qkv.rot_out > 1u ? L.f2_gdn_qkv.out_signs.dev_ptr : nullptr,
                         static_cast<uint8_t*>(qkv.dev_ptr) + uint64_t(c0) * L.f2_gdn_qkv.rows * 2u,
                         L.f2_gdn_qkv.rows, L.f2_gdn_qkv.unit, false, L.f2_gdn_qkv.rot_out},
                        {L.f2_gdn_z.payload.dev_ptr, L.f2_gdn_z.s_row.dev_ptr,
                         L.f2_gdn_z.rot_out > 1u ? L.f2_gdn_z.out_signs.dev_ptr : nullptr,
                         static_cast<uint8_t*>(z.dev_ptr) + uint64_t(c0) * L.f2_gdn_z.rows * 2u,
                         L.f2_gdn_z.rows, L.f2_gdn_z.unit, false, L.f2_gdn_z.rot_out},
                        {},
                        {},
                    };
                    if (ab_in_multi4) {
                        tg[2] = {L.f2_gdn_a.payload.dev_ptr, L.f2_gdn_a.s_row.dev_ptr,
                                 L.f2_gdn_a.rot_out > 1u ? L.f2_gdn_a.out_signs.dev_ptr : nullptr,
                                 static_cast<uint8_t*>(a.dev_ptr) + uint64_t(c0) * L.f2_gdn_a.rows * 2u,
                                 L.f2_gdn_a.rows, L.f2_gdn_a.unit, false, L.f2_gdn_a.rot_out};
                        tg[3] = {L.f2_gdn_b.payload.dev_ptr, L.f2_gdn_b.s_row.dev_ptr,
                                 L.f2_gdn_b.rot_out > 1u ? L.f2_gdn_b.out_signs.dev_ptr : nullptr,
                                 static_cast<uint8_t*>(b.dev_ptr) + uint64_t(c0) * L.f2_gdn_b.rows * 2u,
                                 L.f2_gdn_b.rows, L.f2_gdn_b.unit, false, L.f2_gdn_b.rot_out};
                    }
                    if (kernels::launch_fitq2_p31_dense_multi_dec(
                            s.native_handle(),
                            static_cast<const int8_t*>(w.fitq_a_i8.dev_ptr) + uint64_t(c0) * L.f2_gdn_qkv.cols,
                            static_cast<const float*>(w.fitq2_scale_blk.dev_ptr) + uint64_t(c0) * num_blks,
                            static_cast<const float*>(w.fitq2_wsuma.dev_ptr) + c0, tg, nt, cm,
                            L.f2_gdn_qkv.cols, L.f2_gdn_qkv.rot_out, cfg_.fitq2_a8_block_size, L.f2_gdn_qkv.kind,
                            L.f2_gdn_qkv.code)) {
                        continue;
                    }
                    if (cm > 8u || !kernels::launch_fitq2_dense_multi_a8_simt(
                            s.native_handle(),
                            static_cast<const int8_t*>(w.fitq_a_i8.dev_ptr) + uint64_t(c0) * L.f2_gdn_qkv.cols,
                            static_cast<const float*>(w.fitq2_scale_blk.dev_ptr) + uint64_t(c0) * num_blks,
                            static_cast<const float*>(w.fitq2_wsuma.dev_ptr) + c0, tg, nt, cm,
                            L.f2_gdn_qkv.cols, L.f2_gdn_qkv.rot_out, cfg_.fitq2_a8_block_size, L.f2_gdn_qkv.kind,
                            L.f2_gdn_qkv.code, w.fitq_splitk.dev_ptr, w.fitq_splitk.size)) {
                        multi_done = false;
                        break;
                    }
                }
                if (multi_done && ab_in_multi4) ab_done_multi4 = true;
            } else if (!d_exact && T >= fitq_wmma_min_m() && T <= 16u && L.f2_gdn_qkv.valid() && L.f2_gdn_z.valid() &&
                       (L.f2_gdn_qkv.kind == FitqStorageKind::Packed || L.f2_gdn_qkv.kind == FitqStorageKind::Plain8) &&
                       L.f2_gdn_z.kind == L.f2_gdn_qkv.kind && L.f2_gdn_z.code == L.f2_gdn_qkv.code &&
                       L.f2_gdn_z.rot_in == L.f2_gdn_qkv.rot_in && L.f2_gdn_z.rot_out == L.f2_gdn_qkv.rot_out &&
                       L.f2_gdn_z.cols == L.f2_gdn_qkv.cols &&
                       (L.f2_gdn_qkv.rot_in <= 1u || L.f2_gdn_z.sign_in.dev_ptr == L.f2_gdn_qkv.sign_in.dev_ptr)) {
                const void* sg = L.f2_gdn_qkv.rot_in > 1u ? L.f2_gdn_qkv.sign_in.dev_ptr : nullptr;
                if (!(have_q && sg == q_sign && L.f2_gdn_qkv.rot_in == q_rot && L.f2_gdn_qkv.cols == q_cols)) {
                    kernels::launch_fitq2_rotate_quant_a8_b128(
                        s.native_handle(), x.dev_ptr, sg, w.fitq_a_i8.dev_ptr, w.fitq2_scale_blk.dev_ptr,
                        w.fitq2_wsuma.dev_ptr, T, L.f2_gdn_qkv.cols, L.f2_gdn_qkv.rot_in, cfg_.fitq2_a8_block_size);
                    have_q = true;
                    q_sign = sg;
                    q_rot  = L.f2_gdn_qkv.rot_in;
                    q_cols = L.f2_gdn_qkv.cols;
                }
                const uint32_t               nt    = ab_in_multi4 ? 4u : 2u;
                kernels::Fitq2DenseMultiTarget tg[4] = {
                    {L.f2_gdn_qkv.payload.dev_ptr, L.f2_gdn_qkv.s_row.dev_ptr,
                     L.f2_gdn_qkv.rot_out > 1u ? L.f2_gdn_qkv.out_signs.dev_ptr : nullptr, qkv.dev_ptr,
                     L.f2_gdn_qkv.rows, L.f2_gdn_qkv.unit, false, L.f2_gdn_qkv.rot_out},
                    {L.f2_gdn_z.payload.dev_ptr, L.f2_gdn_z.s_row.dev_ptr,
                     L.f2_gdn_z.rot_out > 1u ? L.f2_gdn_z.out_signs.dev_ptr : nullptr, z.dev_ptr,
                     L.f2_gdn_z.rows, L.f2_gdn_z.unit, false, L.f2_gdn_z.rot_out},
                    {},
                    {},
                };
                if (ab_in_multi4) {
                    tg[2] = {L.f2_gdn_a.payload.dev_ptr, L.f2_gdn_a.s_row.dev_ptr,
                             L.f2_gdn_a.rot_out > 1u ? L.f2_gdn_a.out_signs.dev_ptr : nullptr, a.dev_ptr,
                             L.f2_gdn_a.rows, L.f2_gdn_a.unit, false, L.f2_gdn_a.rot_out};
                    tg[3] = {L.f2_gdn_b.payload.dev_ptr, L.f2_gdn_b.s_row.dev_ptr,
                             L.f2_gdn_b.rot_out > 1u ? L.f2_gdn_b.out_signs.dev_ptr : nullptr, b.dev_ptr,
                             L.f2_gdn_b.rows, L.f2_gdn_b.unit, false, L.f2_gdn_b.rot_out};
                }
                static const bool c16_p31_dense_gdn = []() {
                    const char* v = std::getenv("MAGNETO_FITQ2_C16_P31_DENSE");
                    return !(v != nullptr && v[0] == '0' && v[1] == '\0');
                }();
                if (c16_p31_dense_gdn && T <= kernels::fitq2_p31_dense_dec_max_m()) {
                    multi_done = kernels::launch_fitq2_p31_dense_multi_dec(
                        s.native_handle(), w.fitq_a_i8.dev_ptr, w.fitq2_scale_blk.dev_ptr, w.fitq2_wsuma.dev_ptr, tg,
                        nt, T, L.f2_gdn_qkv.cols, L.f2_gdn_qkv.rot_out, cfg_.fitq2_a8_block_size, L.f2_gdn_qkv.kind,
                        L.f2_gdn_qkv.code);
                }
                if (!multi_done) {
                    multi_done = kernels::launch_fitq2_dense_multi_a8_wmma(
                        s.native_handle(), w.fitq_a_i8.dev_ptr, w.fitq2_scale_blk.dev_ptr, w.fitq2_wsuma.dev_ptr, tg,
                        nt, T, L.f2_gdn_qkv.cols, L.f2_gdn_qkv.rot_out, cfg_.fitq2_a8_block_size, L.f2_gdn_qkv.kind,
                        L.f2_gdn_qkv.code, w.fitq_splitk.dev_ptr, w.fitq_splitk.size);
                }
                if (multi_done && ab_in_multi4) ab_done_multi4 = true;
            }
            if (!multi_done) {
                Q4_TRY(fitq2_proj(L.f2_gdn_qkv, qkv, d_exact));
                Q4_TRY(fitq2_proj(L.f2_gdn_z, z, d_exact));
            }
            if (ab_done_multi4) {
                // Already fused into the 4-target multi-linear above.
            } else if (L.f2_gdn_a.kind == FitqStorageKind::Exact && L.f2_gdn_b.kind == FitqStorageKind::Exact &&
                       T <= 16u && (H_ & 7u) == 0u) {
                if (can_defer_ab(L.f2_gdn_a.exact_bf16, L.f2_gdn_b.exact_bf16)) {
                    ab_wa      = L.f2_gdn_a.exact_bf16;
                    ab_wb      = L.f2_gdn_b.exact_bf16;
                    ab_pending = true;
                } else {
                    Q4_TRY(launch_q4_gdn_ab_bf16(s, x, L.f2_gdn_a.exact_bf16, L.f2_gdn_b.exact_bf16, a, b, T, nv, H_));
                }
            } else {
                // [W9] Heterogeneous fallback: when `a` and `b` are quantized and compatible with each other (even if
                // different `kind`/`code` from `qkv`/`z`), fuse `{a, b}` into 1 multi-linear launch (-48 launches/step).
                bool ab_multi2 = false;
                if (q4_w9_gdn_multi4 && T <= 16u &&
                    (L.f2_gdn_a.kind == FitqStorageKind::Packed || L.f2_gdn_a.kind == FitqStorageKind::Plain8) &&
                    same_multi_cfg(L.f2_gdn_a, L.f2_gdn_b)) {
                    const void* sg = L.f2_gdn_a.rot_in > 1u ? L.f2_gdn_a.sign_in.dev_ptr : nullptr;
                    if (!(have_q && sg == q_sign && L.f2_gdn_a.rot_in == q_rot && L.f2_gdn_a.cols == q_cols)) {
                        kernels::launch_fitq2_rotate_quant_a8_b128(
                            s.native_handle(), x.dev_ptr, sg, w.fitq_a_i8.dev_ptr, w.fitq2_scale_blk.dev_ptr,
                            w.fitq2_wsuma.dev_ptr, T, L.f2_gdn_a.cols, L.f2_gdn_a.rot_in, cfg_.fitq2_a8_block_size);
                        have_q = true;
                        q_sign = sg;
                        q_rot  = L.f2_gdn_a.rot_in;
                        q_cols = L.f2_gdn_a.cols;
                    }
                    const kernels::Fitq2DenseMultiTarget tg_ab[2] = {
                        {L.f2_gdn_a.payload.dev_ptr, L.f2_gdn_a.s_row.dev_ptr,
                         L.f2_gdn_a.rot_out > 1u ? L.f2_gdn_a.out_signs.dev_ptr : nullptr, a.dev_ptr,
                         L.f2_gdn_a.rows, L.f2_gdn_a.unit, false, L.f2_gdn_a.rot_out},
                        {L.f2_gdn_b.payload.dev_ptr, L.f2_gdn_b.s_row.dev_ptr,
                         L.f2_gdn_b.rot_out > 1u ? L.f2_gdn_b.out_signs.dev_ptr : nullptr, b.dev_ptr,
                         L.f2_gdn_b.rows, L.f2_gdn_b.unit, false, L.f2_gdn_b.rot_out},
                    };
                    ab_multi2 = kernels::launch_fitq2_p31_dense_multi_dec(
                        s.native_handle(), w.fitq_a_i8.dev_ptr, w.fitq2_scale_blk.dev_ptr, w.fitq2_wsuma.dev_ptr, tg_ab,
                        2u, T, L.f2_gdn_a.cols, L.f2_gdn_a.rot_out, cfg_.fitq2_a8_block_size, L.f2_gdn_a.kind,
                        L.f2_gdn_a.code);
                }
                if (!ab_multi2) {
                    Q4_TRY(fitq2_proj(L.f2_gdn_a, a, d_exact || nv < kBlasLtMinN));
                    Q4_TRY(fitq2_proj(L.f2_gdn_b, b, d_exact || nv < kBlasLtMinN));
                }
            }
        } else if (cfg_.is_fitq) {
            bool        have_q    = aq_p30w2.fused;
            const void* q_sign    = have_q ? (aq_p30w2.rq.rot_in > 1u ? aq_p30w2.rq.sign_in.dev_ptr : nullptr) : nullptr;
            uint32_t    q_rot     = have_q ? aq_p30w2.rq.rot_in : 0u;
            uint32_t    q_cols    = have_q ? H_ : 0u;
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
            if (L.f_gdn_qkvz.valid() && L.f_gdn_qkvz.rows == cc + vd && (cc & 127u) == 0u) {
                const void* sg     = L.f_gdn_qkvz.rot_in > 1u ? L.f_gdn_qkvz.sign_in.dev_ptr : nullptr;
                const bool  reuse0 = have_q && sg == q_sign && L.f_gdn_qkvz.rot_in == q_rot && L.f_gdn_qkvz.cols == q_cols;
                Q4_TRY(linear_fitq(r, x, L.f_gdn_qkvz, qkv, T, /*out_is_f32=*/false, d_exact, reuse0, &z, cc));
                have_q = true;
                q_sign = sg;
                q_rot  = L.f_gdn_qkvz.rot_in;
                q_cols = L.f_gdn_qkvz.cols;
            } else {
                Q4_TRY(fitq_proj(L.f_gdn_qkv, qkv, d_exact));
                Q4_TRY(fitq_proj(L.f_gdn_z, z, d_exact));
            }
            // gdn_in_a / gdn_in_b (N = 32 / TP): tiny N never goes to hipBLASLt / WMMA (see kBlasLtMinN).
            if (L.f_gdn_a.kind == FitqStorageKind::Exact && L.f_gdn_b.kind == FitqStorageKind::Exact &&
                T <= 16u && (H_ & 7u) == 0u) {
                if (can_defer_ab(L.f_gdn_a.exact_bf16, L.f_gdn_b.exact_bf16)) {
                    ab_wa      = L.f_gdn_a.exact_bf16;
                    ab_wb      = L.f_gdn_b.exact_bf16;
                    ab_pending = true;
                } else {
                    Q4_TRY(launch_q4_gdn_ab_bf16(s, x, L.f_gdn_a.exact_bf16, L.f_gdn_b.exact_bf16, a, b, T, nv, H_));
                }
            } else {
                Q4_TRY(fitq_proj(L.f_gdn_a, a, d_exact || nv < kBlasLtMinN));  // exact BF16 (tiny) unless quantized
                Q4_TRY(fitq_proj(L.f_gdn_b, b, d_exact || nv < kBlasLtMinN));
            }
        } else if (cfg_.is_exl3) {
            // [P14-W1] qkv + z read the same x with the same K: ONE multi-projection W4A8 launch pair (0-bit-diff vs two
            // `launch_exl3_w4a8_dense` calls). Falls through to the per-projection path otherwise.
            void* const gdn_w4ws = (exl3_w4a8_enabled() && T <= 63u && T <= exl3_w4a8_dense_max_m() &&
                                    !L.e_gdn_qkv.exact && !L.e_gdn_z.exact && L.e_gdn_qkv.valid() && L.e_gdn_z.valid())
                                       ? exl3_w4a8_ws_for(w.exl3_w4a8_ws, w.exl3_w_f16, T, H_, std::max(cc, vd))
                                       : nullptr;
            bool ab_done = false;
            if (gdn_w4ws != nullptr) {
                const kernels::Exl3W4A8MultiTarget tg[2] = {{exl3_view(L.e_gdn_qkv), qkv.dev_ptr, false},
                                                            {exl3_view(L.e_gdn_z), z.dev_ptr, false}};
                if (q4_gdn_ab_hadq_w14_enabled() && T <= 16u && H_ == 2048u && L.e_gdn_a.exact && L.e_gdn_b.exact &&
                    (H_ & 7u) == 0u && L.e_gdn_qkv.codebook == 3u && L.e_gdn_z.codebook == 3u &&
                    L.e_gdn_qkv.k_bits == L.e_gdn_z.k_bits &&
                    (L.e_gdn_qkv.k_bits == 4u || L.e_gdn_qkv.k_bits == 5u || L.e_gdn_qkv.k_bits == 6u ||
                     L.e_gdn_qkv.k_bits == 8u) &&
                    L.e_gdn_qkv.suh.dev_ptr == L.e_gdn_z.suh.dev_ptr && L.e_gdn_qkv.suh.dev_ptr != nullptr) {
                    uint64_t done_off = 0u, a_i8_off = 0u, a_scale_off = 0u, done_bytes = 0u;
                    kernels::exl3_w4a8_dense_ws_a_offsets(T, H_, &done_off, &a_i8_off, &a_scale_off, &done_bytes);
                    const DeviceView ws_view{gdn_w4ws, kernels::exl3_w4a8_dense_ws_bytes(T, H_, std::max(cc, vd))};
                    Q4_TRY(launch_q4_gdn_ab_had_quant_w14(s, x, L.e_gdn_a.exact_bf16, L.e_gdn_b.exact_bf16,
                                                          L.e_gdn_qkv.suh, a, b, ws_view, T, nv, H_, a_i8_off,
                                                          a_scale_off, done_off, done_bytes));
                    if (!kernels::launch_exl3_w4a8_dense_multi_preq(s.native_handle(), tg, 2u, gdn_w4ws, T, 0u,
                                                                    /*force_simt=*/false)) {
                        kernels::launch_exl3_w4a8_dense_preq(s.native_handle(), tg[0].w, tg[0].y_out, gdn_w4ws, T,
                                                             false, exl3_w4a8_wmma_min_m(), /*force_simt=*/false);
                        kernels::launch_exl3_w4a8_dense_preq(s.native_handle(), tg[1].w, tg[1].y_out, gdn_w4ws, T,
                                                             false, exl3_w4a8_wmma_min_m(), /*force_simt=*/false);
                    }
                    ab_done = true;
                } else {
                    kernels::launch_exl3_w4a8_dense_multi(s.native_handle(), x.dev_ptr, tg, 2u, gdn_w4ws, T,
                                                          exl3_w4a8_wmma_min_m(), /*force_simt=*/false);
                }
            } else {
                Q4_TRY(linear_exl3(r, x, L.e_gdn_qkv, qkv, T, false, d_exact));
                Q4_TRY(linear_exl3(r, x, L.e_gdn_z, z, T, false, d_exact));
            }
            // gdn_in_a / gdn_in_b (N = 32 / TP): tiny N is stored exact BF16 and never goes to hipBLASLt / the EXL3 GEMM.
            if (ab_done) {
                // launch_q4_gdn_ab_had_quant_w14 already wrote `a` and `b`.
            } else if (L.e_gdn_a.exact && L.e_gdn_b.exact && T <= 16u && (H_ & 7u) == 0u) {
                if (can_defer_ab(L.e_gdn_a.exact_bf16, L.e_gdn_b.exact_bf16)) {
                    ab_wa      = L.e_gdn_a.exact_bf16;
                    ab_wb      = L.e_gdn_b.exact_bf16;
                    ab_pending = true;
                } else {
                    Q4_TRY(launch_q4_gdn_ab_bf16(s, x, L.e_gdn_a.exact_bf16, L.e_gdn_b.exact_bf16, a, b, T, nv, H_));
                }
            } else {
                Q4_TRY(linear_exl3(r, x, L.e_gdn_a, a, T, false, d_exact || nv < kBlasLtMinN));
                Q4_TRY(linear_exl3(r, x, L.e_gdn_b, b, T, false, d_exact || nv < kBlasLtMinN));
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
                if (can_defer_ab(L.gdn_in_a, L.gdn_in_b)) {
                    ab_wa      = L.gdn_in_a;
                    ab_wb      = L.gdn_in_b;
                    ab_pending = true;
                } else {
                    Q4_TRY(launch_q4_gdn_ab_bf16(s, x, L.gdn_in_a, L.gdn_in_b, a, b, T, nv, H_));
                }
            } else {
                // Tiny N (TP=2: 16, TP=1: 32): SIMT GEMV (always valid, <= 128 KiB of weights) instead of a hipBLASLt
                // launch that can fail algo selection and is pure launch overhead at M = 16.
                Q4_TRY(linear_bf16(r, x, L.gdn_in_a, a, T, nv, H_, false, d_exact || nv < kBlasLtMinN));
                Q4_TRY(linear_bf16(r, x, L.gdn_in_b, b, T, nv, H_, false, d_exact || nv < kBlasLtMinN));
            }
        }
        const SlotStateView st = pool_->gdn_state(r, lo);
        auto flush_ab = [&]() -> Status {
            if (!ab_pending) return Status::Ok();
            ab_pending = false;
            return launch_q4_gdn_ab_bf16(s, x, ab_wa, ab_wb, a, b, T, nv, H_);
        };
        const bool w14_exl3_eligible =
            cfg_.is_exl3 && q4_gated_rms_hadq_w14_enabled() && exl3_w4a8_enabled() && !L.e_gdn_out.exact &&
            L.e_gdn_out.valid() && L.e_gdn_out.codebook == 3u &&
            (L.e_gdn_out.k_bits == 4u || L.e_gdn_out.k_bits == 5u || L.e_gdn_out.k_bits == 6u ||
             L.e_gdn_out.k_bits == 8u) &&
            T <= exl3_w4a8_dense_max_m() && (nv == 16u || nv == 32u) && L.e_gdn_out.K == vd &&
            L.e_gdn_out.N == H_ && (H_ & 127u) == 0u;
        void* const w4ws_out = w14_exl3_eligible ? exl3_w4a8_ws_for(w.exl3_w4a8_ws, w.exl3_w_f16, T, vd, H_) : nullptr;
        const bool gdn_out_blaslt =
            cfg_.is_fitq2 && !d_exact && T >= 256u && L.f2_gdn_out.valid() &&
            ((!w.fitq2_pf_w_fp8.empty() &&
              w.fitq2_pf_w_fp8.find(L.f2_gdn_out.payload.dev_ptr) != w.fitq2_pf_w_fp8.end()) ||
             (!w.fitq2_pf_w_bf16.empty() &&
              w.fitq2_pf_w_bf16.find(L.f2_gdn_out.payload.dev_ptr) != w.fitq2_pf_w_bf16.end()));
        const bool fitq2_gdn_rms_eligible =
            cfg_.is_fitq2 && !gdn_out_blaslt && q4_gdn_rms_fitq_p17_enabled() && L.f2_gdn_out.valid() &&
            (L.f2_gdn_out.kind == FitqStorageKind::Plain8 || L.f2_gdn_out.kind == FitqStorageKind::Packed) &&
            L.f2_gdn_out.cols == vd && L.f2_gdn_out.rot_in == 128u && L.f2_gdn_out.sign_in.valid() &&
            cfg_.fitq2_a8_block_size == 128u && (nv == 16u || nv == 32u);
        Q4GdnFitq2PreqOut f2_preq{};
        if (fitq2_gdn_rms_eligible && qwen4_gdn_w9_fitq2_fuse_enabled() && w.gdn_p28_ticket.valid() &&
            w.gdn_p28_ticket.size >= uint64_t(T) * 4u) {
            f2_preq.z             = z;
            f2_preq.norm_w        = L.gdn_norm_w;
            f2_preq.sign_in_u32   = L.f2_gdn_out.sign_in;
            f2_preq.a_i8_out      = w.fitq_a_i8;
            f2_preq.scale_blk_out = w.fitq2_scale_blk;
            f2_preq.wsuma_out     = w.fitq2_wsuma;
            f2_preq.eps           = eps;
            f2_preq.ticket        = w.gdn_p28_ticket.slice(0, uint64_t(T) * 4u);
        }
        bool        gdn_preq_done       = false;
        bool        gdn_fitq2_preq_done = false;
        if (ex.tree) {
            // [P25] tree step: ONE tree-capable fused conv + qk-norm + recurrent launch whatever the T1 / W12 / conv-MT knobs say
            // (row i starts from parent[i]'s conv / S record; the per-row FP32 body is k_gdn_fused_mt_step's).
            if (ab_pending && gdn_ab_mt_step_p18_supported(w.batch, d, x, ab_wa, ab_wb, H_)) {
                ab_pending = false;
                Q4_TRY(launch_gdn_tree_mt_step_p25(s, w.batch, d, w.tree_desc, qkv, DeviceView{}, DeviceView{}, x, ab_wa, ab_wb,
                                                   H_, L.gdn_conv_w, L.gdn_A_log, L.gdn_dt_bias, pool_->gdn_conv(r, lo), st, o));
            } else {
                Q4_TRY(flush_ab());
                Q4_TRY(launch_gdn_tree_mt_step_p25(s, w.batch, d, w.tree_desc, qkv, a, b, DeviceView{}, DeviceView{},
                                                   DeviceView{}, H_, L.gdn_conv_w, L.gdn_A_log, L.gdn_dt_bias,
                                                   pool_->gdn_conv(r, lo), st, o));
            }
        } else if (ex.recurrent && T == ex.num_seqs && q4_gdn_fused_t1_enabled()) {
            Q4GdnPreqOut preq{};
            if (w4ws_out != nullptr && qwen4_gdn_p28_enabled() && w.gdn_p28_ticket.valid() &&
                w.gdn_p28_ticket.size >= uint64_t(T) * 4u) {
                uint64_t done_off = 0u, a_i8_off = 0u, a_scale_off = 0u, done_bytes = 0u;
                kernels::exl3_w4a8_dense_ws_a_offsets(T, vd, &done_off, &a_i8_off, &a_scale_off, &done_bytes);
                preq.z           = z;
                preq.norm_w      = L.gdn_norm_w;
                preq.suh_f16     = L.e_gdn_out.suh;
                preq.dense_ws    = DeviceView{w4ws_out, kernels::exl3_w4a8_dense_ws_bytes(T, vd, H_)};
                preq.a_i8_off    = a_i8_off;
                preq.a_scale_off = a_scale_off;
                preq.done_off    = done_off;
                preq.done_bytes  = done_bytes;
                preq.eps         = eps;
                preq.ticket      = w.gdn_p28_ticket.slice(0, uint64_t(T) * 4u);
            }
            if (ab_pending && gdn_ab_t1_step_p18_supported(w.batch, d, x, ab_wa, ab_wb, H_)) {
                if (preq.valid()) {
                    Q4_TRY(launch_gdn_ab_t1_step_p18(s, w.batch, d, x, ab_wa, ab_wb, H_, qkv, L.gdn_conv_w, L.gdn_A_log,
                                                     L.gdn_dt_bias, pool_->gdn_conv(r, lo), st, o, preq));
                    gdn_preq_done = true;
                } else if (f2_preq.valid()) {
                    Q4_TRY(launch_gdn_ab_t1_step_p18(s, w.batch, d, x, ab_wa, ab_wb, H_, qkv, L.gdn_conv_w, L.gdn_A_log,
                                                     L.gdn_dt_bias, pool_->gdn_conv(r, lo), st, o, f2_preq));
                    gdn_fitq2_preq_done = true;
                } else {
                    Q4_TRY(launch_gdn_ab_t1_step_p18(s, w.batch, d, x, ab_wa, ab_wb, H_, qkv, L.gdn_conv_w, L.gdn_A_log,
                                                     L.gdn_dt_bias, pool_->gdn_conv(r, lo), st, o));
                }
            } else {
                Q4_TRY(flush_ab());
                if (preq.valid()) {
                    Q4_TRY(launch_gdn_fused_t1_step(s, w.batch, d, qkv, a, b, L.gdn_conv_w, L.gdn_A_log, L.gdn_dt_bias,
                                                    pool_->gdn_conv(r, lo), st, o, preq));
                    gdn_preq_done = true;
                } else if (f2_preq.valid()) {
                    Q4_TRY(launch_gdn_fused_t1_step(s, w.batch, d, qkv, a, b, L.gdn_conv_w, L.gdn_A_log, L.gdn_dt_bias,
                                                    pool_->gdn_conv(r, lo), st, o, f2_preq));
                    gdn_fitq2_preq_done = true;
                } else {
                    Q4_TRY(launch_gdn_fused_t1_step(s, w.batch, d, qkv, a, b, L.gdn_conv_w, L.gdn_A_log, L.gdn_dt_bias,
                                                    pool_->gdn_conv(r, lo), st, o));
                }
            }
        } else if (ex.recurrent && q4_gdn_fuse_conv_mt_enabled() && gdn_fused_mt_step_supported(w.batch, d)) {
            // [P15-W2] decode / verify / MTP with 1 <= T <= 16 total tokens (nv / nk in {1, 2}) not on the T=1-per-seq
            // kernel: conv1d + qk-norm + recurrent step in ONE launch (0-bit-diff vs the conv-only + from_conv pair below;
            // the conv scratch is unused when fused). Everything else keeps the separate-launch chains below.
            Q4GdnPreqOut mt_preq{};
            if (w4ws_out != nullptr && qwen4_gdn_mt_preq_p29_enabled() && w.gdn_p28_ticket.valid() &&
                w.gdn_p28_ticket.size >= uint64_t(T) * 4u) {
                uint64_t done_off = 0u, a_i8_off = 0u, a_scale_off = 0u, done_bytes = 0u;
                kernels::exl3_w4a8_dense_ws_a_offsets(T, vd, &done_off, &a_i8_off, &a_scale_off, &done_bytes);
                mt_preq.z           = z;
                mt_preq.norm_w      = L.gdn_norm_w;
                mt_preq.suh_f16     = L.e_gdn_out.suh;
                mt_preq.dense_ws    = DeviceView{w4ws_out, kernels::exl3_w4a8_dense_ws_bytes(T, vd, H_)};
                mt_preq.a_i8_off    = a_i8_off;
                mt_preq.a_scale_off = a_scale_off;
                mt_preq.done_off    = done_off;
                mt_preq.done_bytes  = done_bytes;
                mt_preq.eps         = eps;
                mt_preq.ticket      = w.gdn_p28_ticket.slice(0, uint64_t(T) * 4u);
            }
            if (ab_pending && gdn_ab_mt_step_p18_supported(w.batch, d, x, ab_wa, ab_wb, H_)) {
                if (mt_preq.valid()) {
                    Q4_TRY(launch_gdn_ab_mt_step_p18(s, w.batch, d, x, ab_wa, ab_wb, H_, qkv, L.gdn_conv_w, L.gdn_A_log,
                                                     L.gdn_dt_bias, pool_->gdn_conv(r, lo), st, o, mt_preq));
                    gdn_preq_done = true;
                } else if (f2_preq.valid()) {
                    Q4_TRY(launch_gdn_ab_mt_step_p18(s, w.batch, d, x, ab_wa, ab_wb, H_, qkv, L.gdn_conv_w, L.gdn_A_log,
                                                     L.gdn_dt_bias, pool_->gdn_conv(r, lo), st, o, f2_preq));
                    gdn_fitq2_preq_done = true;
                } else {
                    Q4_TRY(launch_gdn_ab_mt_step_p18(s, w.batch, d, x, ab_wa, ab_wb, H_, qkv, L.gdn_conv_w, L.gdn_A_log,
                                                     L.gdn_dt_bias, pool_->gdn_conv(r, lo), st, o));
                }
            } else {
                Q4_TRY(flush_ab());
                if (mt_preq.valid()) {
                    Q4_TRY(launch_gdn_fused_mt_step(s, w.batch, d, qkv, a, b, L.gdn_conv_w, L.gdn_A_log, L.gdn_dt_bias,
                                                    pool_->gdn_conv(r, lo), st, o,
                                                    w.g_ws.slice(0, gdn_conv_workspace_bytes(T, d)), mt_preq));
                    gdn_preq_done = true;
                } else if (f2_preq.valid()) {
                    Q4_TRY(launch_gdn_fused_mt_step(s, w.batch, d, qkv, a, b, L.gdn_conv_w, L.gdn_A_log, L.gdn_dt_bias,
                                                    pool_->gdn_conv(r, lo), st, o,
                                                    w.g_ws.slice(0, gdn_conv_workspace_bytes(T, d)), f2_preq));
                    gdn_fitq2_preq_done = true;
                } else {
                    Q4_TRY(launch_gdn_fused_mt_step(s, w.batch, d, qkv, a, b, L.gdn_conv_w, L.gdn_A_log, L.gdn_dt_bias,
                                                    pool_->gdn_conv(r, lo), st, o,
                                                    w.g_ws.slice(0, gdn_conv_workspace_bytes(T, d))));
                }
            }
        } else if (ex.recurrent && q4_gdn_fuse_qknorm_enabled()) {
            Q4_TRY(flush_ab());
            // [P14b] decode / verify not on the fused T=1 kernel: conv half, then the recurrent step that applies the
            // q / k L2-norm + beta / g itself from the conv output (0-bit-diff vs conv_qk_beta_g + recurrent_step; no
            // k_gdn_qk_norm launch and no F32 q / k / v / beta / g round trip).
            const DeviceView conv_out = w.g_ws.slice(0, gdn_conv_workspace_bytes(T, d));
            Q4_TRY(launch_gdn_conv_only(s, w.batch, d, qkv, L.gdn_conv_w, pool_->gdn_conv(r, lo), conv_out));
            Q4_TRY(launch_gdn_recurrent_step_from_conv(s, w.batch, d, conv_out, a, b, L.gdn_A_log, L.gdn_dt_bias, st, o));
        } else {
            Q4_TRY(flush_ab());
            Q4_TRY(launch_gdn_conv_qk_beta_g(s, w.batch, d, qkv, a, b, L.gdn_conv_w, L.gdn_A_log, L.gdn_dt_bias,
                                             pool_->gdn_conv(r, lo), q, k, v, be, g,
                                             w.g_ws.slice(0, gdn_conv_workspace_bytes(T, d))));
            if (ex.recurrent) Q4_TRY(launch_gdn_recurrent_step(s, w.batch, d, q, k, v, be, g, st, o));
            else {
                // [P16-W13] launch_gdn_conv_qk_beta_g repeat_interleave's q / k by nv / nk: KV-head pair prep is exact.
                GdnDims d_prep = d;
                d_prep.qk_repeated_by_ratio = true;
                Q4_TRY(launch_gdn_chunk64_prefill(s, w.batch, d_prep, q, k, v, be, g, st, o,
                                                  w.g_chunk_ws.slice(0, gdn_chunk64_workspace_bytes(T, d))));
            }
        }
        if (w4ws_out != nullptr) {
            if (!gdn_preq_done) {
                if (kernels::launch_exl3_w4a8_gdn_out_fused_p29w3(
                        s.native_handle(), exl3_view(L.e_gdn_out), o.dev_ptr, z.dev_ptr, L.gdn_norm_w.dev_ptr,
                        yp.dev_ptr, w4ws_out, T, nv, eps, /*out_is_f32=*/true, exl3_w4a8_wmma_min_m(),
                        /*force_simt=*/false)) {
                    return Status::Ok();
                }
                uint64_t done_off = 0u, a_i8_off = 0u, a_scale_off = 0u, done_bytes = 0u;
                kernels::exl3_w4a8_dense_ws_a_offsets(T, vd, &done_off, &a_i8_off, &a_scale_off, &done_bytes);
                const DeviceView ws_view{w4ws_out, kernels::exl3_w4a8_dense_ws_bytes(T, vd, H_)};
                Q4_TRY(launch_gated_rmsnorm_had_quant_w14(s, o, z, L.gdn_norm_w, L.e_gdn_out.suh, ws_view, T, nv, eps,
                                                          a_i8_off, a_scale_off, done_off, done_bytes));
            }
            kernels::launch_exl3_w4a8_dense_preq(s.native_handle(), exl3_view(L.e_gdn_out), yp.dev_ptr, w4ws_out, T,
                                                 /*out_is_f32=*/true, exl3_w4a8_wmma_min_m(),
                                                 /*force_simt=*/false);
            return Status::Ok();
        }
        if (fitq2_gdn_rms_eligible) {
            if (!gdn_fitq2_preq_done) {
                Q4_TRY(launch_q4_gdn_gated_rmsnorm_fitq2_quant(s, o, z, L.gdn_norm_w, L.f2_gdn_out.sign_in, w.fitq_a_i8,
                                                               w.fitq2_scale_blk, w.fitq2_wsuma, T, nv, eps));
            }
            if (opts_.tp == 2u && ex.recurrent && d_exact && T <= 8u && p2p_fuse_write_norm_enabled(T, H_, hc_) &&
                kernels::fitq2_p32_dense_p2p_enabled() && w.fitq_splitk.size >= kernels::kFitqDenseSplitkScratchBytes) {
                kernels::Fitq2DenseParams dp{};
                dp.M             = T;
                dp.N             = L.f2_gdn_out.rows;
                dp.K             = L.f2_gdn_out.cols;
                dp.rot_in        = L.f2_gdn_out.rot_in;
                dp.rot_out       = L.f2_gdn_out.rot_out;
                dp.a8_block_size = cfg_.fitq2_a8_block_size;
                dp.unit          = L.f2_gdn_out.unit;
                dp.kind          = L.f2_gdn_out.kind;
                dp.code          = L.f2_gdn_out.code;
                dp.out_is_f32    = true;
                if (kernels::fitq2_p32_dense_p2p_dec_eligible(dp, p2p_state(r, uint64_t(T) * H_), hc_)) {
                    P32DenseP2PDeferred dd{};
                    dd.a_i8      = w.fitq_a_i8.dev_ptr;
                    dd.scale_blk = w.fitq2_scale_blk.dev_ptr;
                    dd.wsuma     = w.fitq2_wsuma.dev_ptr;
                    dd.w_payload = L.f2_gdn_out.payload.dev_ptr;
                    dd.s_row     = L.f2_gdn_out.s_row.dev_ptr;
                    dd.out_signs = L.f2_gdn_out.rot_out > 1u ? L.f2_gdn_out.out_signs.dev_ptr : nullptr;
                    dd.params    = dp;
                    tl_hc_fuse.pending_dense_p32[r & 1u]     = dd;
                    tl_hc_fuse.has_pending_dense_p32[r & 1u] = true;
                    return Status::Ok();
                }
            }
            return linear_fitq2(r, on, L.f2_gdn_out, yp, T, /*out_is_f32=*/true, d_exact, /*reuse_quant=*/true);
        }
        if (cfg_.is_fitq && q4_gdn_rms_fitq_p17_enabled() && L.f_gdn_out.valid() &&
            (L.f_gdn_out.kind == FitqStorageKind::Plain8 || L.f_gdn_out.kind == FitqStorageKind::Packed) &&
            L.f_gdn_out.cols == vd && L.f_gdn_out.rot_in == 2048u && L.f_gdn_out.sign_in.valid() &&
            (nv == 16u || nv == 32u)) {
            Q4_TRY(launch_q4_gdn_gated_rmsnorm_fitq_quant_p17(s, o, z, L.gdn_norm_w, L.f_gdn_out.sign_in, w.fitq_a_i8,
                                                              w.fitq_amax, w.fitq_suma, T, nv, eps));
            return linear_fitq(r, on, L.f_gdn_out, yp, T, /*out_is_f32=*/true, d_exact, /*reuse_quant=*/true);
        }
        Q4_TRY(launch_gated_rmsnorm_bf16(s, o, z, L.gdn_norm_w, on, T * nv, kQ4GdnHeadDim, eps));
        if (cfg_.is_fitq2) return linear_fitq2(r, on, L.f2_gdn_out, yp, T, /*out_is_f32=*/true, d_exact);
        if (cfg_.is_fitq) return linear_fitq(r, on, L.f_gdn_out, yp, T, /*out_is_f32=*/true, d_exact);
        if (cfg_.is_exl3) return linear_exl3(r, on, L.e_gdn_out, yp, T, /*out_is_f32=*/true, d_exact);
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
    const bool        qsa      = has_qsa_ && (cfg_.is_fitq2 ? L.f2_idx_qk.valid()
                                                            : cfg_.is_fitq ? L.f_idx_qk.valid()
                                                            : cfg_.is_exl3 ? L.e_idx_qk.valid() : L.idx_qk_proj.valid());
    const uint32_t    iqk_dim  = (kQ4QsaHeads + 1u) * kQ4QsaHeadDim;
    const DeviceView  iqk      = qsa ? rows_of(w.a_iqk, T, uint64_t(iqk_dim) * 2u) : DeviceView{};
    if (cfg_.is_fitq2) {
        bool        have_q   = aq_p30w2.fused;
        bool        have_fp8 = false;
        const void* q_sign   = have_q ? (aq_p30w2.rq.rot_in > 1u ? aq_p30w2.rq.sign_in.dev_ptr : nullptr) : nullptr;
        uint32_t    q_rot    = have_q ? aq_p30w2.rq.rot_in : 0u;
        uint32_t    q_cols   = have_q ? H_ : 0u;
        auto fitq2_proj = [&](const Qwen4Fitq2Linear& wlin, const DeviceView& dst) {
            const bool quantized = wlin.kind == FitqStorageKind::Plain8 || wlin.kind == FitqStorageKind::Packed;
            const bool fp8_pf    = quantized && !d_exact && T >= 256u && !w.fitq2_pf_w_fp8.empty() &&
                                w.fitq2_pf_w_fp8.find(wlin.payload.dev_ptr) != w.fitq2_pf_w_fp8.end();
            const bool bf16_pf   = !fp8_pf && quantized && !d_exact && T >= 256u && !w.fitq2_pf_w_bf16.empty() &&
                                 w.fitq2_pf_w_bf16.find(wlin.payload.dev_ptr) != w.fitq2_pf_w_bf16.end();
            if (fp8_pf) {
                const bool reuse = have_fp8 && wlin.cols == q_cols;
                have_fp8         = true;
                have_q           = false;
                q_cols           = wlin.cols;
                return linear_fitq2(r, x, wlin, dst, T, false, d_exact, reuse);
            }
            const void* sg    = wlin.rot_in > 1u ? wlin.sign_in.dev_ptr : nullptr;
            const bool  reuse = !bf16_pf && quantized && have_q && sg == q_sign && wlin.rot_in == q_rot && wlin.cols == q_cols;
            if (quantized && !bf16_pf && !reuse) {
                have_q   = true;
                have_fp8 = false;
                q_sign   = sg;
                q_rot    = wlin.rot_in;
                q_cols   = wlin.cols;
            }
            return linear_fitq2(r, x, wlin, dst, T, false, d_exact, reuse);
        };
        // Fused 1-launch `q + k + v (+ idx_qk)` when all share `x`, `sign_in`, `rot_in`, `rot_out`, `kind`, `code` (chunked at 8 for `rows_exact` 0-bit-diff!).
        bool multi_done = false;
        auto same_cfg = [](const Qwen4Fitq2Linear& a, const Qwen4Fitq2Linear& b) {
            return b.valid() && b.kind == a.kind && b.code == a.code && b.rot_in == a.rot_in && b.rot_out == a.rot_out &&
                   b.cols == a.cols && (a.rot_in <= 1u || b.sign_in.dev_ptr == a.sign_in.dev_ptr);
        };
        if (d_exact && L.f2_q.valid() &&
            (L.f2_q.kind == FitqStorageKind::Packed || L.f2_q.kind == FitqStorageKind::Plain8) &&
            same_cfg(L.f2_q, L.f2_k) && same_cfg(L.f2_q, L.f2_v) && (!qsa || same_cfg(L.f2_q, L.f2_idx_qk))) {
            const void* sg = L.f2_q.rot_in > 1u ? L.f2_q.sign_in.dev_ptr : nullptr;
            if (!(have_q && sg == q_sign && L.f2_q.rot_in == q_rot && L.f2_q.cols == q_cols)) {
                kernels::launch_fitq2_rotate_quant_a8_b128(
                    s.native_handle(), x.dev_ptr, sg, w.fitq_a_i8.dev_ptr, w.fitq2_scale_blk.dev_ptr,
                    w.fitq2_wsuma.dev_ptr, T, L.f2_q.cols, L.f2_q.rot_in, cfg_.fitq2_a8_block_size);
                have_q = true;
                q_sign = sg;
                q_rot  = L.f2_q.rot_in;
                q_cols = L.f2_q.cols;
            }
            const uint32_t b_eff    = fitq2_effective_a8_block(L.f2_q.cols, cfg_.fitq2_a8_block_size);
            const uint32_t num_blks = (b_eff > 0u) ? (L.f2_q.cols / b_eff) : 1u;
            const uint32_t step     = kernels::fitq2_p31_dense_dec_enabled()
                                          ? std::min<uint32_t>(kernels::fitq2_p31_dense_dec_max_m(), 16u)
                                          : 8u;
            multi_done              = true;
            for (uint32_t c0 = 0u; c0 < T; c0 += step) {
                const uint32_t cm = std::min(step, T - c0);
                kernels::Fitq2DenseMultiTarget tg[4] = {
                    {L.f2_q.payload.dev_ptr, L.f2_q.s_row.dev_ptr, L.f2_q.rot_out > 1u ? L.f2_q.out_signs.dev_ptr : nullptr,
                     static_cast<uint8_t*>(qg.dev_ptr) + uint64_t(c0) * L.f2_q.rows * 2u, L.f2_q.rows, L.f2_q.unit, false},
                    {L.f2_k.payload.dev_ptr, L.f2_k.s_row.dev_ptr, L.f2_k.rot_out > 1u ? L.f2_k.out_signs.dev_ptr : nullptr,
                     static_cast<uint8_t*>(kr.dev_ptr) + uint64_t(c0) * L.f2_k.rows * 2u, L.f2_k.rows, L.f2_k.unit, false},
                    {L.f2_v.payload.dev_ptr, L.f2_v.s_row.dev_ptr, L.f2_v.rot_out > 1u ? L.f2_v.out_signs.dev_ptr : nullptr,
                     static_cast<uint8_t*>(vr.dev_ptr) + uint64_t(c0) * L.f2_v.rows * 2u, L.f2_v.rows, L.f2_v.unit, false},
                    {},
                };
                uint32_t nt = 3u;
                if (qsa) {
                    tg[3] = {L.f2_idx_qk.payload.dev_ptr, L.f2_idx_qk.s_row.dev_ptr,
                             L.f2_idx_qk.rot_out > 1u ? L.f2_idx_qk.out_signs.dev_ptr : nullptr,
                             static_cast<uint8_t*>(iqk.dev_ptr) + uint64_t(c0) * L.f2_idx_qk.rows * 2u,
                             L.f2_idx_qk.rows, L.f2_idx_qk.unit, false};
                    nt = 4u;
                }
                if (kernels::launch_fitq2_p31_dense_multi_dec(
                        s.native_handle(),
                        static_cast<const int8_t*>(w.fitq_a_i8.dev_ptr) + uint64_t(c0) * L.f2_q.cols,
                        static_cast<const float*>(w.fitq2_scale_blk.dev_ptr) + uint64_t(c0) * num_blks,
                        static_cast<const float*>(w.fitq2_wsuma.dev_ptr) + c0, tg, nt, cm,
                        L.f2_q.cols, L.f2_q.rot_out, cfg_.fitq2_a8_block_size, L.f2_q.kind, L.f2_q.code)) {
                    continue;
                }
                if (cm > 8u || !kernels::launch_fitq2_dense_multi_a8_simt(
                        s.native_handle(),
                        static_cast<const int8_t*>(w.fitq_a_i8.dev_ptr) + uint64_t(c0) * L.f2_q.cols,
                        static_cast<const float*>(w.fitq2_scale_blk.dev_ptr) + uint64_t(c0) * num_blks,
                        static_cast<const float*>(w.fitq2_wsuma.dev_ptr) + c0, tg, nt, cm,
                        L.f2_q.cols, L.f2_q.rot_out, cfg_.fitq2_a8_block_size, L.f2_q.kind, L.f2_q.code,
                        w.fitq_splitk.dev_ptr, w.fitq_splitk.size)) {
                    multi_done = false;
                    break;
                }
            }
        } else if (!d_exact && T >= fitq_wmma_min_m() && T <= 16u && L.f2_q.valid() &&
                   (L.f2_q.kind == FitqStorageKind::Packed || L.f2_q.kind == FitqStorageKind::Plain8) &&
                   same_cfg(L.f2_q, L.f2_k) && same_cfg(L.f2_q, L.f2_v) && (!qsa || same_cfg(L.f2_q, L.f2_idx_qk))) {
            const void* sg = L.f2_q.rot_in > 1u ? L.f2_q.sign_in.dev_ptr : nullptr;
            if (!(have_q && sg == q_sign && L.f2_q.rot_in == q_rot && L.f2_q.cols == q_cols)) {
                kernels::launch_fitq2_rotate_quant_a8_b128(
                    s.native_handle(), x.dev_ptr, sg, w.fitq_a_i8.dev_ptr, w.fitq2_scale_blk.dev_ptr,
                    w.fitq2_wsuma.dev_ptr, T, L.f2_q.cols, L.f2_q.rot_in, cfg_.fitq2_a8_block_size);
                have_q = true;
                q_sign = sg;
                q_rot  = L.f2_q.rot_in;
                q_cols = L.f2_q.cols;
            }
            kernels::Fitq2DenseMultiTarget tg[4] = {
                {L.f2_q.payload.dev_ptr, L.f2_q.s_row.dev_ptr, L.f2_q.rot_out > 1u ? L.f2_q.out_signs.dev_ptr : nullptr,
                 qg.dev_ptr, L.f2_q.rows, L.f2_q.unit, false},
                {L.f2_k.payload.dev_ptr, L.f2_k.s_row.dev_ptr, L.f2_k.rot_out > 1u ? L.f2_k.out_signs.dev_ptr : nullptr,
                 kr.dev_ptr, L.f2_k.rows, L.f2_k.unit, false},
                {L.f2_v.payload.dev_ptr, L.f2_v.s_row.dev_ptr, L.f2_v.rot_out > 1u ? L.f2_v.out_signs.dev_ptr : nullptr,
                 vr.dev_ptr, L.f2_v.rows, L.f2_v.unit, false},
                {},
            };
            uint32_t nt = 3u;
            if (qsa) {
                tg[3] = {L.f2_idx_qk.payload.dev_ptr, L.f2_idx_qk.s_row.dev_ptr,
                         L.f2_idx_qk.rot_out > 1u ? L.f2_idx_qk.out_signs.dev_ptr : nullptr, iqk.dev_ptr,
                         L.f2_idx_qk.rows, L.f2_idx_qk.unit, false};
                nt = 4u;
            }
            static const bool c16_p31_dense_gqa = []() {
                const char* v = std::getenv("MAGNETO_FITQ2_C16_P31_DENSE");
                return !(v != nullptr && v[0] == '0' && v[1] == '\0');
            }();
            if (c16_p31_dense_gqa && T <= kernels::fitq2_p31_dense_dec_max_m()) {
                multi_done = kernels::launch_fitq2_p31_dense_multi_dec(
                    s.native_handle(), w.fitq_a_i8.dev_ptr, w.fitq2_scale_blk.dev_ptr, w.fitq2_wsuma.dev_ptr, tg, nt, T,
                    L.f2_q.cols, L.f2_q.rot_out, cfg_.fitq2_a8_block_size, L.f2_q.kind, L.f2_q.code);
            }
            if (!multi_done) {
                multi_done = kernels::launch_fitq2_dense_multi_a8_wmma(
                    s.native_handle(), w.fitq_a_i8.dev_ptr, w.fitq2_scale_blk.dev_ptr, w.fitq2_wsuma.dev_ptr, tg, nt, T,
                    L.f2_q.cols, L.f2_q.rot_out, cfg_.fitq2_a8_block_size, L.f2_q.kind, L.f2_q.code,
                    w.fitq_splitk.dev_ptr, w.fitq_splitk.size);
            }
        }
        if (!multi_done) {
            Q4_TRY(fitq2_proj(L.f2_q, qg));
            Q4_TRY(fitq2_proj(L.f2_k, kr));
            Q4_TRY(fitq2_proj(L.f2_v, vr));
            if (qsa) Q4_TRY(fitq2_proj(L.f2_idx_qk, iqk));
        }
    } else if (cfg_.is_fitq) {
        bool        have_q    = aq_p30w2.fused;
        const void* q_sign    = have_q ? (aq_p30w2.rq.rot_in > 1u ? aq_p30w2.rq.sign_in.dev_ptr : nullptr) : nullptr;
        uint32_t    q_rot     = have_q ? aq_p30w2.rq.rot_in : 0u;
        uint32_t    q_cols    = have_q ? H_ : 0u;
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
        if (d_exact && (H_ & 7u) == 0u && L.f_k.kind == FitqStorageKind::Exact && L.f_v.kind == FitqStorageKind::Exact &&
            (!qsa || L.f_idx_qk.kind == FitqStorageKind::Exact)) {
            const MultiLinearTarget tg[3] = {
                {L.f_k.exact_bf16, kr, L.f_k.rows},
                {L.f_v.exact_bf16, vr, L.f_v.rows},
                {qsa ? L.f_idx_qk.exact_bf16 : DeviceView{}, iqk, qsa ? L.f_idx_qk.rows : 0u},
            };
            Q4_TRY(launch_q4_multi_linear_bf16(s, x, tg, qsa ? 3u : 2u, T, H_, false));
        } else {
            Q4_TRY(fitq_proj(L.f_k, kr));
            Q4_TRY(fitq_proj(L.f_v, vr));
            if (qsa) Q4_TRY(fitq_proj(L.f_idx_qk, iqk));
        }
    } else if (cfg_.is_exl3) {
        const uint32_t qsa_m = exl3_w4a8_qsa_mask(L.e_q.codebook == 3u);
        const bool     w4_qkv = (qsa_m & 1u) != 0u;
        const bool     w4_idx = (qsa_m & 4u) != 0u;
        // [P14-W1] q/k/v (+ idx_qk when its W4A8 bit is set) share x and K: ONE multi-projection W4A8 launch pair.
        bool idx_done = false;
        bool qkv_done = false;
        if (exl3_w4a8_enabled() && T <= 63u && T <= exl3_w4a8_dense_max_m() && w4_qkv && !L.e_q.exact && !L.e_k.exact &&
            !L.e_v.exact && L.e_q.valid() && L.e_k.valid() && L.e_v.valid()) {
            const bool     idx_in = qsa && w4_idx && !L.e_idx_qk.exact && L.e_idx_qk.valid();
            const uint32_t max_n  = std::max({L.e_q.N, L.e_k.N, L.e_v.N, idx_in ? L.e_idx_qk.N : 0u});
            if (void* const qkv_w4ws = exl3_w4a8_ws_for(w.exl3_w4a8_ws, w.exl3_w_f16, T, H_, max_n)) {
                kernels::Exl3W4A8MultiTarget tg[4] = {{exl3_view(L.e_q), qg.dev_ptr, false},
                                                      {exl3_view(L.e_k), kr.dev_ptr, false},
                                                      {exl3_view(L.e_v), vr.dev_ptr, false},
                                                      {}};
                uint32_t count = 3u;
                if (idx_in) {
                    tg[count++] = {exl3_view(L.e_idx_qk), iqk.dev_ptr, false};
                    idx_done    = true;
                }
                kernels::launch_exl3_w4a8_dense_multi(s.native_handle(), x.dev_ptr, tg, count, qkv_w4ws, T,
                                                      exl3_w4a8_wmma_min_m(), /*force_simt=*/false);
                qkv_done = true;
            }
        }
        if (!qkv_done) {
            Q4_TRY(linear_exl3(r, x, L.e_q, qg, T, false, d_exact, w4_qkv));
            Q4_TRY(linear_exl3(r, x, L.e_k, kr, T, false, d_exact, w4_qkv));
            Q4_TRY(linear_exl3(r, x, L.e_v, vr, T, false, d_exact, w4_qkv));
        }
        if (qsa && !idx_done) Q4_TRY(linear_exl3(r, x, L.e_idx_qk, iqk, T, false, d_exact, w4_idx));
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
    if (ex.tree) {
        // [P25] Tree step (tree_verify_supported => every GQA layer has the indexer): q / k RoPE at the LOGICAL position, K / V
        // written at the node's PHYSICAL slot pos0 + i; the QSA update writes NO pending ring / compressed group (the winners
        // are replayed after the commit) and keeps every node's ik in the persistent per-layer `tree_ik`; per-node scores use
        // the node's own path-completed groups; the selection (or the dense list) is remapped to physical positions and the
        // attention runs the explicit-list split-K path (same per-position FP order / split geometry as sequential decode).
        if (!qsa || !w.tree_ik.valid()) return bad("tree verify: GQA layer without the QSA indexer / tree scratch");
        const QsaBuffers bufs = pool_->qsa(r, ko);
        const uint64_t   ikb  = uint64_t(kQ4TreeMaxNodes) * kQ4QsaHeadDim * 2u;
        const DeviceView sel  = rows_of(w.a_sel_idx, T, uint64_t(kQ4QsaMaxSelected) * 4u);
        const DeviceView cnt  = rows_of(w.a_sel_cnt, T, 4u);
        Q4_TRY(launch_gqa_tree_q_gate_rope_p25(s, w.batch, d, w.tree_desc, qg, kr, vr, L.q_norm, L.k_norm, kv, q, gt, eps));
        Q4_TRY(launch_qsa_tree_index_select_p25(s, w.batch, qsa_dims_, w.tree_desc, iqk, L.idx_q_ln, L.idx_k_ln, bufs,
                                                rows_of(w.a_iq, T, uint64_t(kQ4QsaHeads) * kQ4QsaHeadDim * 2u),
                                                w.tree_ik.slice(uint64_t(ko) * ikb, ikb),
                                                rows_of(w.a_scores, T, uint64_t(bufs.max_groups) * 4u), sel, cnt,
                                                ex.max_ctx_tokens, eps));
        Q4_TRY(launch_gqa_tree_attn_gate_p25(s, w.batch, d, w.tree_desc, q, gt, kv, sel, cnt, out,
                                             w.a_attn_ws.slice(0, gqa_attn_workspace_bytes(T, d))));
    } else if (qsa && q4_gqa_fuse_p18_enabled() && gqa_rope_qsa_update_p18_supported(w.batch)) {
        const QsaBuffers bufs  = pool_->qsa(r, ko);
        const DeviceView a_iq  = rows_of(w.a_iq, T, uint64_t(kQ4QsaHeads) * kQ4QsaHeadDim * 2u);
        const DeviceView a_ik  = rows_of(w.a_ik, T, uint64_t(kQ4QsaHeadDim) * 2u);
        Q4_TRY(launch_gqa_rope_qsa_update_p18(s, w.batch, d, qg, kr, vr, L.q_norm, L.k_norm, kv, q, gt, eps, qsa_dims_,
                                              iqk, L.idx_q_ln, L.idx_k_ln, bufs, a_iq, a_ik));
        Q4_TRY(launch_qsa_score_select_p18(s, w.batch, bufs, a_iq, rows_of(w.a_scores, T, uint64_t(bufs.max_groups) * 4u),
                                           rows_of(w.a_sel_idx, T, uint64_t(kQ4QsaMaxSelected) * 4u),
                                           rows_of(w.a_sel_cnt, T, 4u), ex.max_ctx_tokens, /*skip_select=*/ex.dense_attn));
    } else {
        Q4_TRY(launch_gqa_split_q_gate_rope(s, w.batch, d, qg, kr, vr, L.q_norm, L.k_norm, kv, q, gt, eps));

        if (qsa) {
            // Always run: it maintains the per-slot compressed-key groups / pending ring even when the
            // attention below takes the exact-dense entry point.
            const QsaBuffers bufs = pool_->qsa(r, ko);
            Q4_TRY(launch_qsa_index_and_select_ex(s, w.batch, qsa_dims_, iqk, L.idx_q_ln, L.idx_k_ln, bufs,
                                                  rows_of(w.a_iq, T, uint64_t(kQ4QsaHeads) * kQ4QsaHeadDim * 2u),
                                                  rows_of(w.a_ik, T, uint64_t(kQ4QsaHeadDim) * 2u),
                                                  rows_of(w.a_scores, T, uint64_t(bufs.max_groups) * 4u),
                                                  rows_of(w.a_sel_idx, T, uint64_t(kQ4QsaMaxSelected) * 4u),
                                                  rows_of(w.a_sel_cnt, T, 4u), ex.max_ctx_tokens, eps,
                                                  /*skip_select=*/ex.dense_attn));
        }
    }
    if (ex.tree) {
        // [P25] attention already ran on the tree lists above
    } else if (!qsa || ex.dense_attn) {
        Q4_TRY(launch_gqa_dense_attn_gate(s, w.batch, d, q, gt, kv, out,
                                          w.a_attn_ws.slice(0, gqa_attn_workspace_bytes(T, d)), ex.recurrent));
    } else {
        Q4_TRY(launch_gqa_paged_attn_gate(s, w.batch, d, q, gt, kv, rows_of(w.a_sel_idx, T, uint64_t(kQ4QsaMaxSelected) * 4u),
                                          rows_of(w.a_sel_cnt, T, 4u), kQ4QsaMaxSelected, out,
                                          w.a_attn_ws.slice(0, gqa_attn_workspace_bytes(T, d)), ex.recurrent));
    }
    if (cfg_.is_fitq2) {
        if (opts_.tp == 2u && ex.recurrent && d_exact && T <= 8u && p2p_fuse_write_norm_enabled(T, H_, hc_) &&
            kernels::fitq2_p32_dense_p2p_enabled() && w.fitq_splitk.size >= kernels::kFitqDenseSplitkScratchBytes &&
            L.f2_o.valid() && (L.f2_o.kind == FitqStorageKind::Plain8 || L.f2_o.kind == FitqStorageKind::Packed)) {
            kernels::Fitq2DenseParams dp{};
            dp.M             = T;
            dp.N             = L.f2_o.rows;
            dp.K             = L.f2_o.cols;
            dp.rot_in        = L.f2_o.rot_in;
            dp.rot_out       = L.f2_o.rot_out;
            dp.a8_block_size = cfg_.fitq2_a8_block_size;
            dp.unit          = L.f2_o.unit;
            dp.kind          = L.f2_o.kind;
            dp.code          = L.f2_o.code;
            dp.out_is_f32    = true;
            if (kernels::fitq2_p32_dense_p2p_dec_eligible(dp, p2p_state(r, uint64_t(T) * H_), hc_)) {
                kernels::launch_fitq2_rotate_quant_a8_b128(
                    s.native_handle(), out.dev_ptr, L.f2_o.rot_in > 1u ? L.f2_o.sign_in.dev_ptr : nullptr,
                    w.fitq_a_i8.dev_ptr, w.fitq2_scale_blk.dev_ptr, w.fitq2_wsuma.dev_ptr, T, L.f2_o.cols,
                    L.f2_o.rot_in, cfg_.fitq2_a8_block_size);
                P32DenseP2PDeferred dd{};
                dd.a_i8      = w.fitq_a_i8.dev_ptr;
                dd.scale_blk = w.fitq2_scale_blk.dev_ptr;
                dd.wsuma     = w.fitq2_wsuma.dev_ptr;
                dd.w_payload = L.f2_o.payload.dev_ptr;
                dd.s_row     = L.f2_o.s_row.dev_ptr;
                dd.out_signs = L.f2_o.rot_out > 1u ? L.f2_o.out_signs.dev_ptr : nullptr;
                dd.params    = dp;
                tl_hc_fuse.pending_dense_p32[r & 1u]     = dd;
                tl_hc_fuse.has_pending_dense_p32[r & 1u] = true;
                return Status::Ok();
            }
        }
        return linear_fitq2(r, out, L.f2_o, yp, T, /*out_is_f32=*/true, d_exact);
    }
    if (cfg_.is_fitq) return linear_fitq(r, out, L.f_o, yp, T, /*out_is_f32=*/true, d_exact);
    if (cfg_.is_exl3) return linear_exl3(r, out, L.e_o, yp, T, /*out_is_f32=*/true, d_exact,
                                           (exl3_w4a8_qsa_mask(L.e_o.codebook == 3u) & 2u) != 0u);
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
        // [SubFrame] SP2 persistent planar prefill: defer Reduce-Scatter into the next planar HC collapse.
        if (tl_hc_fuse.sp2.owner == this && tl_hc_fuse.sp2.active && T == tl_hc_fuse.sp2.T) {
            if (r == 0u) {
                tl_hc_fuse.sp2.has_pending_rs = true;
                tl_hc_fuse.sp2.rs_from_moe    = false;
                tl_hc_fuse.sp2.rs_round_bf16  = false;
            }
            return Status::Ok();
        }
        const uint64_t ne = uint64_t(T) * H_;
        if ((H_ & 3u) == 0u) {
            const bool wire_bf16 = p2p_reduce_wire_bf16(ex.recurrent, T, H_);  // [P20-W4] + MAGNETO_Q4_P2P_DEC_WBF16_P20
            // [P14b] Defer the whole fused AllReduce + hc_write into the MLP hc_collapse of phase_moe_compute, which
            // runs AllReduce + write + RMSNorm in one launch. Both ranks defer identically (static config / shape only).
            if (p2p_fuse_write_norm_enabled(T, H_, hc_)) {
                const bool          has_dp32 = tl_hc_fuse.has_pending_dense_p32[r & 1u];
                P32DenseP2PDeferred dp32{};
                if (has_dp32) {
                    dp32                                     = tl_hc_fuse.pending_dense_p32[r & 1u];
                    tl_hc_fuse.has_pending_dense_p32[r & 1u] = false;
                }
                hc_defer_write(this, r, yp, Q4DType::F32, T, /*p2p=*/true, /*round_bf16=*/false, wire_bf16,
                               &p2p_state(r, ne), /*p2p_pipe=*/false, DeviceView{}, /*p32_w2_p2p=*/false, {},
                               has_dp32, dp32);
                return Status::Ok();
            }
            const bool d_exact = qwen4_dense_rows_exact(ex.recurrent, T, ex.num_seqs);
            const bool wht6    = k_p2p::p2p_wht6_out_supported(s, p2p_state(r, ne), T, H_);
            bool       use_bulk = false;
            if (p19_prefill_route_enabled()) {
                // [P19-W4] one rank-symmetric decision (same inputs on both ranks, made before anything is enqueued) shared with
                // phase_moe_reduce and run_body's permit; value-preserving vs the legacy predicate in the else branch.
                Qwen4P19ReduceIn in;
                in.tp2       = true;
                in.recurrent = ex.recurrent;
                in.d_exact   = d_exact;
                in.w14       = q4_hc_write_down_w14_enabled();
                in.class_f   = hc_class_f_supported(T, H_, hc_, lowrank_);
                in.wht6      = wht6;
                in.bulk_i8   = !wht6 && k_p2p::p2p_bulk_i8_out_supported(s, p2p_state(r, ne), T, H_, wire_bf16);
                in.T         = T;
                in.hidden    = H_;
                in.read_max  = kQ4HcWriteReadMaxTokens;
                const Qwen4P19ReduceDecision rd = qwen4_p19_prefill_reduce_route(in);
                if (!ex.recurrent && T > kQ4HcWriteReadMaxTokens) p19_log_route_once(0u, rd, T, H_);
                use_bulk = rd.route != Qwen4P19ReduceRoute::HcWrite;
            } else {
                use_bulk = !ex.recurrent && !d_exact && T > kQ4HcWriteReadMaxTokens && T <= 65535u &&
                           q4_hc_write_down_w14_enabled() && hc_class_f_supported(T, H_, hc_, lowrank_) &&
                           (wht6 || k_p2p::p2p_bulk_i8_out_supported(s, p2p_state(r, ne), T, H_, wire_bf16));
            }
            if (use_bulk) {
                k_p2p::P2PAllReduceBulkOutArgs ba;
                ba.input      = yp;
                ba.y_out      = yp;
                ba.num_tokens = T;
                ba.hidden     = H_;
                ba.round_bf16 = false;
                if (!wht6 && !q4_pf_hc_sp_p17_enabled() && !(q4_pf_hc_sp_p30_enabled() && T < 8192u) &&
                    k_p2p::p2p_bulk_i8_pipe_supported(s, p2p_state(r, ne), T, H_, wire_bf16)) {
                    hc_defer_write(this, r, yp, Q4DType::F32, T, /*p2p=*/false, /*round_bf16=*/false, wire_bf16,
                                   &p2p_state(r, ne), /*p2p_pipe=*/true, yp);
                    return Status::Ok();
                }
                if (!wht6 && k_p2p::p2p_pull_sdma_p30_supported(s, p2p_state(r, ne), T, H_)) {
                    DeviceView y_dst = rows_of(w.y, T, H4);
                    k_p2p::P2PPullSdmaArgs pa;
                    pa.input      = yp;
                    pa.peer_input = rows_of(ws_[1u - r].y_part, T, H4);
                    pa.y_out      = y_dst;
                    pa.num_tokens = T;
                    pa.hidden     = H_;
                    pa.in_dtype   = k_p2p::P2PDType::F32;
                    pa.out_bf16   = false;
                    Q4_TRY(k_p2p::launch_p2p_allreduce_pull_sdma_bf16_p30(s, p2p_state(r, ne), pa));
                    hc_defer_write(this, r, y_dst, Q4DType::F32, T);
                    return Status::Ok();
                }
                Q4_TRY(wht6 ? k_p2p::launch_p2p_allreduce_wht6_out(s, p2p_state(r, ne), ba)
                            : k_p2p::launch_p2p_allreduce_bulk_i8_out(s, p2p_state(r, ne), ba));
                hc_defer_write(this, r, yp, Q4DType::F32, T);
                return Status::Ok();
            }
            return k_p2p::launch_p2p_allreduce_hc_write(
                s, p2p_state(r, ne),
                ar_hc_args(yp, h, inj, T, H_, hc_, /*round_bf16=*/false, wire_bf16, p2p_hc_write_recurrent_flag(ex.recurrent)));
        }
        DeviceView y = rows_of(w.y, T, H4);
        Q4_TRY(k_p2p::launch_p2p_allreduce(s, p2p_state(r, ne), ar_args(yp, y, ne, k_p2p::P2PDType::F32)));
        return launch_hc_write(s, h, y, Q4DType::F32, inj, T, H_, hc_);
    }
    // [12-3] TP=1: the MLP hc_collapse of phase_moe_compute is the next launch on this residual -> defer the write
    // into it (k_hc_write_norm_x, [12-7]). `yp` / `inj` are untouched until then; `yp` (w.y_part) never aliases the
    // collapse workspace (w.hc_ws), which the fused write + norm launch fills while it is still reading `yp`.
    const bool d_exact = qwen4_dense_rows_exact(ex.recurrent, T, ex.num_seqs);
    const bool tp1_defer = (T <= kQ4HcWriteReadMaxTokens && hc_fuse_write_norm_enabled()) ||
                           (!d_exact && T > kQ4HcWriteReadMaxTokens && T <= 65535u && q4_hc_write_down_w14_enabled() &&
                            hc_class_f_supported(T, H_, hc_, lowrank_));
    if (r == 0u && tp1_defer) {
        hc_defer_write(this, r, yp, Q4DType::F32, T);
        return Status::Ok();
    }
    return launch_hc_write(s, h, yp, Q4DType::F32, inj, T, H_, hc_);
}

// EXL3 dense projection. `exact` matrices go through linear_bf16. Trellis matrices:
//  * rows_exact || m < exl3_wmma_min_m(): per-row-independent SIMT `gemv_mr` (decode / verify / MTP parity;
//    0-bit-diff vs R=1), with deterministic split-K F32 scratch aliased on `exl3_w_f16`.
//  * m <= 64: fused on-the-fly FP16-WMMA `gemm_bm16` (zero HBM weight reconstruct).
//  * m > 64: N-slices of <= 16384 cols + FP16 hipBLASLt (F32 compute):
//      - RECON_MODE = 1 (default): `had128_bf16_to_f16` on x -> `reconstruct_f16_fast` -> hipBLASLt ->
//        `had128_out_f32_inplace` (F32 out, straight in `y`, never touches `exl3_c_f16`) or `had128_out_f16` (BF16 out).
//      - RECON_MODE = 0: `bf16_to_f16` -> `reconstruct_had_f16` -> hipBLASLt -> `f16_to_bf16` (when !out_is_f32).
Status Qwen4Graph::linear_exl3(uint32_t r, const DeviceView& x, const Qwen4Exl3Linear& w, const DeviceView& y, uint32_t m,
                               bool out_is_f32, bool rows_exact, bool allow_w4a8) {
    if (r >= devices_.size()) return bad("linear_exl3: rank out of range");
    if (m == 0u || w.K == 0u || w.N == 0u || !w.valid()) return bad("linear_exl3: empty shape / invalid weight");
    if (w.exact) return linear_bf16(r, x, w.exact_bf16, y, m, w.N, w.K, out_is_f32, rows_exact);

    RankWs&        ws  = ws_[r];
    const uint32_t K = w.K, N = w.N;
    const uint64_t ob  = out_is_f32 ? 4u : 2u;
    const uint64_t cap = std::max<uint64_t>(opts_.max_tokens, opts_.logits_rows);
    if (m > cap || K > exl3_max_k_) return bad("linear_exl3: rows / K exceed the EXL3 scratch");
    if (x.size < uint64_t(m) * K * 2u || y.size < uint64_t(m) * N * ob) return bad("linear_exl3: views too small");
    if (K % 128u != 0u || N % 128u != 0u) return bad("linear_exl3: K and N must be multiples of 128");

    void*                         st = stream(r).native_handle();
    const kernels::Exl3LinearView v  = exl3_view(w);
    const uint64_t                xb = uint64_t(m) * K * 2u;
    if (xb > ws.exl3_x_f16.size) return bad("linear_exl3: activation scratch too small");

    if (allow_w4a8 && exl3_w4a8_enabled() && m <= exl3_w4a8_dense_max_m()) {
        if (void* const w4ws = exl3_w4a8_ws_for(ws.exl3_w4a8_ws, ws.exl3_w_f16, m, K, N)) {
            // [P16-W16] `ws.exl3_c_f16` is unused by W4A8 and never aliases `w4ws` (`ws.exl3_w4a8_ws` / `ws.exl3_w_f16`),
            // `x`, or `y`, making it safe as reconstruct-once INT8 scratch (`launch_exl3_w4a8_dense_recon` falls back to
            // `launch_exl3_w4a8_dense` whenever disabled, `m < min_m`, or non-mul24).
            kernels::launch_exl3_w4a8_dense_recon(st, x.dev_ptr, v, y.dev_ptr, w4ws, ws.exl3_c_f16.dev_ptr,
                                                  ws.exl3_c_f16.size, m, out_is_f32, exl3_w4a8_wmma_min_m(),
                                                  /*force_simt=*/false);
            return Status::Ok();
        }
    }

    if (rows_exact || m < exl3_wmma_min_m()) {
        // Per-row-independent SIMT; <= 16 rows per launch (rows_exact steps can carry up to 32 tokens, and
        // MAGNETO_EXL3_WMMA_MIN_M can be up to 128). x_rot and w_f16 (aliased as deterministic split-K scratch)
        // are reused by every chunk (stream-ordered). out_is_f32 == false writes BF16 directly.
        void* const sk_ws = (ws.exl3_w_f16.size >= kernels::exl3_gemv_splitk_ws_bytes(kExl3SimtChunk, N))
                                ? ws.exl3_w_f16.dev_ptr
                                : nullptr;
        for (uint32_t c0 = 0; c0 < m; c0 += kExl3SimtChunk) {
            const uint32_t cm = std::min(kExl3SimtChunk, m - c0);
            kernels::launch_exl3_gemv_mr(st, static_cast<const uint8_t*>(x.dev_ptr) + uint64_t(c0) * K * 2u, v,
                                         static_cast<uint8_t*>(y.dev_ptr) + uint64_t(c0) * N * ob, cm, out_is_f32,
                                         ws.exl3_x_rot.dev_ptr, sk_ws);
        }
        return Status::Ok();
    }

    if (m <= kExl3WmmaChunk) {
        // Fused on-the-fly FP16-WMMA (zero HBM reconstruct) for !rows_exact medium batches (m in [min_m, 64]).
        for (uint32_t c0 = 0; c0 < m; c0 += kExl3WmmaChunk) {
            const uint32_t cm = std::min(kExl3WmmaChunk, m - c0);
            kernels::launch_exl3_gemm_bm16(st, static_cast<const uint8_t*>(x.dev_ptr) + uint64_t(c0) * K * 2u, v,
                                           static_cast<uint8_t*>(y.dev_ptr) + uint64_t(c0) * N * ob, cm, out_is_f32,
                                           ws.exl3_x_rot.dev_ptr);
        }
        return Status::Ok();
    }

    HipBlasLtContext& bl = devices_[r]->blaslt();
    const uint32_t    chunk_n = std::min<uint32_t>(N, kExl3MaxChunkN);  // multiple of 128 (N % 128 == 0)
    const bool        fast_recon = (exl3_recon_mode() != 0u);
    const uint64_t    a_bytes    = q4_align256(uint64_t(m) * K);
    const uint64_t    sc_bytes   = q4_align256(uint64_t(m) * 4u);
    const bool        try_fp8 =
        fast_recon && exl3_prefill_fp8_enabled() && (allow_w4a8 || exl3_prefill_fp8_qsa_enabled()) &&
        (!out_is_f32 || ws.exl3_one_f32.size >= 4u) &&
        ws.exl3_w_scale.size >= uint64_t(chunk_n) * 8u && (ws.exl3_x_f16.size >= a_bytes + sc_bytes) &&
        (ws.exl3_w_f16.size >= uint64_t(K) * chunk_n);
    if (try_fp8) {
        const DeviceView a_fp8   = ws.exl3_x_f16.slice(0, uint64_t(m) * K);
        const DeviceView a_scale = ws.exl3_x_f16.slice(a_bytes, uint64_t(m) * 4u);
        kernels::launch_exl3_had_quant_fp8(st, x.dev_ptr, v.suh_f16, a_fp8.dev_ptr, a_scale.dev_ptr, m, K,
                                           /*apply_had=*/true);
        Status fp8_st = Status::Ok();
        for (uint32_t n0 = 0; n0 < N && fp8_st.ok(); n0 += chunk_n) {
            const uint32_t   cn      = std::min(chunk_n, N - n0);
            const uint64_t   wb_fp8  = uint64_t(K) * cn;
            kernels::launch_exl3_reconstruct_fp8_tn(st, v, ws.exl3_w_f16.dev_ptr, n0, cn, ws.exl3_w_scale.dev_ptr);
            const DeviceView wv      = ws.exl3_w_f16.slice(0, wb_fp8);
            const DeviceView w_sc    = ws.exl3_w_scale.slice(0, uint64_t(cn) * 4u);
            const uint64_t   c_elems = uint64_t(m - 1u) * N + cn;
            if (out_is_f32) {
                // ROCm 10.2 gfx1201 hipBLASLt does not support FP8->F32 with OUTER_VEC_32F; run with 1.0 scalar scales
                // and apply per-row a_scale[m] * per-column w_scale[n] in the Hadamard output epilogue.
                const DeviceView one_sc = ws.exl3_one_f32.slice(0, 4u);
                fp8_st = bl.gemm_fp8_to_f32(stream(r), a_fp8, wv, one_sc, one_sc,
                                            y.slice(uint64_t(n0) * 4u, c_elems * 4u), m, cn, K, false, true, 1.0f,
                                            0.0f, /*ldc_elems=*/N);
                if (fp8_st.ok()) {
                    kernels::launch_exl3_had128_out_f32_scaled_inplace(
                        st, static_cast<uint8_t*>(y.dev_ptr) + uint64_t(n0) * 4u, a_scale.dev_ptr,
                        v.svh_f16 ? (static_cast<const uint8_t*>(v.svh_f16) + uint64_t(n0) * 2u) : nullptr,
                        m, cn, w_sc.dev_ptr, N);
                }
            } else {
                fp8_st = bl.gemm_fp8_to_bf16(stream(r), a_fp8, wv, a_scale, w_sc,
                                             y.slice(uint64_t(n0) * 2u, c_elems * 2u), m, cn, K, false, true, 1.0f,
                                             0.0f, /*ldc_elems=*/N);
            }
        }
        if (fp8_st.ok()) {
            if (!out_is_f32) {
                kernels::launch_exl3_had128_out_bf16_inplace(st, y.dev_ptr, v.svh_f16, m, N);
            }
            return Status::Ok();
        }
    }

    if (!out_is_f32 && uint64_t(m) * N * 2u > ws.exl3_c_f16.size) return bad("linear_exl3: F16 output scratch too small");
    if (fast_recon) {
        kernels::launch_exl3_had128_bf16_to_f16(st, x.dev_ptr, v.suh_f16, ws.exl3_x_f16.dev_ptr, m, K);
    } else {
        kernels::launch_exl3_bf16_to_f16(st, x.dev_ptr, ws.exl3_x_f16.dev_ptr, uint64_t(m) * K);
    }
    const DeviceView  xh = ws.exl3_x_f16.slice(0, xb);
    for (uint32_t n0 = 0; n0 < N; n0 += chunk_n) {
        const uint32_t cn = std::min(chunk_n, N - n0);                  // tail is a multiple of 128 as well
        const uint64_t wb = uint64_t(K) * cn * 2u;
        if (wb > ws.exl3_w_f16.size) return bad("linear_exl3: reconstruct scratch too small");
        if (fast_recon) {
            // Plain trellis W_trellis[:, n0 : n0 + cn] row-major [K, cn] F16 -> C[:, n0 : n0 + cn] = X_rot @ W_trellis.
            kernels::launch_exl3_reconstruct_f16_fast(st, v, ws.exl3_w_f16.dev_ptr, n0, cn);
        } else {
            // W_eff[:, n0 : n0 + cn] row-major [K, cn] F16 (Hadamard / suh / svh folded) -> C[:, n0 : n0 + cn] = X @ W.
            kernels::launch_exl3_reconstruct_had_f16(st, v, ws.exl3_w_f16.dev_ptr, n0, cn);
        }
        const DeviceView wv = ws.exl3_w_f16.slice(0, wb);
        // Row-major [m, N] output, row stride N: the slice only needs to cover (m - 1) * N + cn elements.
        const uint64_t   c_elems = uint64_t(m - 1u) * N + cn;
        if (out_is_f32) {
            Q4_TRY(bl.gemm_f16_to_f32(stream(r), xh, wv, y.slice(uint64_t(n0) * 4u, c_elems * 4u), m, cn, K, false, false,
                                      1.0f, 0.0f, /*ldc_elems=*/N));
        } else {
            Q4_TRY(bl.gemm_f16_to_f16(stream(r), xh, wv, ws.exl3_c_f16.slice(uint64_t(n0) * 2u, c_elems * 2u), m, cn, K,
                                      false, false, 1.0f, 0.0f, /*ldc_elems=*/N));
        }
    }
    if (fast_recon) {
        if (out_is_f32) {
            kernels::launch_exl3_had128_out_f32_inplace(st, y.dev_ptr, v.svh_f16, m, N);
        } else {
            kernels::launch_exl3_had128_out_f16(st, ws.exl3_c_f16.dev_ptr, v.svh_f16, y.dev_ptr, m, N,
                                                /*out_is_f32=*/false);
        }
    } else if (!out_is_f32) {
        kernels::launch_exl3_f16_to_bf16(st, ws.exl3_c_f16.dev_ptr, y.dev_ptr, uint64_t(m) * N);
    }
    return Status::Ok();
}

// EXL3 MoE compute phase: hc_collapse -> BF16 router (F32 logits, top-k softmax) -> routed trellis experts (F32 `rt`) ->
// quantized shared expert (unfused: gate / up -> act -> down -> scale-add) -> `rt` (TP=2) or `y` (TP=1); paired with
// `phase_moe_reduce` (AllReduce + hc_write). Routed: SIMT w13 / w2 for d_exact || T < exl3_moe_wmma_min_m() (per-row
// independent), else the grouped FP16-WMMA forward.
Status Qwen4Graph::exl3_moe_compute(uint32_t r, const Qwen4LayerViews& L, const Qwen4LayerExec& ex) {
    if (L.exl3_moe == nullptr) return bad("exl3_moe_compute: layer has no EXL3 routed-expert groups");
    const Qwen4Exl3MoeGroup &gg = L.exl3_moe->gate, &ug = L.exl3_moe->up, &dg = L.exl3_moe->down;
    const uint32_t           E = cfg_.num_experts, K = moe_topk_, Iloc = moe_inter_local_;
    if (gg.E != E || ug.E != E || dg.E != E || gg.N != Iloc || ug.N != Iloc || gg.K != H_ || ug.K != H_ ||
        dg.K != Iloc || dg.N != H_) {
        return bad("exl3_moe_compute: EXL3 MoE group shape mismatch vs config");
    }
    // MoE kernels only decode 3 / 4 / 5-bit trellis experts (dense linears also allow 8). k_bits 3 (`mul24` only) comes as the uniform
    // 3bpw layer (3, 3, 3) or ([P27-C]) the projection-mixed layer (gate, up, down) = (3, 3, 4): the W4A8 MoE (every route: SIMT /
    // dedup / co-dispatch / grouped WMMA / BM128 / fused combine; `w4_kb_moe3_ok`) and the FP16 SIMT w13 / w2 pair decode each group
    // at its own width; the FP16 grouped WMMA forward has no k_bits 3 decode (rejected below).
    const bool all_mul24 = gg.codebook == 3u && ug.codebook == 3u && dg.codebook == 3u;
    const bool kb3_mul24 = all_mul24 && gg.k_bits == 3u && ug.k_bits == 3u && (dg.k_bits == 3u || dg.k_bits == 4u);
    if (!kb3_mul24) {
        for (const Qwen4Exl3MoeGroup* g : {&gg, &ug, &dg}) {
            if (g->k_bits != 4u && g->k_bits != 5u) {
                return bad("exl3_moe_compute: routed-expert k_bits must be 4 or 5 (or mul24 (3, 3, 3) / (3, 3, 4))");
            }
        }
    }
    RankWs&          w   = ws_[r];
    HipStream&       s   = stream(r);
    const uint32_t   T   = ex.num_tokens;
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

    const kernels::Exl3MoeGroupView gv  = exl3_view(gg), uv = exl3_view(ug), dv = exl3_view(dg);

    const auto w4_shared_ok = [&](const Qwen4Exl3Linear& e) {
        return e.valid() && !e.exact && (e.codebook == 2u || e.codebook == 3u) &&
               (e.k_bits == 4u || e.k_bits == 5u || e.k_bits == 6u || e.k_bits == 8u);
    };
    const bool shared_mlp_w4 =
        exl3_w4a8_enabled() && T <= 16u && T <= exl3_w4a8_dense_max_m() && H_ <= 2048u && (H_ & 127u) == 0u &&
        Is >= 128u && Is <= 4096u && (Is & 127u) == 0u && w4_shared_ok(L.e_shared_gate) && w4_shared_ok(L.e_shared_up) &&
        w4_shared_ok(L.e_shared_down) && L.e_shared_gate.codebook == L.e_shared_up.codebook &&
        L.e_shared_gate.K == H_ && L.e_shared_gate.N == Is && L.e_shared_up.K == H_ && L.e_shared_up.N == Is &&
        L.e_shared_down.K == Is && L.e_shared_down.N == H_ && L.shared.gate_inp.valid() && w.exl3_w4a8_ws.valid() &&
        w.exl3_w4a8_ws.size >= kernels::exl3_w4a8_shared_mlp_ws_bytes(T, H_, Is, H_);

    const bool d_exact = qwen4_dense_rows_exact(ex.recurrent, T, ex.num_seqs);
    const uint32_t moe_dedup_tile =
        (exl3_moe_w4a8_enabled() && shared_mlp_w4 && d_exact && T >= 2u && T <= 16u && w.exl3_w4a8_moe_ws.valid())
            ? kernels::exl3_w4a8_moe_dedup_tile_p22(T, K, gv, uv, dv)
            : 0u;
    bool              dedup_precomputed = false;
    Q4HcRouterP28Tail p28_tail;
    Q4HcRouterP28Args& a = p28_tail.args;
    a.x          = x;
    a.w_router   = L.router_w;
    a.logits     = lg;
    a.ids        = ids;
    a.wts        = wt;
    a.ws         = w.hc_router_p28_ws;
    a.num_tokens = T;
    a.topk       = K;
    a.renorm     = cfg_.norm_topk_prob;
    if (moe_dedup_tile != 0u && q4_router_dedup_fuse_p22_enabled() && w.exl3_w4a8_moe_ws.valid()) {
        a.moe = Q4RouterDedupP22Moe{w.exl3_w4a8_moe_ws, H_, moe_dedup_tile};
    }
    p28_tail.want_dedup = true;
    const bool p28_router =
        qwen4_hc_router_fuse_p28_enabled() && q4_router_wmma_fused_w15_enabled() && d_exact && q4_topk_fast_enabled() &&
        !q4_router_wmma_enabled() && !q4_router_fast_enabled() && E == kQ4MoeMaxExperts && H_ == kQ4Hidden &&
        K >= 1u && K <= 8u && T <= 16u && q4_hc_router_p28_supported(a);
    if (p28_router) {
        {
            const Q4HcRouterP28Scope scope(p28_tail);
            Q4_TRY(hc_collapse(r, L.mlp_hc, h, x, &inj, T, eps, d_exact));
        }
        if (p28_tail.fused) {
            dedup_precomputed = p28_tail.dedup_done;
        } else {
            Q4_TRY(launch_q4_hc_router_shared_p28(s, a, &dedup_precomputed));
        }
    } else {
        Q4_TRY(hc_collapse(r, L.mlp_hc, h, x, &inj, T, eps, d_exact));
        Q4_TRY(router_and_topk(r, x, L.router_w, lg, ids, wt, T, E, K, d_exact, cfg_.norm_topk_prob, moe_dedup_tile,
                               &dedup_precomputed));
    }

    // ---- routed trellis experts -> rt (F32 [T, H]) ----
    void*                           st  = s.native_handle();

    // Shared-expert operands (declared up front: the fused MoE combine consumes `dnv` / `sg` inside the routed launch).
    const bool       tp2    = opts_.tp == 2u;
    const DeviceView sh_out = tp2 ? rt : y;
    const Q4DType    sh_dt  = tp2 ? Q4DType::F32 : Q4DType::BF16;
    const uint64_t   TI4    = uint64_t(T) * Is * 4u;
    const DeviceView gate   = sws.slice(moe_shared_ws_off_gate_f32(T, Is), TI4);
    const DeviceView up     = sws.slice(moe_shared_ws_off_up_f32(T, Is), TI4);
    const DeviceView dnv    = sws.slice(moe_shared_ws_off_down_f32(T, Is), uint64_t(T) * H_ * 4u);
    const DeviceView mid    = sws.slice(0, uint64_t(T) * Is * 2u);
    const DeviceView sg     = sws.slice(q4_align256(uint64_t(T) * Is * 2u), uint64_t(T) * 4u);
    // [P15-W1] Shared expert gate + up + sigmoid gate + SiLU + down as ONE `launch_exl3_w4a8_shared_mlp[_acc]` (M <= 16 && I <= 512
    // run a single fused launch — small M <= 4, med M = 5..16; any other I runs, inside the launcher, the bit-identical
    // `shared_gate_up` + dense down chain below). Every predicate the launcher silently no-ops on is checked here first.
    // The fused kernel's ticket / arrival counters live in `done[253..255]` of its workspace and need the `ATOMIC_SK = 2`
    // contract (nothing else writes small values into the first 1 KiB between calls), so it runs ONLY on the PERSISTENT
    // `exl3_w4a8_ws` (never the aliased `exl3_w_f16` scratch), which must also hold `exl3_w4a8_shared_mlp_ws_bytes(T, H, Is, H)`
    // (carved >= M = 16 in `carve_workspace`); the workspace is zeroed once at init and every launch leaves its counters 0.
    bool shared_acc_done     = false;
    bool shared_unfused_done = false;
    // Unfused shared expert -> `dnv` (F32 [T, H]) + `sg` (F32 [T]). A lambda: the fused-combine path runs it BEFORE the routed MoE, every
    // other path after it. Its workspaces (`sws`, the `linear_exl3` dense scratch) never overlap `x`, `ids`, `wt`, `rt`, `y`,
    // `exl3_moe_ws` or `exl3_w4a8_moe_ws`, so the order is irrelevant to the results.
    const auto run_shared_unfused = [&]() -> Status {
        void* const shared_w4ws = (exl3_w4a8_enabled() && T <= 16u && H_ <= 2048u && Is <= 4096u &&
                                   !L.e_shared_gate.exact && !L.e_shared_up.exact && L.e_shared_gate.valid() &&
                                   L.e_shared_up.valid())
                                      ? exl3_w4a8_ws_for(w.exl3_w4a8_ws, w.exl3_w_f16, T, H_, Is)
                                      : nullptr;
        if (shared_w4ws != nullptr) {
            kernels::launch_exl3_w4a8_shared_gate_up(st, x.dev_ptr, exl3_view(L.e_shared_gate), exl3_view(L.e_shared_up),
                                                     L.shared.gate_inp.dev_ptr, mid.dev_ptr, sg.dev_ptr, shared_w4ws, T);
        } else {
            Q4_TRY(linear_exl3(r, x, L.e_shared_gate, gate, T, /*out_is_f32=*/true, d_exact));
            Q4_TRY(linear_exl3(r, x, L.e_shared_up, up, T, /*out_is_f32=*/true, d_exact));
            Q4_TRY(launch_moe_shared_act(s, gate, up, x, L.shared.gate_inp, mid, sg, T, H_, Is));
        }
        Q4_TRY(linear_exl3(r, mid, L.e_shared_down, dnv, T, /*out_is_f32=*/true, d_exact));
        return Status::Ok();
    };

    const bool moe_fills_rt =
        p19_skip_zero_enabled() &&
        qwen4_p19_exl3_moe_fills_output(gg.k_bits, ug.k_bits, dg.k_bits, gg.codebook, ug.codebook, dg.codebook, H_, Iloc, H_, T, K);
    if (exl3_moe_w4a8_enabled()) {
        void* const    moe_ws        = (T <= 64u && w.exl3_w4a8_moe_ws.valid()) ? w.exl3_w4a8_moe_ws.dev_ptr : w.exl3_moe_ws.dev_ptr;
        void* const    recon_scratch = w.exl3_c_f16.valid() ? w.exl3_c_f16.dev_ptr : nullptr;
        const uint64_t recon_bytes   = w.exl3_c_f16.valid() ? w.exl3_c_f16.size : 0u;
        if (shared_mlp_w4) {
            kernels::W4SharedFusedArgs sh_args{};
            sh_args.x_bf16        = x.dev_ptr;
            sh_args.gate_w        = exl3_view(L.e_shared_gate);
            sh_args.up_w          = exl3_view(L.e_shared_up);
            sh_args.down_w        = exl3_view(L.e_shared_down);
            sh_args.gate_inp_bf16 = L.shared.gate_inp.dev_ptr;
            sh_args.sg_f32        = sg.dev_ptr;
            sh_args.y_out_bf16    = tp2 ? nullptr : y.dev_ptr;
            sh_args.ws            = w.exl3_w4a8_ws.dev_ptr;
            sh_args.ws_bytes      = w.exl3_w4a8_ws.size;
            kernels::launch_exl3_w4a8_moe_p22(st, x.dev_ptr, ids.dev_ptr, wt.dev_ptr, gv, uv, dv, rt.dev_ptr, moe_ws, T, K,
                                              /*out_is_f32=*/true, exl3_moe_w4a8_wmma_min_m(), recon_scratch, recon_bytes,
                                              dedup_precomputed, &sh_args, &shared_acc_done);
        } else {
            // [P16-W10] shared expert FIRST, then the routed MoE: its non-atomic prefill combine folds `y = routed + sg * shared`
            // (returns true). Any other shape runs the plain routed MoE into `rt` and returns false -> scale-add below.
            Q4_TRY(run_shared_unfused());
            shared_unfused_done = true;
            shared_acc_done     = kernels::launch_exl3_w4a8_moe_fused_p22(
                st, x.dev_ptr, ids.dev_ptr, wt.dev_ptr, gv, uv, dv, dnv.dev_ptr, sg.dev_ptr, /*shared_is_bf16=*/false,
                sh_out.dev_ptr, /*out_is_f32=*/tp2, rt.dev_ptr, moe_ws, T, K, exl3_moe_w4a8_wmma_min_m(), recon_scratch,
                recon_bytes);
        }
    } else if (d_exact || T < exl3_moe_wmma_min_m()) {
        // [P19-W4] the SIMT w2 + combine writes every [m, c] of `rt` (acc = 0 for rows with only invalid ids): the zero-fill is dead
        // work whenever the launchers cannot silently no-op (`qwen4_p19_exl3_moe_fills_output`). MAGNETO_Q4_SKIP_ZERO_P19=0 restores it.
        if (!moe_fills_rt) Q4_TRY(s.memset_async(rt, 0u, rt.size));  // routed kernels may accumulate; capture-safe, tiny
        // Per-row-independent SIMT, <= 16 rows per launch (d_exact steps can carry up to 32 tokens, and
        // MAGNETO_EXL3_MOE_WMMA_MIN_M can be up to 128).
        for (uint32_t c0 = 0; c0 < T; c0 += kExl3SimtChunk) {
            const uint32_t cm = std::min(kExl3SimtChunk, T - c0);
            kernels::launch_exl3_moe_simt_w13(st, static_cast<const uint8_t*>(x.dev_ptr) + uint64_t(c0) * H2,
                                              static_cast<const uint8_t*>(ids.dev_ptr) + uint64_t(c0) * K * 4u, gv, uv,
                                              dv.suh_f16, w.exl3_moe_mid_rot.dev_ptr, w.exl3_moe_ws.dev_ptr, cm, K);
            kernels::launch_exl3_moe_simt_w2(st, w.exl3_moe_mid_rot.dev_ptr,
                                             static_cast<const uint8_t*>(ids.dev_ptr) + uint64_t(c0) * K * 4u,
                                             static_cast<const uint8_t*>(wt.dev_ptr) + uint64_t(c0) * K * 4u, dv,
                                             static_cast<uint8_t*>(rt.dev_ptr) + uint64_t(c0) * H_ * 4u,
                                             w.exl3_moe_ws.dev_ptr, cm, K, /*out_is_f32=*/true);
        }
    } else {
        // Any k_bits 3 group ((3, 3, 3) or [P27-C] (3, 3, 4)): the FP16 grouped WMMA launcher would silently no-op (stale `rt`).
        if (kb3_mul24) return bad("exl3_moe_compute: KB=3 requires W4A8 MoE or SIMT path");
        // [P19-W4] grouped WMMA: the atomic-w2 launcher zeroes `y_out` itself, the non-atomic one ends in the deterministic combine
        // that writes every element -- the caller-side zero-fill (a 64 MiB byte-granular fill at T = 8192) is dead work.
        if (!moe_fills_rt) Q4_TRY(s.memset_async(rt, 0u, rt.size));  // routed kernels may accumulate; capture-safe, tiny
        kernels::launch_exl3_moe_wmma_forward(st, x.dev_ptr, ids.dev_ptr, wt.dev_ptr, gv, uv, dv, rt.dev_ptr,
                                              w.exl3_moe_ws.dev_ptr, T, K, /*out_is_f32=*/true, exl3_moe_atomic_w2());
    }

    // ---- shared expert (trellis / exact projections) ----
    if (shared_mlp_w4) {
        if (!shared_acc_done) {
            shared_acc_done = kernels::launch_exl3_w4a8_shared_mlp_acc(
                st, x.dev_ptr, exl3_view(L.e_shared_gate), exl3_view(L.e_shared_up), exl3_view(L.e_shared_down),
                L.shared.gate_inp.dev_ptr, mid.dev_ptr, sg.dev_ptr, rt.dev_ptr, dnv.dev_ptr,
                w.exl3_w4a8_ws.dev_ptr, T, exl3_w4a8_wmma_min_m(), /*accum_scaled_y=*/true,
                /*y_out_bf16=*/tp2 ? nullptr : y.dev_ptr);
        }
    } else if (!shared_unfused_done) {
        Q4_TRY(run_shared_unfused());
    }
    if (!shared_acc_done) {
        Q4_TRY(launch_moe_shared_scale_add(s, rt, dnv, sg, sh_out, sh_dt, T, H_));
    }
    return Status::Ok();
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
    const bool d_exact = qwen4_dense_rows_exact(ex.recurrent, T, ex.num_seqs);
    Q4HcRouterP28Tail p30_tail;
    Q4HcRouterP28Args& ra = p30_tail.args;
    ra.x          = x;
    ra.w_router   = L.router_w;
    ra.logits     = lg;
    ra.ids        = ids;
    ra.wts        = wt;
    ra.ws         = w.hc_router_p28_ws;
    ra.num_tokens = T;
    ra.topk       = K;
    ra.renorm     = cfg_.norm_topk_prob;
    p30_tail.want_dedup = false;
    const bool p30_fitq_router =
        qwen4_fitq_hc_router_p30_enabled() && qwen4_hc_router_fuse_p28_enabled() && q4_router_wmma_fused_w15_enabled() &&
        d_exact && q4_topk_fast_enabled() && !q4_router_wmma_enabled() && !q4_router_fast_enabled() &&
        E == kQ4MoeMaxExperts && H_ == kQ4Hidden && K >= 1u && K <= 8u && T <= 16u &&
        q4_hc_router_p28_supported(ra);
    if (p30_fitq_router) {
        Q4FitqRotQuantP30 rq;
        rq.enabled  = true;
        rq.sign_in  = gu.rot_in > 1u ? gu.sign_in : DeviceView{};
        rq.a_i8     = w.fitq_a_i8;
        rq.amax     = w.fitq_amax;
        rq.suma     = w.fitq_suma;
        rq.rot_in   = gu.rot_in;
        rq.ws_p30w2 = w.hc_quant_p30w2_ws;  // [P30W2] fuse rot_in in {1, 2048} into router kernel
        p30_tail.quant_p30w2 = &rq;
        {
            const Q4HcRouterP28Scope scope(p30_tail);
            Q4_TRY(hc_collapse(r, L.mlp_hc, h, x, &inj, T, eps, d_exact));
        }
        Q4_TRY(launch_q4_fitq_router_finish_p30(s, p30_tail, &rq));
    } else {
        Q4_TRY(hc_collapse(r, L.mlp_hc, h, x, &inj, T, eps, d_exact));
        Q4_TRY(router_and_topk(r, x, L.router_w, lg, ids, wt, T, E, K, d_exact, cfg_.norm_topk_prob));
        kernels::launch_fitq_rotate_quant_a8(st, x.dev_ptr, gu.rot_in > 1u ? gu.sign_in.dev_ptr : nullptr,
                                             w.fitq_a_i8.dev_ptr, w.fitq_amax.dev_ptr, w.fitq_suma.dev_ptr, T, H_,
                                             gu.rot_in);
    }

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
    mp13.code_mask   = gu.code_mask;
    kernels::FitqMoeParams mp2 = mp13;
    mp2.rot_in    = dn.rot_in;
    mp2.rot_out   = dn.rot_out;
    mp2.code_mask = dn.code_mask;

    const void* w13_osigns = gu.rot_out > 1u ? gu.out_signs.dev_ptr : nullptr;
    const void* w2_osigns  = dn.rot_out > 1u ? dn.out_signs.dev_ptr : nullptr;
    const void* w2_sign_in = dn.rot_in > 1u ? dn.sign_in.dev_ptr : nullptr;
    const auto* d13 = static_cast<const kernels::FitqExpertDesc*>(gu.desc.dev_ptr);
    const auto* d2  = static_cast<const kernels::FitqExpertDesc*>(dn.desc.dev_ptr);

    const bool tp2_early    = opts_.tp == 2u;
    const DeviceView sh_out = tp2_early ? rt : y;
    const Q4DType    sh_dt  = tp2_early ? Q4DType::F32 : Q4DType::BF16;
    const bool use_simt_early   = T < fitq_moe_wmma_min_m();
    const bool tiled_moe_early  = !use_simt_early && fitq_tiled_moe_enabled();
    const bool atomic_w2_early  = tiled_moe_early && fitq_moe_atomic_w2_enabled();
    const kernels::FitqBf16SharedArgs sh_args{
        x.dev_ptr,
        L.shared.gate_w.dev_ptr,
        L.shared.up_w.dev_ptr,
        L.shared.down_w.dev_ptr,
        L.shared.gate_inp.dev_ptr,
        sws.dev_ptr,
        static_cast<uint8_t*>(sws.dev_ptr) + q4_align256(uint64_t(T) * Is * 2u),
        sh_out.dev_ptr,
        Is,
        tp2_early,
        !L.f_shared_gate.valid() && ex.recurrent && d_exact && T <= 16u &&
            (use_simt_early || (tiled_moe_early && !atomic_w2_early)),
    };
    const bool                         sh_fused = kernels::fitq_bf16_shared_fuse_eligible(&sh_args, T, H_);
    const kernels::FitqBf16SharedArgs* sh_ptr   = sh_fused ? &sh_args : nullptr;

    if (use_simt_early) {
        // Decode / small verify: SIMT w13 (+ fused rotate/quant of mid), then SIMT w2 split-K with the top-k
        // combine fused straight into F32 `rt`.
        if (K != 8u || dn.rot_out != 128u || w2_osigns == nullptr) {
            return unsupported("fitq_moe_dispatch: SIMT combine needs topk 8 and down rot_out 128");
        }
        kernels::launch_fitq_moe_w13_t46_p30(
            st, w.fitq_a_i8.dev_ptr, w.fitq_amax.dev_ptr, w.fitq_suma.dev_ptr, ids.dev_ptr, wt.dev_ptr,
            gu.streams.dev_ptr, d13, gu.code_mask, gu.s_row.dev_ptr, w13_osigns, w2_sign_in, dn.rot_in,
            w.fitq_moe_mid_bf16.dev_ptr, w.fitq_moe_mid_i8.dev_ptr, w.fitq_moe_mid_amax.dev_ptr,
            w.fitq_moe_mid_suma.dev_ptr, mp13, w.fitq_moe_splitk.dev_ptr, w.fitq_moe_splitk.size, sh_ptr);
        kernels::launch_fitq_moe_w2_t46_combine_p30(
            st, w.fitq_moe_mid_i8.dev_ptr, w.fitq_moe_mid_amax.dev_ptr, w.fitq_moe_mid_suma.dev_ptr, ids.dev_ptr,
            dn.streams.dev_ptr, d2, dn.code_mask, dn.s_row.dev_ptr, w2_osigns, w.fitq_moe_splitk.dev_ptr,
            w.fitq_moe_splitk.size, rt.dev_ptr, mp2, /*out_is_f32=*/true, sh_ptr);
    } else {
        // Prefill / large verify: deterministic grouped INT8 WMMA (sorted by expert), scatter-combine to F32 `rt`.
        const bool tiled_moe  = tiled_moe_early;
        const bool atomic_w2  = atomic_w2_early;
        const bool e256_tiles = tiled_moe && T <= 16u && E == 256u &&
                                kernels::launch_fitq_moe_group_prep_and_tiles_e256(
                                    st, ids.dev_ptr, w.fitq_moe_exp_off.dev_ptr, w.fitq_moe_pair_pos.dev_ptr,
                                    w.fitq_moe_src_pair.dev_ptr, w.fitq_moe_splitk.dev_ptr, T, E, K, /*tile_bm=*/16u);
        if (!e256_tiles) {
            kernels::launch_fitq_moe_group_prep(st, ids.dev_ptr, w.fitq_moe_exp_cnt.dev_ptr, w.fitq_moe_exp_off.dev_ptr,
                                                w.fitq_moe_pair_pos.dev_ptr, w.fitq_moe_src_pair.dev_ptr, T, E, K);
        }
        if (tiled_moe) {
            if (e256_tiles) mp13.reuse_tiles = true;
            mp2.reuse_tiles = true;
            kernels::launch_fitq_moe_w13_p31(
                st, w.fitq_a_i8.dev_ptr, w.fitq_amax.dev_ptr, w.fitq_suma.dev_ptr, wt.dev_ptr, w.fitq_moe_src_pair.dev_ptr,
                w.fitq_moe_a_sorted.dev_ptr, w.fitq_moe_amax_sorted.dev_ptr, w.fitq_moe_suma_sorted.dev_ptr,
                w.fitq_moe_wts_sorted.dev_ptr, w.fitq_moe_exp_off.dev_ptr, gu.streams.dev_ptr, d13, gu.s_row.dev_ptr,
                w13_osigns, w2_sign_in, dn.rot_in, w.fitq_moe_splitk.dev_ptr, w.fitq_moe_mid_bf16.dev_ptr,
                w.fitq_moe_mid_i8.dev_ptr, w.fitq_moe_mid_amax.dev_ptr, w.fitq_moe_mid_suma.dev_ptr, P, T, mp13,
                /*active_pairs_i32=*/nullptr, sh_ptr);
            bool p31_comb_done = false;
            if (!atomic_w2) {
                p31_comb_done = kernels::launch_fitq_moe_w2_comb_p31(
                    st, w.fitq_moe_mid_i8.dev_ptr, w.fitq_moe_mid_amax.dev_ptr, w.fitq_moe_mid_suma.dev_ptr,
                    ids.dev_ptr, w.fitq_moe_pair_pos.dev_ptr, dn.streams.dev_ptr, d2, dn.s_row.dev_ptr, w2_osigns,
                    rt.dev_ptr, /*out_is_f32=*/true, P, mp2, sh_ptr);
            }
            bool p30w2_atomic_done = false;
            if (!atomic_w2 && !p31_comb_done) {
                p30w2_atomic_done = kernels::launch_fitq_moe_w2_atomic_sh_p31(
                    st, w.fitq_moe_mid_i8.dev_ptr, w.fitq_moe_mid_amax.dev_ptr, w.fitq_moe_mid_suma.dev_ptr,
                    w.fitq_moe_exp_off.dev_ptr, dn.streams.dev_ptr, d2, dn.s_row.dev_ptr, w2_osigns,
                    w.fitq_moe_src_pair.dev_ptr, w.fitq_moe_splitk.dev_ptr, rt.dev_ptr, P, T, mp2, sh_ptr,
                    /*dst_pre_seeded=*/false);
            }
            if (atomic_w2) {
                Q4_TRY(s.memset_async(rt, 0u, rt.size));
                kernels::launch_fitq_moe_w2_het_a8_wmma_atomic_tiled(
                    st, w.fitq_moe_mid_i8.dev_ptr, w.fitq_moe_mid_amax.dev_ptr, w.fitq_moe_mid_suma.dev_ptr,
                    w.fitq_moe_exp_off.dev_ptr, dn.streams.dev_ptr, d2, dn.s_row.dev_ptr, w2_osigns,
                    w.fitq_moe_src_pair.dev_ptr, w.fitq_moe_splitk.dev_ptr, rt.dev_ptr, P, T, mp2);
            } else if (!p31_comb_done && !p30w2_atomic_done) {
                kernels::launch_fitq_moe_w2_p31(
                    st, w.fitq_moe_mid_i8.dev_ptr, w.fitq_moe_mid_amax.dev_ptr, w.fitq_moe_mid_suma.dev_ptr,
                    w.fitq_moe_exp_off.dev_ptr, dn.streams.dev_ptr, d2, dn.s_row.dev_ptr, w2_osigns,
                    w.fitq_moe_splitk.dev_ptr, w.fitq_moe_ypair.dev_ptr, P, T, mp2);
                kernels::launch_fitq_moe_scatter_combine_bf16(st, w.fitq_moe_ypair.dev_ptr, w.fitq_moe_pair_pos.dev_ptr,
                                                              rt.dev_ptr, T, K, H_, /*out_is_f32=*/true, sh_ptr);
            }
        } else {
            kernels::launch_fitq_moe_gather_a8(
                st, w.fitq_a_i8.dev_ptr, w.fitq_amax.dev_ptr, w.fitq_suma.dev_ptr, wt.dev_ptr,
                w.fitq_moe_src_pair.dev_ptr, w.fitq_moe_a_sorted.dev_ptr, w.fitq_moe_amax_sorted.dev_ptr,
                w.fitq_moe_suma_sorted.dev_ptr, w.fitq_moe_wts_sorted.dev_ptr, P, K, H_);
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
            kernels::launch_fitq_moe_scatter_combine_bf16(st, w.fitq_moe_ypair.dev_ptr, w.fitq_moe_pair_pos.dev_ptr,
                                                          rt.dev_ptr, T, K, H_, /*out_is_f32=*/true, sh_ptr);
        }
    }

    // ---- shared expert (BF16 or Launch80 plain8/packed) ----
    if (L.f_shared_gate.valid()) {
        const DeviceView mid = sws.slice(0, uint64_t(T) * Is * 2u);
        const DeviceView sg  = sws.slice(q4_align256(uint64_t(T) * Is * 2u), uint64_t(T) * 4u);
        // [P30] 2-launch fused Plain8 shared expert for Launch80 v1.0.3 (0-bit-diff rows_exact).
        bool p8_sh_done = false;
        if (ex.recurrent && d_exact && L.f_shared_up.valid() && L.f_shared_down.valid()) {
            const bool share_x = (gu.rot_in == L.f_shared_gate.rot_in &&
                                  (gu.rot_in <= 1u || gu.sign_in.dev_ptr == L.f_shared_gate.sign_in.dev_ptr));
            kernels::FitqP8SharedP30Args sp{};
            sp.x_bf16        = x.dev_ptr;
            sp.a_i8          = share_x ? w.fitq_a_i8.dev_ptr : nullptr;
            sp.amax_f32      = share_x ? w.fitq_amax.dev_ptr : nullptr;
            sp.suma_i32      = share_x ? w.fitq_suma.dev_ptr : nullptr;
            sp.gate_u8       = L.f_shared_gate.payload.dev_ptr;
            sp.gate_srow_f16 = L.f_shared_gate.s_row.dev_ptr;
            sp.gate_sign_in  = L.f_shared_gate.rot_in > 1u ? L.f_shared_gate.sign_in.dev_ptr : nullptr;
            sp.up_u8         = L.f_shared_up.payload.dev_ptr;
            sp.up_srow_f16   = L.f_shared_up.s_row.dev_ptr;
            sp.up_sign_in    = L.f_shared_up.rot_in > 1u ? L.f_shared_up.sign_in.dev_ptr : nullptr;
            sp.down_u8       = L.f_shared_down.payload.dev_ptr;
            sp.down_srow_f16 = L.f_shared_down.s_row.dev_ptr;
            sp.down_sign_in  = L.f_shared_down.rot_in > 1u ? L.f_shared_down.sign_in.dev_ptr : nullptr;
            sp.gate_inp_bf16 = L.shared.gate_inp.dev_ptr;
            sp.mid_bf16      = mid.dev_ptr;
            sp.sg_f32        = sg.dev_ptr;
            sp.rt_f32        = rt.dev_ptr;
            sp.out           = sh_out.dev_ptr;
            sp.gate_kind     = L.f_shared_gate.kind;
            sp.up_kind       = L.f_shared_up.kind;
            sp.down_kind     = L.f_shared_down.kind;
            sp.gate_rot_in   = L.f_shared_gate.rot_in;
            sp.gate_rot_out  = L.f_shared_gate.rot_out;
            sp.up_rot_in     = L.f_shared_up.rot_in;
            sp.up_rot_out    = L.f_shared_up.rot_out;
            sp.down_rot_in   = L.f_shared_down.rot_in;
            sp.down_rot_out  = L.f_shared_down.rot_out;
            sp.Is            = Is;
            sp.out_is_f32    = tp2_early;
            p8_sh_done = kernels::launch_fitq_shared_plain8_mlp_add_p30(st, sp, T, H_);
        }
        if (!p8_sh_done) {
            const uint64_t   TI4  = uint64_t(T) * Is * 4u;
            const DeviceView gate = sws.slice(moe_shared_ws_off_gate_f32(T, Is), TI4);
            const DeviceView up   = sws.slice(moe_shared_ws_off_up_f32(T, Is), TI4);
            const DeviceView dnv  = sws.slice(moe_shared_ws_off_down_f32(T, Is), uint64_t(T) * H_ * 4u);
            Q4_TRY(linear_fitq(r, x, L.f_shared_gate, gate, T, /*out_is_f32=*/true, d_exact));
            const bool reuse_su = L.f_shared_gate.kind != FitqStorageKind::Exact &&
                                  L.f_shared_up.kind != FitqStorageKind::Exact &&
                                  L.f_shared_up.rot_in == L.f_shared_gate.rot_in &&
                                  L.f_shared_up.cols == L.f_shared_gate.cols &&
                                  (L.f_shared_up.rot_in <= 1u ||
                                   L.f_shared_up.sign_in.dev_ptr == L.f_shared_gate.sign_in.dev_ptr);
            Q4_TRY(linear_fitq(r, x, L.f_shared_up, up, T, /*out_is_f32=*/true, d_exact, reuse_su));
            Q4_TRY(launch_moe_shared_act(s, gate, up, x, L.shared.gate_inp, mid, sg, T, H_, Is));
            Q4_TRY(linear_fitq(r, mid, L.f_shared_down, dnv, T, /*out_is_f32=*/true, d_exact));
            Q4_TRY(launch_moe_shared_scale_add(s, rt, dnv, sg, sh_out, sh_dt, T, H_));
        }
    } else if (ex.recurrent) {
        if (!sh_fused) Q4_TRY(launch_moe_shared_combine(s, x, L.shared, rt, sh_out, sh_dt, sws, T, d_exact));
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

// FITQ 2.0 MoE compute phase: hc_collapse -> BF16 router -> block-128 A8 quant -> heterogeneous 15-code `input_major`
// routed experts (SIMT decode/verify or grouped WMMA prefill) -> quantized/BF16 shared expert; paired with phase_moe_reduce.
Status Qwen4Graph::fitq2_moe_compute(uint32_t r, const Qwen4LayerViews& L, const Qwen4LayerExec& ex) {
    if (L.fitq2_moe == nullptr || !L.fitq2_moe->gate_up.valid() || !L.fitq2_moe->down.valid()) {
        return bad("fitq2_moe_compute: layer has no FITQ 2.0 routed-expert slabs");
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

    const Fitq2MoeGroup& gu = L.fitq2_moe->gate_up;
    const Fitq2MoeGroup& dn = L.fitq2_moe->down;
    if (!gu.shared_sign_in && gu.rot_in > 1u) {
        return unsupported("fitq2_moe_compute: gate_up needs a shared sign_in");
    }
    if (gu.rows_per_expert / 2u != moe_inter_local_ || dn.cols_per_expert != moe_inter_local_ ||
        gu.num_experts != E || dn.num_experts != E) {
        return bad("fitq2_moe_compute: FITQ 2.0 MoE group shape mismatch vs config");
    }

    void* const    st      = s.native_handle();
    const uint32_t P       = T * K;
    const uint32_t Iloc    = moe_inter_local_;
    const uint32_t a8_b    = cfg_.fitq2_a8_block_size;
    const bool     d_exact = qwen4_dense_rows_exact(ex.recurrent, T, ex.num_seqs);

    Q4HcRouterP28Tail p30_tail;
    Q4HcRouterP28Args& ra = p30_tail.args;
    ra.x          = x;
    ra.w_router   = L.router_w;
    ra.logits     = lg;
    ra.ids        = ids;
    ra.wts        = wt;
    ra.ws         = w.hc_router_p28_ws;
    ra.num_tokens = T;
    ra.topk       = K;
    ra.renorm     = cfg_.norm_topk_prob;
    p30_tail.want_dedup = false;
    const bool p30_fitq2_router =
        qwen4_fitq_hc_router_p30_enabled() && qwen4_hc_router_fuse_p28_enabled() && q4_router_wmma_fused_w15_enabled() &&
        d_exact && q4_topk_fast_enabled() && !q4_router_wmma_enabled() && !q4_router_fast_enabled() &&
        E == kQ4MoeMaxExperts && H_ == kQ4Hidden && K >= 1u && K <= 8u && T <= 16u && a8_b == 128u &&
        q4_hc_router_p28_supported(ra);
    if (p30_fitq2_router) {
        Q4FitqRotQuantP30 rq;
        rq.enabled  = true;
        rq.is_fitq2 = true;
        rq.sign_in  = gu.rot_in > 1u ? gu.sign_in : DeviceView{};
        rq.a_i8     = w.fitq_a_i8;
        rq.amax     = w.fitq2_scale_blk;
        rq.suma     = w.fitq2_wsuma;
        rq.rot_in   = gu.rot_in;
        rq.ws_p30w2 = w.hc_quant_p30w2_ws;
        p30_tail.quant_p30w2 = &rq;
        {
            const Q4HcRouterP28Scope scope(p30_tail);
            Q4_TRY(hc_collapse(r, L.mlp_hc, h, x, &inj, T, eps, d_exact));
        }
        Q4_TRY(launch_q4_fitq_router_finish_p30(s, p30_tail, &rq));
    } else {
        Q4_TRY(hc_collapse(r, L.mlp_hc, h, x, &inj, T, eps, d_exact));
        Q4_TRY(router_and_topk(r, x, L.router_w, lg, ids, wt, T, E, K, d_exact, cfg_.norm_topk_prob));
        kernels::launch_fitq2_rotate_quant_a8_b128(
            st, x.dev_ptr, gu.rot_in > 1u ? gu.sign_in.dev_ptr : nullptr, w.fitq_a_i8.dev_ptr,
            w.fitq2_scale_blk.dev_ptr, w.fitq2_wsuma.dev_ptr, T, H_, gu.rot_in, a8_b);
    }

    kernels::Fitq2MoeParams mp13{};
    mp13.num_rows      = T;
    mp13.num_experts   = E;
    mp13.topk          = K;
    mp13.hidden_size   = H_;
    mp13.inter_size    = Iloc;
    mp13.rot_in        = gu.rot_in;
    mp13.rot_out       = gu.rot_out;
    mp13.a8_block_size = a8_b;
    mp13.gate_cap      = 0.0f;
    mp13.up_cap        = 0.0f;
    mp13.activation    = kernels::FitqMoeActivation::SiluSwiglu;
    mp13.code_mask     = gu.code_mask;
    kernels::Fitq2MoeParams mp2 = mp13;
    mp2.rot_in    = dn.rot_in;
    mp2.rot_out   = dn.rot_out;
    mp2.code_mask = dn.code_mask;

    const void* w13_osigns = gu.rot_out > 1u ? gu.out_signs.dev_ptr : nullptr;
    const void* w2_osigns  = dn.rot_out > 1u ? dn.out_signs.dev_ptr : nullptr;
    const void* w2_sign_in = dn.rot_in > 1u ? dn.sign_in.dev_ptr : nullptr;
    const auto* d13        = static_cast<const kernels::Fitq2ExpertDesc*>(gu.desc.dev_ptr);
    const auto* d2         = static_cast<const kernels::Fitq2ExpertDesc*>(dn.desc.dev_ptr);

    const bool       tp2      = opts_.tp == 2u;
    const DeviceView sh_out   = tp2 ? rt : y;
    const Q4DType    sh_dt    = tp2 ? Q4DType::F32 : Q4DType::BF16;
    const bool       use_simt = (ex.recurrent && d_exact) || (T < fitq_moe_wmma_min_m());

    const kernels::FitqBf16SharedArgs sh_args{
        x.dev_ptr,
        L.shared.gate_w.dev_ptr,
        L.shared.up_w.dev_ptr,
        L.shared.down_w.dev_ptr,
        L.shared.gate_inp.dev_ptr,
        sws.dev_ptr,
        static_cast<uint8_t*>(sws.dev_ptr) + q4_align256(uint64_t(T) * Is * 2u),
        sh_out.dev_ptr,
        Is,
        tp2,
        !L.f2_shared_gate.valid() && ex.recurrent && d_exact && T <= 8u && use_simt,
    };
    const bool                         sh_fused = kernels::fitq_bf16_shared_fuse_eligible(&sh_args, T, H_);
    const kernels::FitqBf16SharedArgs* sh_ptr   = sh_fused ? &sh_args : nullptr;

    const bool f2_sh_share_x = L.f2_shared_gate.valid() && L.f2_shared_up.valid() &&
                               L.f2_shared_gate.kind != FitqStorageKind::Exact &&
                               L.f2_shared_up.kind != FitqStorageKind::Exact &&
                               gu.rot_in == L.f2_shared_gate.rot_in && L.f2_shared_gate.cols == H_ &&
                               L.f2_shared_up.rot_in == L.f2_shared_gate.rot_in && L.f2_shared_up.cols == H_ &&
                               (gu.rot_in <= 1u ||
                                (gu.sign_in.dev_ptr == L.f2_shared_gate.sign_in.dev_ptr &&
                                 gu.sign_in.dev_ptr == L.f2_shared_up.sign_in.dev_ptr));
    const bool f2_sh_can_fuse = use_simt && ex.recurrent && d_exact && f2_sh_share_x && L.f2_shared_down.valid() &&
                                L.f2_shared_down.kind != FitqStorageKind::Exact && L.f2_shared_down.rot_in == 128u &&
                                L.f2_shared_down.sign_in.valid() && a8_b == 128u;
    bool f2_sh_fused_in_moe = false;
    bool comb_pending       = false;
    const bool can_defer    = !use_simt && !(ex.recurrent && d_exact) &&
                              (L.f2_shared_gate.valid() || !ex.recurrent) &&
                              kernels::fitq2_pf_comb_shared_p33_enabled() && (H_ & 7u) == 0u && K <= 16u;
    auto pf_combine = [&]() {
        if (can_defer) {
            comb_pending = true;
            return;
        }
        kernels::launch_fitq_moe_scatter_combine_bf16(st, w.fitq_moe_ypair.dev_ptr, w.fitq_moe_pair_pos.dev_ptr,
                                                      rt.dev_ptr, T, K, H_, /*out_is_f32=*/true, /*shared=*/nullptr);
    };
    auto pf_finish = [&](const DeviceView& dnv, const DeviceView& sg) -> Status {
        if (comb_pending) {
            comb_pending = false;
            if (kernels::launch_fitq_moe_scatter_combine_shared_scale_add_p33(
                    st, w.fitq_moe_ypair.dev_ptr, w.fitq_moe_pair_pos.dev_ptr, dnv.dev_ptr, sg.dev_ptr,
                    sh_out.dev_ptr, T, K, H_, sh_dt == Q4DType::F32)) {
                return Status::Ok();
            }
            kernels::launch_fitq_moe_scatter_combine_bf16(st, w.fitq_moe_ypair.dev_ptr, w.fitq_moe_pair_pos.dev_ptr,
                                                          rt.dev_ptr, T, K, H_, /*out_is_f32=*/true,
                                                          /*shared=*/nullptr);
        }
        return launch_moe_shared_scale_add(s, rt, dnv, sg, sh_out, sh_dt, T, H_);
    };

    if (use_simt) {
        // Chunk `rows_exact` MoE SIMT at <= 8 rows so T=1, 4, 8, 16, 32, 64 all execute the exact
        // same block-128 FP32 reduction order (0-bit-diff T=0 parity across all batch sizes!).
        const uint32_t   h_blks = H_ / fitq2_effective_a8_block(H_, a8_b);
        const uint32_t   step   = (ex.recurrent && d_exact) ? 8u : T;
        const DeviceView mid_sh = sws.slice(0, uint64_t(T) * Is * 2u);
        const DeviceView sg_sh  = sws.slice(q4_align256(uint64_t(T) * Is * 2u), uint64_t(T) * 4u);
        bool             all_sh = f2_sh_can_fuse;
        for (uint32_t t0 = 0u; t0 < T; t0 += step) {
            const uint32_t ct = std::min(step, T - t0);
            mp13.num_rows     = ct;
            mp2.num_rows      = ct;
            const int8_t*  a_sl  = static_cast<const int8_t*>(w.fitq_a_i8.dev_ptr) + uint64_t(t0) * H_;
            const float*   sc_sl = static_cast<const float*>(w.fitq2_scale_blk.dev_ptr) + uint64_t(t0) * h_blks;
            const float*   ws_sl = static_cast<const float*>(w.fitq2_wsuma.dev_ptr) + t0;
            const int32_t* id_sl = static_cast<const int32_t*>(ids.dev_ptr) + uint64_t(t0) * K;
            const float*   wt_sl = static_cast<const float*>(wt.dev_ptr) + uint64_t(t0) * K;
            void*          rt_sl = static_cast<float*>(rt.dev_ptr) + uint64_t(t0) * H_;
            void*          sh_sl = static_cast<uint8_t*>(sh_out.dev_ptr) + uint64_t(t0) * H_ * (tp2 ? 4u : 2u);

            kernels::Fitq2SharedMlpArgs sp{};
            const kernels::Fitq2SharedMlpArgs* sp_ptr = nullptr;
            if (f2_sh_can_fuse && all_sh) {
                sp.x_bf16        = static_cast<const uint8_t*>(x.dev_ptr) + uint64_t(t0) * H2;
                sp.a_i8          = a_sl;
                sp.scale_blk_f32 = sc_sl;
                sp.wsuma_f32     = ws_sl;
                sp.gate_payload  = L.f2_shared_gate.payload.dev_ptr;
                sp.gate_srow_f32 = L.f2_shared_gate.s_row.dev_ptr;
                sp.gate_osigns   = L.f2_shared_gate.rot_out > 1u ? L.f2_shared_gate.out_signs.dev_ptr : nullptr;
                sp.gate_kind     = L.f2_shared_gate.kind;
                sp.gate_code     = L.f2_shared_gate.code;
                sp.gate_unit     = L.f2_shared_gate.unit;
                sp.gate_rot_out  = L.f2_shared_gate.rot_out;
                sp.up_payload    = L.f2_shared_up.payload.dev_ptr;
                sp.up_srow_f32   = L.f2_shared_up.s_row.dev_ptr;
                sp.up_osigns     = L.f2_shared_up.rot_out > 1u ? L.f2_shared_up.out_signs.dev_ptr : nullptr;
                sp.up_kind       = L.f2_shared_up.kind;
                sp.up_code       = L.f2_shared_up.code;
                sp.up_unit       = L.f2_shared_up.unit;
                sp.up_rot_out    = L.f2_shared_up.rot_out;
                sp.down_payload  = L.f2_shared_down.payload.dev_ptr;
                sp.down_srow_f32 = L.f2_shared_down.s_row.dev_ptr;
                sp.down_sign_in  = L.f2_shared_down.sign_in.dev_ptr;
                sp.down_osigns   = L.f2_shared_down.rot_out > 1u ? L.f2_shared_down.out_signs.dev_ptr : nullptr;
                sp.down_kind     = L.f2_shared_down.kind;
                sp.down_code     = L.f2_shared_down.code;
                sp.down_unit     = L.f2_shared_down.unit;
                sp.down_rot_in   = L.f2_shared_down.rot_in;
                sp.down_rot_out  = L.f2_shared_down.rot_out;
                sp.gate_inp_bf16 = L.shared.gate_inp.dev_ptr;
                sp.mid_bf16      = static_cast<uint8_t*>(mid_sh.dev_ptr) + uint64_t(t0) * Is * 2u;
                sp.sg_f32        = static_cast<float*>(sg_sh.dev_ptr) + t0;
                sp.splitk_ws     = w.fitq_splitk.dev_ptr;
                sp.splitk_bytes  = w.fitq_splitk.size;
                sp.rt_f32        = static_cast<const float*>(rt_sl);
                sp.out           = sh_sl;
                sp.Is            = Is;
                sp.a8_block_size = a8_b;
                sp.out_is_f32    = tp2;
                sp_ptr           = &sp;
            }

            bool p32_w13 = false;
            if (sh_ptr == nullptr && ct <= kernels::fitq2_p32_w13_t1_max_t()) {
                p32_w13 = kernels::launch_fitq2_p32_moe_w13_t1_1launch(
                    st, a_sl, sc_sl, ws_sl, id_sl, wt_sl, gu.streams.dev_ptr, d13, gu.s_row.dev_ptr, w13_osigns,
                    w2_sign_in, dn.rot_in, nullptr, w.fitq_moe_mid_i8.dev_ptr, w.fitq2_moe_mid_scale_blk.dev_ptr,
                    w.fitq2_moe_mid_wsuma.dev_ptr, mp13, w.fitq_splitk.dev_ptr, w.fitq_splitk.size, sp_ptr);
            }
            const bool p33_w13 = !p32_w13 && sh_ptr == nullptr &&
                                 kernels::launch_fitq2_p33_moe_w13_split2(
                                     st, a_sl, sc_sl, ws_sl, id_sl, wt_sl, gu.streams.dev_ptr, d13, gu.s_row.dev_ptr,
                                     w13_osigns, w2_sign_in, dn.rot_in, nullptr, w.fitq_moe_mid_i8.dev_ptr,
                                     w.fitq2_moe_mid_scale_blk.dev_ptr, w.fitq2_moe_mid_wsuma.dev_ptr, mp13,
                                     w.fitq_moe_splitk.dev_ptr, w.fitq_moe_splitk.size, sp_ptr);
            const bool p31_w13 = p32_w13 || p33_w13 || ((sh_ptr == nullptr) && kernels::launch_fitq2_moe_w13_dec_unified(
                st, a_sl, sc_sl, ws_sl, id_sl, wt_sl, gu.streams.dev_ptr, d13, gu.s_row.dev_ptr, w13_osigns,
                w2_sign_in, dn.rot_in, nullptr, w.fitq_moe_mid_i8.dev_ptr, w.fitq2_moe_mid_scale_blk.dev_ptr,
                w.fitq2_moe_mid_wsuma.dev_ptr, mp13, w.fitq_moe_splitk.dev_ptr, w.fitq_moe_splitk.size, sp_ptr));
            if (!p31_w13) {
                all_sh = false;
                sp_ptr = nullptr;
                kernels::launch_fitq2_moe_w13_het_a8_simt(
                    st, a_sl, sc_sl, ws_sl, id_sl, wt_sl, gu.streams.dev_ptr, d13, gu.s_row.dev_ptr, w13_osigns,
                    w2_sign_in, dn.rot_in, w.fitq_moe_mid_bf16.dev_ptr, w.fitq_moe_mid_i8.dev_ptr,
                    w.fitq2_moe_mid_scale_blk.dev_ptr, w.fitq2_moe_mid_wsuma.dev_ptr, mp13, w.fitq_moe_splitk.dev_ptr,
                    w.fitq_moe_splitk.size, (t0 == 0u && ct == T) ? sh_ptr : nullptr);
            }

            const bool can_w2_p2p = tp2 && (H_ & 3u) == 0u && ex.recurrent && d_exact && T <= 8u && t0 == 0u &&
                                    ct == T && sh_ptr == nullptr && kernels::fitq2_p32_w2_p2p_enabled() &&
                                    kernels::fitq2_p32_w2_p2p_hc_write_norm_eligible(p2p_state(r, uint64_t(T) * H_), T,
                                                                                     H_, hc_, K);
            auto record_w2_p2p = [&]() {
                const auto lo = kernels::fitq2_p32_w2_scratch_layout(T, K, H_, sp_ptr != nullptr);
                kernels::Fitq2P32W2P2PInput wi{};
                wi.y_pair_bf16 = w.fitq_moe_splitk.dev_ptr;
                if (sp_ptr != nullptr) {
                    wi.sh_down_f32 = static_cast<const uint8_t*>(w.fitq_moe_splitk.dev_ptr) + lo.sh_down_offset;
                    wi.sg_f32      = sg_sh.dev_ptr;
                }
                wi.topk                               = K;
                tl_hc_fuse.pending_w2_p32[r & 1u]     = wi;
                tl_hc_fuse.has_pending_w2_p32[r & 1u] = true;
            };
            bool p32_w2 = false;
            if (sh_ptr == nullptr && ct >= kernels::fitq2_p32_w2_dedup_min_t()) {
                p32_w2 = kernels::launch_fitq2_p32_moe_w2_dedup_dec(
                    st, w.fitq_moe_mid_i8.dev_ptr, w.fitq2_moe_mid_scale_blk.dev_ptr, w.fitq2_moe_mid_wsuma.dev_ptr,
                    id_sl, dn.streams.dev_ptr, d2, dn.s_row.dev_ptr, w2_osigns,
                    (sp_ptr != nullptr) ? sh_sl : rt_sl, (sp_ptr != nullptr) ? tp2 : true, mp2,
                    w.fitq_moe_splitk.dev_ptr, w.fitq_moe_splitk.size, sp_ptr, /*skip_p2_sum=*/can_w2_p2p);
                if (p32_w2 && can_w2_p2p) record_w2_p2p();
            }
            bool p31_skipped_p2 = false;
            const bool p31_w2 = p32_w2 || ((sh_ptr == nullptr) && kernels::launch_fitq2_moe_w2_comb_shared_dec(
                st, w.fitq_moe_mid_i8.dev_ptr, w.fitq2_moe_mid_scale_blk.dev_ptr, w.fitq2_moe_mid_wsuma.dev_ptr,
                id_sl, dn.streams.dev_ptr, d2, dn.s_row.dev_ptr, w2_osigns,
                (sp_ptr != nullptr) ? sh_sl : rt_sl, (sp_ptr != nullptr) ? tp2 : true, mp2,
                w.fitq_moe_splitk.dev_ptr, w.fitq_moe_splitk.size, sp_ptr,
                /*skip_p2_sum=*/can_w2_p2p, &p31_skipped_p2));
            if (!p32_w2 && p31_w2 && p31_skipped_p2) record_w2_p2p();
            if (!p31_w2) {
                all_sh = false;
                kernels::launch_fitq2_moe_w2_het_a8_simt_combine(
                    st, w.fitq_moe_mid_i8.dev_ptr, w.fitq2_moe_mid_scale_blk.dev_ptr, w.fitq2_moe_mid_wsuma.dev_ptr,
                    id_sl, dn.streams.dev_ptr, d2, dn.s_row.dev_ptr, w2_osigns, rt_sl, /*out_is_f32=*/true, mp2,
                    w.fitq_moe_splitk.dev_ptr, w.fitq_moe_splitk.size, (t0 == 0u && ct == T) ? sh_ptr : nullptr);
            }
        }
        f2_sh_fused_in_moe = all_sh;
    } else {
        const bool p33_c16 =
            kernels::fitq2_p33_moe_c16_eligible(mp13, mp2, dn.rot_in) &&
            kernels::launch_fitq2_p33_moe_c16_w13(
                st, w.fitq_a_i8.dev_ptr, w.fitq2_scale_blk.dev_ptr, w.fitq2_wsuma.dev_ptr, ids.dev_ptr, wt.dev_ptr,
                gu.streams.dev_ptr, d13, gu.s_row.dev_ptr, w13_osigns, w2_sign_in, dn.rot_in, nullptr,
                w.fitq_moe_mid_i8.dev_ptr, w.fitq2_moe_mid_scale_blk.dev_ptr, w.fitq2_moe_mid_wsuma.dev_ptr, mp13,
                w.fitq_moe_splitk.dev_ptr, w.fitq_moe_splitk.size) &&
            kernels::launch_fitq2_p33_moe_c16_w2(
                st, w.fitq_moe_mid_i8.dev_ptr, w.fitq2_moe_mid_scale_blk.dev_ptr, w.fitq2_moe_mid_wsuma.dev_ptr,
                ids.dev_ptr, dn.streams.dev_ptr, d2, dn.s_row.dev_ptr, w2_osigns, rt.dev_ptr, /*out_is_f32=*/true,
                mp2, w.fitq_moe_ypair.dev_ptr, w.fitq_moe_ypair.size);
        if (!p33_c16) {
        const bool e256_tiles = T <= 16u && E == 256u &&
                                kernels::launch_fitq_moe_group_prep_and_tiles_e256(
                                    st, ids.dev_ptr, w.fitq_moe_exp_off.dev_ptr, w.fitq_moe_pair_pos.dev_ptr,
                                    w.fitq_moe_src_pair.dev_ptr, w.fitq_moe_splitk.dev_ptr, T, E, K, /*tile_bm=*/16u);
        if (!e256_tiles) {
            kernels::launch_fitq_moe_group_prep(st, ids.dev_ptr, w.fitq_moe_exp_cnt.dev_ptr, w.fitq_moe_exp_off.dev_ptr,
                                                w.fitq_moe_pair_pos.dev_ptr, w.fitq_moe_src_pair.dev_ptr, T, E, K);
        }
        bool pf_v2_done = false;
        if (T > 256u && kernels::fitq2_moe_i8_pf_v2_enabled() && kernels::fitq2_moe_i8_pf_v2_eligible(mp13, mp2)) {
            const bool at    = kernels::fitq2_moe_i8_w2_atomic_enabled();
            mp13.reuse_tiles = false;
            mp2.reuse_tiles  = true;
            const bool v3    = kernels::fitq2_moe_i8_pf_v3_enabled();
            auto* w13_fn     = v3 ? &kernels::launch_fitq2_moe_w13_i8_pf_v3 : &kernels::launch_fitq2_moe_w13_i8_pf_v2;
            auto* w2_fn      = v3 ? &kernels::launch_fitq2_moe_w2_i8_pf_v3 : &kernels::launch_fitq2_moe_w2_i8_pf_v2;
            if (w13_fn(
                    st, w.fitq_a_i8.dev_ptr, w.fitq2_scale_blk.dev_ptr, w.fitq2_wsuma.dev_ptr, wt.dev_ptr,
                    w.fitq_moe_src_pair.dev_ptr, w.fitq_moe_exp_off.dev_ptr, gu.streams.dev_ptr, d13,
                    gu.s_row.dev_ptr, w13_osigns, w2_sign_in, dn.rot_in, w.fitq_moe_splitk.dev_ptr,
                    w.fitq_moe_mid_bf16.dev_ptr, w.fitq_moe_mid_i8.dev_ptr, w.fitq2_moe_mid_scale_blk.dev_ptr,
                    w.fitq2_moe_mid_wsuma.dev_ptr, P, T, mp13) &&
                w2_fn(
                    st, w.fitq_moe_mid_i8.dev_ptr, w.fitq2_moe_mid_scale_blk.dev_ptr, w.fitq2_moe_mid_wsuma.dev_ptr,
                    w.fitq_moe_exp_off.dev_ptr, dn.streams.dev_ptr, d2, dn.s_row.dev_ptr, w2_osigns,
                    w.fitq_moe_splitk.dev_ptr, w.fitq_moe_ypair.dev_ptr, at, w.fitq_moe_src_pair.dev_ptr, rt.dev_ptr,
                    /*dst_pre_seeded=*/false, P, T, mp2)) {
                if (!at) pf_combine();
                pf_v2_done = true;
            }
        } else if (T >= 256u && kernels::fitq2_moe_fp8_pf_enabled() &&
                   kernels::fitq2_moe_fp8_pf_eligible(mp13, mp2) &&
                   kernels::launch_fitq2_rotate_quant_fp8_b128(st, x.dev_ptr,
                                                               gu.rot_in > 1u ? gu.sign_in.dev_ptr : nullptr,
                                                               w.fitq_moe_mid_bf16.dev_ptr,
                                                               w.fitq2_moe_mid_wsuma.dev_ptr, T, H_, gu.rot_in)) {
            const bool at    = kernels::fitq2_moe_fp8_w2_atomic_enabled();
            mp13.reuse_tiles = false;
            mp2.reuse_tiles  = true;
            if (kernels::launch_fitq2_moe_w13_fp8_wmma(
                    st, w.fitq_moe_mid_bf16.dev_ptr, w.fitq2_moe_mid_wsuma.dev_ptr, wt.dev_ptr,
                    w.fitq_moe_src_pair.dev_ptr, w.fitq_moe_exp_off.dev_ptr, gu.streams.dev_ptr, d13,
                    gu.s_row.dev_ptr, w13_osigns, w2_sign_in, dn.rot_in, w.fitq_moe_splitk.dev_ptr,
                    w.fitq_moe_mid_i8.dev_ptr, w.fitq2_moe_mid_scale_blk.dev_ptr, P, T, mp13) &&
                kernels::launch_fitq2_moe_w2_fp8_wmma(
                    st, w.fitq_moe_mid_i8.dev_ptr, w.fitq2_moe_mid_scale_blk.dev_ptr, w.fitq_moe_exp_off.dev_ptr,
                    dn.streams.dev_ptr, d2, dn.s_row.dev_ptr, w2_osigns, w.fitq_moe_splitk.dev_ptr,
                    w.fitq_moe_ypair.dev_ptr, at, w.fitq_moe_src_pair.dev_ptr, rt.dev_ptr, /*dst_pre_seeded=*/false,
                    P, T, mp2)) {
                if (!at) pf_combine();
                pf_v2_done = true;
            }
        }
        if (!pf_v2_done) {
            mp13.reuse_tiles = e256_tiles;
            const bool pf_w13_ok = kernels::launch_fitq2_moe_w13_pf_fast(
                    st, w.fitq_a_i8.dev_ptr, w.fitq2_scale_blk.dev_ptr, w.fitq2_wsuma.dev_ptr, wt.dev_ptr,
                    w.fitq_moe_src_pair.dev_ptr, w.fitq_moe_exp_off.dev_ptr, gu.streams.dev_ptr, d13, gu.s_row.dev_ptr,
                    w13_osigns, w2_sign_in, dn.rot_in, w.fitq_moe_splitk.dev_ptr, w.fitq_moe_mid_bf16.dev_ptr,
                    w.fitq_moe_mid_i8.dev_ptr, w.fitq2_moe_mid_scale_blk.dev_ptr, w.fitq2_moe_mid_wsuma.dev_ptr, P, T, mp13);
            if (!pf_w13_ok) {
                kernels::launch_fitq2_moe_w13_het_a8_wmma_gather(
                    st, w.fitq_a_i8.dev_ptr, w.fitq2_scale_blk.dev_ptr, w.fitq2_wsuma.dev_ptr, wt.dev_ptr,
                    w.fitq_moe_src_pair.dev_ptr, w.fitq_moe_exp_off.dev_ptr, gu.streams.dev_ptr, d13, gu.s_row.dev_ptr,
                    w13_osigns, w2_sign_in, dn.rot_in, w.fitq_moe_splitk.dev_ptr, w.fitq_moe_mid_bf16.dev_ptr,
                    w.fitq_moe_mid_i8.dev_ptr, w.fitq2_moe_mid_scale_blk.dev_ptr, w.fitq2_moe_mid_wsuma.dev_ptr, P, T, mp13);
            }
            mp2.reuse_tiles = pf_w13_ok ? true : (T <= 64u);
            if (!kernels::launch_fitq2_moe_w2_pf_fast(
                    st, w.fitq_moe_mid_i8.dev_ptr, w.fitq2_moe_mid_scale_blk.dev_ptr, w.fitq2_moe_mid_wsuma.dev_ptr,
                    w.fitq_moe_exp_off.dev_ptr, dn.streams.dev_ptr, d2, dn.s_row.dev_ptr, w2_osigns,
                    w.fitq_moe_splitk.dev_ptr, w.fitq_moe_ypair.dev_ptr, P, T, mp2)) {
                mp2.reuse_tiles = (T <= 64u) || (T > 256u);
                kernels::launch_fitq2_moe_w2_het_a8_wmma(
                    st, w.fitq_moe_mid_i8.dev_ptr, w.fitq2_moe_mid_scale_blk.dev_ptr, w.fitq2_moe_mid_wsuma.dev_ptr,
                    w.fitq_moe_exp_off.dev_ptr, dn.streams.dev_ptr, d2, dn.s_row.dev_ptr, w2_osigns,
                    w.fitq_moe_splitk.dev_ptr, w.fitq_moe_ypair.dev_ptr, P, T, mp2);
            }
            pf_combine();
        }
        }
    }

    // ---- shared expert (quantized FITQ 2.0 packed/plain8 or exact BF16) ----
    if (f2_sh_fused_in_moe) {
        // Shared expert gate/up/sg/down already fused inside P31 MoE kernels above.
    } else if (L.f2_shared_gate.valid()) {
        const DeviceView mid     = sws.slice(0, uint64_t(T) * Is * 2u);
        const DeviceView sg      = sws.slice(q4_align256(uint64_t(T) * Is * 2u), uint64_t(T) * 4u);
        const bool       share_x = L.f2_shared_gate.kind != FitqStorageKind::Exact &&
                                   L.f2_shared_up.kind != FitqStorageKind::Exact &&
                                   gu.rot_in == L.f2_shared_gate.rot_in && L.f2_shared_gate.cols == H_ &&
                                   L.f2_shared_up.rot_in == L.f2_shared_gate.rot_in && L.f2_shared_up.cols == H_ &&
                                   (gu.rot_in <= 1u ||
                                    (gu.sign_in.dev_ptr == L.f2_shared_gate.sign_in.dev_ptr &&
                                     gu.sign_in.dev_ptr == L.f2_shared_up.sign_in.dev_ptr));
        bool sh2_done = false;
        if (ex.recurrent && d_exact && share_x && L.f2_shared_up.valid() && L.f2_shared_down.valid() &&
            L.f2_shared_down.kind != FitqStorageKind::Exact && L.f2_shared_down.rot_in == 128u &&
            L.f2_shared_down.sign_in.valid() && a8_b == 128u) {
            const uint32_t h_blks = H_ / fitq2_effective_a8_block(H_, a8_b);
            sh2_done              = true;
            for (uint32_t t0 = 0u; t0 < T; t0 += 8u) {
                const uint32_t ct = std::min(8u, T - t0);
                kernels::Fitq2SharedMlpArgs sp{};
                sp.x_bf16        = static_cast<const uint8_t*>(x.dev_ptr) + uint64_t(t0) * H2;
                sp.a_i8          = static_cast<const int8_t*>(w.fitq_a_i8.dev_ptr) + uint64_t(t0) * H_;
                sp.scale_blk_f32 = static_cast<const float*>(w.fitq2_scale_blk.dev_ptr) + uint64_t(t0) * h_blks;
                sp.wsuma_f32     = static_cast<const float*>(w.fitq2_wsuma.dev_ptr) + t0;
                sp.gate_payload  = L.f2_shared_gate.payload.dev_ptr;
                sp.gate_srow_f32 = L.f2_shared_gate.s_row.dev_ptr;
                sp.gate_osigns   = L.f2_shared_gate.rot_out > 1u ? L.f2_shared_gate.out_signs.dev_ptr : nullptr;
                sp.gate_kind     = L.f2_shared_gate.kind;
                sp.gate_code     = L.f2_shared_gate.code;
                sp.gate_unit     = L.f2_shared_gate.unit;
                sp.gate_rot_out  = L.f2_shared_gate.rot_out;
                sp.up_payload    = L.f2_shared_up.payload.dev_ptr;
                sp.up_srow_f32   = L.f2_shared_up.s_row.dev_ptr;
                sp.up_osigns     = L.f2_shared_up.rot_out > 1u ? L.f2_shared_up.out_signs.dev_ptr : nullptr;
                sp.up_kind       = L.f2_shared_up.kind;
                sp.up_code       = L.f2_shared_up.code;
                sp.up_unit       = L.f2_shared_up.unit;
                sp.up_rot_out    = L.f2_shared_up.rot_out;
                sp.down_payload  = L.f2_shared_down.payload.dev_ptr;
                sp.down_srow_f32 = L.f2_shared_down.s_row.dev_ptr;
                sp.down_sign_in  = L.f2_shared_down.sign_in.dev_ptr;
                sp.down_osigns   = L.f2_shared_down.rot_out > 1u ? L.f2_shared_down.out_signs.dev_ptr : nullptr;
                sp.down_kind     = L.f2_shared_down.kind;
                sp.down_code     = L.f2_shared_down.code;
                sp.down_unit     = L.f2_shared_down.unit;
                sp.down_rot_in   = L.f2_shared_down.rot_in;
                sp.down_rot_out  = L.f2_shared_down.rot_out;
                sp.gate_inp_bf16 = L.shared.gate_inp.dev_ptr;
                sp.mid_bf16      = static_cast<uint8_t*>(mid.dev_ptr) + uint64_t(t0) * Is * 2u;
                sp.sg_f32        = static_cast<float*>(sg.dev_ptr) + t0;
                sp.splitk_ws     = w.fitq_splitk.dev_ptr;
                sp.splitk_bytes  = w.fitq_splitk.size;
                sp.rt_f32        = static_cast<const float*>(rt.dev_ptr) + uint64_t(t0) * H_;
                sp.out           = static_cast<uint8_t*>(sh_out.dev_ptr) + uint64_t(t0) * H_ * (tp2 ? 4u : 2u);
                sp.Is            = Is;
                sp.a8_block_size = a8_b;
                sp.out_is_f32    = tp2;
                if (!kernels::launch_fitq2_shared_mlp_add_simt(st, sp, ct, H_)) {
                    sh2_done = false;
                    break;
                }
            }
        }
        if (!sh2_done) {
            const uint64_t   TI4  = uint64_t(T) * Is * 4u;
            const DeviceView gate = sws.slice(moe_shared_ws_off_gate_f32(T, Is), TI4);
            const DeviceView up   = sws.slice(moe_shared_ws_off_up_f32(T, Is), TI4);
            const DeviceView dnv  = sws.slice(moe_shared_ws_off_down_f32(T, Is), uint64_t(T) * H_ * 4u);
            bool gu_multi_done = false;
            if (!d_exact && T >= fitq_wmma_min_m() && T <= 16u && share_x && L.f2_shared_up.valid() &&
                L.f2_shared_gate.kind == L.f2_shared_up.kind && L.f2_shared_gate.code == L.f2_shared_up.code &&
                L.f2_shared_gate.rot_out == L.f2_shared_up.rot_out && L.f2_shared_gate.cols == L.f2_shared_up.cols) {
                const kernels::Fitq2DenseMultiTarget tg[2] = {
                    {L.f2_shared_gate.payload.dev_ptr, L.f2_shared_gate.s_row.dev_ptr,
                     L.f2_shared_gate.rot_out > 1u ? L.f2_shared_gate.out_signs.dev_ptr : nullptr, gate.dev_ptr,
                     L.f2_shared_gate.rows, L.f2_shared_gate.unit, true},
                    {L.f2_shared_up.payload.dev_ptr, L.f2_shared_up.s_row.dev_ptr,
                     L.f2_shared_up.rot_out > 1u ? L.f2_shared_up.out_signs.dev_ptr : nullptr, up.dev_ptr,
                     L.f2_shared_up.rows, L.f2_shared_up.unit, true},
                };
                gu_multi_done = kernels::launch_fitq2_dense_multi_a8_wmma(
                    st, w.fitq_a_i8.dev_ptr, w.fitq2_scale_blk.dev_ptr, w.fitq2_wsuma.dev_ptr, tg, 2u, T,
                    L.f2_shared_gate.cols, L.f2_shared_gate.rot_out, a8_b, L.f2_shared_gate.kind,
                    L.f2_shared_gate.code, w.fitq_splitk.dev_ptr, w.fitq_splitk.size);
            }
            if (!gu_multi_done) {
                const bool sg_fp8 = !d_exact && T >= 256u && !w.fitq2_pf_w_fp8.empty() &&
                                    w.fitq2_pf_w_fp8.find(L.f2_shared_gate.payload.dev_ptr) != w.fitq2_pf_w_fp8.end();
                const bool su_fp8 = !d_exact && T >= 256u && !w.fitq2_pf_w_fp8.empty() &&
                                    w.fitq2_pf_w_fp8.find(L.f2_shared_up.payload.dev_ptr) != w.fitq2_pf_w_fp8.end();
                Q4_TRY(linear_fitq2(r, x, L.f2_shared_gate, gate, T, /*out_is_f32=*/true, d_exact,
                                    sg_fp8 ? false : share_x));
                const bool reuse_su =
                    su_fp8 ? (sg_fp8 && L.f2_shared_up.cols == L.f2_shared_gate.cols)
                           : (!sg_fp8 && L.f2_shared_gate.kind != FitqStorageKind::Exact &&
                              L.f2_shared_up.kind != FitqStorageKind::Exact &&
                              L.f2_shared_up.rot_in == L.f2_shared_gate.rot_in &&
                              L.f2_shared_up.cols == L.f2_shared_gate.cols &&
                              (L.f2_shared_up.rot_in <= 1u ||
                               L.f2_shared_up.sign_in.dev_ptr == L.f2_shared_gate.sign_in.dev_ptr));
                Q4_TRY(linear_fitq2(r, x, L.f2_shared_up, up, T, /*out_is_f32=*/true, d_exact, reuse_su));
            }
            Q4_TRY(launch_moe_shared_act(s, gate, up, x, L.shared.gate_inp, mid, sg, T, H_, Is));
            Q4_TRY(linear_fitq2(r, mid, L.f2_shared_down, dnv, T, /*out_is_f32=*/true, d_exact));
            Q4_TRY(pf_finish(dnv, sg));
        }
    } else if (ex.recurrent) {
        if (!sh_fused) Q4_TRY(launch_moe_shared_combine(s, x, L.shared, rt, sh_out, sh_dt, sws, T, d_exact));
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
        Q4_TRY(pf_finish(dnv, sg));
    }
    return Status::Ok();
}

Status Qwen4Graph::phase_moe_compute(uint32_t r, const Qwen4LayerViews& L, const Qwen4LayerExec& ex) {
    if (cfg_.is_fitq2) return fitq2_moe_compute(r, L, ex);
    if (cfg_.is_fitq) return fitq_moe_compute(r, L, ex);
    if (cfg_.is_exl3) return exl3_moe_compute(r, L, ex);
    RankWs&          w   = ws_[r];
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
    const DeviceView rws = w.m_routed_ws.slice(0, moe_routed_workspace_bytes(T, K, moe_inter_local_, H_));
    // Small batches (decode / verify): router + bucketing in ONE launch; the routed launcher then skips its bucket.
    const bool fused_route = T <= kQ4MoeNSplitMaxTokens && K <= 8u && E <= kQ4MoeMaxExperts && (E % 32u) == 0u;
    const bool rt_aligned =
        ((reinterpret_cast<uintptr_t>(x.dev_ptr) | reinterpret_cast<uintptr_t>(L.router_w.dev_ptr)) & 15u) == 0u &&
        ((reinterpret_cast<uintptr_t>(ids.dev_ptr) | reinterpret_cast<uintptr_t>(wt.dev_ptr)) & 3u) == 0u;
    if (!fused_route && rt_aligned && q4_pf_router_wmma_supported(T, E, H_, K, d_exact)) {
        // [SubFrame] Opt-in 1-term FP16 WMMA 64x256x32 + wave32 DPP top-8 prefill router on FP8 MoE path.
        Q4_TRY(launch_q4_pf_router_f16_wmma(s, x, L.router_w, ids, wt, T, E, H_, K, cfg_.norm_topk_prob));
    } else {
        // Replicated router (F32 logits): identical inputs on both ranks => identical top-k.
        Q4_TRY(router_bf16(r, x, L.router_w, lg, T, E, H_, d_exact));
        if (fused_route) {
            Q4_TRY(launch_moe_topk_and_bucket(s, lg, ids, wt, rws, T, E, K, cfg_.norm_topk_prob));
        } else {
            Q4_TRY(router_topk_softmax(s, lg, ids, wt, T, E, K, cfg_.norm_topk_prob));
        }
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
        // [SubFrame] SP2 persistent planar prefill: defer Reduce-Scatter into next layer's planar HC or final handoff.
        if (tl_hc_fuse.sp2.owner == this && tl_hc_fuse.sp2.active && T == tl_hc_fuse.sp2.T) {
            if (r == 0u) {
                tl_hc_fuse.sp2.has_pending_rs = true;
                tl_hc_fuse.sp2.rs_from_moe    = true;
                tl_hc_fuse.sp2.rs_round_bf16  = true;
            }
            return Status::Ok();
        }
        // One AllReduce of the F32 partials, one RNE rounding to BF16 (+ fused h += inj * y).
        const uint64_t ne = uint64_t(T) * H_;
        if ((H_ & 3u) == 0u) {
            const bool wire_bf16 = p2p_reduce_wire_bf16(ex.recurrent, T, H_);  // [P20-W4] + MAGNETO_Q4_P2P_DEC_WBF16_P20
            // [P14b] run_body's permit (the next launch is the attn hc_collapse of layer l + 1) lets the whole fused
            // AllReduce + hc_write defer into it (AllReduce + write + RMSNorm in one launch). TP=2 reads the permit
            // WITHOUT clearing it: both ranks must see it (run_decoder_layer clears it after the rank loop).
            const bool                  has_w2_p32 = tl_hc_fuse.has_pending_w2_p32[r & 1u];
            kernels::Fitq2P32W2P2PInput w2_p32{};
            if (has_w2_p32) {
                w2_p32                                = tl_hc_fuse.pending_w2_p32[r & 1u];
                tl_hc_fuse.has_pending_w2_p32[r & 1u] = false;
            }
            if (tl_hc_fuse.permit_owner == this && p2p_fuse_write_norm_enabled(T, H_, hc_)) {
                hc_defer_write(this, r, rt, Q4DType::F32, T, /*p2p=*/true, /*round_bf16=*/true, wire_bf16,
                               &p2p_state(r, ne), /*p2p_pipe=*/false, DeviceView{}, has_w2_p32, w2_p32);
                return Status::Ok();
            }
            if (has_w2_p32) {
                const auto ha = ar_hc_args(rt, h, inj, T, H_, hc_, /*round_bf16=*/true, wire_bf16,
                                           p2p_hc_write_recurrent_flag(ex.recurrent));
                if (!kernels::launch_fitq2_p32_w2_p2p_hc_write(s.native_handle(), p2p_state(r, ne), ha, w2_p32)) {
                    return bad("phase_moe_reduce: launch_fitq2_p32_w2_p2p_hc_write failed");
                }
                return Status::Ok();
            }
            const bool d_exact = qwen4_dense_rows_exact(ex.recurrent, T, ex.num_seqs);
            const bool wht6    = k_p2p::p2p_wht6_out_supported(s, p2p_state(r, ne), T, H_);
            bool       use_bulk = false;
            if (p19_prefill_route_enabled()) {
                // [P19-W4] same shared decision as phase_mixer_reduce (+ run_body's permit, read WITHOUT clearing it: both ranks).
                Qwen4P19ReduceIn in;
                in.tp2         = true;
                in.recurrent   = ex.recurrent;
                in.d_exact     = d_exact;
                in.need_permit = true;
                in.have_permit = tl_hc_fuse.permit_owner == this;
                in.w14         = q4_hc_write_down_w14_enabled();
                in.class_f     = hc_class_f_supported(T, H_, hc_, lowrank_);
                in.wht6        = wht6;
                in.bulk_i8     = !wht6 && k_p2p::p2p_bulk_i8_out_supported(s, p2p_state(r, ne), T, H_, wire_bf16);
                in.T           = T;
                in.hidden      = H_;
                in.read_max    = kQ4HcWriteReadMaxTokens;
                const Qwen4P19ReduceDecision rd = qwen4_p19_prefill_reduce_route(in);
                if (!ex.recurrent && T > kQ4HcWriteReadMaxTokens) p19_log_route_once(1u, rd, T, H_);
                use_bulk = rd.route != Qwen4P19ReduceRoute::HcWrite;
            } else {
                use_bulk = tl_hc_fuse.permit_owner == this && !ex.recurrent && !d_exact && T > kQ4HcWriteReadMaxTokens &&
                           T <= 65535u && q4_hc_write_down_w14_enabled() && hc_class_f_supported(T, H_, hc_, lowrank_) &&
                           (wht6 || k_p2p::p2p_bulk_i8_out_supported(s, p2p_state(r, ne), T, H_, wire_bf16));
            }
            if (use_bulk) {
                k_p2p::P2PAllReduceBulkOutArgs ba;
                ba.input      = rt;
                ba.y_out      = y;
                ba.num_tokens = T;
                ba.hidden     = H_;
                ba.round_bf16 = true;
                if (!wht6 && !q4_pf_hc_sp_p17_enabled() && !(q4_pf_hc_sp_p30_enabled() && T < 8192u) &&
                    k_p2p::p2p_bulk_i8_pipe_supported(s, p2p_state(r, ne), T, H_, wire_bf16)) {
                    hc_defer_write(this, r, y, Q4DType::BF16, T, /*p2p=*/false, /*round_bf16=*/true, wire_bf16,
                                   &p2p_state(r, ne), /*p2p_pipe=*/true, rt);
                    return Status::Ok();
                }
                if (!wht6 && k_p2p::p2p_pull_sdma_p30_supported(s, p2p_state(r, ne), T, H_)) {
                    k_p2p::P2PPullSdmaArgs pa;
                    pa.input      = rt;
                    pa.peer_input = rows_of(ws_[1u - r].m_routed, T, uint64_t(H_) * 4u);
                    pa.landing    = rows_of(w.y_part, T, uint64_t(H_) * 4u);
                    pa.y_out      = y;
                    pa.num_tokens = T;
                    pa.hidden     = H_;
                    pa.in_dtype   = k_p2p::P2PDType::F32;
                    pa.out_bf16   = true;
                    Q4_TRY(k_p2p::launch_p2p_allreduce_pull_sdma_bf16_p30(s, p2p_state(r, ne), pa));
                    hc_defer_write(this, r, y, Q4DType::BF16, T);
                    return Status::Ok();
                }
                Q4_TRY(wht6 ? k_p2p::launch_p2p_allreduce_wht6_out(s, p2p_state(r, ne), ba)
                            : k_p2p::launch_p2p_allreduce_bulk_i8_out(s, p2p_state(r, ne), ba));
                hc_defer_write(this, r, y, Q4DType::BF16, T);
                return Status::Ok();
            }
            return k_p2p::launch_p2p_allreduce_hc_write(
                s, p2p_state(r, ne),
                ar_hc_args(rt, h, inj, T, H_, hc_, /*round_bf16=*/true, wire_bf16, p2p_hc_write_recurrent_flag(ex.recurrent)));
        }
        Q4_TRY(k_p2p::launch_p2p_allreduce(s, p2p_state(r, ne), ar_args(rt, y, ne, k_p2p::P2PDType::BF16)));
    }
    // [12-3] TP=1 with run_body's permit (the next launch is the attn hc_collapse of layer l + 1): defer the write
    // into that collapse. Without the permit (last layer, PLE / tap / hook next, MTP, external callers) write now.
    const bool permit = tl_hc_fuse.permit_owner == this;
    tl_hc_fuse.permit_owner = nullptr;
    const bool d_exact   = qwen4_dense_rows_exact(ex.recurrent, T, ex.num_seqs);
    const bool tp1_defer = (T <= kQ4HcWriteReadMaxTokens && hc_fuse_write_norm_enabled()) ||
                           (!d_exact && T > kQ4HcWriteReadMaxTokens && T <= 65535u && q4_hc_write_down_w14_enabled() &&
                            hc_class_f_supported(T, H_, hc_, lowrank_));
    if (permit && opts_.tp == 1u && r == 0u && tp1_defer) {
        hc_defer_write(this, r, y, Q4DType::BF16, T);
        return Status::Ok();
    }
    return launch_hc_write(s, h, y, Q4DType::BF16, inj, T, H_, hc_);
}

Status Qwen4Graph::head_rank(uint32_t r, bool mtp, std::span<const uint32_t> sel, uint32_t row_offset,
                             bool rows_exact, bool greedy_hs, bool hc_rows_exact) {
    RankWs&        w  = ws_[r];
    HipStream&     s  = stream(r);
    const uint32_t n  = uint32_t(sel.size());
    const uint64_t rb = uint64_t(C_) * 2u;

    // [12-3] The head gathers / collapses the residual: no hc_write may still be deferred (no-op safety net; the last
    // layer never defers).
    Q4_TRY(hc_flush_deferred(this, r, s, w.h, w.inj, H_, hc_));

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
            kernels::FitqHsP2PSeed        p2p_seed{};
            const kernels::FitqHsP2PSeed* p2p_seed_ptr = hs_p2p_seed_fitq(hs_seed_tgt_bufs_, r, &p2p_seed);
            if (cfg_.is_fitq2) {
                const auto& lm = views_[r].f2_lm_head;
                kernels::launch_fitq2_rotate_quant_a8_b128(
                    s.native_handle(), xf.dev_ptr, lm.rot_in > 1u ? lm.sign_in.dev_ptr : nullptr, w.fitq_a_i8.dev_ptr,
                    w.fitq2_scale_blk.dev_ptr, w.fitq2_wsuma.dev_ptr, n, H_, lm.rot_in, cfg_.fitq2_a8_block_size);
                if (!kernels::launch_fitq2_hs_v4_pipeline(
                        s.native_handle(), w.fitq_a_i8.dev_ptr, w.fitq2_scale_blk.dev_ptr, w.fitq2_wsuma.dev_ptr,
                        lm.payload.dev_ptr, lm.s_row.dev_ptr, lm.kind, lm.code, lm.unit, cfg_.fitq2_a8_block_size,
                        w.fhs_q4.dev_ptr, w.fhs_gscale.dev_ptr, w.fhs_beta.dev_ptr, w.fhs_ws.dev_ptr,
                        w.am_ids.slice(uint64_t(row_offset) * 4u, uint64_t(n) * 4u).dev_ptr,
                        w.am_vals.slice(uint64_t(row_offset) * 4u, uint64_t(n) * 4u).dev_ptr, n, vocab_local_,
                        vocab_local_, H_, n == 1u ? w.fhs_q2.dev_ptr : nullptr, n == 1u ? w.fhs_beta2.dev_ptr : nullptr,
                        p2p_seed_ptr) &&
                    !kernels::launch_fitq2_hs_v3_pipeline(
                        s.native_handle(), w.fitq_a_i8.dev_ptr, w.fitq2_scale_blk.dev_ptr, w.fitq2_wsuma.dev_ptr,
                        lm.payload.dev_ptr, lm.s_row.dev_ptr, lm.kind, lm.code, lm.unit, cfg_.fitq2_a8_block_size,
                        w.fhs_q4.dev_ptr, w.fhs_gscale.dev_ptr, w.fhs_beta.dev_ptr, w.fhs_ws.dev_ptr,
                        w.am_ids.slice(uint64_t(row_offset) * 4u, uint64_t(n) * 4u).dev_ptr,
                        w.am_vals.slice(uint64_t(row_offset) * 4u, uint64_t(n) * 4u).dev_ptr, n, vocab_local_,
                        vocab_local_, H_, n == 1u ? w.fhs_q2.dev_ptr : nullptr, n == 1u ? w.fhs_beta2.dev_ptr : nullptr,
                        p2p_seed_ptr)) {
                    kernels::launch_fitq2_hs_pipeline(
                        s.native_handle(), w.fitq_a_i8.dev_ptr, w.fitq2_scale_blk.dev_ptr, w.fitq2_wsuma.dev_ptr,
                        lm.payload.dev_ptr, lm.s_row.dev_ptr, lm.kind, lm.code, lm.unit, cfg_.fitq2_a8_block_size,
                        w.fhs_q4.dev_ptr, w.fhs_gscale.dev_ptr, w.fhs_beta.dev_ptr, w.fhs_ws.dev_ptr,
                        w.am_ids.slice(uint64_t(row_offset) * 4u, uint64_t(n) * 4u).dev_ptr,
                        w.am_vals.slice(uint64_t(row_offset) * 4u, uint64_t(n) * 4u).dev_ptr, n, vocab_local_,
                        vocab_local_, H_, n == 1u ? w.fhs_q2.dev_ptr : nullptr, n == 1u ? w.fhs_beta2.dev_ptr : nullptr,
                        p2p_seed_ptr);
                }
                return Status::Ok();
            }
            const auto&                   lm           = views_[r].f_lm_head;
            kernels::launch_fitq_rotate_quant_a8(
                s.native_handle(), xf.dev_ptr, lm.rot_in > 1u ? lm.sign_in.dev_ptr : nullptr,
                w.fitq_a_i8.dev_ptr, w.fitq_amax.dev_ptr, w.fitq_suma.dev_ptr, n, H_, lm.rot_in);
            kernels::launch_fitq_plain8_hs_pipeline(
                s.native_handle(), w.fitq_a_i8.dev_ptr, w.fitq_amax.dev_ptr, w.fitq_suma.dev_ptr,
                lm.payload.dev_ptr, lm.s_row.dev_ptr, w.fhs_q4.dev_ptr, w.fhs_gscale.dev_ptr, w.fhs_beta.dev_ptr,
                w.fhs_ws.dev_ptr, w.am_ids.slice(uint64_t(row_offset) * 4u, uint64_t(n) * 4u).dev_ptr,
                w.am_vals.slice(uint64_t(row_offset) * 4u, uint64_t(n) * 4u).dev_ptr, n, vocab_local_, H_,
                n == 1u ? w.fhs_q2.dev_ptr : nullptr, n == 1u ? w.fhs_beta2.dev_ptr : nullptr, p2p_seed_ptr);
            return Status::Ok();
        }
        if (exl3_hs_on_) {
            const kernels::Exl3LinearView lm = exl3_view(views_[r].e_lm_head);
            kernels::Exl3HsP2PSeed        p2p_seed{};
            const kernels::Exl3HsP2PSeed*  p2p_seed_ptr = hs_p2p_seed(hs_seed_tgt_bufs_, r, &p2p_seed);
            const bool                     use_2bit     = exl3_hs_2bit_enabled_for_vocab(vocab_local_);
            kernels::launch_exl3_hs_pipeline(
                s.native_handle(), xf.dev_ptr, lm, w.ehs_q4.dev_ptr, w.ehs_gscale.dev_ptr, w.ehs_beta.dev_ptr,
                w.ehs_srow.dev_ptr, w.ehs_wl2.dev_ptr, w.ehs_ws.dev_ptr, w.exl3_x_rot.dev_ptr,
                w.am_ids.slice(uint64_t(row_offset) * 4u, uint64_t(n) * 4u).dev_ptr,
                w.am_vals.slice(uint64_t(row_offset) * 4u, uint64_t(n) * 4u).dev_ptr, n,
                use_2bit ? w.ehs_q2.dev_ptr : nullptr, use_2bit ? w.ehs_beta2.dev_ptr : nullptr, nullptr, p2p_seed_ptr);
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
    if (cfg_.is_exl3) {  // trellis lm_head, F32 logits (N-chunked); head_exact => per-row-independent SIMT gemv_mr
        return linear_exl3(r, xf, views_[r].e_lm_head, w.logits.slice(uint64_t(row_offset) * vb, n * vb), n,
                           /*out_is_f32=*/true, head_exact, /*allow_w4a8=*/false);
    }
    if (cfg_.is_fitq2) {  // FITQ 2.0 lm_head (packed fq6 / plain8 / exact BF16), F32 logits
        return linear_fitq2(r, xf, views_[r].f2_lm_head, w.logits.slice(uint64_t(row_offset) * vb, n * vb), n,
                            /*out_is_f32=*/true, head_exact);
    }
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
        if (q.tree != nullptr) {  // [P25]
            if (!q.verify || n != 1u) return err("tree verify needs verify = true and a single-sequence request");
            if (q.tree->num_nodes != q.tokens.size() || !qwen4_tree_valid(*q.tree)) return err("invalid tree (topology / size)");
            if (!tree_verify_supported(q.pos0, q.tree->num_nodes)) return err("tree verify unsupported for this window");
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

// ============================================================================
// [P25] Tree verify: support predicate + commit (adopt the winner, compact KV / QSA / taps)
// ============================================================================
bool Qwen4Graph::tree_verify_supported(uint32_t pos0, uint32_t num_nodes) const noexcept {
    if (!all_gqa_qsa_ || !pool_ || poisoned_ || num_nodes < 2u || num_nodes > kQ4TreeMaxNodes) return false;
    if (num_nodes > std::min<uint32_t>(kQ4MaxVerifyRows, 1u + opts_.spec_rows)) return false;
    if (num_nodes > opts_.max_tokens || num_nodes > opts_.logits_rows) return false;
    if (uint64_t(pos0) + num_nodes > opts_.max_model_len) return false;
    const uint32_t nk = gdn_dims_.num_k_heads, nv = gdn_dims_.num_v_heads;
    if (nk == 0u || (nv % nk) != 0u || nv / nk > 2u) return false;  // k_gdn_fused_mt_step contract (ratio in {1, 2})
    for (uint32_t r = 0; r < opts_.tp; ++r) {
        if (!ws_[r].tree_ik.valid() || !ws_[r].tree_desc.valid()) return false;
    }
    return true;
}

Status Qwen4Graph::commit_tree_verify(uint32_t slot, std::span<const uint32_t> win, uint32_t num_kept) {
    if (poisoned_) return poisoned_err();
    if (!pool_ || slot >= pool_->num_slots() || !pool_->verify_open(slot)) {
        return bad("commit_tree_verify: no open verify window on the slot");
    }
    const uint32_t rows = pool_->verify_rows(slot);
    if (num_kept == 0u || num_kept > win.size() || num_kept > rows) return bad("commit_tree_verify: num_kept out of range");
    if (win[0] != 0u) return bad("commit_tree_verify: win[0] must be the anchor (node 0)");
    for (uint32_t j = 1; j < num_kept; ++j) {
        if (win[j] <= win[j - 1u] || win[j] >= rows) return bad("commit_tree_verify: win must be strictly increasing node ids");
    }
    const uint32_t pos0 = pool_->seq_len(slot);
    const uint32_t wn   = win[num_kept - 1u];
    // (1) Adopt node wn's record (GDN S + GDN conv + PLE conv: commit_verify keeps row wn's record, zero copy) and its PLE
    //     context (set per node by forward_tokens), then fix the committed length to pos0 + num_kept. commit_verify also
    //     re-copies the QSA pending entries of the incomplete committed group from the begin_verify backup: a tree forward
    //     never writes the ring, so those bytes are unchanged (the replay below runs after it on the same streams).
    if (Status s = pool_->commit_verify(slot, wn + 1u); !s.ok()) return s;
    pool_->commit_tokens(slot, pos0 + num_kept, pool_->ple_context(slot));
    ++m_.tree_commits;
    const bool contiguous = qwen4_tree_win_contiguous(win.data(), num_kept);
    if (!contiguous) ++m_.tree_compactions;

    // (2) KV rows of the winners -> pos0 .. pos0 + num_kept - 1 (only when the path left the linear prefix) + the QSA pending /
    //     compress replay of those positions (always: the tree forward wrote neither). ONE eager launch per rank.
    if (!contiguous || all_gqa_qsa_) {
        const uint64_t ikb = uint64_t(kQ4TreeMaxNodes) * kQ4QsaHeadDim * 2u;
        Status         s   = for_each_rank([&](uint32_t r) -> Status {
            Q4TreeCompactArgs a;
            a.nkv        = gqa_dims_.num_kv_heads;
            a.slot       = int32_t(slot);
            a.pos0       = pos0;
            a.num_kept   = num_kept;
            a.move_kv    = !contiguous;
            a.replay_qsa = all_gqa_qsa_;
            a.qsa_rot    = qsa_dims_.rotary_dim;
            a.qsa_theta  = qsa_dims_.rope_theta;
            for (uint32_t j = 0; j < kQ4TreeMaxNodes; ++j) a.win[j] = j < num_kept ? int32_t(win[j]) : -1;
            for (const Qwen4LayerViews& L : views_[r].layers) {
                if (!L.full || L.kv_ordinal < 0) continue;
                const uint32_t ko = uint32_t(L.kv_ordinal);
                if (ko >= kQ4TreeMaxKvLayers) return bad("commit_tree_verify: too many GQA layers");
                a.layers[ko].kv      = pool_->kv(r, ko);
                a.layers[ko].qsa     = all_gqa_qsa_ ? pool_->qsa(r, ko) : QsaBuffers{};
                a.layers[ko].ik_tree = all_gqa_qsa_ ? ws_[r].tree_ik.slice(uint64_t(ko) * ikb, ikb) : DeviceView{};
                a.num_layers         = std::max<uint32_t>(a.num_layers, ko + 1u);
            }
            return launch_gqa_compact_tree_kv_p25(stream(r), a);
        });
        if (!s.ok()) return mark_poisoned(wrap(s, "commit_tree_verify: compaction"));
    }

    // (3) Rank-0 DFlash2 tap rows win[j] -> j (ascending j is alias-safe: win[j] >= j, earlier targets j' < j <= win[j]).
    if (!contiguous && opts_.dflash_num_taps > 0u && dflash_taps_.valid()) {
        if (Status s = devices_[0]->set_current(); !s.ok()) return mark_poisoned(s);
        const uint64_t rowb = uint64_t(opts_.dflash_num_taps) * H_ * 2u;
        for (uint32_t j = 1; j < num_kept; ++j) {
            if (win[j] == j) continue;
            if (Status s = stream(0).copy_d2d_async(dflash_taps_.slice(uint64_t(win[j]) * rowb, rowb),
                                                    dflash_taps_.slice(uint64_t(j) * rowb, rowb), rowb);
                !s.ok()) {
                return mark_poisoned(wrap(s, "commit_tree_verify: tap gather"));
            }
        }
    }
    return devices_[0]->set_current();
}

Status Qwen4Graph::stage_sub_batch(const Qwen4ForwardRequest& req, std::span<const Segment> segs, uint32_t T,
                                   bool ple_defer_ok) {
    ple_pipe_pending_ = false;
    // Pinned staging reuse: drain only when a prior H2D may still be pending (forward_tokens already syncs
    // after every execute_sub_batch, so this is normally skipped).
    if (staging_inflight_) {
        if (Status s = sync_all(); !s.ok()) return mark_poisoned(s);
    }
    const uint32_t S   = uint32_t(segs.size());
    int32_t*       b   = ws_[0].pin_blob.view().as<int32_t>();
    int32_t*       cu  = b + blob_cu_;
    int32_t*       sin = b + blob_in_;
    int32_t*       out = b + blob_out_;
    int32_t*       pos = b + blob_pos_;
    int32_t*       slt = b + blob_slot_;
    // [P25] tree verify (one segment == the whole tree): node i sits at the LOGICAL position pos0 + depth[i] (RoPE, QSA,
    // attention range); its physical KV slot / record come from the tree descriptor and seq_vrec_[i].
    const bool     tree = tree_active_ && S == 1u;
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
            pos[row]         = int32_t(q.pos0 + (tree ? tree_spec_.depth[j] : j));
            slt[row]         = int32_t(q.slot);
            // verify: row r writes version record r; otherwise the segment's last token persists the state.
            out[row]         = q.verify ? seq_vrec_[g.seq][j] : (i + 1u == g.count ? cur : -1);
            embed_ids_[row]  = q.tokens[j];
        }
    }
    if (tree && !q4_tree_fill_desc(tree_desc_h_.data(), req.seqs[segs[0].seq].pos0, tree_spec_.num_nodes,
                                   tree_spec_.parent.data())) {
        return bad("stage_sub_batch: invalid tree");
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
    if (tree) d.tree_desc = std::span<const int32_t>(tree_desc_h_.data(), kQ4TreeDescInts);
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
            if (tree) {
                // [P25] node j's n-gram context = the committed history advanced along ITS ancestor path (== the context after
                // its parent), so its PLE row is exactly the one sequential decode of that path gathers.
                const uint32_t j  = g.offset + i;
                const int32_t  pj = tree_spec_.parent[j];
                ctx               = (j == 0u || pj < 0) ? seq_ctx_[g.seq] : tree_ctx_after_[uint32_t(pj)];
            }
            ple_tok_ctx_.push_back(PleTokCtx{tok, ctx});
            ctx = ctx.advanced(tok, eos);
        }
    }
    // Same-prompt batches repeat identical (tok, ctx) rows: gather once, memcpy the rest (small T only: O(T^2)).
    ple_dup_of_.resize(T);
    for (uint32_t i = 0; i < T; ++i) {
        ple_dup_of_[i] = i;
        if (T > kPleDedupMaxT) continue;  // invariant relied on by the row-block parallel fill below
        for (uint32_t j = 0; j < i; ++j) {
            if (ple_tok_ctx_[j].tok == ple_tok_ctx_[i].tok && ple_tok_ctx_[j].ctx == ple_tok_ctx_[i].ctx) {
                ple_dup_of_[i] = j;
                break;
            }
        }
    }
    // [P16-W11] PLE pipe: defer the gather + H2D to ple_pipe_flush() (right before the PLE layer). ple_tok_ctx_ /
    // ple_dup_of_ stay untouched until then (seq_ctx_ only advances after execute_sub_batch + sync_all).
    if (ple_defer_ok && T >= 128u && ple_pipe_enabled() && num_tables == 1u && t_stride <= pin_cap &&
        !cfg_.ple_layer_ids.empty() && cfg_.ple_layer_ids[0] > 0u && ple_events_[0] != nullptr) {
        ple_pipe_pending_ = true;
        ple_pipe_T_       = T;
        return Status::Ok();
    }
    uint32_t chunks_issued = 0u;
    const bool ple_shared  = q4_ple_shared_pin_enabled() && opts_.tp > 1u;  // MAGNETO_Q4_PLE_SHARED_PIN (default 1)
    const bool w11         = ple_w11_enabled();                              // MAGNETO_Q4_PLE_W11 (default 1)

    // [P16-W11] Writes rows [r0, r0 + rn) of `tab` to `dst` (row r0 at dst). Every storage kind is emitted inline
    // (no per-token gather_bf16 wrapper, zero heap allocations); token rr + 1 is hashed + prefetched before rr is
    // dequantized. Bit-identical to the legacy fill below.
    auto fill_table_rows_w11 = [&](const PleHostTables& tab, uint32_t r0, uint32_t rn, uint8_t* dst) {
        if (rn == 0u) return;
        std::array<int64_t, kMaxPleHeads> ia{};
        std::array<int64_t, kMaxPleHeads> ib{};
        int64_t*       cur = ia.data();
        int64_t*       nxt = ib.data();
        const uint32_t r1  = r0 + rn;
        tab.compute_ngram_indices(ple_tok_ctx_[r0].ctx, ple_tok_ctx_[r0].tok, cur);
        tab.prefetch_rows(cur);
        for (uint32_t rr = r0; rr < r1; ++rr) {
            if (rr + 1u < r1) {
                const PleTokCtx& tn = ple_tok_ctx_[rr + 1u];
                tab.compute_ngram_indices(tn.ctx, tn.tok, nxt);
                tab.prefetch_rows(nxt);
            }
            uint8_t* p = dst + uint64_t(rr - r0) * bpt;
            if (const uint32_t dj = ple_dup_of_[rr]; dj != rr && dj >= r0) {
                std::memcpy(p, dst + uint64_t(dj - r0) * bpt, bpt);
            } else {
                tab.emit_rows(cur, p);
            }
            std::swap(cur, nxt);
        }
    };

    auto fill_table_rows = [&](const PleHostTables& tab, uint32_t r0, uint32_t rn, uint8_t* dst) -> Status {
        if (w11) {
            fill_table_rows_w11(tab, r0, rn, dst);
            return Status::Ok();
        }
        const uint32_t rd = tab.row_dim(), nh = tab.num_heads();
        std::array<int64_t, kMaxPleHeads> idx{};
        for (uint32_t rr = r0; rr < r0 + rn; ++rr) {
            const PleTokCtx& tc = ple_tok_ctx_[rr];
            uint8_t* p = dst + uint64_t(rr - r0) * bpt;
            if (const uint32_t dj = ple_dup_of_[rr]; dj != rr && dj >= r0) {
                std::memcpy(p, dst + uint64_t(dj - r0) * bpt, bpt);
                continue;
            }
            if (tab.storage() == PleStorage::Int8SymGroup32 || tab.storage() == PleStorage::Bf16) {
                // EXL3 tables: the table gathers + host-dequantizes one row set to BF16 (same ngram hash).
                const int32_t     tok = int32_t(tc.tok);
                const PleContext  ctx = tc.ctx;
                if (Status gs = tab.gather_bf16(std::span<const int32_t>(&tok, 1), std::span<const PleContext>(&ctx, 1),
                                                reinterpret_cast<uint16_t*>(p), bpt);
                    !gs.ok()) {
                    return gs;
                }
                continue;
            }
            tab.compute_ngram_indices(tc.ctx, tc.tok, idx.data());
            if (tab.storage() == PleStorage::Int8Row || tab.storage() == PleStorage::PackedRow) {
                tab.emit_rows(idx.data(), p);
            } else {
                for (uint32_t hh = 0; hh < nh; ++hh) std::memcpy(p + uint64_t(hh) * rd, tab.row(uint64_t(idx[hh])), rd);
            }
        }
        return Status::Ok();
    };

    if (t_stride <= pin_cap) {
        const uint32_t tables_per_chunk = std::max<uint32_t>(1u, uint32_t(pin_cap / t_stride));
        for (uint32_t t0 = 0; t0 < num_tables; t0 += tables_per_chunk) {
            const uint32_t t1  = std::min(num_tables, t0 + tables_per_chunk);
            const uint32_t pbi = ple_pin_idx_ & 1u;
            ple_pin_idx_       = pbi ^ 1u;
            uint8_t* const dst_base = static_cast<uint8_t*>(ws_[0].pin_ple_all[pbi].host_ptr());
            staging_inflight_ = true;
            if (chunks_issued++ >= 2u) {  // buffer pbi was last used by chunk k-2 of this call
                if (Status s = sync_all(); !s.ok()) return mark_poisoned(s);
                staging_inflight_ = true;
            }
            const uint32_t n_tbl = t1 - t0;
            const bool small_inline = T <= 16u && q4_ple_small_inline();  // never the thread pool for tiny batches
            if (w11 && !small_inline && T > kPleDedupMaxT && !ple_workers_.empty()) {
                // [P16-W11] (table, 64-row block) task grid: parallel even for ONE PLE table. T > kPleDedupMaxT =>
                // ple_dup_of_[i] == i, so blocks never read each other's dst rows.
                const uint32_t nblk = (T + kPleRowBlock - 1u) / kPleRowBlock;
                auto task = [&](uint32_t id) {
                    const uint32_t dt = id / nblk, b0 = (id % nblk) * kPleRowBlock;
                    fill_table_rows_w11(*ple_tables_[t0 + dt], b0, std::min(kPleRowBlock, T - b0),
                                        dst_base + uint64_t(dt) * t_stride + uint64_t(b0) * bpt);
                };
                ple_parallel_tasks(n_tbl * nblk, task);
            } else if (!w11 && !small_inline && T >= 128u && n_tbl > 1u && !ple_workers_.empty()) {
                std::mutex fill_mu;
                Status     fill_err = Status::Ok();
                auto task = [&](uint32_t dt) {
                    Status fs = fill_table_rows(*ple_tables_[t0 + dt], 0u, T, dst_base + uint64_t(dt) * t_stride);
                    if (!fs.ok()) {
                        std::lock_guard<std::mutex> lk(fill_mu);
                        if (fill_err.ok()) fill_err = fs;
                    }
                };
                ple_parallel_tasks(n_tbl, task);
                if (!fill_err.ok()) return mark_poisoned(wrap(fill_err, "PLE gather"));
            } else if (w11 && small_inline && ple_xlayer_p18_enabled()) {
                for (uint32_t dt0 = 0; dt0 < n_tbl; dt0 += 64u) {
                    const uint32_t chunk_tbl = std::min<uint32_t>(64u, n_tbl - dt0);
                    std::array<const PleHostTables*, 64> raw_tabs{};
                    for (uint32_t k = 0; k < chunk_tbl; ++k) raw_tabs[k] = ple_tables_[t0 + dt0 + k].get();
                    if (Status fs = PleHostTables::emit_layers_p18(
                            std::span<const PleHostTables* const>(raw_tabs.data(), chunk_tbl),
                            std::span<const PleRowRef>(ple_tok_ctx_.data(), T), ple_dup_of_.data(),
                            dst_base + uint64_t(dt0) * t_stride, t_stride, uint64_t(chunk_tbl) * t_stride);
                        !fs.ok()) {
                        return mark_poisoned(wrap(fs, "PLE gather p18"));
                    }
                }
            } else {
                for (uint32_t dt = 0; dt < n_tbl; ++dt) {
                    if (Status fs = fill_table_rows(*ple_tables_[t0 + dt], 0u, T, dst_base + uint64_t(dt) * t_stride);
                        !fs.ok()) {
                        return mark_poisoned(wrap(fs, "PLE gather"));
                    }
                }
            }
            const uint64_t bytes = uint64_t(n_tbl) * t_stride;
            Status         s     = for_each_rank([&](uint32_t r) -> Status {
                RankWs& w = ws_[r];
                // [P16-W8] shared: every rank DMAs straight from rank 0's gathered pinned buffer (no host memcpy ahead of
                // rank 1's submission). Reuse safety is unchanged: buffer pbi is only rewritten after the sync_all()
                // above (chunk k-2) / at the top of the next stage_sub_batch, both of which drain EVERY rank's stream.
                if (!ple_shared && r > 0u && bytes > 0u && bytes <= kPleAllPinnedCapBytes && bytes <= w.pin_ple_all[pbi].size()) {
                    std::memcpy(w.pin_ple_all[pbi].host_ptr(), dst_base, bytes);
                }
                return stream(r).upload_async((ple_shared ? ws_[0] : w).pin_ple_all[pbi].view(0u, bytes),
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
            staging_inflight_ = true;
            if (chunks_issued++ >= 2u) {
                if (Status s = sync_all(); !s.ok()) return mark_poisoned(s);
                staging_inflight_ = true;
            }
            if (w11 && T > kPleDedupMaxT && rn > kPleRowBlock && !ple_workers_.empty()) {
                // [P16-W11] row-block parallel fill of this piece (rows independent: T > kPleDedupMaxT).
                const uint32_t nblk = (rn + kPleRowBlock - 1u) / kPleRowBlock;
                auto task = [&](uint32_t b) {
                    const uint32_t o = b * kPleRowBlock;
                    fill_table_rows_w11(*ple_tables_[t], r0 + o, std::min(kPleRowBlock, rn - o), dst_base + uint64_t(o) * bpt);
                };
                ple_parallel_tasks(nblk, task);
            } else if (Status fs = fill_table_rows(*ple_tables_[t], r0, rn, dst_base); !fs.ok()) {
                return mark_poisoned(wrap(fs, "PLE gather"));
            }
            const uint64_t bytes = uint64_t(rn) * bpt;
            const uint64_t d_off = uint64_t(t) * t_stride + uint64_t(r0) * bpt;
            Status         s     = for_each_rank([&](uint32_t r) -> Status {
                RankWs& w = ws_[r];
                if (!ple_shared && r > 0u && bytes > 0u && bytes <= kPleAllPinnedCapBytes && bytes <= w.pin_ple_all[pbi].size()) {
                    std::memcpy(w.pin_ple_all[pbi].host_ptr(), dst_base, bytes);
                }
                return stream(r).upload_async((ple_shared ? ws_[0] : w).pin_ple_all[pbi].view(0u, bytes),
                                              w.ple_all.slice(d_off, bytes), bytes);
            });
            if (!s.ok()) return mark_poisoned(wrap(s, "PLE upload"));
            m_.ple_h2d_bytes += bytes * opts_.tp;
        }
    }
    return Status::Ok();
}

Status Qwen4Graph::ple_pipe_flush() {
    if (!ple_pipe_pending_) return Status::Ok();
    ple_pipe_pending_ = false;
    const uint32_t T        = ple_pipe_T_;
    const uint64_t bpt      = ple_bpt_;
    const uint64_t t_stride = q4_align256(uint64_t(T) * bpt);
    const uint32_t pbi      = ple_pin_idx_ & 1u;
    ple_pin_idx_            = pbi ^ 1u;
    // Reuse safety: a previous pipe H2D (not yet drained by sync_all) may still read pin_ple_all[*] -> wait for it.
    // forward_tokens sync_all()s after every sub-batch, so this is normally a no-op.
    if (ple_pipe_inflight_) {
        for (uint32_t r = 0; r < opts_.tp; ++r) {
            Status s = devices_[r]->set_current();
            if (s.ok()) s = ple_streams_[r]->synchronize();
            if (!s.ok()) return mark_poisoned(wrap(s, "PLE pipe drain"));
        }
        ple_pipe_inflight_ = false;
    }
    uint8_t* const          dst = static_cast<uint8_t*>(ws_[0].pin_ple_all[pbi].host_ptr());
    const PleHostTables*    ptab = ple_tables_[0].get();
    const PleHostTables&    tab  = *ptab;
    // Row blocks across the pool (T >= 128 > kPleDedupMaxT => every row is independent: no dedup memcpy needed).
    const uint32_t nblk = (T + kPleRowBlock - 1u) / kPleRowBlock;
    if (ple_w11_enabled() && ple_xlayer_p18_enabled()) {
        auto task = [&](uint32_t b) {
            const uint32_t r0 = b * kPleRowBlock, r1 = std::min(T, r0 + kPleRowBlock);
            (void)PleHostTables::emit_layers_p18(std::span<const PleHostTables* const>(&ptab, 1u),
                                                 std::span<const PleRowRef>(ple_tok_ctx_.data() + r0, r1 - r0),
                                                 nullptr, dst + uint64_t(r0) * bpt, t_stride, uint64_t(r1 - r0) * bpt);
        };
        ple_parallel_tasks(nblk, task);
    } else {
        auto task = [&](uint32_t b) {
            const uint32_t r0 = b * kPleRowBlock, r1 = std::min(T, r0 + kPleRowBlock);
            std::array<int64_t, kMaxPleHeads> ia{};
            std::array<int64_t, kMaxPleHeads> ib{};
            int64_t* cur = ia.data();
            int64_t* nxt = ib.data();
            tab.compute_ngram_indices(ple_tok_ctx_[r0].ctx, ple_tok_ctx_[r0].tok, cur);
            tab.prefetch_rows(cur);
            for (uint32_t rr = r0; rr < r1; ++rr) {
                if (rr + 1u < r1) {
                    tab.compute_ngram_indices(ple_tok_ctx_[rr + 1u].ctx, ple_tok_ctx_[rr + 1u].tok, nxt);
                    tab.prefetch_rows(nxt);
                }
                tab.emit_rows(cur, dst + uint64_t(rr) * bpt);
                std::swap(cur, nxt);
            }
        };
        ple_parallel_tasks(nblk, task);
    }
    const bool     ple_shared = q4_ple_shared_pin_enabled() && opts_.tp > 1u;
    const uint64_t bytes      = t_stride;
    staging_inflight_  = true;
    ple_pipe_inflight_ = true;
    for (uint32_t r = 0; r < opts_.tp; ++r) {
        RankWs& w = ws_[r];
        Status  s = devices_[r]->set_current();
        if (s.ok() && !ple_shared && r > 0u && bytes <= kPleAllPinnedCapBytes && bytes <= w.pin_ple_all[pbi].size()) {
            std::memcpy(w.pin_ple_all[pbi].host_ptr(), dst, bytes);
        }
        if (s.ok()) s = ple_streams_[r]->upload_async((ple_shared ? ws_[0] : w).pin_ple_all[pbi].view(0u, bytes),
                                                      w.ple_all.slice(0u, bytes), bytes);
        if (s.ok()) s = ple_streams_[r]->record_event(*ple_events_[r]);
        if (s.ok()) s = stream(r).wait_event(*ple_events_[r]);
        if (!s.ok()) return mark_poisoned(wrap(s, "PLE pipe upload"));
    }
    m_.ple_h2d_bytes += bytes * opts_.tp;
    return devices_[0]->set_current();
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
    // [12-3] Residual taps read `h` after layer l: run_body grants no defer permit for such layers (no-op safety net).
    Q4_TRY(hc_flush_deferred(this, 0u, stream(0), ws_[0].h, ws_[0].inj, H_, hc_));
    if (opts_.tp == 2u) {  // TP=2: rank 1's pending P2P write must be flushed too (balanced with rank 0's)
        if (Status s = devices_[1]->set_current(); !s.ok()) return s;
        Q4_TRY(hc_flush_deferred(this, 1u, stream(1), ws_[1].h, ws_[1].inj, H_, hc_));
        if (Status s = devices_[0]->set_current(); !s.ok()) return s;
    }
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
    if (embed_host_) {
        std::vector<int32_t> ids(n);
        if (Status s = stream(0).download_sync(token_ids_i32.slice(0, uint64_t(n) * 4u), ids.data(), uint64_t(n) * 4u); !s.ok()) {
            return s;
        }
        const uint32_t chunk_cap = std::max<uint32_t>(1u, opts_.max_tokens);
        for (uint32_t off = 0u; off < n; off += chunk_cap) {
            const uint32_t cn = std::min<uint32_t>(chunk_cap, n - off);
            const uint64_t cb = uint64_t(cn) * H_ * 2u;
            host_embed_.gather_rows(std::span<const int32_t>(ids.data() + off, cn),
                                    ws_[0].pin_embed.view().as<uint16_t>());
            if (Status s = stream(0).upload_async(ws_[0].pin_embed.view(0, cb),
                                                  out_bf16.slice(uint64_t(off) * H_ * 2u, cb), cb);
                !s.ok()) {
                return s;
            }
            if (off + cn < n) {
                if (Status s = stream(0).synchronize(); !s.ok()) return s;
            }
        }
        return Status::Ok();
    }
    if (cfg_.is_fitq || (cfg_.is_fitq2 && views_[0].f_embed.valid())) {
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
        if (cfg_.is_fitq2) {
            Q4_TRY(linear_fitq2(r, hid, views_[r].f2_lm_head, lg, n, /*out_is_f32=*/true, use_exact));
        } else if (cfg_.is_fitq) {
            Q4_TRY(linear_fitq(r, hid, views_[r].f_lm_head, lg, n, /*out_is_f32=*/true, use_exact));
        } else if (cfg_.is_exl3) {
            Q4_TRY(linear_exl3(r, hid, views_[r].e_lm_head, lg, n, /*out_is_f32=*/true, use_exact, /*allow_w4a8=*/false));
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
        const DeviceView hid = (r == 0u) ? hidden_bf16_rank0.slice(0, hb) : w.x_final.slice(0, hb);
        if (cfg_.is_fitq2) {
            const auto& lm = views_[r].f2_lm_head;
            kernels::launch_fitq2_rotate_quant_a8_b128(s.native_handle(), hid.dev_ptr,
                                                       lm.rot_in > 1u ? lm.sign_in.dev_ptr : nullptr, w.fitq_a_i8.dev_ptr,
                                                       w.fitq2_scale_blk.dev_ptr, w.fitq2_wsuma.dev_ptr, k, H_, lm.rot_in,
                                                       cfg_.fitq2_a8_block_size);
            if (!kernels::launch_fitq2_hs_v4_top16_pipeline(
                    s.native_handle(), w.fitq_a_i8.dev_ptr, w.fitq2_scale_blk.dev_ptr, w.fitq2_wsuma.dev_ptr,
                    lm.payload.dev_ptr, lm.s_row.dev_ptr, lm.kind, lm.code, lm.unit, cfg_.fitq2_a8_block_size,
                    w.fhs_q4.dev_ptr, w.fhs_gscale.dev_ptr, w.fhs_beta.dev_ptr, w.fhs_ws.dev_ptr, out_ids[r].dev_ptr,
                    out_vals[r].dev_ptr, k, vocab_local_, vocab_local_, H_)) {
                kernels::launch_fitq2_hs_top16_wmma(s.native_handle(), w.fitq_a_i8.dev_ptr, w.fitq2_scale_blk.dev_ptr,
                                                    w.fitq2_wsuma.dev_ptr, lm.payload.dev_ptr, lm.s_row.dev_ptr, lm.kind,
                                                    lm.code, lm.unit, cfg_.fitq2_a8_block_size, w.fhs_q4.dev_ptr,
                                                    w.fhs_gscale.dev_ptr, w.fhs_ws.dev_ptr, out_ids[r].dev_ptr,
                                                    out_vals[r].dev_ptr, k, vocab_local_, vocab_local_, H_);
            }
        } else {
            const auto& lm = views_[r].f_lm_head;
            kernels::launch_fitq_rotate_quant_a8(s.native_handle(), hid.dev_ptr,
                                                 lm.rot_in > 1u ? lm.sign_in.dev_ptr : nullptr, w.fitq_a_i8.dev_ptr,
                                                 w.fitq_amax.dev_ptr, w.fitq_suma.dev_ptr, k, H_, lm.rot_in);
            kernels::launch_fitq_plain8_hs_top16_wmma(s.native_handle(), w.fitq_a_i8.dev_ptr, w.fitq_amax.dev_ptr,
                                                      w.fitq_suma.dev_ptr, lm.payload.dev_ptr, lm.s_row.dev_ptr,
                                                      w.fhs_q4.dev_ptr, w.fhs_gscale.dev_ptr, w.fhs_ws.dev_ptr,
                                                      out_ids[r].dev_ptr, out_vals[r].dev_ptr, k, vocab_local_, H_);
        }
    }
    return Status::Ok();
}

// [P17-W1] Rank-local FITQ top-16: rank r's vocab shard on its own compute stream (hidden already resident on rank r),
// rank-local ids + raw logits, no host sync, graph-capturable.
Status Qwen4Graph::project_lm_head_top16_fitq_rank(uint32_t r, const DeviceView& hidden_bf16_r, uint32_t k,
                                                   const DeviceView& out_ids, const DeviceView& out_vals) {
    if (poisoned_) return poisoned_err();
    if (r >= opts_.tp) return bad("project_lm_head_top16_fitq_rank: rank out of range");
    if (!fitq_head_screen_top16_ready()) return bad("project_lm_head_top16_fitq_rank: FITQ HeadScreen not built");
    if (!kernels::fitq_plain8_hs_top16_supported(k, vocab_local_, H_)) {
        return bad("project_lm_head_top16_fitq_rank: unsupported k/V/H shape");
    }
    const uint64_t hb = uint64_t(k) * H_ * 2u;
    const uint64_t ob = uint64_t(k) * 16u * 4u;
    if (hidden_bf16_r.size < hb) return bad("project_lm_head_top16_fitq_rank: hidden too small");
    if (out_ids.size < ob || out_vals.size < ob) return bad("project_lm_head_top16_fitq_rank: out view too small");
    Q4_TRY(devices_[r]->set_current());
    RankWs&    w = ws_[r];
    HipStream& s = stream(r);
    if (cfg_.is_fitq2) {
        const auto& lm = views_[r].f2_lm_head;
        kernels::launch_fitq2_rotate_quant_a8_b128(s.native_handle(), hidden_bf16_r.dev_ptr,
                                                   lm.rot_in > 1u ? lm.sign_in.dev_ptr : nullptr, w.fitq_a_i8.dev_ptr,
                                                   w.fitq2_scale_blk.dev_ptr, w.fitq2_wsuma.dev_ptr, k, H_, lm.rot_in,
                                                   cfg_.fitq2_a8_block_size);
        if (!kernels::launch_fitq2_hs_v4_top16_pipeline(
                s.native_handle(), w.fitq_a_i8.dev_ptr, w.fitq2_scale_blk.dev_ptr, w.fitq2_wsuma.dev_ptr,
                lm.payload.dev_ptr, lm.s_row.dev_ptr, lm.kind, lm.code, lm.unit, cfg_.fitq2_a8_block_size,
                w.fhs_q4.dev_ptr, w.fhs_gscale.dev_ptr, w.fhs_beta.dev_ptr, w.fhs_ws.dev_ptr, out_ids.dev_ptr,
                out_vals.dev_ptr, k, vocab_local_, vocab_local_, H_)) {
            kernels::launch_fitq2_hs_top16_wmma(s.native_handle(), w.fitq_a_i8.dev_ptr, w.fitq2_scale_blk.dev_ptr,
                                                w.fitq2_wsuma.dev_ptr, lm.payload.dev_ptr, lm.s_row.dev_ptr, lm.kind,
                                                lm.code, lm.unit, cfg_.fitq2_a8_block_size, w.fhs_q4.dev_ptr,
                                                w.fhs_gscale.dev_ptr, w.fhs_ws.dev_ptr, out_ids.dev_ptr, out_vals.dev_ptr,
                                                k, vocab_local_, vocab_local_, H_);
        }
        return Status::Ok();
    }
    const auto& lm = views_[r].f_lm_head;
    kernels::launch_fitq_rotate_quant_a8(s.native_handle(), hidden_bf16_r.dev_ptr,
                                         lm.rot_in > 1u ? lm.sign_in.dev_ptr : nullptr, w.fitq_a_i8.dev_ptr,
                                         w.fitq_amax.dev_ptr, w.fitq_suma.dev_ptr, k, H_, lm.rot_in);
    kernels::launch_fitq_plain8_hs_top16_wmma(s.native_handle(), w.fitq_a_i8.dev_ptr, w.fitq_amax.dev_ptr,
                                              w.fitq_suma.dev_ptr, lm.payload.dev_ptr, lm.s_row.dev_ptr,
                                              w.fhs_q4.dev_ptr, w.fhs_gscale.dev_ptr, w.fhs_ws.dev_ptr,
                                              out_ids.dev_ptr, out_vals.dev_ptr, k, vocab_local_, H_);
    return Status::Ok();
}

// [P30] Rank-local FITQ Plain8 exact argmax: rank r's vocab shard on its own compute stream (hidden already on rank r),
// `[k]` rank-local I32 ids + `[k]` raw F32 logits, graph-capturable, optional TP = 2 cross-rank P2P seed exchange.
Status Qwen4Graph::project_lm_head_argmax_fitq_rank(uint32_t r, const DeviceView& hidden_bf16_r, uint32_t k,
                                                    const DeviceView& out_ids, const DeviceView& out_vals) {
    if (poisoned_) return poisoned_err();
    if (r >= opts_.tp) return bad("project_lm_head_argmax_fitq_rank: rank out of range");
    if (!fitq_head_screen_top16_ready()) return bad("project_lm_head_argmax_fitq_rank: FITQ HeadScreen not built");
    if (!kernels::fitq_plain8_hs_argmax_supported(k, vocab_local_, H_)) {
        return bad("project_lm_head_argmax_fitq_rank: unsupported k/V/H shape");
    }
    const uint64_t hb = uint64_t(k) * H_ * 2u;
    const uint64_t ob = uint64_t(k) * 4u;
    if (hidden_bf16_r.size < hb) return bad("project_lm_head_argmax_fitq_rank: hidden too small");
    if (out_ids.size < ob || out_vals.size < ob) return bad("project_lm_head_argmax_fitq_rank: out view too small");
    Q4_TRY(devices_[r]->set_current());
    RankWs&                       w            = ws_[r];
    HipStream&                    s            = stream(r);
    kernels::FitqHsP2PSeed        p2p_seed{};
    const kernels::FitqHsP2PSeed* p2p_seed_ptr = hs_p2p_seed_fitq(hs_seed_df_bufs_, r, &p2p_seed);
    if (cfg_.is_fitq2) {
        const auto& lm = views_[r].f2_lm_head;
        kernels::launch_fitq2_rotate_quant_a8_b128(s.native_handle(), hidden_bf16_r.dev_ptr,
                                                   lm.rot_in > 1u ? lm.sign_in.dev_ptr : nullptr, w.fitq_a_i8.dev_ptr,
                                                   w.fitq2_scale_blk.dev_ptr, w.fitq2_wsuma.dev_ptr, k, H_, lm.rot_in,
                                                   cfg_.fitq2_a8_block_size);
        if (!kernels::launch_fitq2_hs_v4_pipeline(
                s.native_handle(), w.fitq_a_i8.dev_ptr, w.fitq2_scale_blk.dev_ptr, w.fitq2_wsuma.dev_ptr,
                lm.payload.dev_ptr, lm.s_row.dev_ptr, lm.kind, lm.code, lm.unit, cfg_.fitq2_a8_block_size,
                w.fhs_q4.dev_ptr, w.fhs_gscale.dev_ptr, w.fhs_beta.dev_ptr, w.fhs_ws.dev_ptr, out_ids.dev_ptr,
                out_vals.dev_ptr, k, vocab_local_, vocab_local_, H_, k == 1u ? w.fhs_q2.dev_ptr : nullptr,
                k == 1u ? w.fhs_beta2.dev_ptr : nullptr, p2p_seed_ptr) &&
            !kernels::launch_fitq2_hs_v3_pipeline(
                s.native_handle(), w.fitq_a_i8.dev_ptr, w.fitq2_scale_blk.dev_ptr, w.fitq2_wsuma.dev_ptr,
                lm.payload.dev_ptr, lm.s_row.dev_ptr, lm.kind, lm.code, lm.unit, cfg_.fitq2_a8_block_size,
                w.fhs_q4.dev_ptr, w.fhs_gscale.dev_ptr, w.fhs_beta.dev_ptr, w.fhs_ws.dev_ptr, out_ids.dev_ptr,
                out_vals.dev_ptr, k, vocab_local_, vocab_local_, H_, k == 1u ? w.fhs_q2.dev_ptr : nullptr,
                k == 1u ? w.fhs_beta2.dev_ptr : nullptr, p2p_seed_ptr)) {
            kernels::launch_fitq2_hs_pipeline(
                s.native_handle(), w.fitq_a_i8.dev_ptr, w.fitq2_scale_blk.dev_ptr, w.fitq2_wsuma.dev_ptr,
                lm.payload.dev_ptr, lm.s_row.dev_ptr, lm.kind, lm.code, lm.unit, cfg_.fitq2_a8_block_size,
                w.fhs_q4.dev_ptr, w.fhs_gscale.dev_ptr, w.fhs_beta.dev_ptr, w.fhs_ws.dev_ptr, out_ids.dev_ptr,
                out_vals.dev_ptr, k, vocab_local_, vocab_local_, H_, k == 1u ? w.fhs_q2.dev_ptr : nullptr,
                k == 1u ? w.fhs_beta2.dev_ptr : nullptr, p2p_seed_ptr);
        }
        return Status::Ok();
    }
    const auto&                   lm           = views_[r].f_lm_head;
    kernels::launch_fitq_rotate_quant_a8(s.native_handle(), hidden_bf16_r.dev_ptr,
                                         lm.rot_in > 1u ? lm.sign_in.dev_ptr : nullptr, w.fitq_a_i8.dev_ptr,
                                         w.fitq_amax.dev_ptr, w.fitq_suma.dev_ptr, k, H_, lm.rot_in);
    kernels::launch_fitq_plain8_hs_pipeline(
        s.native_handle(), w.fitq_a_i8.dev_ptr, w.fitq_amax.dev_ptr, w.fitq_suma.dev_ptr, lm.payload.dev_ptr,
        lm.s_row.dev_ptr, w.fhs_q4.dev_ptr, w.fhs_gscale.dev_ptr, w.fhs_beta.dev_ptr, w.fhs_ws.dev_ptr,
        out_ids.dev_ptr, out_vals.dev_ptr, k, vocab_local_, H_, k == 1u ? w.fhs_q2.dev_ptr : nullptr,
        k == 1u ? w.fhs_beta2.dev_ptr : nullptr, p2p_seed_ptr);
    return Status::Ok();
}

Status Qwen4Graph::project_lm_head_top16_exl3(const DeviceView& hidden_bf16_rank0, uint32_t k,
                                              std::array<DeviceView, kQ4MaxTpRanks> out_ids,
                                              std::array<DeviceView, kQ4MaxTpRanks> out_vals) {
    if (poisoned_) return poisoned_err();
    if (!exl3_head_screen_top16_ready()) return bad("project_lm_head_top16_exl3: EXL3 HeadScreen not built");
    if (!kernels::exl3_hs_top16_supported(k, vocab_local_, H_)) {
        return bad("project_lm_head_top16_exl3: unsupported k/V/H shape");
    }
    const uint64_t hb = uint64_t(k) * H_ * 2u;
    const uint64_t ob = uint64_t(k) * 16u * 4u;
    if (hidden_bf16_rank0.size < hb) return bad("project_lm_head_top16_exl3: hidden too small");
    for (uint32_t r = 0; r < opts_.tp; ++r) {
        if (out_ids[r].size < ob || out_vals[r].size < ob) return bad("project_lm_head_top16_exl3: out view too small");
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
        RankWs&                       w   = ws_[r];
        HipStream&                    s   = stream(r);
        const kernels::Exl3LinearView lm  = exl3_view(views_[r].e_lm_head);
        const DeviceView              hid = (r == 0u) ? hidden_bf16_rank0.slice(0, hb) : w.x_final.slice(0, hb);
        kernels::launch_exl3_hs_top16_wmma(s.native_handle(), hid.dev_ptr, lm, w.ehs_q4.dev_ptr,
                                           w.ehs_gscale.dev_ptr, w.ehs_srow.dev_ptr, w.ehs_ws.dev_ptr,
                                           w.exl3_x_rot.dev_ptr, out_ids[r].dev_ptr, out_vals[r].dev_ptr, k,
                                           w.ehs_q2.dev_ptr);
    }
    return Status::Ok();
}

// [P14-W3] Rank-local EXL3 top-16: rank r's vocab shard on its own compute stream (hidden already resident on rank r),
// rank-local ids + raw logits, no host sync, graph-capturable.
Status Qwen4Graph::project_lm_head_top16_exl3_rank(uint32_t r, const DeviceView& hidden_bf16_r, uint32_t k,
                                                   const DeviceView& out_ids, const DeviceView& out_vals) {
    if (poisoned_) return poisoned_err();
    if (r >= opts_.tp) return bad("project_lm_head_top16_exl3_rank: rank out of range");
    if (!exl3_head_screen_top16_ready()) return bad("project_lm_head_top16_exl3_rank: EXL3 HeadScreen not built");
    if (!kernels::exl3_hs_top16_supported(k, vocab_local_, H_)) {
        return bad("project_lm_head_top16_exl3_rank: unsupported k/V/H shape");
    }
    const uint64_t hb = uint64_t(k) * H_ * 2u;
    const uint64_t ob = uint64_t(k) * 16u * 4u;
    if (hidden_bf16_r.size < hb) return bad("project_lm_head_top16_exl3_rank: hidden too small");
    if (out_ids.size < ob || out_vals.size < ob) return bad("project_lm_head_top16_exl3_rank: out view too small");
    Q4_TRY(devices_[r]->set_current());
    RankWs& w = ws_[r];
    kernels::launch_exl3_hs_top16_wmma(stream(r).native_handle(), hidden_bf16_r.dev_ptr,
                                       exl3_view(views_[r].e_lm_head), w.ehs_q4.dev_ptr, w.ehs_gscale.dev_ptr,
                                       w.ehs_srow.dev_ptr, w.ehs_ws.dev_ptr, w.exl3_x_rot.dev_ptr, out_ids.dev_ptr,
                                       out_vals.dev_ptr, k, w.ehs_q2.dev_ptr);
    return Status::Ok();
}

// [P29-W2] Rank-local EXL3 exact argmax: rank r's vocab shard on its own compute stream (hidden already on rank r),
// `[k]` rank-local I32 ids + `[k]` raw F32 logits, graph-capturable, optional TP = 2 cross-rank P2P seed exchange.
Status Qwen4Graph::project_lm_head_argmax_exl3_rank(uint32_t r, const DeviceView& hidden_bf16_r, uint32_t k,
                                                    const DeviceView& out_ids, const DeviceView& out_vals) {
    if (poisoned_) return poisoned_err();
    if (r >= opts_.tp) return bad("project_lm_head_argmax_exl3_rank: rank out of range");
    if (!exl3_head_screen_top16_ready()) return bad("project_lm_head_argmax_exl3_rank: EXL3 HeadScreen not built");
    if (!kernels::exl3_hs_top16_supported(k, vocab_local_, H_)) {
        return bad("project_lm_head_argmax_exl3_rank: unsupported k/V/H shape");
    }
    const uint64_t hb = uint64_t(k) * H_ * 2u;
    const uint64_t ob = uint64_t(k) * 4u;
    if (hidden_bf16_r.size < hb) return bad("project_lm_head_argmax_exl3_rank: hidden too small");
    if (out_ids.size < ob || out_vals.size < ob) return bad("project_lm_head_argmax_exl3_rank: out view too small");
    Q4_TRY(devices_[r]->set_current());
    RankWs&                        w  = ws_[r];
    const kernels::Exl3LinearView  lm = exl3_view(views_[r].e_lm_head);
    kernels::Exl3HsP2PSeed        p2p_seed{};
    const kernels::Exl3HsP2PSeed*  p2p_seed_ptr = hs_p2p_seed(hs_seed_df_bufs_, r, &p2p_seed);
    const bool                     use_2bit     = exl3_hs_2bit_enabled_for_vocab(vocab_local_);
    kernels::launch_exl3_hs_pipeline(stream(r).native_handle(), hidden_bf16_r.dev_ptr, lm, w.ehs_q4.dev_ptr,
                                     w.ehs_gscale.dev_ptr, w.ehs_beta.dev_ptr, w.ehs_srow.dev_ptr, w.ehs_wl2.dev_ptr,
                                     w.ehs_ws.dev_ptr, w.exl3_x_rot.dev_ptr, out_ids.dev_ptr, out_vals.dev_ptr, k,
                                     use_2bit ? w.ehs_q2.dev_ptr : nullptr,
                                     use_2bit ? w.ehs_beta2.dev_ptr : nullptr, nullptr, p2p_seed_ptr);
    return Status::Ok();
}

bool Qwen4Graph::short_vocab_head_supported(uint32_t v_limit) const noexcept {
    if (v_limit < 16u || v_limit > vocab_local_) return false;
    if (cfg_.is_fitq2) {
        return fitq_head_screen_top16_ready() ||
               (views_[0].f2_lm_head.valid() &&
                (views_[0].f2_lm_head.kind == FitqStorageKind::Plain8 || views_[0].f2_lm_head.kind == FitqStorageKind::Exact));
    }
    if (cfg_.is_fitq) {
        return fitq_head_screen_top16_ready() ||
               (views_[0].f_lm_head.kind == FitqStorageKind::Plain8 && views_[0].f_lm_head.valid());
    }
    if (cfg_.is_exl3) {
        return exl3_head_screen_top16_ready() && (H_ % 256u) == 0u;
    }
    return views_[0].lm_head.valid();
}

Status Qwen4Graph::project_lm_head_f32_rank0_short(const DeviceView& hidden_bf16_rank0, uint32_t n, uint32_t v_limit,
                                                   DeviceView* out_logits_r0, bool exact) {
    if (poisoned_) return poisoned_err();
    if (n == 0u || n > opts_.logits_rows) return bad("project_lm_head_f32_rank0_short: n must be in [1, logits_rows]");
    if (v_limit < 16u || v_limit > vocab_local_) return bad("project_lm_head_f32_rank0_short: v_limit out of rank-0 shard");
    const uint64_t hb = uint64_t(n) * H_ * 2u;
    if (hidden_bf16_rank0.size < hb) return bad("project_lm_head_f32_rank0_short: hidden too small");
    Q4_TRY(devices_[0]->set_current());
    const bool       use_exact = exact && n <= 16u;
    const DeviceView hid       = hidden_bf16_rank0.slice(0, hb);
    const DeviceView lg        = ws_[0].logits.slice(0, uint64_t(n) * uint64_t(v_limit) * 4u);
    if (cfg_.is_fitq2) {
        Qwen4Fitq2Linear lm = views_[0].f2_lm_head;
        if (lm.kind == FitqStorageKind::Exact) {
            lm.rows       = v_limit;
            lm.exact_bf16 = lm.exact_bf16.slice(0, uint64_t(v_limit) * H_ * 2u);
        } else if (lm.kind == FitqStorageKind::Plain8) {
            lm.rows    = v_limit;
            lm.payload = lm.payload.slice(0, uint64_t(v_limit) * H_);
            lm.s_row   = lm.s_row.slice(0, uint64_t(v_limit) * 4u);
        } else {
            return bad("project_lm_head_f32_rank0_short: FITQ2 packed lm_head does not support short-vocab slicing");
        }
        Q4_TRY(linear_fitq2(0u, hid, lm, lg, n, /*out_is_f32=*/true, use_exact));
    } else if (cfg_.is_fitq) {
        Qwen4FitqLinear lm = views_[0].f_lm_head;
        if (lm.kind != FitqStorageKind::Plain8) return bad("project_lm_head_f32_rank0_short: FITQ lm_head must be plain8");
        lm.rows    = v_limit;
        lm.payload = lm.payload.slice(0, uint64_t(v_limit) * H_);
        lm.s_row   = lm.s_row.slice(0, uint64_t(v_limit) * 2u);
        Q4_TRY(linear_fitq(0u, hid, lm, lg, n, /*out_is_f32=*/true, use_exact));
    } else if (cfg_.is_exl3) {
        if (!exl3_head_screen_top16_ready() || (H_ % 256u) != 0u || n > 16u) {
            return bad("project_lm_head_f32_rank0_short: EXL3 short-vocab requires HeadScreen q4 + H%256==0 + n<=16");
        }
        RankWs&                       w  = ws_[0];
        void* const                   hs = stream(0).native_handle();
        const kernels::Exl3LinearView lm = exl3_view(views_[0].e_lm_head);
        kernels::launch_exl3_had128_bf16_to_f16(hs, hid.dev_ptr, lm.suh_f16, w.exl3_x_rot.dev_ptr, n, H_);
        const int32_t rc = k_dflash_short::launch_exl3_q4_short_logits_f32(
            hs, w.exl3_x_rot.dev_ptr, w.ehs_q4.dev_ptr, w.ehs_gscale.dev_ptr, w.ehs_srow.dev_ptr, lg.dev_ptr, n, v_limit,
            H_);
        if (rc != 0) return Status::Err(ErrorCode::BackendError, "project_lm_head_f32_rank0_short: EXL3 q4 short kernel failed");
    } else {
        const DeviceView lm_short = views_[0].lm_head.slice(0, uint64_t(v_limit) * H_ * 2u);
        Q4_TRY(linear_bf16(0u, hid, lm_short, lg, n, v_limit, H_, /*f32_out=*/true, use_exact, /*allow_wmma=*/false));
    }
    if (out_logits_r0 != nullptr) *out_logits_r0 = lg;
    return Status::Ok();
}

Status Qwen4Graph::project_lm_head_top16_fitq_rank0_short(const DeviceView& hidden_bf16_rank0, uint32_t k, uint32_t v_limit,
                                                          const DeviceView& out_ids, const DeviceView& out_vals) {
    if (poisoned_) return poisoned_err();
    if (!fitq_head_screen_top16_ready()) return bad("project_lm_head_top16_fitq_rank0_short: FITQ HeadScreen not built");
    if (v_limit < 16u || v_limit > vocab_local_ || !kernels::fitq_plain8_hs_top16_supported(k, v_limit, H_)) {
        return bad("project_lm_head_top16_fitq_rank0_short: unsupported k/v_limit/H shape");
    }
    const uint64_t hb = uint64_t(k) * H_ * 2u;
    const uint64_t ob = uint64_t(k) * 16u * 4u;
    if (hidden_bf16_rank0.size < hb || out_ids.size < ob || out_vals.size < ob) {
        return bad("project_lm_head_top16_fitq_rank0_short: view too small");
    }
    Q4_TRY(devices_[0]->set_current());
    RankWs&    w = ws_[0];
    HipStream& s = stream(0);
    if (cfg_.is_fitq2) {
        const auto& lm = views_[0].f2_lm_head;
        kernels::launch_fitq2_rotate_quant_a8_b128(s.native_handle(), hidden_bf16_rank0.dev_ptr,
                                                   lm.rot_in > 1u ? lm.sign_in.dev_ptr : nullptr, w.fitq_a_i8.dev_ptr,
                                                   w.fitq2_scale_blk.dev_ptr, w.fitq2_wsuma.dev_ptr, k, H_, lm.rot_in,
                                                   cfg_.fitq2_a8_block_size);
        if (!kernels::launch_fitq2_hs_v4_top16_pipeline(
                s.native_handle(), w.fitq_a_i8.dev_ptr, w.fitq2_scale_blk.dev_ptr, w.fitq2_wsuma.dev_ptr,
                lm.payload.dev_ptr, lm.s_row.dev_ptr, lm.kind, lm.code, lm.unit, cfg_.fitq2_a8_block_size,
                w.fhs_q4.dev_ptr, w.fhs_gscale.dev_ptr, w.fhs_beta.dev_ptr, w.fhs_ws.dev_ptr, out_ids.dev_ptr,
                out_vals.dev_ptr, k, v_limit, vocab_local_, H_)) {
            kernels::launch_fitq2_hs_top16_wmma(s.native_handle(), w.fitq_a_i8.dev_ptr, w.fitq2_scale_blk.dev_ptr,
                                                w.fitq2_wsuma.dev_ptr, lm.payload.dev_ptr, lm.s_row.dev_ptr, lm.kind,
                                                lm.code, lm.unit, cfg_.fitq2_a8_block_size, w.fhs_q4.dev_ptr,
                                                w.fhs_gscale.dev_ptr, w.fhs_ws.dev_ptr, out_ids.dev_ptr, out_vals.dev_ptr,
                                                k, v_limit, vocab_local_, H_);
        }
        return Status::Ok();
    }
    const auto& lm = views_[0].f_lm_head;
    kernels::launch_fitq_rotate_quant_a8(s.native_handle(), hidden_bf16_rank0.dev_ptr,
                                         lm.rot_in > 1u ? lm.sign_in.dev_ptr : nullptr, w.fitq_a_i8.dev_ptr,
                                         w.fitq_amax.dev_ptr, w.fitq_suma.dev_ptr, k, H_, lm.rot_in);
    kernels::launch_fitq_plain8_hs_top16_wmma(s.native_handle(), w.fitq_a_i8.dev_ptr, w.fitq_amax.dev_ptr,
                                              w.fitq_suma.dev_ptr, lm.payload.dev_ptr, lm.s_row.dev_ptr,
                                              w.fhs_q4.dev_ptr, w.fhs_gscale.dev_ptr, w.fhs_ws.dev_ptr,
                                              out_ids.dev_ptr, out_vals.dev_ptr, k, v_limit, H_);
    return Status::Ok();
}

Status Qwen4Graph::project_lm_head_argmax_fitq_rank0_short(const DeviceView& hidden_bf16_rank0, uint32_t k, uint32_t v_limit,
                                                           const DeviceView& out_ids, const DeviceView& out_vals) {
    if (poisoned_) return poisoned_err();
    if (!fitq_head_screen_top16_ready()) return bad("project_lm_head_argmax_fitq_rank0_short: FITQ HeadScreen not built");
    if (v_limit < 16u || v_limit > vocab_local_ || !kernels::fitq_plain8_hs_argmax_supported(k, v_limit, H_)) {
        return bad("project_lm_head_argmax_fitq_rank0_short: unsupported k/v_limit/H shape");
    }
    const uint64_t hb = uint64_t(k) * H_ * 2u;
    const uint64_t ob = uint64_t(k) * 4u;
    if (hidden_bf16_rank0.size < hb || out_ids.size < ob || out_vals.size < ob) {
        return bad("project_lm_head_argmax_fitq_rank0_short: view too small");
    }
    Q4_TRY(devices_[0]->set_current());
    RankWs&    w = ws_[0];
    HipStream& s = stream(0);
    if (cfg_.is_fitq2) {
        const auto& lm = views_[0].f2_lm_head;
        kernels::launch_fitq2_rotate_quant_a8_b128(s.native_handle(), hidden_bf16_rank0.dev_ptr,
                                                   lm.rot_in > 1u ? lm.sign_in.dev_ptr : nullptr, w.fitq_a_i8.dev_ptr,
                                                   w.fitq2_scale_blk.dev_ptr, w.fitq2_wsuma.dev_ptr, k, H_, lm.rot_in,
                                                   cfg_.fitq2_a8_block_size);
        if (!kernels::launch_fitq2_hs_v4_pipeline(
                s.native_handle(), w.fitq_a_i8.dev_ptr, w.fitq2_scale_blk.dev_ptr, w.fitq2_wsuma.dev_ptr,
                lm.payload.dev_ptr, lm.s_row.dev_ptr, lm.kind, lm.code, lm.unit, cfg_.fitq2_a8_block_size,
                w.fhs_q4.dev_ptr, w.fhs_gscale.dev_ptr, w.fhs_beta.dev_ptr, w.fhs_ws.dev_ptr, out_ids.dev_ptr,
                out_vals.dev_ptr, k, v_limit, vocab_local_, H_, k == 1u ? w.fhs_q2.dev_ptr : nullptr,
                k == 1u ? w.fhs_beta2.dev_ptr : nullptr, /*p2p_seed=*/nullptr) &&
            !kernels::launch_fitq2_hs_v3_pipeline(
                s.native_handle(), w.fitq_a_i8.dev_ptr, w.fitq2_scale_blk.dev_ptr, w.fitq2_wsuma.dev_ptr,
                lm.payload.dev_ptr, lm.s_row.dev_ptr, lm.kind, lm.code, lm.unit, cfg_.fitq2_a8_block_size,
                w.fhs_q4.dev_ptr, w.fhs_gscale.dev_ptr, w.fhs_beta.dev_ptr, w.fhs_ws.dev_ptr, out_ids.dev_ptr,
                out_vals.dev_ptr, k, v_limit, vocab_local_, H_, k == 1u ? w.fhs_q2.dev_ptr : nullptr,
                k == 1u ? w.fhs_beta2.dev_ptr : nullptr, /*p2p_seed=*/nullptr)) {
            kernels::launch_fitq2_hs_pipeline(
                s.native_handle(), w.fitq_a_i8.dev_ptr, w.fitq2_scale_blk.dev_ptr, w.fitq2_wsuma.dev_ptr,
                lm.payload.dev_ptr, lm.s_row.dev_ptr, lm.kind, lm.code, lm.unit, cfg_.fitq2_a8_block_size,
                w.fhs_q4.dev_ptr, w.fhs_gscale.dev_ptr, w.fhs_beta.dev_ptr, w.fhs_ws.dev_ptr, out_ids.dev_ptr,
                out_vals.dev_ptr, k, v_limit, vocab_local_, H_, k == 1u ? w.fhs_q2.dev_ptr : nullptr,
                k == 1u ? w.fhs_beta2.dev_ptr : nullptr, /*p2p_seed=*/nullptr);
        }
        return Status::Ok();
    }
    const auto& lm = views_[0].f_lm_head;
    kernels::launch_fitq_rotate_quant_a8(s.native_handle(), hidden_bf16_rank0.dev_ptr,
                                         lm.rot_in > 1u ? lm.sign_in.dev_ptr : nullptr, w.fitq_a_i8.dev_ptr,
                                         w.fitq_amax.dev_ptr, w.fitq_suma.dev_ptr, k, H_, lm.rot_in);
    kernels::launch_fitq_plain8_hs_pipeline(
        s.native_handle(), w.fitq_a_i8.dev_ptr, w.fitq_amax.dev_ptr, w.fitq_suma.dev_ptr, lm.payload.dev_ptr,
        lm.s_row.dev_ptr, w.fhs_q4.dev_ptr, w.fhs_gscale.dev_ptr, w.fhs_beta.dev_ptr, w.fhs_ws.dev_ptr,
        out_ids.dev_ptr, out_vals.dev_ptr, k, v_limit, H_, k == 1u ? w.fhs_q2.dev_ptr : nullptr,
        k == 1u ? w.fhs_beta2.dev_ptr : nullptr, /*p2p_seed=*/nullptr);
    return Status::Ok();
}

Status Qwen4Graph::run_body(const BodyParams& bp, std::span<const uint32_t> logit_rows, uint32_t logit_offset) {
    const uint32_t T = bp.ex.num_tokens;
    Q4_TRY(enter_residual(T));
    // [12-3] mlp_reduce(l) -> attn_collapse(l + 1) fusion: layer l may leave its MLP hc_write pending only when the
    // very next launch on the residual is the attn hc_collapse of layer l + 1, i.e. there IS a next layer, it has no
    // PLE (PLE reads / updates h first), and nothing below touches h in between: no layer hook, and
    // dflash_tap_after_layer(l) is a no-op (no taps, or an AttnCur / non-tail AttnNext tap mode, which capture the
    // collapsed x inside phase_mixer_compute). hc_states / the logits head only follow the LAST layer, which never
    // defers. Static per (config, step shape) => the same launch sequence eager and under HipGraph capture.
    const bool has_hook = bp.allow_hook && bp.hook != nullptr && static_cast<bool>(*bp.hook);
    const bool taps_read_h =
        opts_.dflash_num_taps > 0u && opts_.dflash_tap_mode != Qwen4DFlashTapMode::AttnCur &&
        opts_.dflash_tap_mode != Qwen4DFlashTapMode::AttnNext;
    // [P14b] TP=2: the deferred write is the fused P2P AllReduce + hc_write (T <= kP2PNormMaxTokens, H % 4 == 0), fused
    // with the next attn collapse into `launch_p2p_allreduce_hc_write_norm`.
    const bool d_exact   = qwen4_dense_rows_exact(bp.ex.recurrent, T, bp.ex.num_seqs);
    const bool tp1_defer = (T <= kQ4HcWriteReadMaxTokens && hc_fuse_write_norm_enabled()) ||
                           (!d_exact && T > kQ4HcWriteReadMaxTokens && T <= 65535u && q4_hc_write_down_w14_enabled() &&
                            hc_class_f_supported(T, H_, hc_, lowrank_));
    // [P19-WIRE] `tp2_defer_pre` / `tp2_wht6` below only decide run_body's PERMIT; the reduce phases decide the actual route with
    // `qwen4_p19_prefill_reduce_route` (MAGNETO_Q4_PREFILL_INTERLEAVE_P19, MAGNETO_Q4_P19_ROUTE_LOG=1 names the first failing reason).
    // They differ only for 16 < T < 64 (the permit assumes the BF16-wire predicate, the reduce uses `wire_bf16`); a permit without a
    // bulk route just launches the plain fused AllReduce + hc_write, never a hang. Protocol-level rank interleaving (alternating the
    // pack / gate / copy / ready kernels of rank 0 and rank 1) needs a phased `p2p_allreduce_*_begin / _finish` API from
    // p2p_allreduce.hpp: `for_each_rank` already enqueues rank 0 then rank 1 per AllReduce segment, which is the finest this file can do.
    const bool tp2_wht6  = opts_.tp == 2u &&
                           k_p2p::p2p_wht6_out_supported(stream(0), p2p_state(0, uint64_t(T) * H_), T, H_);
    const bool tp2_defer_pre = opts_.tp == 2u && !bp.ex.recurrent && !d_exact && T > kQ4HcWriteReadMaxTokens &&
                               T <= 65535u && (H_ & 7u) == 0u && q4_hc_write_down_w14_enabled() &&
                               hc_class_f_supported(T, H_, hc_, lowrank_) &&
                               (tp2_wht6 ||
                                (p2p_prefill_wire_bf16_enabled() &&
                                 k_p2p::p2p_bulk_i8_out_supported(stream(0), p2p_state(0, uint64_t(T) * H_), T, H_, true)));
    const bool fuse_next = (opts_.tp == 1u ? tp1_defer
                                           : (opts_.tp == 2u && (H_ & 3u) == 0u &&
                                              (p2p_fuse_write_norm_enabled(T, H_, hc_) || tp2_defer_pre))) &&
                           !has_hook && !taps_read_h;
    // [SubFrame] Persistent Planar Sequence-Parallel (SP2) prefill activation plan (opt-in MAGNETO_Q4_PF_SP2=1).
    // Strictly bypassed when tp != 2, T < 128, recurrent/strict, capturing, hooks, any DFlash tap reading `h`
    // (including AttnNext with a tap on the final layer `num_hidden_layers - 1`), disjoint sf_recv not connected,
    // or ANY layer/rank lacks w_down_i8/w_up_i8 (e.g. EXL3 layers 20..39 under MAGNETO_Q4_HC_INT8_DIRECT=1).
    const bool sp2_taps_read_h =
        sp2_dflash_taps_read_h(opts_.dflash_num_taps, opts_.dflash_tap_layers.data(),
                               opts_.dflash_tap_mode == Qwen4DFlashTapMode::AttnCur,
                               opts_.dflash_tap_mode == Qwen4DFlashTapMode::AttnNext, cfg_.num_hidden_layers);
    if (q4_pf_sp2_enabled() && opts_.tp == 2u && !bp.ex.recurrent && !d_exact && T >= kSp2MinRows &&
        H_ == kSp2Hidden && hc_ == kSp2HcCount && lowrank_ == 256u && !has_hook && !sp2_taps_read_h &&
        !stream(0).is_capturing() && ws_[0].sp2_h_planar.valid() && ws_[1].sp2_h_planar.valid() &&
        ar_.size() == 2u && ar_tiny_.size() == 2u && ar_large_.size() == 2u &&
        ar_[0].sf_connected && ar_[1].sf_connected && ar_tiny_[0].sf_connected && ar_tiny_[1].sf_connected &&
        ar_large_[0].sf_connected && ar_large_[1].sf_connected &&
        views_[0].layers.size() >= cfg_.num_hidden_layers && views_[1].layers.size() >= cfg_.num_hidden_layers) {
        const uint32_t half_cap = (T + 1u) >> 1u;
        bool           all_hc_ok = true;
        uint32_t       last_ple  = kSp2NoPleLayer;
        for (uint32_t l = 0u; l < cfg_.num_hidden_layers; ++l) {
            if (views_[0].layers[l].ple_ordinal >= 0) last_ple = l;
            for (uint32_t r = 0u; r < 2u; ++r) {
                if (!hc_planar_sp2_supported(views_[r].layers[l].attn_hc, half_cap) ||
                    !hc_planar_sp2_supported(views_[r].layers[l].mlp_hc, half_cap)) {
                    all_hc_ok = false;
                    break;
                }
            }
            if (!all_hc_ok) break;
        }
        if (all_hc_ok) {
            tl_hc_fuse.sp2         = HcSp2RuntimeState{};
            tl_hc_fuse.sp2.owner   = this;
            tl_hc_fuse.sp2.T       = T;
            tl_hc_fuse.sp2.plan[0] = make_sp2_partition(T, opts_.tp, 0u, true, kSp2MinRows, last_ple);
            tl_hc_fuse.sp2.plan[1] = make_sp2_partition(T, opts_.tp, 1u, true, kSp2MinRows, last_ple);
            if (sp2_should_activate_before_layer(tl_hc_fuse.sp2.plan[0], 0u)) {
                if (Status s = sp2_activate_chunk(T, last_ple); !s.ok()) {
                    hc_drop_deferred(this);
                    const Status e = wrap(s, "sp2_activate_chunk");
                    return stream(0).is_capturing() ? e : mark_poisoned(e);
                }
            }
        }
    }
    for (uint32_t l = 0; l < cfg_.num_hidden_layers; ++l) {
        const bool defer_mlp_write = fuse_next && l + 1u < cfg_.num_hidden_layers && l + 1u < views_[0].layers.size() &&
                                     views_[0].layers[l + 1u].ple_ordinal < 0;
        tl_hc_fuse.permit_owner = defer_mlp_write ? this : nullptr;
        const Status ls         = run_decoder_layer(false, l, bp.ex);
        tl_hc_fuse.permit_owner = nullptr;
        if (!ls.ok()) return ls;
        if (opts_.dflash_num_taps > 0u) Q4_TRY(dflash_tap_after_layer(l, bp));
        if (bp.allow_hook && bp.hook != nullptr && *bp.hook) {
            // Both ranks are enqueued through layer l (AllReduces balanced): the hook may sync stream0.
            if (Status s = devices_[0]->set_current(); !s.ok()) return mark_poisoned(s);
            const Status hs = (*bp.hook)(l, rows_of(ws_[0].h, T, uint64_t(C_) * 2u), T, stream(0));
            if (!hs.ok()) return wrap(hs, "layer_hook(layer " + std::to_string(l) + ")");
        }
    }
    if (tl_hc_fuse.sp2.owner == this && tl_hc_fuse.sp2.active) {
        if (Status s = sp2_materialize_for_head(T, logit_rows, bp.want_hc_states); !s.ok()) {
            hc_drop_deferred(this);
            const Status e = wrap(s, "sp2_materialize_for_head");
            return stream(0).is_capturing() ? e : mark_poisoned(e);
        }
    }
    if (tl_hc_fuse.sp2.owner == this) tl_hc_fuse.sp2 = HcSp2RuntimeState{};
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
    // `why` attributes every eager step to one cause (the hit-rate gap is NOT a host stall): ineligible shape
    // (prefill / multi-sub-batch / host logits), first-seen-shape warmup, or a permanently disabled key.
    auto eager = [&](uint64_t* why) -> Status {
        Q4_TRY(run_body(bp, logit_rows, logit_offset));
        ++m_.steps_eager;
        ++*why;
        return Status::Ok();
    };
    if (!graph_ok) return eager(&m_.steps_eager_ineligible);

    uint16_t mask = 0;
    for (uint32_t row : logit_rows) mask = uint16_t(mask | (1u << row));
    const uint8_t              kv_key = opts_.kv_wht_q4 ? uint8_t(3u) : (opts_.kv_q8 ? uint8_t(5u) : (opts_.kv_fp8 ? uint8_t(4u) : uint8_t(0u)));
    const VerifyKeyCanonResult vcr =
        q4_make_canonical_graph_key(mode, bp.ex.num_tokens, bp.ex.num_seqs, mask, bp.want_hc_states, bp.ex.recurrent,
                                    mode == GraphMode::VerifyChain, bp.greedy_hs, kv_key, bp.ex.tree,
                                    opts_.max_seqs_per_step, q4_verify_key_canon_enabled());
    const HipGraphKey key = vcr.key;

    // Replay: g0 on s0 and g1 on s1 back-to-back, BEFORE either stream is synchronized (the AllReduce device
    // seq counters / SYSTEM-scope flags are the only cross-rank sync; zero cross-device hipEvent nodes).
    // [P21-W4] TP=2: g1 is submitted by the graph's persistent rank-1 launcher CONCURRENTLY with g0 (see the P21 notes at the
    // top of this file); MAGNETO_Q4_TP2_LAUNCH_SYNC_P21=0 keeps the exact legacy serial for_each_rank order.
    auto replay = [&](const PairedGraph& pg) -> Status {
        Status s = opts_.tp == 2u ? qwen4_tp2_launch_graph_pair(this, *devices_[0], stream(0), *pg.g[0], *devices_[1],
                                                                 stream(1), *pg.g[1])
                                  : for_each_rank([&](uint32_t r) { return stream(r).launch_graph(*pg.g[r]); });
        if (!s.ok()) return mark_poisoned(wrap(s, "launch_graph"));
        ++m_.steps_graph;
        *used_graph = true;
        return Status::Ok();
    };
    if (auto it = graphs_.find(key); it != graphs_.end()) return replay(it->second);

    // At least one eager execution of the shape first, so hipBLASLt never meets a new shape mid-capture.
    uint32_t&      seen = graph_seen_[key];
    const uint32_t warm = std::max<uint32_t>(1u, opts_.graph_warmup_steps);
    if (seen == kGraphDisabled) return eager(&m_.steps_eager_disabled);
    if (seen < warm) {
        ++seen;
        return eager(&m_.steps_eager_warmup);
    }

    // ---- paired capture (interleaved submission; nothing executes, so the P2P spin-waits cannot hang) ----
    BodyParams cbp = bp;
    cbp.allow_hook = false;
    cbp.hook       = nullptr;
    // [SubFrame] When verify-key canonicalization collapses S -> exec_num_seqs, widen staged batch metadata views
    // during capture so the captured grid covers [0, exec_num_seqs) while trailing padded slots stay empty on replay.
    std::array<Q4Batch, kQ4MaxTpRanks> saved_batch{};
    const bool widened_canon = vcr.canonicalized && vcr.exec_num_seqs != bp.ex.num_seqs;
    if (widened_canon) {
        cbp.ex.num_seqs = vcr.exec_num_seqs;
        for (uint32_t r = 0; r < opts_.tp; ++r) {
            saved_batch[r]              = ws_[r].batch;
            ws_[r].batch.num_seqs       = vcr.exec_num_seqs;
            ws_[r].batch.cu_seqlens     = ws_[r].blob.slice(uint64_t(blob_cu_) * 4u, uint64_t(vcr.exec_num_seqs + 1u) * 4u);
            ws_[r].batch.seq_state_in   = ws_[r].blob.slice(uint64_t(blob_in_) * 4u, uint64_t(vcr.exec_num_seqs) * 4u);
        }
    }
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
    if (widened_canon) {
        for (uint32_t r = 0; r < opts_.tp; ++r) ws_[r].batch = saved_batch[r];
    }
    for (uint32_t r = 0; r < begun; ++r) {
        (void)devices_[r]->set_current();
        const Status es = stream(r).end_capture(&pg.g[r]);
        if (cs.ok() && !es.ok()) cs = es;
        if (cs.ok() && (!pg.g[r] || !pg.g[r]->valid())) cs = Status::Err(ErrorCode::BackendError, "invalid graph exec");
    }
    // Nothing ran on the devices during capture, so a capture-time failure can never unbalance the ranks.
    poisoned_ = was_poisoned;
    if (!cs.ok()) {
        ++m_.graph_capture_failures;
        seen = kGraphDisabled;  // both graphs discarded; this shape stays eager (a single graph is never launched)
        return eager(&m_.steps_eager_disabled);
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
    am_staged_           = false;  // this overwrites the device am_ids / am_vals rows (and the staged copy is now stale)
    // [P16-W8] MAGNETO_Q4_GREEDY_ASYNC_PIN: argmax + async D2H into pinned staging on every rank, then ONE sync_all().
    bool async_pin = q4_greedy_async_pin_enabled();
    for (uint32_t r = 0; async_pin && r < opts_.tp; ++r) async_pin = ws_[r].pin_am.valid();
    const uint64_t slice = q4_align256(uint64_t(opts_.logits_rows) * sizeof(uint32_t));
    std::array<const int32_t*, kQ4MaxTpRanks> ids_p{};
    std::array<const float*, kQ4MaxTpRanks>   vals_p{};
    for (uint32_t r = 0; r < opts_.tp; ++r) {
        Q4_TRY(devices_[r]->set_current());
        RankWs& w = ws_[r];
        Q4_TRY(launch_q4_argmax_f32(stream(r), w.logits, w.am_ids, w.am_vals, n, Vl));
        if (async_pin) {
            Q4_TRY(stream(r).download_async(w.am_ids.slice(0, bytes), w.pin_am.view(0, bytes), bytes));
            Q4_TRY(stream(r).download_async(w.am_vals.slice(0, bytes), w.pin_am.view(slice, bytes), bytes));
            ids_p[r]  = static_cast<const int32_t*>(w.pin_am.view(0, bytes).host_ptr);
            vals_p[r] = static_cast<const float*>(w.pin_am.view(slice, bytes).host_ptr);
        } else {
            Q4_TRY(stream(r).download_sync(w.am_ids.slice(0, bytes), am_ids_h_[r].data(), bytes));
            Q4_TRY(stream(r).download_sync(w.am_vals.slice(0, bytes), am_vals_h_[r].data(), bytes));
            ids_p[r]  = am_ids_h_[r].data();
            vals_p[r] = am_vals_h_[r].data();
        }
    }
    if (async_pin) {
        if (Status e = sync_all(); !e.ok()) return mark_poisoned(e);
    }
    for (uint32_t row = 0; row < n; ++row) {
        float   best = -std::numeric_limits<float>::infinity();
        int32_t id   = 0;
        bool    any  = false;
        for (uint32_t r = 0; r < opts_.tp; ++r) {  // ascending rank == ascending global id: strict '>' keeps the lowest id
            const float v   = sane(vals_p[r][row]);
            int32_t     lid = ids_p[r][row];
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
    const uint16_t    mask   = uint16_t((1u << B) - 1u);
    const uint8_t     kv_key = opts_.kv_wht_q4 ? uint8_t(3u) : (opts_.kv_q8 ? uint8_t(5u) : (opts_.kv_fp8 ? uint8_t(4u) : uint8_t(0u)));
    const HipGraphKey key    = make_graph_key(GraphMode::MtpDraft, B, B, mask, false, true, false, false, kv_key);

    auto replay = [&](const PairedGraph& pg) -> Status {
        // [P21-W4] concurrent rank-1 submission (same contract as execute_sub_batch's replay).
        Status s = opts_.tp == 2u ? qwen4_tp2_launch_graph_pair(this, *devices_[0], stream(0), *pg.g[0], *devices_[1],
                                                                 stream(1), *pg.g[1])
                                  : for_each_rank([&](uint32_t r) { return stream(r).launch_graph(*pg.g[r]); });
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
        if (cs.ok() && (!pg.g[r] || !pg.g[r]->valid())) cs = Status::Err(ErrorCode::BackendError, "invalid graph exec");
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
    static const bool skip_prewarm = []() {
        const char* e = std::getenv("MAGNETO_Q4_SKIP_PREWARM");
        return e != nullptr && e[0] == '1';
    }();
    if (skip_prewarm) return Status::Ok();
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

    auto shape = [&](uint32_t S, uint32_t R, bool verify, bool want_hc, bool hs, bool tree = false) -> Status {
        const uint32_t T = S * R;
        if (S == 0u || T == 0u || T > cap_rows || T > opts_.max_tokens || T > opts_.logits_rows || S > opts_.max_seqs_per_step) return Status::Ok();
        std::vector<int32_t> cu(S + 1u), sin(S, -1), out(T, -1), pos(T, -1), slt(T, -1), ids(T, 0);
        for (uint32_t k = 0; k <= S; ++k) cu[k] = int32_t(k * R);
        // [P25] tree shape: a dummy star tree (every node a child of the anchor); positions / KV words are -1, so no state is
        // touched. Replays read the real descriptor from the staged blob (kernel arguments are shape-only).
        std::array<int32_t, kQ4TreeDescInts> tdesc{};
        if (tree) {
            if (S != 1u || R < 2u || R > kQ4TreeMaxNodes) return Status::Ok();
            std::array<int32_t, kQ4TreeMaxNodes> par{};
            par[0] = -1;
            for (uint32_t i = 1; i < R; ++i) par[i] = 0;
            if (!q4_tree_fill_desc(tdesc.data(), 0u, R, par.data(), /*dummy=*/true)) return Status::Ok();
        }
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
        if (tree) d.tree_desc = std::span<const int32_t>(tdesc.data(), tdesc.size());
        BodyParams bp;
        bp.ex.num_tokens     = T;
        bp.ex.num_seqs       = S;
        bp.ex.recurrent      = verify || (R <= kQ4RecurrentMaxSegment);
        bp.ex.max_ctx_tokens = opts_.max_model_len;  // graph-eligible shapes always use the slot-capacity QSA grid
        bp.ex.dense_attn     = false;
        bp.ex.tree           = tree;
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
        // Must match execute_sub_batch's key exactly (incl. the KV dtype), or this prewarm loop never sees its own
        // captured graph (count == 0) and re-runs the shape for nothing under MAGNETO_Q4_KV_FP8 / _Q8.
        const uint8_t     kv_key = opts_.kv_wht_q4 ? uint8_t(3u) : (opts_.kv_q8 ? uint8_t(5u) : (opts_.kv_fp8 ? uint8_t(4u) : uint8_t(0u)));
        const HipGraphKey key    = make_graph_key(mode, T, S, mask, want_hc, bp.ex.recurrent, verify, bp.greedy_hs,
                                                  kv_key, tree, opts_.max_seqs_per_step, q4_verify_key_canon_enabled());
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
        for (uint32_t hs = 0; hs <= ((hs_on_ || fitq_hs_on_ || exl3_hs_on_) ? 1u : 0u); ++hs) {  // full-logits head, then greedy HeadScreen
            for (uint32_t b = 1; b <= max_b; ++b) Q4_TRY(shape(b, 1u, false, want_hc, hs != 0u));
            if (spec) {
                for (uint32_t R = 2; R <= std::min<uint32_t>(kQ4GraphMaxRows, 1u + opts_.spec_rows); ++R) {
                    // B * R <= kQ4GraphMaxRows (R <= 8 => B <= 16 / R)
                    for (uint32_t b = 1; b <= std::min({max_b, kPrewarmVerifyBatch, kQ4GraphMaxRows / R}); ++b) {
                        Q4_TRY(shape(b, R, true, want_hc, hs != 0u));
                    }
                }
                // [P25] the c = 1 tree verify shape (R = tree_prewarm_nodes), when the tree kernels can serve it
                const uint32_t tr = opts_.tree_prewarm_nodes;
                if (!want_hc && tr >= 2u && tree_verify_supported(0u, tr)) Q4_TRY(shape(1u, tr, true, false, hs != 0u, true));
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
                return mark_poisoned(Status::Err(ErrorCode::BackendError, "qwen4_graph: P2P AllReduce spin timeout on rank " +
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
    am_staged_       = false;
    bool staged_am   = false;  // this forward queued the pre-sync_all am_ids / am_vals D2H (single HeadScreen sub-batch)
    bool staged_argmax = false;  // [P19-W4] ... after a device argmax of the F32 logits rows (HeadScreen ineligible)
    Q4_TRY(validate_request(req));

    const uint32_t n = uint32_t(req.seqs.size()), MT = opts_.max_tokens, MS = opts_.max_seqs_per_step;
    const uint64_t C2 = uint64_t(C_) * 2u;
    const int32_t  eos = cfg_.ple_eos();
    // [P25] Tree verify forward (validate_request checked: the only sequence, verify, a valid tree the kernels support). The PLE
    // context AFTER node i is the committed context advanced along node i's root path (== after its parent, then node i).
    tree_active_ = n == 1u && req.seqs[0].tree != nullptr;
    if (tree_active_) {
        tree_spec_ = *req.seqs[0].tree;
        for (uint32_t i = 0; i < tree_spec_.num_nodes; ++i) {
            const int32_t    p      = tree_spec_.parent[i];
            const PleContext before = (i == 0u || p < 0) ? seq_ctx_[0] : tree_ctx_after_[uint32_t(p)];
            tree_ctx_after_[i]      = before.advanced(req.seqs[0].tokens[i], eos);
        }
        ++m_.tree_steps;
    }
    const bool     graph_req = opts_.use_hip_graphs && !req.force_eager && !req.layer_hook && !req.host_logits;
    uint32_t       seq_i = 0, off = 0, logit_count = 0, total = 0, subs = 0;
    bool           any_graph = false;
    // [P21-W4] TP=2 graph-eligible step (<= kQ4GraphMaxRows rows): pre-wake the rank-1 launcher NOW so its futex wake-up overlaps
    // the host staging below and it is spinning when execute_sub_batch posts g1 (host-only; no device op, no graph change).
    if (opts_.tp == 2u && graph_req) {
        uint64_t rows = 0u;
        for (const Qwen4SeqInput& q : req.seqs) rows += q.tokens.size();
        if (rows <= kQ4GraphMaxRows) qwen4_tp2_launcher_prewake(this);
    }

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
        bp.ex.tree           = tree_active_;  // [P25] (a verify window is one sub-batch)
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
        Q4_TRY(stage_sub_batch(req, segs_, T, /*ple_defer_ok=*/!graph_ok));
        const std::span<const uint32_t> body_rows =
            req.host_logits ? std::span<const uint32_t>{} : std::span<const uint32_t>(sub_logit_rows_);
        bool   used = false;
        bool   p2p_err_staged = false;  // [P19-W4] the P2P error words were D2H-staged behind this sub-batch's body
        Status s    = execute_sub_batch(req, bp, graph_ok, mode, body_rows, logit_count, &used);
        if (s.ok()) {
            // [P16-W8] Greedy HeadScreen forward (single sub-batch: bp.greedy_hs implies subs == 0 && seq_i == n, so the
            // am_ids / am_vals rows [0, nrows) are ALL of this forward's result rows): queue every rank's argmax-row
            // D2H into its pinned pin_am right behind the body (outside any HipGraph capture), so the sync_all() below
            // also completes them and greedy() reads host memory with no further copy / sync. A failed enqueue only
            // forgoes the staging (greedy() falls back to its own path, which re-reports any persistent error).
            const uint32_t nrows = uint32_t(sub_row_ids_.size());
            if (bp.greedy_hs && q4_greedy_async_pin_enabled() && !req.host_logits && logit_count == 0u && nrows > 0u &&
                nrows <= opts_.logits_rows) {
                const uint64_t slice = q4_align256(uint64_t(opts_.logits_rows) * sizeof(uint32_t));
                const uint64_t nb    = uint64_t(nrows) * sizeof(uint32_t);
                bool           ok    = true;
                for (uint32_t r = 0; ok && r < opts_.tp; ++r) {
                    RankWs& w = ws_[r];
                    ok = w.pin_am.valid() && devices_[r]->set_current().ok() &&
                         stream(r).download_async(w.am_ids.slice(0, nb), w.pin_am.view(0, nb), nb).ok() &&
                         stream(r).download_async(w.am_vals.slice(0, nb), w.pin_am.view(slice, nb), nb).ok();
                }
                staged_am = ok;
            } else if (p19_dev_verify_enabled() && !bp.greedy_hs && req.greedy_only && q4_greedy_async_pin_enabled() &&
                       !req.host_logits && subs == 0u && seq_i == n && logit_count == 0u && nrows > 0u &&
                       nrows <= opts_.logits_rows) {
                // [P19-W4] Greedy forward whose HeadScreen is ineligible (e.g. > 16 verify rows): the device argmax of the F32
                // logits rows + its D2H ride BEHIND the body, so the sync_all() below also completes them and greedy() pays no second
                // host synchronize. Same kernel / same inputs / same host rank-reduction as greedy()'s own path => bitwise identical.
                const uint64_t slice = q4_align256(uint64_t(opts_.logits_rows) * sizeof(uint32_t));
                const uint64_t nb    = uint64_t(nrows) * sizeof(uint32_t);
                bool           ok    = true;
                for (uint32_t r = 0; ok && r < opts_.tp; ++r) {
                    RankWs& w = ws_[r];
                    ok = w.pin_am.valid() && devices_[r]->set_current().ok() &&
                         launch_q4_argmax_f32(stream(r), w.logits, w.am_ids, w.am_vals, nrows, vocab_local_).ok() &&
                         stream(r).download_async(w.am_ids.slice(0, nb), w.pin_am.view(0, nb), nb).ok() &&
                         stream(r).download_async(w.am_vals.slice(0, nb), w.pin_am.view(slice, nb), nb).ok();
                }
                staged_am     = ok;
                staged_argmax = ok;
            }
            // [P19-W4] TP=2 dev runs (MAGNETO_Q4_P2P_SPIN_LIMIT != 0): stage every P2P state's error word into the rank's pinned
            // buffer behind the body (instead of 2 x 3 blocking download_sync calls after sync_all). Production (spin limit 0) skips it.
            // [P21-W4] ROOT CAUSE of the TP=2-only verify -> draft host bubble on spin-bounded runs (MAGNETO_Q4_P2P_SPIN_LIMIT != 0,
            // e.g. the TP=2 T=0 parity / trace runs use 10000000): with MAGNETO_Q4_DEV_VERIFY_P19 pruned to opt-in, the loop below
            // fell back to SIX serial pageable `p2p_allreduce_read_error` download_syncs (3 states x 2 ranks, each a hipSetDevice +
            // blocking hipMemcpy D2H round-trip) after every TP=2 forward while BOTH GPUs sit idle (1x has no P2P state, hence no
            // gap). MAGNETO_Q4_TP2_LAUNCH_SYNC_P21 stages the same six words behind the body independently of the P19 knob, so the
            // sync_all() below completes them and the host reads pinned memory (the very same words => identical verdict).
            const bool stage_err = p19_dev_verify_enabled() || tp2_launch_sync_p21_enabled_impl();
            if (stage_err && opts_.tp == 2u && opts_.p2p_spin_limit != 0u && ar_.size() == 2u &&
                ar_tiny_.size() == 2u && ar_large_.size() == 2u) {
                const uint64_t eoff = 2u * q4_align256(uint64_t(opts_.logits_rows) * sizeof(uint32_t));
                bool           ok   = true;
                for (uint32_t r = 0; ok && r < 2u; ++r) {
                    RankWs& w = ws_[r];
                    ok        = w.pin_am.valid() && w.pin_am.size() >= eoff + kP19ErrStageBytes && devices_[r]->set_current().ok();
                    if (!ok) break;
                    std::memset(w.pin_am.view(eoff, kP19ErrStageBytes).host_ptr, 0, kP19ErrStageBytes);
                    const k_p2p::P2PAllReduceState* const sts[3] = {&ar_[r], &ar_tiny_[r], &ar_large_[r]};
                    for (uint32_t i = 0; ok && i < 3u; ++i) {
                        ok = stream(r)
                                 .download_async(sts[i]->ctrl.view(k_p2p::kP2PCtrlSeqBytes, sizeof(uint32_t)),
                                                 w.pin_am.view(eoff + uint64_t(i) * sizeof(uint32_t), sizeof(uint32_t)),
                                                 sizeof(uint32_t))
                                 .ok();
                    }
                }
                p2p_err_staged = ok;
                if (ok && !p19_dev_verify_enabled()) g_q4_tp2_ls_p21_err_staged.fetch_add(1u, std::memory_order_relaxed);
            }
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
            const uint64_t eoff = 2u * q4_align256(uint64_t(opts_.logits_rows) * sizeof(uint32_t));
            for (uint32_t r = 0; r < 2u; ++r) {
                uint32_t e  = 0;
                uint32_t et = 0;
                uint32_t el = 0;
                Status   es = Status::Ok();
                if (p2p_err_staged) {  // [P19-W4] already on the host (sync_all() completed the staged D2H)
                    const auto* words = static_cast<const uint32_t*>(ws_[r].pin_am.view(eoff, kP19ErrStageBytes).host_ptr);
                    e  = words[0];
                    et = words[1];
                    el = words[2];
                } else {
                    es = devices_[r]->set_current();
                    if (es.ok()) es = k_p2p::p2p_allreduce_read_error(stream(r), ar_[r], &e);
                    if (es.ok() && ar_tiny_.size() == 2u) es = k_p2p::p2p_allreduce_read_error(stream(r), ar_tiny_[r], &et);
                    if (es.ok() && ar_large_.size() == 2u) es = k_p2p::p2p_allreduce_read_error(stream(r), ar_large_[r], &el);
                }
                if (!es.ok()) return mark_poisoned(es);
                if (e != 0u || et != 0u || el != 0u) {
                    return mark_poisoned(Status::Err(ErrorCode::BackendError, "qwen4_graph: P2P AllReduce spin timeout on rank " +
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
                // [P25] tree row: the context after node i's own root path (commit_tree_verify adopts the winner's).
                if (tree_active_) ctx = tree_ctx_after_[g.offset + i];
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
    am_staged_          = staged_am && (last_hs_ || staged_argmax) && subs == 1u && logit_count > 0u;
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
    am_staged_ = false;  // host logits now back greedy(); never serve a stale staged argmax copy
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
        // [P16-W8] MAGNETO_Q4_GREEDY_ASYNC_PIN (default on): the (id, value) rows come from per-rank pinned staging.
        //  * am_staged_: forward_tokens() already queued the D2H before its sync_all() => zero copies / syncs here.
        //  * otherwise: enqueue [argmax +] async D2H on EVERY rank, then ONE sync_all() (instead of 2 serial
        //    unpinned download_sync per rank). The rank reduction below is unchanged (0-bit-diff).
        // "0" keeps the legacy serial download_sync into am_ids_h_ / am_vals_h_.
        bool async_pin = q4_greedy_async_pin_enabled() && n <= opts_.logits_rows;
        for (uint32_t r = 0; async_pin && r < opts_.tp; ++r) async_pin = ws_[r].pin_am.valid();
        const uint64_t slice = q4_align256(uint64_t(opts_.logits_rows) * sizeof(uint32_t));
        std::array<const int32_t*, kQ4MaxTpRanks> ids_p{};
        std::array<const float*, kQ4MaxTpRanks>   vals_p{};
        if (async_pin && !am_staged_) {
            for (uint32_t r = 0; r < opts_.tp; ++r) {
                Q4_TRY(devices_[r]->set_current());
                RankWs& w = ws_[r];
                if (!last_hs_) Q4_TRY(launch_q4_argmax_f32(stream(r), w.logits, w.am_ids, w.am_vals, n, Vl));
                Q4_TRY(stream(r).download_async(w.am_ids.slice(0, bytes), w.pin_am.view(0, bytes), bytes));
                Q4_TRY(stream(r).download_async(w.am_vals.slice(0, bytes), w.pin_am.view(slice, bytes), bytes));
            }
            if (Status e = sync_all(); !e.ok()) return mark_poisoned(e);
        } else if (!async_pin) {
            for (uint32_t r = 0; r < opts_.tp; ++r) {
                Q4_TRY(devices_[r]->set_current());
                RankWs& w = ws_[r];
                if (!last_hs_) Q4_TRY(launch_q4_argmax_f32(stream(r), w.logits, w.am_ids, w.am_vals, n, Vl));
                Q4_TRY(stream(r).download_sync(w.am_ids.slice(0, bytes), am_ids_h_[r].data(), bytes));
                Q4_TRY(stream(r).download_sync(w.am_vals.slice(0, bytes), am_vals_h_[r].data(), bytes));
            }
        }
        for (uint32_t r = 0; r < opts_.tp; ++r) {
            if (async_pin) {
                ids_p[r]  = static_cast<const int32_t*>(ws_[r].pin_am.view(0, bytes).host_ptr);
                vals_p[r] = static_cast<const float*>(ws_[r].pin_am.view(slice, bytes).host_ptr);
            } else {
                ids_p[r]  = am_ids_h_[r].data();
                vals_p[r] = am_vals_h_[r].data();
            }
        }
        for (uint32_t row = 0; row < n; ++row) {
            float   best = -std::numeric_limits<float>::infinity();
            int32_t id   = 0;
            bool    any  = false;
            for (uint32_t r = 0; r < opts_.tp; ++r) {  // ascending rank == ascending global id: strict '>' keeps the lowest id
                const float v   = sane(vals_p[r][row]);
                int32_t     lid = ids_p[r][row];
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

// ============================================================================
// [P26] Offline Hessian Calibration (FP8 reference MoE -> Q4HS binary dumps)
// ============================================================================
struct Qwen4Graph::Qwen4HessianCalib {
    struct RankStorage {
        uint32_t     layer_begin = 0;
        uint32_t     layer_count = 0;
        DeviceBuffer h_in_buf;
        DeviceBuffer h_down_buf;
        DeviceBuffer counts_buf;
        DeviceBuffer mid_peer_buf;
    };
    uint32_t                 inter_full = 0;
    std::array<RankStorage, kQ4MaxTpRanks> ranks{};
    std::vector<uint64_t>    total_tokens;
    uint64_t                 h_in_layer_bytes   = 0;
    uint64_t                 h_down_layer_bytes = 0;
    uint64_t                 counts_layer_bytes = 0;
};

Status Qwen4Graph::enable_hessian_calib() {
    if (poisoned_) return poisoned_err();
    if (cfg_.is_fitq || cfg_.is_fitq2 || cfg_.is_exl3) {
        return unsupported("enable_hessian_calib requires the FP8 reference checkpoint (not EXL3 / FITQ / FITQ2)");
    }
    if (opts_.use_hip_graphs) {
        return bad("enable_hessian_calib requires use_hip_graphs == false");
    }
    if (opts_.tp != 1u && opts_.tp != 2u) {
        return bad("enable_hessian_calib requires tp == 1 or 2");
    }
    if (hessian_calib_ != nullptr) return Status::Ok();

    const uint32_t L = cfg_.num_hidden_layers;
    const uint32_t E = cfg_.num_experts;
    const uint32_t I_full = cfg_.moe_intermediate_size;
    if (L == 0u || E == 0u || H_ == 0u || I_full == 0u) {
        return bad("enable_hessian_calib: invalid MoE geometry");
    }
    if (moe_inter_local_ * opts_.tp != I_full) {
        return bad("enable_hessian_calib: moe_inter_local * tp != moe_intermediate_size");
    }

    auto cal = std::make_unique<Qwen4HessianCalib>();
    cal->inter_full         = I_full;
    cal->h_in_layer_bytes   = uint64_t(H_) * H_ * sizeof(float);
    cal->h_down_layer_bytes = uint64_t(E) * I_full * I_full * sizeof(float);
    cal->counts_layer_bytes = uint64_t(E) * sizeof(uint64_t);
    cal->total_tokens.assign(L, 0u);

    const uint32_t split = (opts_.tp == 2u) ? (L / 2u) : L;
    const uint64_t peer_mid_bytes =
        q4_align256(uint64_t(opts_.max_tokens) * moe_topk_ * moe_inter_local_ * sizeof(uint16_t));

    for (uint32_t r = 0u; r < opts_.tp; ++r) {
        auto& rs       = cal->ranks[r];
        rs.layer_begin = (r == 0u) ? 0u : split;
        rs.layer_count = (r == 0u) ? split : (L - split);
        if (rs.layer_count == 0u) continue;
        Q4_TRY(devices_[r]->set_current());
        Q4_TRY(devices_[r]->alloc_device(uint64_t(rs.layer_count) * cal->h_in_layer_bytes, &rs.h_in_buf));
        Q4_TRY(devices_[r]->alloc_device(uint64_t(rs.layer_count) * cal->h_down_layer_bytes, &rs.h_down_buf));
        Q4_TRY(devices_[r]->alloc_device(uint64_t(rs.layer_count) * cal->counts_layer_bytes, &rs.counts_buf));
        Q4_TRY(stream(r).memset_async(rs.h_in_buf.view(), 0, rs.h_in_buf.size()));
        Q4_TRY(stream(r).memset_async(rs.h_down_buf.view(), 0, rs.h_down_buf.size()));
        Q4_TRY(stream(r).memset_async(rs.counts_buf.view(), 0, rs.counts_buf.size()));
        if (opts_.tp == 2u) {
            Q4_TRY(devices_[r]->alloc_device(peer_mid_bytes, &rs.mid_peer_buf));
        }
    }
    Q4_TRY(sync_all());
    hessian_calib_ = std::move(cal);
    return Status::Ok();
}

Status Qwen4Graph::record_hessian_calib(uint32_t layer, const Qwen4LayerExec& ex) {
    if (hessian_calib_ == nullptr) return Status::Ok();
    const uint32_t T = ex.num_tokens;
    if (T == 0u) return Status::Ok();
    if (T > kQ4MoeChunkTokens) {
        return bad("record_hessian_calib: num_tokens exceeds kQ4MoeChunkTokens (2048); set prefill_chunk <= 2048");
    }
    if (layer >= cfg_.num_hidden_layers) return bad("record_hessian_calib: layer out of range");

    Q4_TRY(sync_all());

    const uint32_t owner =
        (opts_.tp == 2u && layer >= hessian_calib_->ranks[1].layer_begin) ? 1u : 0u;
    const auto&    rs  = hessian_calib_->ranks[owner];
    const uint32_t loc = layer - rs.layer_begin;
    Q4_TRY(devices_[owner]->set_current());

    const DeviceView h_in_view =
        rs.h_in_buf.view(uint64_t(loc) * hessian_calib_->h_in_layer_bytes, hessian_calib_->h_in_layer_bytes);
    const DeviceView x_view = rows_of(ws_[owner].x, T, uint64_t(H_) * 2u);
    Q4_TRY(launch_q4_calib_gram_bf16(stream(owner), x_view, h_in_view, T, H_));

    uint64_t off_offs = 0u, off_sorted = 0u, off_mid = 0u;
    moe_routed_ws_offs_and_mid(T, moe_topk_, moe_inter_local_, H_, &off_offs, &off_sorted, &off_mid);
    const uint64_t   pairs        = uint64_t(T) * moe_topk_;
    const uint64_t   mid_bytes    = pairs * moe_inter_local_ * sizeof(uint16_t);
    const uint64_t   offs_bytes   = uint64_t(cfg_.num_experts + 1u) * sizeof(uint32_t);
    const uint64_t   sorted_bytes = pairs * sizeof(uint32_t);
    const DeviceView offs_view    = ws_[owner].m_routed_ws.slice(off_offs, offs_bytes);
    const DeviceView sorted_view  = ws_[owner].m_routed_ws.slice(off_sorted, sorted_bytes);

    DeviceView mid0, mid1;
    if (opts_.tp == 1u) {
        mid0 = ws_[0].m_routed_ws.slice(off_mid, mid_bytes);
    } else {
        const uint32_t peer = 1u - owner;
        Q4_TRY(stream(owner).copy_peer_async(ws_[peer].m_routed_ws.slice(off_mid, mid_bytes),
                                             devices_[peer]->caps().device_id,
                                             rs.mid_peer_buf.view(0, mid_bytes),
                                             devices_[owner]->caps().device_id,
                                             mid_bytes));
        if (owner == 0u) {
            mid0 = ws_[0].m_routed_ws.slice(off_mid, mid_bytes);
            mid1 = rs.mid_peer_buf.view(0, mid_bytes);
        } else {
            mid0 = rs.mid_peer_buf.view(0, mid_bytes);
            mid1 = ws_[1].m_routed_ws.slice(off_mid, mid_bytes);
        }
    }

    const DeviceView h_dn_view =
        rs.h_down_buf.view(uint64_t(loc) * hessian_calib_->h_down_layer_bytes, hessian_calib_->h_down_layer_bytes);
    const DeviceView cnt_view =
        rs.counts_buf.view(uint64_t(loc) * hessian_calib_->counts_layer_bytes, hessian_calib_->counts_layer_bytes);
    Q4_TRY(launch_q4_calib_moe_down_gram_bf16(stream(owner), mid0, mid1, offs_view, sorted_view, h_dn_view, cnt_view,
                                               cfg_.num_experts, moe_inter_local_));
    Q4_TRY(stream(owner).synchronize());
    hessian_calib_->total_tokens[layer] += T;
    return Status::Ok();
}

Status Qwen4Graph::dump_hessians(const std::string& out_dir) {
    if (hessian_calib_ == nullptr) {
        return bad("dump_hessians: enable_hessian_calib() was not called");
    }
    Q4_TRY(sync_all());
    std::error_code ec;
    std::filesystem::create_directories(out_dir, ec);
    if (ec) {
        return Status::Err(ErrorCode::IoError, "dump_hessians: create_directories failed: " + ec.message());
    }

    const uint32_t L = cfg_.num_hidden_layers;
    const uint32_t E = cfg_.num_experts;
    const uint32_t I_full = hessian_calib_->inter_full;
    std::vector<uint64_t> counts(E);
    std::vector<float>    h_in(uint64_t(H_) * H_);
    std::vector<float>    h_down(uint64_t(E) * I_full * I_full);

    for (uint32_t l = 0u; l < L; ++l) {
        const uint32_t owner =
            (opts_.tp == 2u && l >= hessian_calib_->ranks[1].layer_begin) ? 1u : 0u;
        const auto&    rs  = hessian_calib_->ranks[owner];
        const uint32_t loc = l - rs.layer_begin;
        Q4_TRY(devices_[owner]->set_current());
        Q4_TRY(stream(owner).download_sync(
            rs.counts_buf.view(uint64_t(loc) * hessian_calib_->counts_layer_bytes, hessian_calib_->counts_layer_bytes),
            counts.data(), counts.size() * sizeof(uint64_t)));
        Q4_TRY(stream(owner).download_sync(
            rs.h_in_buf.view(uint64_t(loc) * hessian_calib_->h_in_layer_bytes, hessian_calib_->h_in_layer_bytes),
            h_in.data(), h_in.size() * sizeof(float)));
        Q4_TRY(stream(owner).download_sync(
            rs.h_down_buf.view(uint64_t(loc) * hessian_calib_->h_down_layer_bytes, hessian_calib_->h_down_layer_bytes),
            h_down.data(), h_down.size() * sizeof(float)));

        for (float v : h_in) {
            if (!std::isfinite(v)) return Status::Err(ErrorCode::BackendError, "dump_hessians: non-finite H_in");
        }
        for (float v : h_down) {
            if (!std::isfinite(v)) return Status::Err(ErrorCode::BackendError, "dump_hessians: non-finite H_down");
        }

        char fname[64];
        std::snprintf(fname, sizeof(fname), "hessian_L%02u.bin", l);
        const std::string path = (std::filesystem::path(out_dir) / fname).string();
        std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
        if (!ofs) return Status::Err(ErrorCode::IoError, "dump_hessians: failed to open " + path);

        const uint32_t hdr[5] = {1u, l, H_, E, I_full};
        const uint64_t tot    = hessian_calib_->total_tokens[l];
        ofs.write("Q4HS", 4);
        ofs.write(reinterpret_cast<const char*>(hdr), sizeof(hdr));
        ofs.write(reinterpret_cast<const char*>(&tot), sizeof(tot));
        ofs.write(reinterpret_cast<const char*>(counts.data()), static_cast<std::streamsize>(counts.size() * sizeof(uint64_t)));
        ofs.write(reinterpret_cast<const char*>(h_in.data()), static_cast<std::streamsize>(h_in.size() * sizeof(float)));
        ofs.write(reinterpret_cast<const char*>(h_down.data()), static_cast<std::streamsize>(h_down.size() * sizeof(float)));
        if (!ofs.good()) return Status::Err(ErrorCode::IoError, "dump_hessians: write error on " + path);

        auto sorted_cnt = counts;
        std::sort(sorted_cnt.begin(), sorted_cnt.end());
        std::fprintf(stderr, "[calib-hessian] L%02u: tokens=%llu counts(min/med/max)=%llu/%llu/%llu -> %s\n",
                     l, static_cast<unsigned long long>(tot),
                     static_cast<unsigned long long>(sorted_cnt.front()),
                     static_cast<unsigned long long>(sorted_cnt[E / 2u]),
                     static_cast<unsigned long long>(sorted_cnt.back()), path.c_str());
    }
    return Status::Ok();
}

// ============================================================================
// [SubFrame] Optional Eager Prefill Aux Queue (MAGNETO_Q4_PF_AUX_QUEUE=1)
// & Persistent Planar SP2 Prefill Orchestration (MAGNETO_Q4_PF_SP2=1)
// ============================================================================
Status Qwen4Graph::init_pf_aux_queues() {
    if (!q4_pf_aux_queue_enabled()) return Status::Ok();
    for (uint32_t r = 0u; r < opts_.tp; ++r) {
        auto aux = k_p2p::p2p_create_nonblocking_stream(devices_[r]->caps().device_id);
        if (!aux) continue;  // best-effort (HIP-off or stream creation fallback stays on compute_stream)
        std::unique_ptr<HipEvent> ev_r, ev_d;
        if (!stream(r).create_event(false, &ev_r).ok() || !stream(r).create_event(false, &ev_d).ok()) continue;
        pf_aux_q_[r].stream   = std::move(aux);
        pf_aux_q_[r].ev_ready = std::move(ev_r);
        pf_aux_q_[r].ev_done  = std::move(ev_d);
    }
    return Status::Ok();
}

bool Qwen4Graph::pf_aux_queue_active(uint32_t r, uint32_t M) const noexcept {
    return r < pf_aux_q_.size() && pf_aux_q_[r].valid() &&
           q4_pf_aux_queue_eligible(M, stream(r).is_capturing(), q4_pf_aux_queue_enabled());
}

Status Qwen4Graph::sp2_activate_chunk(uint32_t T, uint32_t last_ple_layer) {
    if (opts_.tp != 2u || T < kSp2MinRows) return Status::Ok();
    const uint64_t C2 = uint64_t(C_) * 2u;
    const uint64_t I4 = uint64_t(hc_) * 4u;
    const float    eps = float(cfg_.rms_norm_eps);
    // Flush any pre-PLE deferred write before entering persistent planar mode.
    Q4_TRY(for_each_rank([&](uint32_t r) { return hc_flush_deferred(this, r, stream(r), ws_[r].h, ws_[r].inj, H_, hc_); }));
    Q4_TRY(for_each_rank([&](uint32_t r) -> Status {
        const Sp2Partition p = make_sp2_partition(T, opts_.tp, r, true, kSp2MinRows, last_ple_layer);
        tl_hc_fuse.sp2.plan[r] = p;
        RankWs&    w = ws_[r];
        DeviceView h_loc = w.h.slice(uint64_t(p.local_off) * C2, uint64_t(p.local_rows) * C2);
        Q4_TRY(launch_hc_interleaved_to_planar_sp2(stream(r), h_loc, w.sp2_h_planar, w.sp2_rinv, p.local_rows,
                                                   p.half_cap, eps));
        const uint64_t inj_bytes = uint64_t(p.local_rows) * I4;
        return stream(r).copy_d2d_async(w.inj.slice(uint64_t(p.local_off) * I4, inj_bytes),
                                        w.sp2_inj.slice(0u, inj_bytes), inj_bytes);
    }));
    tl_hc_fuse.sp2.owner          = this;
    tl_hc_fuse.sp2.active         = true;
    tl_hc_fuse.sp2.has_pending_rs = false;
    tl_hc_fuse.sp2.T              = T;
    tl_hc_fuse.sp2.mixed_ready    = {false, false};
    return Status::Ok();
}

Status Qwen4Graph::sp2_rs_and_collapse(uint32_t T, const HcWeights& hw_r0, const HcWeights& hw_r1, bool has_pending_rs,
                                       bool rs_from_moe, bool round_bf16, bool want_inj_out, bool do_ag) {
    const uint64_t H2  = uint64_t(H_) * 2u;
    const uint64_t H4  = uint64_t(H_) * 4u;
    const float    eps = float(cfg_.rms_norm_eps);
    const auto&    p0  = tl_hc_fuse.sp2.plan[0];
    const auto&    p1  = tl_hc_fuse.sp2.plan[1];
    const uint64_t max_rs_elems = uint64_t(p0.half_cap) * H_;
    const bool     use_i8_wire  = p2p_prefill_wire_bf16_enabled() && ((H_ & 63u) == 0u);
    const k_p2p::P2PSfWire rs_wire = use_i8_wire ? k_p2p::P2PSfWire::INT8_G64 : k_p2p::P2PSfWire::BF16;

    // 1. Reduce-Scatter of pending partial (half the wire volume of AllReduce).
    if (has_pending_rs) {
        Q4_TRY(for_each_rank([&](uint32_t r) -> Status {
            const Sp2Partition& p   = (r == 0u) ? p0 : p1;
            RankWs&             w   = ws_[r];
            const DeviceView    src = rs_from_moe ? rows_of(w.m_routed, T, H4) : rows_of(w.y_part, T, H4);
            k_p2p::P2PSingleFlagPushArgs pa{};
            pa.input      = src.slice(uint64_t(p.peer_off) * H4, uint64_t(p.peer_rows) * H4);
            pa.num_elems  = uint64_t(p.peer_rows) * H_;
            pa.wire       = rs_wire;
            pa.in_is_bf16 = false;
            return k_p2p::launch_p2p_sf_push_signal(stream(r), p2p_state(r, max_rs_elems), pa);
        }));
        Q4_TRY(for_each_rank([&](uint32_t r) -> Status {
            const Sp2Partition& p   = (r == 0u) ? p0 : p1;
            RankWs&             w   = ws_[r];
            const DeviceView    src = rs_from_moe ? rows_of(w.m_routed, T, H4) : rows_of(w.y_part, T, H4);
            k_p2p::P2PSingleFlagReduceArgs ra{};
            ra.local_in    = src.slice(uint64_t(p.local_off) * H4, uint64_t(p.local_rows) * H4);
            ra.output      = w.sp2_y_local.slice(0u, uint64_t(p.local_rows) * (round_bf16 ? H2 : H4));
            ra.num_elems   = uint64_t(p.local_rows) * H_;
            ra.wire        = rs_wire;
            ra.out_bf16    = round_bf16;
            ra.local_is_q8 = false;
            return k_p2p::launch_p2p_sf_wait_reduce(stream(r), p2p_state(r, max_rs_elems), ra);
        }));
    }

    // 2. Half-row planar HC collapse on each rank's local rows in MALL-hot 2048-row stripes.
    //    When MAGNETO_Q4_PF_AUX_QUEUE=1 && T >= 8192 && !capturing && >= 2 stripes, overlap stripe work on aux queue.
    Q4_TRY(for_each_rank([&](uint32_t r) -> Status {
        const Sp2Partition& p  = (r == 0u) ? p0 : p1;
        const HcWeights&    hw = (r == 0u) ? hw_r0 : hw_r1;
        RankWs&             w  = ws_[r];
        const DeviceView    x_loc = w.x.slice(uint64_t(p.local_off) * H2, uint64_t(p.local_rows) * H2);
        const DeviceView    d_ws  = w.hc_ws.slice(0u, uint64_t(p.half_cap) * 256u * sizeof(float));
        const Q4DType       y_dt  = round_bf16 ? Q4DType::BF16 : Q4DType::F32;
        const DeviceView*   y_ptr = has_pending_rs ? &w.sp2_y_local : nullptr;
        const DeviceView*   ii    = has_pending_rs ? &w.sp2_inj : nullptr;
        const DeviceView*   io    = want_inj_out ? &w.sp2_inj : nullptr;
        const uint32_t      ns    = sp2_num_stripes(p.local_rows, kSp2StripeRows);

        if (ns >= 2u && pf_aux_queue_active(r, T)) {
            uint32_t off0 = 0u, cnt0 = 0u;
            sp2_stripe_range(p.local_rows, 0u, &off0, &cnt0, kSp2StripeRows);
            if (has_pending_rs) {
                Q4_TRY(launch_hc_planar_inject_rinv_sp2(stream(r), w.sp2_h_planar, w.sp2_y_local, y_dt, w.sp2_inj,
                                                        w.sp2_rinv, off0, cnt0, p.half_cap, eps));
            }
            Q4_TRY(stream(r).record_event(*pf_aux_q_[r].ev_ready));
            Q4_TRY(pf_aux_q_[r].stream->wait_event(*pf_aux_q_[r].ev_ready));
            // Stripe 0 planar collapse runs on aux stream while remaining stripes' inject + collapse run on compute stream.
            Q4_TRY(launch_hc_planar_collapse_sp2(*pf_aux_q_[r].stream, hw, w.sp2_h_planar, w.sp2_rinv, nullptr, y_dt,
                                                 nullptr, io, x_loc, d_ws, off0, cnt0, p.half_cap, eps));
            Q4_TRY(pf_aux_q_[r].stream->record_event(*pf_aux_q_[r].ev_done));
            for (uint32_t si = 1u; si < ns; ++si) {
                uint32_t off = 0u, cnt = 0u;
                sp2_stripe_range(p.local_rows, si, &off, &cnt, kSp2StripeRows);
                Q4_TRY(launch_hc_planar_collapse_sp2(stream(r), hw, w.sp2_h_planar, w.sp2_rinv, y_ptr, y_dt, ii, io,
                                                     x_loc, d_ws, off, cnt, p.half_cap, eps));
            }
            return stream(r).wait_event(*pf_aux_q_[r].ev_done);
        }

        for (uint32_t si = 0u; si < ns; ++si) {
            uint32_t off = 0u, cnt = 0u;
            sp2_stripe_range(p.local_rows, si, &off, &cnt, kSp2StripeRows);
            Q4_TRY(launch_hc_planar_collapse_sp2(stream(r), hw, w.sp2_h_planar, w.sp2_rinv, y_ptr, y_dt, ii, io, x_loc,
                                                 d_ws, off, cnt, p.half_cap, eps));
        }
        return Status::Ok();
    }));

    // 3. AllGather ONLY `mixed` (x[M, 2048] BF16) via single-flag bulk P2P.
    if (do_ag) {
        Q4_TRY(for_each_rank([&](uint32_t r) -> Status {
            const Sp2Partition& p = (r == 0u) ? p0 : p1;
            k_p2p::P2PSingleFlagPushArgs pa{};
            pa.input      = ws_[r].x.slice(uint64_t(p.local_off) * H2, uint64_t(p.local_rows) * H2);
            pa.num_elems  = uint64_t(p.local_rows) * H_;
            pa.wire       = k_p2p::P2PSfWire::BF16;
            pa.in_is_bf16 = true;
            return k_p2p::launch_p2p_sf_push_signal(stream(r), p2p_state(r, max_rs_elems), pa);
        }));
        Q4_TRY(for_each_rank([&](uint32_t r) -> Status {
            const Sp2Partition& p = (r == 0u) ? p0 : p1;
            k_p2p::P2PSingleFlagUnpackArgs ua{};
            ua.dst       = ws_[r].x.slice(uint64_t(p.peer_off) * H2, uint64_t(p.peer_rows) * H2);
            ua.num_elems = uint64_t(p.peer_rows) * H_;
            ua.wire      = k_p2p::P2PSfWire::BF16;
            return k_p2p::launch_p2p_sf_wait_unpack(stream(r), p2p_state(r, max_rs_elems), ua);
        }));
    }

    tl_hc_fuse.sp2.has_pending_rs = false;
    tl_hc_fuse.sp2.mixed_ready    = {true, true};
    return Status::Ok();
}

Status Qwen4Graph::sp2_materialize_for_head(uint32_t T, std::span<const uint32_t> logit_rows, bool want_hc_states) {
    const uint64_t H2   = uint64_t(H_) * 2u;
    const uint64_t H4   = uint64_t(H_) * 4u;
    const uint64_t C2   = uint64_t(C_) * 2u;
    const float    eps  = float(cfg_.rms_norm_eps);
    const auto&    p0   = tl_hc_fuse.sp2.plan[0];
    const auto&    p1   = tl_hc_fuse.sp2.plan[1];
    const bool     pend = tl_hc_fuse.sp2.has_pending_rs;
    const bool     from_moe   = tl_hc_fuse.sp2.rs_from_moe;
    const bool     round_bf16 = tl_hc_fuse.sp2.rs_round_bf16;

    // Fast path: final single-row logits handoff (row M - 1 owned by rank 1) -> transfers only 16 KiB!
    if (!logit_rows.empty() &&
        sp2_can_use_final_1row_handoff(p0, uint32_t(logit_rows.size()), logit_rows[0], want_hc_states)) {
        const uint32_t last_row = T - 1u;
        const auto&    st0      = p2p_state(0u, uint64_t(C_));
        const auto&    st1      = p2p_state(1u, uint64_t(C_));
        if (pend) {
            // Symmetric 1-row Reduce-Scatter on row M - 1 (rank 0 pushes row M-1 to rank 1; rank 1 pushes dummy row 0).
            Q4_TRY(for_each_rank([&](uint32_t r) -> Status {
                const DeviceView src = from_moe ? rows_of(ws_[r].m_routed, T, H4) : rows_of(ws_[r].y_part, T, H4);
                const uint32_t   row = (r == 0u) ? last_row : 0u;
                k_p2p::P2PSingleFlagPushArgs pa{};
                pa.input      = src.slice(uint64_t(row) * H4, H4);
                pa.num_elems  = H_;
                pa.wire       = k_p2p::P2PSfWire::F32;
                pa.in_is_bf16 = false;
                return k_p2p::launch_p2p_sf_push_signal(stream(r), r == 0u ? st0 : st1, pa);
            }));
            Q4_TRY(for_each_rank([&](uint32_t r) -> Status {
                const DeviceView src = from_moe ? rows_of(ws_[r].m_routed, T, H4) : rows_of(ws_[r].y_part, T, H4);
                const uint32_t   row = (r == 1u) ? last_row : 0u;
                k_p2p::P2PSingleFlagReduceArgs ra{};
                ra.local_in  = src.slice(uint64_t(row) * H4, H4);
                ra.output    = ws_[r].sp2_y_local.slice(0u, round_bf16 ? H2 : H4);
                ra.num_elems = H_;
                ra.wire      = k_p2p::P2PSfWire::F32;
                ra.out_bf16  = round_bf16;
                return k_p2p::launch_p2p_sf_wait_reduce(stream(r), r == 0u ? st0 : st1, ra);
            }));
        }
        // Rank 1 extracts & injects last_row from planar h_planar -> interleaved ws_[1].h[last_row].
        Q4_TRY(devices_[1]->set_current());
        const DeviceView y1    = ws_[1].sp2_y_local.slice(0u, round_bf16 ? H2 : H4);
        const DeviceView inj1  = ws_[1].sp2_inj.slice(uint64_t(p1.last_row_local) * hc_ * 4u, uint64_t(hc_) * 4u);
        const DeviceView dst1  = ws_[1].h.slice(uint64_t(last_row) * C2, C2);
        Q4_TRY(launch_hc_planar_1row_final_sp2(stream(1), ws_[1].sp2_h_planar, pend ? &y1 : nullptr,
                                               round_bf16 ? Q4DType::BF16 : Q4DType::F32, pend ? &inj1 : nullptr, dst1,
                                               p1.last_row_local, p1.half_cap));
        // Symmetric 1-row [1, 4, H] BF16 handoff: rank 1 -> rank 0 (`ws_[0].h[last_row]`).
        Q4_TRY(for_each_rank([&](uint32_t r) -> Status {
            k_p2p::P2PSingleFlagPushArgs pa{};
            pa.input      = (r == 1u) ? ws_[1].h.slice(uint64_t(last_row) * C2, C2) : ws_[0].h.slice(0u, C2);
            pa.num_elems  = C_;
            pa.wire       = k_p2p::P2PSfWire::BF16;
            pa.in_is_bf16 = true;
            return k_p2p::launch_p2p_sf_push_signal(stream(r), r == 0u ? st0 : st1, pa);
        }));
        Q4_TRY(for_each_rank([&](uint32_t r) -> Status {
            k_p2p::P2PSingleFlagUnpackArgs ua{};
            ua.dst       = (r == 0u) ? ws_[0].h.slice(uint64_t(last_row) * C2, C2) : ws_[1].h_gather.slice(0u, C2);
            ua.num_elems = C_;
            ua.wire      = k_p2p::P2PSfWire::BF16;
            return k_p2p::launch_p2p_sf_wait_unpack(stream(r), r == 0u ? st0 : st1, ua);
        }));
        tl_hc_fuse.sp2.has_pending_rs = false;
        return Status::Ok();
    }

    // Intermediate prefill chunk (no logits, no hc_states): skip final RS and materialization completely.
    if (logit_rows.empty() && !want_hc_states) {
        tl_hc_fuse.sp2.has_pending_rs = false;
        return Status::Ok();
    }

    // General path (want_hc_states or multi-row logits): materialize full interleaved `h` on both ranks.
    if (pend) {
        const uint64_t max_rs_elems = uint64_t(p0.half_cap) * H_;
        Q4_TRY(for_each_rank([&](uint32_t r) -> Status {
            const Sp2Partition& p   = (r == 0u) ? p0 : p1;
            const DeviceView    src = from_moe ? rows_of(ws_[r].m_routed, T, H4) : rows_of(ws_[r].y_part, T, H4);
            k_p2p::P2PSingleFlagPushArgs pa{};
            pa.input      = src.slice(uint64_t(p.peer_off) * H4, uint64_t(p.peer_rows) * H4);
            pa.num_elems  = uint64_t(p.peer_rows) * H_;
            pa.wire       = k_p2p::P2PSfWire::BF16;
            pa.in_is_bf16 = false;
            return k_p2p::launch_p2p_sf_push_signal(stream(r), p2p_state(r, max_rs_elems), pa);
        }));
        Q4_TRY(for_each_rank([&](uint32_t r) -> Status {
            const Sp2Partition& p   = (r == 0u) ? p0 : p1;
            const DeviceView    src = from_moe ? rows_of(ws_[r].m_routed, T, H4) : rows_of(ws_[r].y_part, T, H4);
            k_p2p::P2PSingleFlagReduceArgs ra{};
            ra.local_in  = src.slice(uint64_t(p.local_off) * H4, uint64_t(p.local_rows) * H4);
            ra.output    = ws_[r].sp2_y_local.slice(0u, uint64_t(p.local_rows) * (round_bf16 ? H2 : H4));
            ra.num_elems = uint64_t(p.local_rows) * H_;
            ra.wire      = k_p2p::P2PSfWire::BF16;
            ra.out_bf16  = round_bf16;
            Q4_TRY(k_p2p::launch_p2p_sf_wait_reduce(stream(r), p2p_state(r, max_rs_elems), ra));
            return launch_hc_planar_inject_rinv_sp2(stream(r), ws_[r].sp2_h_planar, ws_[r].sp2_y_local,
                                                    round_bf16 ? Q4DType::BF16 : Q4DType::F32, ws_[r].sp2_inj,
                                                    ws_[r].sp2_rinv, 0u, p.local_rows, p.half_cap, eps);
        }));
    }
    // Convert local planar -> interleaved `ws_[r].h[local_off..]` and AllGather in slot-sized chunks.
    Q4_TRY(for_each_rank([&](uint32_t r) -> Status {
        const Sp2Partition& p = (r == 0u) ? p0 : p1;
        return launch_hc_planar_to_interleaved_sp2(stream(r), ws_[r].sp2_h_planar,
                                                   ws_[r].h.slice(uint64_t(p.local_off) * C2, uint64_t(p.local_rows) * C2),
                                                   p.local_rows, p.half_cap);
    }));
    const auto&    st_ag    = p2p_state(0u, uint64_t(T) * H_);
    const uint32_t max_rows = std::max<uint32_t>(1u, uint32_t(st_ag.slot_bytes / C2));
    for (uint32_t off = 0u; off < p0.half_cap; off += max_rows) {
        Q4_TRY(for_each_rank([&](uint32_t r) -> Status {
            const Sp2Partition& p   = (r == 0u) ? p0 : p1;
            const uint32_t      cnt = (off < p.local_rows) ? std::min<uint32_t>(max_rows, p.local_rows - off) : 0u;
            k_p2p::P2PSingleFlagPushArgs pa{};
            pa.input      = ws_[r].h.slice(uint64_t(p.local_off + off) * C2, uint64_t(cnt) * C2);
            pa.num_elems  = uint64_t(cnt) * C_;
            pa.wire       = k_p2p::P2PSfWire::BF16;
            pa.in_is_bf16 = true;
            // Always push at least 1 dummy row if one rank has 1 fewer row (odd M) so epochs stay in lockstep.
            if (cnt == 0u) {
                pa.input     = ws_[r].h.slice(0u, C2);
                pa.num_elems = C_;
            }
            return k_p2p::launch_p2p_sf_push_signal(stream(r), p2p_state(r, uint64_t(T) * H_), pa);
        }));
        Q4_TRY(for_each_rank([&](uint32_t r) -> Status {
            const Sp2Partition& p   = (r == 0u) ? p0 : p1;
            const uint32_t      cnt = (off < p.peer_rows) ? std::min<uint32_t>(max_rows, p.peer_rows - off) : 0u;
            k_p2p::P2PSingleFlagUnpackArgs ua{};
            if (cnt > 0u) {
                ua.dst       = ws_[r].h.slice(uint64_t(p.peer_off + off) * C2, uint64_t(cnt) * C2);
                ua.num_elems = uint64_t(cnt) * C_;
            } else {
                ua.dst       = ws_[r].h_gather.slice(0u, C2);
                ua.num_elems = C_;
            }
            ua.wire = k_p2p::P2PSfWire::BF16;
            return k_p2p::launch_p2p_sf_wait_unpack(stream(r), p2p_state(r, uint64_t(T) * H_), ua);
        }));
    }
    tl_hc_fuse.sp2.has_pending_rs = false;
    return Status::Ok();
}

} // namespace magneto::qwen4

#undef Q4_TRY
