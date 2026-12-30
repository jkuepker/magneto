#pragma once

// models/qwen4/src/qwen4_dflash.hpp — Qwen4 DFlash2 block-diffusion drafter (FITQ 6.00bpw, Slice F3c; BF16
// safetensors + prompt-lookup bypass, Phase 12 [12-4]).
//
// PURE C++20 (ZERO <hip/...>, ZERO inkling2 includes). Loads `Qwen4-35B-A3B-DFlash2-FITQ-6.00bpw-Morrowmake.fitq`
// (`meta.drafter.target.model_type == "qwen4_moe"`) or the BF16 safetensors checkpoint `Qwen4-35B-A3B-Dflash2`
// (see "Weight sources" below) onto RANK 0 only and drives it through the `Qwen4Graph`
// rank-0 helpers (`dflash_taps_rank0`, `embed_tokens_rank0`, `project_lm_head_f32`). Everything (weights, KV rings,
// workspaces, host scratch, pinned staging) is allocated in `create()`; propose / ingest allocate nothing.
//
// Drafter geometry (from the `.fitq` header, `meta.drafter.source.config`): 5 layers, H = 2048, 16 q heads,
// 2 kv heads (GQA-8), head_dim 128, I = 6144, NeoX RoPE theta 1e7, grouped dynamic conv (kernel 2, group 16),
// block_size 8, candidate selector (rank 256, top-16, codebooks [V, 256]).
//
// Flow:
//   ingest_rows : taps [n, num_taps * H] -> fc (t6) -> hidden_norm -> per layer {k_proj, v_proj (t6) -> k_norm ->
//                 NeoX RoPE -> ring write at positions pos0.. }.  (async on rank 0's compute stream)
//   propose     : block [anchor, mask x (B - 1)] at positions anchor_pos.. -> 5 layers (the block's own KV is written
//                 into the ring at [anchor_pos, anchor_pos + B) and attended together with the context window;
//                 CAUSAL inside the block by default, see Qwen4DFlashConfig::is_causal) -> final norm (rows 1..k)
//                 -> target lm_head (all TP ranks) -> per-rank
//                 top-16 -> host merge -> candidate_selector. Synchronous (ONE `download_sync` of the packed
//                 `[nk | ids | probs]` output block). `run_block` replays as a single-device HipGraph on rank 0's
//                 stream; the per-step scalars (anchor_pos, block ids) live in a fixed-address device
//                 `DFlashStepParamsDev` + ids block refreshed by ONE async H2D before the launch (eager uses the very
//                 same device params, so graph == eager bit for bit).
//                   * TP == 1, output_multiplier == 1, T == 0 (greedy): the ENTIRE proposal (block body + selector
//                     projection + lm_head + top-16 + candidate_selector) is ONE HipGraph keyed by (slot, attn splits,
//                     pack_k, ignore_eos, quantized confidence cut, full = 1): every baked kernel argument is invariant
//                     across replays (anchor_pos / rng key are unused by the greedy selector).
//                   * TP == 2, T == 0, P2P head available ([P14-W3]): the ENTIRE proposal is ONE PAIRED HipGraph
//                     (full = 2; g0 on rank 0, g1 on rank 1): rank 0 pushes the final-normed rows to rank 1 over PCIe P2P,
//                     both ranks run their lm_head shard top-16 (`project_lm_head_top16_exl3_rank`), rank 1 pushes its
//                     top-16 back and rank 0 merges on device (SYSTEM-scope epoch flags, no cross-device hipEvent).
//                   * otherwise (TP == 2 without the P2P head / T > 0): only the block body (embed .. final norm) is
//                     graphed (full = 0); lm_head / top-16 / selector stay eager (with T > 0 and the P2P head, the
//                     top-16 exchange still runs on device, eagerly).
//
// KV ring: `kKvRingCap = 2112 = 2048 + 64` slots per (slot, layer, k|v), position p lives at ring slot p % 2112.
// A plain 2048 ring would be corrupted by the block's own speculative writes (position anchor_pos + j would overwrite
// in-window context anchor_pos + j - 2048 + ...), so the ring carries 64 rows of slack. Because speculative block rows
// are always at >= anchor_pos and the next ingest rewrites them, rollback is a pure `kv_len` clamp.
//
// Weight sources (Phase 12 [12-4]; auto-detected by `resolve_qwen4_dflash_source`):
//   * FITQ  : `<file>.fitq`, or a directory with exactly one `*.fitq` (FITQ wins when both kinds are present).
//   * BF16  : the HF checkpoint `Qwen4-35B-A3B-Dflash2` = `model.safetensors` + `config.json`, taken when the draft
//             directory has `*.safetensors` and NO `.fitq` (or when a `.safetensors` file is passed directly).
//             `config.json` is the same object the FITQ header embeds as `meta.drafter.source.config` (top-level
//             geometry + `dflash_config`), so both sources share one parser and one set of geometry checks.
//             Streaming is the frozen core contract `SafetensorsIndex::stream_tensor_to_device`
//             (`pread` -> PinnedPool staging -> `hipMemcpyAsync`); the file is never mmap'ed.
//
// Safetensors tensor layout (every tensor BF16, row-major; matrices are `[out, in]`; H = hidden_size,
// I = intermediate_size, hd = head_dim, Kc = conv_kernel_size, G = H / conv_group_size; Qwen4 values in braces):
//   fc.weight                                            [H, num_taps * H]        {2048, 10240}  taps -> context
//   hidden_norm.weight, norm.weight                      [H]
//   candidate_selector.hidden_projection.weight          [selector_rank, H]       {256, 2048}
//   candidate_selector.{predecessor,successor}_codebook  [>= vocab_size, rank]    {248320, 256}  (first V rows used)
//   layers.{l}.{input_layernorm,post_attention_layernorm}.weight       [H]
//   layers.{l}.self_attn.{q_norm,k_norm}.weight                        [hd]       {128}
//   layers.{l}.self_attn.q_proj.weight                   [num_q_heads * hd, H]    {2048, 2048}
//   layers.{l}.self_attn.{k_proj,v_proj}.weight          [num_kv_heads * hd, H]   {256, 2048}
//   layers.{l}.self_attn.o_proj.weight                   [H, num_q_heads * hd]    {2048, 2048}
//   layers.{l}.mlp.{gate_proj,up_proj}.weight            [I, H]                   {6144, 2048}
//   layers.{l}.mlp.down_proj.weight                      [H, I]                   {2048, 6144}
//   layers.{l}.{attention_conv,mlp_conv}.kernel_projection.weight      [2 * Kc * G, H]   {512, 2048}
//   layers.{l}.{attention_conv,mlp_conv}.base_kernel     [2, Kc, H]               {2, 2, 2048}   [side, tap, channel]
//   (side 0 = pre-conv on the normed input, side 1 = post-conv on the sub-layer output; tap 0 = current row,
//    tap 1 = previous block row; `kernel_projection` rows use the same [side, tap, group] order)
// There is no `embed_tokens` / `lm_head`: both are shared with the target (`embed_tokens_rank0`,
// `project_lm_head_*`). Tensors not listed above are ignored. Any other dtype is a hard load error, and so is any
// other SHAPE ([12-6]): vectors must be 1-D, base kernels exactly [2, Kc, H] -- nothing loads by element count alone.
// The layout above is the one `.ref/qwen4-dflash2/{pack_dflash2.py,verify_dflash2_ref.py}` reads from the same file.
// Device layout: one BF16 buffer per tensor, except q_proj | k_proj | v_proj which are stacked row-wise into ONE
// `[q_dim + 2 * kv_dim, H]` buffer per layer, so the block computes q|k|v in one launch (rows 0..) and the ingest
// computes k|v in one launch (rows q_dim..) through `k_dflash::hip_launch_dflash_linear_bf16`.
// Q8_0 mode ([13-w4], MAGNETO_Q4_DFLASH_Q8, default ON for BF16 safetensors; =0 keeps the BF16 layout above): the
// stacked q|k|v, o_proj, gate|up (one [2 * I, H] matrix), down_proj and both conv kernel projections are quantized at
// load time (GPU, as the tensors stream through the PinnedPool staging) to symmetric group-32 int8 [N, K] + fp16
// [N, K / 32] (`k_dflash_q8` below); fc / selector projection / codebooks / norms / conv bases stay BF16. Activations are
// quantized per linear (one quantization per ingest chunk for all layers' k|v), gate + up + SwiGLU is ONE launch.
// Q4_0 mode ([P14-W3], MAGNETO_Q4_DFLASH_Q4, default ON inside Q8_0 mode; =0 keeps Q8_0): the same matrices are
// quantized to Q4_0 g32 (packed [N, K / 2] + fp16 scales tiled [N / 16][K / 32][16], least-squares) instead and run through
// `launch_linear_q4_0` / `launch_swiglu_gu_q4_0` on the same Q8_0 activation block; a conv kernel projection whose K
// fails `q4_shape_supported` stays Q8_0.

#include "magneto/fitq.hpp"
#include "magneto/hip_ctx.hpp"
#include "magneto/spec.hpp"
#include "magneto/types.hpp"

#include "qwen4_graph.hpp"
#include "qwen4_verify_util.hpp"  // [P23-W3] qwen4_p23_parse_unit / kQ4P23Def* (pure, no drafter / graph dependency)

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace magneto::qwen4 {

// [P29W4] (1B) fused TP == 2 wait + merge + select arguments (defined in ../kernels/qwen4_dflash_q8.hpp (6)).
namespace k_dflash_p29w4 {
struct DfSelArgsP29W4;
}  // namespace k_dflash_p29w4

// Verify draft-length buckets (T = 1 + k): rounds `raw_m` UP to {1,3,5,7,11,15}, clamped to `k_max`
// (0 stays 0). Bounds verify shapes to <= 6 graph sizes {2,4,6,8,12,16}.
inline uint32_t qwen4_dflash_bucket_verify_k(uint32_t raw_m, uint32_t k_max) noexcept {
    if (raw_m == 0u || k_max == 0u) return 0u;
    static constexpr uint32_t kB[6] = {1u, 3u, 5u, 7u, 11u, 15u};
    uint32_t                  b     = kB[5];
    for (const uint32_t v : kB) {
        if (v >= raw_m) { b = v; break; }
    }
    return b < k_max ? b : k_max;
}

// Pure host Paiton-style confidence cutoff: `top16` = descending top-k logits of one draft position. Returns
// p1 = exp(v0) / sum_j exp(vj) (an UPPER bound of the true softmax probability: tail mass is ignored).
inline float qwen4_dflash_top16_conf(const float* top, uint32_t n) noexcept {
    if (top == nullptr || n == 0u) return 0.0f;
    float s = 0.0f;
    for (uint32_t j = 0; j < n; ++j) s += std::exp(top[j] - top[0]);
    return 1.0f / s;
}

// Number of leading draft positions to keep: truncates at the first position with conf < cut. conf_cut <= 0 keeps all.
// Never exceeds `n`; keeps >= 1 only if `n >= 1` and `keep_min_one`.
inline uint32_t qwen4_dflash_conf_truncate(const float* conf, uint32_t n, float conf_cut, bool keep_min_one) noexcept {
    uint32_t m = n;
    if (conf != nullptr && conf_cut > 0.0f) {
        for (uint32_t i = 0; i < n; ++i) {
            if (conf[i] < conf_cut) { m = i; break; }
        }
    }
    if (keep_min_one && n >= 1u && m == 0u) m = 1u;
    return m;
}

// ---------------------------------------------------------------------------------------------------------------------
// DFlash2 (B, m) draft-depth gate, v2 (Phase 12 [12-6]). Pure host logic (no HIP), unit-tested on the CPU.
//
// The gate picks the draft depth m of the next group step from {0 = plain decode} + the candidate depths
// {min(3, m_max), min(7, m_max), m_max}. It never touches WHAT is drafted or verified, only how many drafts are
// requested, so T = 0 parity (spec=off == spec=dflash) cannot depend on it.
//
// Why v2 (the legacy EMA gate measured `lru` accept_len 3.39 .. 4.93 where a fixed depth-7 drafter reaches ~6.4):
//  1. Lock-in at the shallow depth. The legacy gate only updated the cell of the depth it ran. Once depth 3 looked
//     better than depth 7 (a few hard steps, or a cold first sample), the depth-7 cell was never sampled again: its stale
//     rate could only be beaten by depth 3 getting WORSE, while a depth-3 step that accepts all 3 drafts (4 tokens, the
//     depth's cap) is exactly the evidence that depth 7 would do better. accept_len then saturates below 4.0 for the
//     rest of the process (the gate state outlives a request, so one bad warm-up request pins every later one).
//     v2 models acceptance structurally instead of one independent EMA per depth. The block is always drafted in full
//     and the selector chain is a prefix chain, so a step at depth m_run tells EXACTLY what every depth d <= m_run
//     would have committed (min(accepted, d) + 1). For candidates c_0 < c_1 < ..:
//         tok(c_0) = EMA[1 + min(accepted, c_0)]                      (every speculative step observes it)
//         tok(c_i) = tok(c_{i-1}) + p_sat(c_i) * gain(c_i)
//         p_sat(c_i) = EMA[accepted >= c_{i-1}]                       (every step at depth >= c_{i-1} observes it)
//         gain(c_i)  = EMA[min(accepted, c_i) - c_{i-1} | accepted >= c_{i-1}]   (steps at depth >= c_i only)
//     so (a) running deep keeps every shallower estimate fresh, (b) at low acceptance p_sat -> 0 makes the deeper
//     depth exactly as good as the shallower one in tokens and strictly worse in time (no flapping on EMA noise), and
//     (c) the only quantity a shallow run cannot observe is `gain`, which matters exactly when shallow steps are
//     fully accepted (censored): such a step schedules a short probe of the next deeper depth, with exponential
//     back-off while the deeper depth keeps losing. Any candidate that has not run for kQ4DfGateStaleEvery steps is
//     re-timed for one step, and an estimate that went stale moves with kQ4DfGateStaleAlpha instead of kQ4DfGateAlpha.
//  2. Cold samples. The first two steps of a depth carry the eager warm-up + HipGraph capture of that depth's block
//     graph; the legacy gate seeded the step-time EMA with them. v2 discards them for timing (acceptance still counts)
//     and clips later spikes at kQ4DfGateMsClip x the running estimate.
//  3. Exploration order. v2 explores the deepest depth first (it informs every other cell) instead of 6 shallow steps.
// ---------------------------------------------------------------------------------------------------------------------
inline constexpr uint32_t kQ4DfGateMaxM          = 15;    // >= kQ4MaxSpecRows (checked in qwen4_engine.cpp)
inline constexpr double   kQ4DfGateAlpha         = 0.2;   // EMA weight of a fresh sample
inline constexpr double   kQ4DfGateStaleAlpha    = 0.5;   // ... of the first acceptance sample after a stale period
inline constexpr double   kQ4DfGateMargin        = 1.02;  // spec stays on while tok * t_dec > margin * t_ver
inline constexpr double   kQ4DfGateMsClip        = 2.0;   // one step's time is clipped at this x the running estimate
inline constexpr uint32_t kQ4DfGateColdSpec      = 2;     // timing samples discarded per draft depth (eager + capture)
inline constexpr uint32_t kQ4DfGateColdPlain     = 1;     // ... for the plain-decode cell
inline constexpr uint32_t kQ4DfGateExploreDeep   = 2;     // timed samples of the deepest depth before deciding
inline constexpr uint32_t kQ4DfGateStaleEvery    = 64;    // steps without running a candidate before it is re-timed
inline constexpr uint32_t kQ4DfGateUpLen         = 2;     // steps of one saturation-triggered deeper probe
inline constexpr uint32_t kQ4DfGateUpCoolMax     = 32;    // back-off cap (steps) between deeper probes that lost
inline constexpr uint32_t kQ4DfGateOffProbeEvery = 8;     // gated off: re-probe the deepest depth this often ... (was 32)
inline constexpr uint32_t kQ4DfGateOffProbeLen   = 4;     // ... for this many steps
// Exponential back-off of the re-probe interval while gated off stays correct: 8 -> 16 -> 32 (cap), doubled each time a
// probe window starts; any winning evaluation (drafting stays on) resets it to kQ4DfGateOffProbeEvery.
inline constexpr uint32_t kQ4DfGateOffProbeEveryMax = 32;
// Lockout guard ([13-w4]): the gate only goes OFF (plain decode) once the winning cell has >= kQ4DfGateOffMinTok
// acceptance samples AND the on / off test has LOST kQ4DfGateOffLoseStreak consecutive evaluations (any win resets the
// streak). A transient acceptance dip (a few hard steps moving the EMA below break-even) therefore keeps drafting
// instead of parking the drafter for a whole probe period.
inline constexpr uint32_t kQ4DfGateOffMinTok     = 6;
inline constexpr uint32_t kQ4DfGateOffLoseStreak = 4;
inline constexpr uint32_t kQ4DfGateRefreshEvery  = 256;   // gated on: refresh t_dec this often ...
inline constexpr uint32_t kQ4DfGateRefreshLen    = 2;     // ... with this many plain steps
// [P29] B == 1 Deep-mode tuning (MAGNETO_Q4_DF_GATE_P29, see "P29 gate" below): a parked drafter needs a longer losing streak, and the
// t_dec refresh (a stretch of plain steps while drafting is winning) becomes rarer and one step long once t_dec has been measured.
inline constexpr uint32_t kQ4DfGateP29OffLoseStreak = 12;
inline constexpr uint32_t kQ4DfGateP29RefreshEvery  = 2048;
inline constexpr uint32_t kQ4DfGateP29RefreshLen    = 1;

// MAGNETO_Q4_DFLASH_GATE: `v2` | `legacy` (pre-[12-6] EMA gate, A/B only) | `deep` (engine default; v2 with the single
// candidate depth m_max: the gate only decides drafting on / off, never a shallower depth) | `always` (never gate:
// every group step drafts at m_max, no exploration / probing / plain steps; observations are still recorded).
enum class Qwen4DFlashGateMode : uint8_t { V2, Legacy, Deep, Always };
constexpr Qwen4DFlashGateMode qwen4_dflash_parse_gate_mode(std::string_view s) noexcept {
    if (s == "legacy" || s == "0") return Qwen4DFlashGateMode::Legacy;
    if (s == "deep") return Qwen4DFlashGateMode::Deep;
    if (s == "always") return Qwen4DFlashGateMode::Always;
    return Qwen4DFlashGateMode::V2;  // unset / "v2" / anything else
}

struct Qwen4DFlashGateCell {
    double   ms        = 0.0;  // EMA of the whole group step at this depth (draft + forward + commit + ingest)
    double   tok       = 1.0;  // shallowest candidate only: EMA of tokens committed per sequence (1 + accepted)
    double   p_sat     = 0.0;  // deeper candidates: EMA of P(a sequence accepts >= the previous candidate depth)
    double   gain      = 0.0;  // deeper candidates: EMA of the extra tokens over the previous candidate, given that
    uint32_t n_ms      = 0;    // timing samples taken (cold ones excluded)
    uint32_t n_tok     = 0;    // `tok` / `p_sat` samples taken (own steps + exact counterfactuals)
    uint32_t n_gain    = 0;    // `gain` samples taken
    uint32_t raw       = 0;    // steps actually run at this depth
    uint64_t last_run  = 0;    // gate step of the last step run at this depth
    uint64_t last_tok  = 0;    // gate step of the last `tok` / `p_sat` sample
    uint64_t last_gain = 0;    // gate step of the last `gain` sample
};
// Outcome of one sequence of the group step: drafts verified (<= the gate's depth) and drafts accepted (<= proposed).
// [P18-W3] `trimmed`: the engine verified only a prefix of the drafter's draft (the acceptance-aware depth trim). Only a trimmed
// observation can be CENSORED: when all `proposed` rows were accepted, the rows it never verified (depths above `proposed`) are
// unknown, whereas a rejection inside the prefix pins the counterfactual at every depth >= proposed (accepted is exact there). A
// draft the drafter itself cut short (confidence cut, `trimmed == false`) is deterministic at every depth, so it stays exact.
// (A constructor with defaults, not NSDMI aggregate init: every existing `Qwen4DFlashGateObs{proposed, accepted}` stays valid and
// warning-free under -Wextra -Wmissing-field-initializers.)
struct Qwen4DFlashGateObs {
    uint32_t proposed = 0;
    uint32_t accepted = 0;
    bool     trimmed  = false;
    constexpr Qwen4DFlashGateObs() noexcept = default;
    constexpr Qwen4DFlashGateObs(uint32_t p, uint32_t a, bool t = false) noexcept : proposed(p), accepted(a), trimmed(t) {}
};
// True when `o` says nothing exact about depth `d` (it was trimmed below `d` and every verified row was accepted).
constexpr bool qwen4_dflash_obs_censored_at(const Qwen4DFlashGateObs& o, uint32_t d) noexcept {
    return o.trimmed && o.accepted >= o.proposed && o.proposed < d;
}
struct Qwen4DFlashGate {
    Qwen4DFlashGateCell cell[kQ4DfGateMaxM + 1];  // [0] = plain decode
    uint64_t step      = 0;                       // group steps seen by `choose`
    uint64_t last_up   = 0;                       // step of the last saturation-triggered deeper probe
    uint64_t up_probes = 0, stale_probes = 0;     // diagnostics
    uint32_t up_cool   = 1;                       // steps to wait before the next deeper probe (doubles while it loses)
    uint32_t up_left = 0, up_m = 0;               // remaining steps / depth of the running deeper probe
    uint32_t sat_run   = 0;                       // consecutive fully accepted steps below the deepest depth
    uint32_t prev_best = 0;
    uint32_t off_steps = 0, on_steps = 0, probe_left = 0, refresh_left = 0;
    uint32_t lose_streak = 0;                     // consecutive losing on / off evaluations (reset by any win)
    uint32_t off_every = kQ4DfGateOffProbeEvery;  // current gated-off re-probe interval (8 -> 16 -> 32, reset on a win)
};

// ---- [P29] gate tuning (MAGNETO_Q4_DF_GATE_P29, default ON, "0" disables; read once, test override wins) ----------------
// Scope: B == 1 groups in `Deep` mode only (`qwen4_dflash_gate_p29_applies`). The tuning is a PARAMETER of `qwen4_dflash_gate_choose`
// (trailing `bool p29`, default false = the exact pre-P29 gate), never a field of the gate (the engine resets gates with
// `Qwen4DFlashGate{}`) and never an env read inside `choose` (every existing 3-argument caller keeps its behaviour). The gate only decides
// HOW MANY drafts are requested, so T = 0 parity cannot depend on it.
//  * off_lose_streak 4 -> 12: a hard stretch of prose / chat has to lose 12 consecutive on / off evaluations before drafting parks.
//  * refresh 256 steps x 2 plain steps -> 2048 x 1, but only once t_dec is measured (cell[0].n_ms >= kQ4DfGateColdPlain); before that
//    the legacy 256 x 2 applies so the cold-start plain calibration is untouched. (Through `choose` the cold branch is unreachable:
//    exploration never reaches the win path while cell[0].n_ms < 2; the helper is pinned directly by the CPU tests.)
namespace detail_p29 {
inline std::atomic<int>& gate_override() noexcept {
    static std::atomic<int> v{-1};
    return v;
}
}  // namespace detail_p29
inline void qwen4_set_df_gate_p29_override_for_test(int mode) noexcept {
    detail_p29::gate_override().store(detail_p27::norm_override(mode), std::memory_order_relaxed);
}
// Default-ON flag rule (`qwen4_p27_flag_on`): unset / empty / anything not starting with '0' => ON.
inline bool qwen4_df_gate_p29_enabled() noexcept {
    const int ov = detail_p29::gate_override().load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool v = qwen4_p27_flag_on(std::getenv("MAGNETO_Q4_DF_GATE_P29"));
    return v;
}
// The engine passes `qwen4_dflash_gate_p29_applies(qwen4_df_gate_p29_enabled(), B, mode)` as `choose`'s `p29` argument.
constexpr bool qwen4_dflash_gate_p29_applies(bool enabled, uint32_t B, Qwen4DFlashGateMode mode) noexcept {
    return enabled && B == 1u && mode == Qwen4DFlashGateMode::Deep;
}
constexpr uint32_t qwen4_dflash_gate_off_lose_streak(bool p29) noexcept {
    return p29 ? kQ4DfGateP29OffLoseStreak : kQ4DfGateOffLoseStreak;
}
struct Qwen4DFlashRefresh {
    uint32_t every = kQ4DfGateRefreshEvery;  // gated-on steps between t_dec refreshes
    uint32_t len   = kQ4DfGateRefreshLen;    // plain steps per refresh
};
constexpr Qwen4DFlashRefresh qwen4_dflash_gate_refresh(bool p29, const Qwen4DFlashGate& g) noexcept {
    if (p29 && g.cell[0].n_ms >= kQ4DfGateColdPlain) return {kQ4DfGateP29RefreshEvery, kQ4DfGateP29RefreshLen};
    return {};
}
// A new request starts on this gate bucket: drop the TRANSIENT drafting-off state so a hard prompt (prose / chat) can neither park
// DFlash2 on itself nor leave it parked for the next prompt: the losing streak, the gated-off re-probe cadence / window, and a pending
// t_dec refresh or deeper-probe window. The learned state is kept: every `cell[d]` (timings, tok / p_sat / gain, counters), `step` (the
// stale-probe clocks are `step - last_run` differences: never rewound), the win counter toward the next refresh (`on_steps`), `prev_best`
// and the deeper-probe back-off. The next `choose` re-evaluates from the measured cells; it parks again only after a FRESH losing streak.
constexpr void qwen4_dflash_gate_on_new_request(Qwen4DFlashGate& g) noexcept {
    g.lose_streak  = 0u;
    g.off_steps    = 0u;
    g.probe_left   = 0u;
    g.refresh_left = 0u;
    g.up_left      = 0u;
    g.off_every    = kQ4DfGateOffProbeEvery;
}

// Candidate depths, deduplicated and ascending. Returns the count (>= 1 for m_max >= 1, else 0).
inline uint32_t qwen4_dflash_gate_cands(uint32_t m_max, Qwen4DFlashGateMode mode, std::array<uint32_t, 3>* cand) noexcept {
    m_max = std::min<uint32_t>(m_max, kQ4DfGateMaxM);
    *cand = {};
    if (m_max == 0u) return 0u;
    if (mode == Qwen4DFlashGateMode::Deep || mode == Qwen4DFlashGateMode::Always) {
        (*cand)[0] = m_max;
        return 1u;
    }
    const std::array<uint32_t, 3> raw = {std::min<uint32_t>(3u, m_max), std::min<uint32_t>(7u, m_max), m_max};
    uint32_t                      nc  = 0;
    for (const uint32_t m : raw) {
        if (nc == 0u || m > (*cand)[nc - 1u]) (*cand)[nc++] = m;
    }
    return nc;
}

// Records the group step that `qwen4_dflash_gate_choose` just scheduled: it ran at depth `m_run` (0 = plain) and took
// `ms`; `obs` holds one entry per sequence (ignored for plain steps).
//
// [P18-W3] A step whose verify depth was TRIMMED below `m_run` (`any_trimmed`, or any `obs[i].trimmed`) ran a cheaper forward
// than the depth's cell models: it neither counts as a run (`raw`, the cold-sample counter) nor feeds the step-time EMA. Its
// acceptance observations still count, censoring-aware per observation (`qwen4_dflash_obs_censored_at`): a censored one is left out
// of every statistic about a depth it says nothing about (ci == 0: depth hi; p_sat: depth lo; gain: depth hi), and a statistic with
// zero uncensored observations is not updated at all (neither the value nor n_tok / last_tok / n_gain).
inline void qwen4_dflash_gate_record(Qwen4DFlashGate& g, uint32_t m_run, uint32_t m_max, Qwen4DFlashGateMode mode,
                                     double ms, std::span<const Qwen4DFlashGateObs> obs, bool any_trimmed = false) noexcept {
    m_run = std::min<uint32_t>(m_run, kQ4DfGateMaxM);
    for (const Qwen4DFlashGateObs& o : obs) any_trimmed = any_trimmed || o.trimmed;
    Qwen4DFlashGateCell& c = g.cell[m_run];
    c.last_run = g.step;
    if (!any_trimmed && c.raw++ >= (m_run == 0u ? kQ4DfGateColdPlain : kQ4DfGateColdSpec) && ms > 0.0) {
        if (c.n_ms == 0u) c.ms = ms;
        else c.ms += kQ4DfGateAlpha * (std::min(ms, kQ4DfGateMsClip * c.ms) - c.ms);
        ++c.n_ms;
    }
    if (m_run == 0u) {  // plain decode: exactly one token per sequence, nothing learned about acceptance
        g.sat_run = 0u;
        return;
    }
    if (obs.empty()) return;

    // First sample seeds an estimate, a sample after a stale period moves it faster, otherwise the plain EMA weight.
    const auto weight = [&](uint32_t n, uint64_t last) {
        if (n == 0u) return 1.0;
        return g.step - last >= kQ4DfGateStaleEvery ? kQ4DfGateStaleAlpha : kQ4DfGateAlpha;
    };
    std::array<uint32_t, 3> cand{};
    const uint32_t          nc = qwen4_dflash_gate_cands(m_max, mode, &cand);
    for (uint32_t ci = 0; ci < nc; ++ci) {
        const uint32_t lo = ci == 0u ? 0u : cand[ci - 1u], hi = cand[ci];
        if (m_run < (ci == 0u ? hi : lo)) break;  // this step says nothing about this (or any deeper) candidate
        Qwen4DFlashGateCell& x = g.cell[hi];
        if (ci == 0u) {
            double   sum = 0.0;
            uint32_t n_u = 0;  // observations that are exact at depth `hi`
            for (const Qwen4DFlashGateObs& o : obs) {
                if (qwen4_dflash_obs_censored_at(o, hi)) continue;
                sum += 1.0 + double(std::min<uint32_t>({o.accepted, o.proposed, hi}));
                ++n_u;
            }
            if (n_u == 0u) continue;  // nothing exact to learn about this depth from this step
            x.tok += weight(x.n_tok, x.last_tok) * (sum / double(n_u) - x.tok);
        } else {
            uint32_t n_p = 0, n_sat = 0;  // p_sat: observations exact at depth `lo` / of those, saturated (a >= lo)
            uint32_t n_g = 0;             // gain: saturated observations that are also exact at depth `hi`
            double   extra = 0.0;
            for (const Qwen4DFlashGateObs& o : obs) {
                const uint32_t a = std::min<uint32_t>(o.accepted, o.proposed);
                if (!qwen4_dflash_obs_censored_at(o, lo)) {
                    ++n_p;
                    if (a >= lo) ++n_sat;
                }
                if (a >= lo && !qwen4_dflash_obs_censored_at(o, hi)) {
                    ++n_g;
                    extra += double(std::min<uint32_t>(a, hi) - lo);
                }
            }
            if (n_p == 0u) continue;  // every observation was censored below `lo`: p_sat (and so n_tok) is not updated
            x.p_sat += weight(x.n_tok, x.last_tok) * (double(n_sat) / double(n_p) - x.p_sat);
            if (m_run >= hi && n_g > 0u) {  // only a step that really drafted to `hi` observes the extra tokens
                x.gain += weight(x.n_gain, x.last_gain) * (extra / double(n_g) - x.gain);
                x.last_gain = g.step;
                ++x.n_gain;
            }
        }
        x.last_tok = g.step;
        ++x.n_tok;
    }

    // Censored step: every sequence accepted the full requested depth, so a deeper draft could only have gained.
    bool sat = nc > 0u && m_run < cand[nc - 1u];
    for (const Qwen4DFlashGateObs& o : obs) sat = sat && o.proposed >= m_run && o.accepted >= m_run;
    g.sat_run = sat ? g.sat_run + 1u : 0u;
}

// Estimated tokens committed per sequence per step at candidate `ci` (see the model in the header comment).
inline double qwen4_dflash_gate_tok(const Qwen4DFlashGate& g, const std::array<uint32_t, 3>& cand, uint32_t ci) noexcept {
    double t = g.cell[cand[0]].tok;
    for (uint32_t i = 1; i <= ci && i < cand.size(); ++i) t += g.cell[cand[i]].p_sat * g.cell[cand[i]].gain;
    return t;
}

// [P18-W3] True while the NEXT `qwen4_dflash_gate_choose` is still calibrating timings (call it BEFORE `choose`): the deepest depth
// has < kQ4DfGateExploreDeep timed samples, some candidate was never timed, plain decode has < 2 timed samples, or a
// probe / deeper-probe window is open (`probe_left` / `up_left` > 0). The engine verifies the full draft on such steps so every
// timing sample (and the t_dec / t_ver comparison built from them) describes the depth it is filed under. `Always` never times
// anything it decides on, `m_max == 0` has no candidate: both are never "exploring".
inline bool qwen4_dflash_gate_exploring(const Qwen4DFlashGate& g, uint32_t m_max, Qwen4DFlashGateMode mode) noexcept {
    std::array<uint32_t, 3> cand{};
    const uint32_t          nc = qwen4_dflash_gate_cands(m_max, mode, &cand);
    if (nc == 0u || mode == Qwen4DFlashGateMode::Always) return false;
    if (g.probe_left > 0u || g.up_left > 0u) return true;
    if (g.cell[cand[nc - 1u]].n_ms < kQ4DfGateExploreDeep) return true;
    for (uint32_t ci = 0; ci + 1u < nc; ++ci) {
        if (g.cell[cand[ci]].n_ms == 0u) return true;
    }
    return g.cell[0].n_ms < 2u;
}

// Draft depth of the next group step of this bucket (0 = plain decode). `p29` (default false = the exact pre-P29 gate): the B == 1 Deep
// tuning of `qwen4_dflash_gate_p29_applies` (ignored outside Deep mode).
inline uint32_t qwen4_dflash_gate_choose(Qwen4DFlashGate& g, uint32_t m_max, Qwen4DFlashGateMode mode, bool p29 = false) noexcept {
    std::array<uint32_t, 3> cand{};
    const uint32_t          nc = qwen4_dflash_gate_cands(m_max, mode, &cand);
    if (nc == 0u) return 0u;
    const uint32_t deep  = cand[nc - 1u];
    const bool     tuned = p29 && mode == Qwen4DFlashGateMode::Deep;  // [P29]
    ++g.step;
    if (mode == Qwen4DFlashGateMode::Always) return deep;  // never gated off: no refresh / probe / exploration state
    if (g.refresh_left > 0u) {
        --g.refresh_left;
        return 0u;
    }
    if (g.probe_left > 0u) {
        --g.probe_left;
        return deep;
    }
    if (g.up_left > 0u && g.up_m >= 1u && g.up_m <= deep) {
        --g.up_left;
        return g.up_m;
    }
    g.up_left = 0u;

    // Exploration: the deepest depth first (its outcomes are the acceptance samples of every shallower depth too),
    // then one timed sample per shallower candidate, then plain decode.
    if (g.cell[deep].n_ms < kQ4DfGateExploreDeep) return deep;
    for (uint32_t ci = nc - 1u; ci-- > 0u;) {
        if (g.cell[cand[ci]].n_ms == 0u) return cand[ci];
    }
    if (g.cell[0].n_ms < 2u) return 0u;

    uint32_t best = deep;
    double   best_tok = 1.0, rate = -1.0;
    for (uint32_t ci = 0; ci < nc; ++ci) {
        const Qwen4DFlashGateCell& c = g.cell[cand[ci]];
        if (c.n_ms == 0u || c.ms <= 0.0) continue;
        const double t = qwen4_dflash_gate_tok(g, cand, ci);
        if (const double r = t / c.ms; r > rate) {
            rate     = r;
            best     = cand[ci];
            best_tok = t;
        }
    }
    if (best > g.prev_best) g.up_cool = 1u;  // a deeper depth won: probe eagerly again
    g.prev_best = best;

    const bool win = best_tok * g.cell[0].ms > kQ4DfGateMargin * g.cell[best].ms;
    g.lose_streak  = win ? 0u : g.lose_streak + 1u;
    // A losing evaluation only gates the drafter off once it is backed by enough samples and a streak of losses.
    const bool gate_off = !win && g.cell[best].n_tok >= kQ4DfGateOffMinTok && g.lose_streak >= qwen4_dflash_gate_off_lose_streak(tuned);
    if (!win && !gate_off) {  // not (yet) convincing: keep drafting at the best depth
        g.off_steps = 0u;
        return best;
    }
    if (win) {
        g.off_steps = 0u;
        g.off_every = kQ4DfGateOffProbeEvery;  // drafting stays on: the back-off starts over
        if (const Qwen4DFlashRefresh rf = qwen4_dflash_gate_refresh(tuned, g); ++g.on_steps >= rf.every) {
            g.on_steps     = 0u;
            g.refresh_left = rf.len;
        }
        // (c) re-time a candidate that has not run for a long time (one step; its timing drifts with context length)
        for (uint32_t ci = 0; ci < nc; ++ci) {
            const uint32_t d = cand[ci];
            if (d != best && g.step - g.cell[d].last_run >= kQ4DfGateStaleEvery) {
                ++g.stale_probes;
                return d;
            }
        }
        // (b) the chosen depth was fully accepted: probe the next deeper candidate (back-off while it keeps losing)
        if (best < deep && g.sat_run >= 1u && g.step - g.last_up >= g.up_cool) {
            uint32_t next = deep;
            for (uint32_t ci = 0; ci < nc; ++ci) {
                if (cand[ci] > best) {
                    next = cand[ci];
                    break;
                }
            }
            g.last_up = g.step;
            g.up_cool = std::min<uint32_t>(g.up_cool * 2u, kQ4DfGateUpCoolMax);
            g.up_m    = next;
            g.up_left = kQ4DfGateUpLen - 1u;
            ++g.up_probes;
            return next;
        }
        return best;
    }
    g.on_steps = 0u;
    if (++g.off_steps >= g.off_every) {
        g.off_steps  = 0u;
        g.probe_left = kQ4DfGateOffProbeLen;
        g.off_every  = std::min<uint32_t>(g.off_every * 2u, kQ4DfGateOffProbeEveryMax);
    }
    return 0u;
}

// ---------------------------------------------------------------------------------------------------------------------
// [P29] Per-slot adaptive cut (MAGNETO_Q4_DF_ADAPT_CUT_P29) and the proposal pipeline (MAGNETO_Q4_DF_PIPE_P29). Pure host, constexpr /
// inline, allocation-free; CPU-tested in `test_p29_spec_policy.inc`. Both only choose HOW the next proposal is shaped / when it is
// launched, never what the target verifies, so T = 0 parity is structural.
//
// MAGNETO_Q4_DF_ADAPT_CUT_P29 (default 1; "0" / "1" / "2", anything else => 1; read once, test override wins). The cut is
// `qwen4_dflash_adaptive_cut_p29(k, ema, mode)` with `ema` = an acceptance RATE in [0, 1] (accepted / proposed of the drafter's own
// portion) and exp_acc = ema * k:
//     0  the legacy cut (`qwen4_dflash_adaptive_cut`, qwen4_mtp.hpp) on the GLOBAL EMA (`qwen4_p29_adapt_ema` picks the EMA),
//     1  the SAME thresholds on the slot's own EMA (`Qwen4P29SlotAcc`, falling back to the global EMA while the slot has no history),
//     2  per-slot EMA with the tuned TP = 2 thresholds: 0 if exp_acc >= 2.6, 0.10 if >= 1.6, else 0.20.
// As in both existing adaptive cuts, k <= 3 never cuts (0), whatever the mode. Mode 2 is NOT the engine's existing
// MAGNETO_Q4_DFLASH_ADAPTIVE_CUT=2 (`qwen4_dflash_adaptive_cut_v2`, 0.25 / 0.40): that one is a different A/B knob. The caller still
// quantizes the result to 0.05 steps (0.10 / 0.15 / 0.20 / 0.30 are already on that grid), so graph keys stay bounded.
// ---------------------------------------------------------------------------------------------------------------------
namespace detail_p29 {
inline std::atomic<int>& adapt_cut_override() noexcept {
    static std::atomic<int> v{-1};
    return v;
}
inline std::atomic<int>& pipe_override() noexcept {
    static std::atomic<int> v{-1};
    return v;
}
}  // namespace detail_p29

inline void qwen4_set_df_adapt_cut_p29_override_for_test(int mode) noexcept {
    detail_p29::adapt_cut_override().store(detail_p29::norm_mode_override(mode), std::memory_order_relaxed);
}
// MAGNETO_Q4_DF_ADAPT_CUT_P29 mode in {0, 1, 2}; default 0 (opt-in after A/B pruning).
inline int qwen4_df_adapt_cut_p29_mode() noexcept {
    const int ov = detail_p29::adapt_cut_override().load(std::memory_order_relaxed);
    if (ov >= 0) return ov;
    static const int v = qwen4_p29_parse_mode(std::getenv("MAGNETO_Q4_DF_ADAPT_CUT_P29"), 0);
    return v;
}

// `mode` 0 / 1 (and anything else but 2): bit-identical to `qwen4_dflash_adaptive_cut(k, slot_ema)`; mode 2: the tuned thresholds.
constexpr float qwen4_dflash_adaptive_cut_p29(uint32_t k, double slot_ema, int mode) noexcept {
    const double exp_acc = slot_ema * static_cast<double>(k);
    if (k <= 3u) return 0.0f;
    if (mode == 2) return exp_acc >= 2.6 ? 0.0f : (exp_acc >= 1.6 ? 0.10f : 0.20f);
    if (exp_acc >= 2.0) return 0.0f;
    return exp_acc >= 1.2 ? 0.15f : 0.30f;
}

// Per-slot EMA of the drafter's acceptance rate (lives in the engine's per-request state; value-initialized per request).
inline constexpr double kQ4P29SlotAccAlpha = 0.2;  // == kQ4GateAlpha (the global EMA's weight, qwen4_mtp.hpp)
struct Qwen4P29SlotAcc {
    double ema = -1.0;  // < 0: no observation yet
    // The EMA the cut should use: this slot's once it has history, else `fallback` (the global EMA).
    constexpr double value(double fallback) const noexcept { return ema >= 0.0 ? ema : fallback; }
    // One verified DFlash2 step of the slot: `proposed` drafter drafts verified, `accepted` of them accepted. No-op for proposed == 0.
    // The first sample moves the EMA from `prior` (the global EMA) instead of replacing it by one noisy rate.
    constexpr void record(uint32_t proposed, uint32_t accepted, double prior) noexcept {
        if (proposed == 0u) return;
        if (accepted > proposed) accepted = proposed;
        if (!(ema >= 0.0)) ema = prior < 0.0 ? 0.0 : (prior > 1.0 ? 1.0 : prior);
        ema += kQ4P29SlotAccAlpha * (double(accepted) / double(proposed) - ema);
        ema = ema < 0.0 ? 0.0 : (ema > 1.0 ? 1.0 : ema);
    }
};
// Which EMA feeds the cut: mode 0 => the global EMA, mode >= 1 => the slot's (global while it has no history).
constexpr double qwen4_p29_adapt_ema(int mode, double global_ema, const Qwen4P29SlotAcc& slot) noexcept {
    return mode <= 0 ? global_ema : slot.value(global_ema);
}

// ---- MAGNETO_Q4_DF_PIPE_P29 (default 0 after P29 BetterBench A/B; "0" / "1" / "2", anything else => 0) ----------------------------------------------------
//   0  legacy: the post-verify DFlash2 ingest runs after `deliver()` (unless the P18 knob MAGNETO_Q4_DF_EARLY_ING_P18 moves it),
//   1  early `df_ingest_step` BEFORE `deliver()` for a step that keeps going (`will_finish` false, like the P18 early ingest),
//   2  mode 1 + an async `propose_enqueue` PREFETCH of the next proposal before `deliver()` for B == 1, greedy, non-finishing,
//      non-hold steps. The next step's `k` (gate) and `cut` (adaptive) are not known yet, so the prefetch is a guess keyed by
//      `Qwen4P29PrefetchTicket`: the next `draft()` reuses it only when slot, anchor, position, k, cut and ignore_eos all match
//      exactly; otherwise the ticket is dropped and the step proposes normally (so a wrong guess costs one wasted launch, never output).
inline void qwen4_set_df_pipe_p29_override_for_test(int mode) noexcept {
    detail_p29::pipe_override().store(detail_p29::norm_mode_override(mode), std::memory_order_relaxed);
}
inline int qwen4_df_pipe_p29_mode() noexcept {
    const int ov = detail_p29::pipe_override().load(std::memory_order_relaxed);
    if (ov >= 0) return ov;
    static const int v = qwen4_p29_parse_mode(std::getenv("MAGNETO_Q4_DF_PIPE_P29"), 0);
    return v;
}

// Early ingest before `deliver()`: `p18_early` = the existing MAGNETO_Q4_DF_EARLY_ING_P18 flag (still honoured in mode 0), `will_finish`
// = the predicate `deliver` applies. A finishing request never ingests early (its slot is released by `deliver`).
constexpr bool qwen4_p29_early_ingest(int mode, bool p18_early, bool will_finish) noexcept {
    return !will_finish && (mode >= 1 || p18_early);
}
// Prefetch the next proposal before `deliver()` (mode 2 only): B == 1 group (`single_seq`), plain greedy request, a step that keeps
// going, the next step will not bypass the GPU proposal through copy_hold (`hold_next` = the slot's P28 hold after this step's record)
// and the drafter can enqueue without a synchronize (`deferrable` = `propose_deferrable_k(k)` of the guessed depth).
constexpr bool qwen4_p29_prefetch_eligible(int mode, bool single_seq, bool greedy, bool will_finish, bool hold_next,
                                           bool deferrable) noexcept {
    return mode >= 2 && single_seq && greedy && !will_finish && !hold_next && deferrable;
}

// The guess a prefetched proposal was enqueued for: exactly the arguments of `Qwen4DFlashDrafter::propose_enqueue(slot, anchor, pos0,
// k, cut, ignore_eos, ..)` (the drafter's own `ProposeTicket` is kept next to it by the engine). Single shot: `take` consumes it.
// NOTE for the engine: a dropped / mismatched ticket still has its proposal queued in the drafter; that proposal must be drained through
// `propose_collect` before the next `propose_enqueue` (the pending queue is bounded and the pinned output slot is per ticket).
struct Qwen4P29PrefetchTicket {
    bool     valid       = false;
    uint32_t slot        = 0;
    int32_t  anchor      = 0;
    uint32_t pos0        = 0;
    uint32_t k           = 0;
    float    cut         = 0.0f;
    bool     ignore_eos  = false;

    constexpr void clear() noexcept { *this = Qwen4P29PrefetchTicket{}; }
    constexpr void arm(uint32_t slot_, int32_t anchor_, uint32_t pos0_, uint32_t k_, float cut_, bool ignore_eos_) noexcept {
        valid      = true;
        slot       = slot_;
        anchor     = anchor_;
        pos0       = pos0_;
        k          = k_;
        cut        = cut_;
        ignore_eos = ignore_eos_;
    }
    // Armed and every field equal (`cut` compared exactly: both sides come from the same quantized computation; NaN never matches).
    constexpr bool ticket_matches(uint32_t slot_, int32_t anchor_, uint32_t pos0_, uint32_t k_, float cut_, bool ignore_eos_) const noexcept {
        return valid && slot == slot_ && anchor == anchor_ && pos0 == pos0_ && k == k_ && cut == cut_ && ignore_eos == ignore_eos_;
    }
    // The next `draft()` asks for the prefetch: true iff it matches; the ticket is consumed either way (a mismatch invalidates it).
    constexpr bool take(uint32_t slot_, int32_t anchor_, uint32_t pos0_, uint32_t k_, float cut_, bool ignore_eos_) noexcept {
        const bool ok = ticket_matches(slot_, anchor_, pos0_, k_, cut_, ignore_eos_);
        clear();
        return ok;
    }
    // The slot finished / failed / was reset: its prefetch is void.
    constexpr void invalidate_slot(uint32_t slot_) noexcept {
        if (valid && slot == slot_) clear();
    }
};

// ---------------------------------------------------------------------------------------------------------------------
// Strict 4-gram prompt lookup (Phase 12 [12-4], `MAGNETO_Q4_DFLASH_PL_BYPASS=1`). Pure host code.
//
// `hist` = the slot's accepted token history [prompt .., generated ..], whose LAST token is the current anchor.
// Scans backwards (most recent occurrence first) for an earlier occurrence of the exact 4-token suffix
// hist[N-4 .. N-1]; candidates are prefiltered with ONE 64-bit compare of the packed trailing bigram and confirmed
// with the packed leading bigram (so a hit is always an exact 4-gram match, never a hash match). On a hit the tokens
// that followed that occurrence are copied to `out` (up to min(max_k, kMaxDraftTokens)) and their count is returned.
//
// Strictness rules:
//   * The most recent occurrence decides. Its continuation is NOT extrapolated: only tokens that really exist in
//     `hist` are proposed (an occurrence ending at index e offers at most N - 1 - e tokens).
//   * Stop boundary: a suffix that contains a stop token never matches (no lookup across a turn / EOS boundary), and
//     the continuation is cut BEFORE the first stop token (a stop token is never drafted, nothing is drafted past it).
//     If that leaves zero tokens the lookup is a miss (0), i.e. the caller falls back to the GPU drafter.
//   * Fewer than 5 tokens of history, `max_k == 0` or `out == nullptr` => miss.
// `match_end` (optional) receives the index e of the last token of the matched occurrence.
// ---------------------------------------------------------------------------------------------------------------------
inline constexpr uint32_t kQ4PlNgram = 4u;

constexpr uint64_t qwen4_pl_bigram_key(int32_t a, int32_t b) noexcept {
    return (uint64_t(uint32_t(a)) << 32) | uint64_t(uint32_t(b));
}

// `window` (> 0) bounds the backwards scan to occurrences ending in the last `window` tokens (O(window) miss cost,
// MAGNETO_Q4_DFLASH_PL_WINDOW); 0 = unlimited.
inline uint32_t qwen4_pl4_lookup(std::span<const int32_t> hist, uint32_t max_k, std::span<const int32_t> stop_ids,
                                 int32_t* out, uint32_t* match_end = nullptr, size_t window = 0u) noexcept {
    const size_t N = hist.size();
    if (out == nullptr || max_k == 0u || N < size_t(kQ4PlNgram) + 1u) return 0u;
    const int32_t* const h = hist.data();
    const auto is_stop = [&](int32_t t) noexcept {
        for (const int32_t s : stop_ids) {
            if (s == t) return true;
        }
        return false;
    };
    for (size_t i = N - kQ4PlNgram; i < N; ++i) {
        if (is_stop(h[i])) return 0u;
    }
    const uint64_t key_hi = qwen4_pl_bigram_key(h[N - 4u], h[N - 3u]);
    const uint64_t key_lo = qwen4_pl_bigram_key(h[N - 2u], h[N - 1u]);
    // e = index of the LAST token of an earlier occurrence: e in [e_min, N - 2], most recent first.
    const size_t e_min = (window != 0u && N > window + 4u) ? N - 1u - window : 3u;
    for (size_t e = N - 2u; e >= e_min; --e) {
        if (qwen4_pl_bigram_key(h[e - 1u], h[e]) != key_lo) continue;       // 64-bit bigram prefilter
        if (qwen4_pl_bigram_key(h[e - 3u], h[e - 2u]) != key_hi) continue;  // exact 4-gram confirmation
        const size_t   avail = N - 1u - e;  // >= 1 real continuation tokens
        const uint32_t n     = uint32_t(std::min<size_t>({size_t(max_k), size_t(kMaxDraftTokens), avail}));
        uint32_t       w     = 0u;
        for (; w < n; ++w) {
            const int32_t t = h[e + 1u + w];
            if (is_stop(t)) break;
            out[w] = t;
        }
        if (match_end != nullptr) *match_end = uint32_t(e);
        return w;  // the most recent occurrence decides (0 => miss)
    }
    return 0u;
}

// ---------------------------------------------------------------------------------------------------------------------
// [P15-W3] Adaptive prompt-lookup bypass (`MAGNETO_Q4_DFLASH_PL_BYPASS`, default 0 = off; 1|2 opt in). Pure host code; the engine calls
// exactly these helpers, so the CPU tests (`test_p15_w3_cpu.inc`) pin the production logic.
//
//   0 = off, 1 = legacy strict 4-gram lookup (`qwen4_pl4_lookup`, draft <= the gate's k, no hysteresis),
//   2 = adaptive (default):
//     * Trigger: the LAST kQ4PlMinMatch (6) accepted tokens occur earlier in the slot's history, ending inside the
//       `MAGNETO_Q4_DFLASH_PL_WINDOW` window. The MOST RECENT such occurrence decides (a unique occurrence is trivially
//       the most recent one); nothing is extrapolated past the real history.
//     * Length: `match_len` = length of the common suffix of the history and the history ending at that occurrence
//       (>= 6, extended backwards up to kQ4PlMaxMatchLen, never across a stop token). The draft is
//       min(max_k, match_len, available continuation, kMaxDraftTokens) tokens, cut BEFORE the first stop token. The
//       engine passes max_k = min(spec_k_, remaining budget), i.e. "up to min(spec_k_, match_len)".
//     * Hysteresis (per slot, `Qwen4PlHyst`): a bypassed step whose verify accepted fewer than kQ4PlMinAccept (2) of the
//       lookup's tokens arms a cooldown of kQ4PlCooldownSteps (4) draft opportunities during which the lookup is not
//       tried (the GPU drafter runs instead); the opportunity after that tries the lookup again.
//   `qwen4_pl_bypass_parse_mode`: anything else (unknown) => 2; the ENV default (unset / empty) is 0 via
//   `qwen4_pl_bypass_env_mode`.
// T = 0 parity: every lookup token is verified by the target exactly like a GPU draft (accept while target argmax ==
// draft, emit target tokens only), so the greedy output never depends on the mode.
// ---------------------------------------------------------------------------------------------------------------------
enum class Qwen4PlBypassMode : uint8_t { Off = 0, Legacy4 = 1, Adaptive6 = 2 };

inline constexpr uint32_t kQ4PlMinMatch      = 6u;   // trigger: last 6 accepted tokens
inline constexpr uint32_t kQ4PlMaxMatchLen   = 64u;  // backwards extension bound of `match_len` (O(1) per hit)
inline constexpr uint32_t kQ4PlMinAccept     = 2u;   // a bypass accepting fewer lookup tokens arms the cooldown
inline constexpr uint32_t kQ4PlCooldownSteps = 4u;   // draft opportunities skipped after a bad bypass

constexpr Qwen4PlBypassMode qwen4_pl_bypass_parse_mode(const char* s) noexcept {
    if (s != nullptr && s[0] != '\0' && s[1] == '\0') {
        if (s[0] == '0') return Qwen4PlBypassMode::Off;
        if (s[0] == '1') return Qwen4PlBypassMode::Legacy4;
    }
    return Qwen4PlBypassMode::Adaptive6;
}

// Env default: unset / empty -> Off; otherwise `qwen4_pl_bypass_parse_mode`.
constexpr Qwen4PlBypassMode qwen4_pl_bypass_env_mode(const char* s) noexcept {
    return (s == nullptr || s[0] == '\0') ? Qwen4PlBypassMode::Off : qwen4_pl_bypass_parse_mode(s);
}

constexpr const char* qwen4_pl_bypass_mode_name(Qwen4PlBypassMode m) noexcept {
    return m == Qwen4PlBypassMode::Off ? "off" : (m == Qwen4PlBypassMode::Legacy4 ? "legacy4" : "adaptive6");
}

struct Qwen4PlMatch {
    uint32_t n         = 0;  // draft tokens written to `out` (0 = miss: the caller runs the GPU drafter)
    uint32_t match_end = 0;  // index e of the last token of the matched occurrence (valid when match_len > 0)
    uint32_t match_len = 0;  // common-suffix length (>= kQ4PlMinMatch on a match, <= kQ4PlMaxMatchLen); 0 = no match
};

// `hist` = the slot's accepted history [prompt .., generated ..] whose LAST token is the current anchor. `window` (> 0)
// bounds the scan to occurrences ending in the last `window` tokens (0 = unlimited). Fewer than kQ4PlMinMatch + 1
// tokens, `max_k == 0` or `out == nullptr` => miss. A suffix that contains a stop token never matches.
inline Qwen4PlMatch qwen4_pl6_lookup(std::span<const int32_t> hist, uint32_t max_k, std::span<const int32_t> stop_ids,
                                     int32_t* out, size_t window = 0u) noexcept {
    Qwen4PlMatch   r{};
    constexpr size_t G = kQ4PlMinMatch;
    const size_t   N   = hist.size();
    if (out == nullptr || max_k == 0u || N < G + 1u) return r;
    const int32_t* const h = hist.data();
    const auto is_stop = [&](int32_t t) noexcept {
        for (const int32_t s : stop_ids) {
            if (s == t) return true;
        }
        return false;
    };
    for (size_t i = N - G; i < N; ++i) {
        if (is_stop(h[i])) return r;
    }
    const uint64_t key_lo = qwen4_pl_bigram_key(h[N - 2u], h[N - 1u]);
    // e = index of the LAST token of an earlier occurrence, e in [e_min, N - 2] (e >= G - 1 so the 6-gram fits).
    // N >= G + 1 => N - 2 >= G - 1, and window >= 1 => N - 1 - window <= N - 2: the loop below never underflows.
    size_t e_min = G - 1u;
    if (window != 0u && N > window + G) e_min = std::max<size_t>(e_min, N - 1u - window);
    for (size_t e = N - 2u;; --e) {
        if (qwen4_pl_bigram_key(h[e - 1u], h[e]) == key_lo) {  // 64-bit trailing-bigram prefilter
            bool eq = true;
            for (size_t j = 2u; j < G && eq; ++j) eq = (h[e - j] == h[N - 1u - j]);
            if (eq) {
                // Backwards extension: h[e - L] == h[N - 1 - L] (e - L >= 0; N - 1 - L > e - L), never across a stop.
                size_t L = G;
                while (L < kQ4PlMaxMatchLen && L <= e && h[e - L] == h[N - 1u - L] && !is_stop(h[e - L])) ++L;
                const size_t   avail = N - 1u - e;  // >= 1 real continuation tokens
                const uint32_t n     = uint32_t(std::min<size_t>({size_t(max_k), size_t(kMaxDraftTokens), avail, L}));
                uint32_t       w     = 0u;
                for (; w < n; ++w) {
                    const int32_t t = h[e + 1u + w];
                    if (is_stop(t)) break;
                    out[w] = t;
                }
                r.n         = w;
                r.match_end = uint32_t(e);
                r.match_len = uint32_t(L);
                return r;  // the most recent occurrence decides (n == 0 => miss)
            }
        }
        if (e == e_min) break;
    }
    return r;
}

// Per-slot hysteresis of the adaptive bypass (lives in the engine's per-request state; value-initialized per request).
struct Qwen4PlHyst {
    uint32_t cool = 0;  // draft opportunities still to skip before the lookup is tried again
};

// Called EXACTLY ONCE per draft opportunity of the slot (a step that would run a GPU proposal, k > 0). true => try the
// lookup this step; false => cooling down (consumes one of the kQ4PlCooldownSteps skipped opportunities).
constexpr bool qwen4_pl_hyst_try(Qwen4PlHyst& h) noexcept {
    if (h.cool > 0u) {
        --h.cool;
        return false;
    }
    return true;
}

// Verify outcome of a bypassed step: `accepted` = leading lookup tokens accepted by the target.
constexpr void qwen4_pl_hyst_record(Qwen4PlHyst& h, uint32_t accepted) noexcept {
    if (accepted < kQ4PlMinAccept) h.cool = kQ4PlCooldownSteps;
}

// How many of the lookup's own `pl_n` tokens the target accepts, derived from a verify whose draft may differ from the
// lookup's (hybrid suffix merge, verify-budget truncation): `pl_ok` = common prefix of the lookup draft and the verified
// draft, `a` = verified-draft tokens accepted (greedy: target argmax == draft token).
//   a <  pl_ok            -> rejected inside the shared prefix: exactly a.
//   a >  pl_ok            -> the target accepted the verified draft's token at pl_ok, which differs from the lookup's
//                            (or the lookup ended there): exactly pl_ok.
//   a == pl_ok >= pl_n    -> every lookup token was verified and accepted: exactly pl_n.
//   a == pl_ok <  pl_n    -> the lookup's token at pl_ok was never verified: unknown (returns false, `*acc` untouched).
// The engine arms the cooldown only from a KNOWN outcome, so a lookup is never punished for tokens nobody verified.
constexpr bool qwen4_pl_lookup_outcome(uint32_t pl_n, uint32_t pl_ok, uint32_t a, uint32_t* acc) noexcept {
    if (a < pl_ok) {
        *acc = a;
        return true;
    }
    if (a > pl_ok) {
        *acc = pl_ok;
        return true;
    }
    if (pl_ok >= pl_n) {
        *acc = pl_n;
        return true;
    }
    return false;
}

// ---------------------------------------------------------------------------------------------------------------------
// `magneto-bench --prompt-style` (Phase 12 [12-4]). Lives here (pure, header-only) so the CPU unit tests check the
// exact parsing / prompt text the bench uses. `lru` / `rpw` are FIXED single-turn prompts (the text below, framed by
// the tokenizer's chat template; `--sizes` is then only a label): `lru` is repetitive code (prompt-lookup friendly),
// `rpw` is short free-form reasoning (prompt-lookup hostile).
// ---------------------------------------------------------------------------------------------------------------------
enum class Qwen4BenchPromptStyle : uint8_t { Realistic, Synthetic, Code, Edit, Lru, Rpw, Invalid };

inline constexpr std::string_view kQ4BenchPromptLru =
    "Write a Python implementation of an LRU cache using OrderedDict with get, put, and delete methods. "
    "Output only code.";
inline constexpr std::string_view kQ4BenchPromptRpw =
    "A ball is dropped from a height of 10 meters. Ignoring air resistance, how long does it take to hit the ground "
    "and what is its velocity on impact?";

// Exact, case-sensitive match of the CLI value; anything else is `Invalid`.
constexpr Qwen4BenchPromptStyle qwen4_bench_parse_prompt_style(std::string_view s) noexcept {
    if (s == "realistic") return Qwen4BenchPromptStyle::Realistic;
    if (s == "synthetic") return Qwen4BenchPromptStyle::Synthetic;
    if (s == "code") return Qwen4BenchPromptStyle::Code;
    if (s == "edit") return Qwen4BenchPromptStyle::Edit;
    if (s == "lru") return Qwen4BenchPromptStyle::Lru;
    if (s == "rpw") return Qwen4BenchPromptStyle::Rpw;
    return Qwen4BenchPromptStyle::Invalid;
}

// User-turn text of a fixed-prompt style; empty for every other style.
constexpr std::string_view qwen4_bench_fixed_prompt(Qwen4BenchPromptStyle st) noexcept {
    switch (st) {
        case Qwen4BenchPromptStyle::Lru: return kQ4BenchPromptLru;
        case Qwen4BenchPromptStyle::Rpw: return kQ4BenchPromptRpw;
        default: return {};
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// [P17-W2] Batched DFlash2 (c = 2..8) eligibility + A/B knobs. Pure host helpers (CPU-tested, no HIP).
//
//   MAGNETO_Q4_BATCH_DFLASH_P17 (default 1; "0" = the pre-P17 cap `kQ4DfBatchMaxBLegacy` and `MAGNETO_BATCH_DFLASH_MAX_B`
//     ignored) gates the whole feature. MAGNETO_BATCH_DFLASH_MAX_B (also set by `magneto-bench --batch-dflash-max-b`)
//     overrides the default cap `kQ4DfBatchMaxBDefault` (= 8): an unset / empty / non-numeric / 0 value keeps the default,
//     other values are clamped to [1, kQ4DfBatchMaxBCap = 15].
//   The cap only decides how many concurrent requests may speculate (admission + step gate). Verify groups stay
//   <= kDFlashGroupMax (4) sequences, so every verify forward has num_seqs <= 4 and `qwen4_dense_rows_exact` keeps the
//   SIMT rows_exact projections for it, exactly like the plain R = 1 decode of the same batch (T = 0 parity).
//   MAGNETO_Q4_DFLASH_W2_OPT (default 1; "0" = exact pre-W2 host path) gates the verify -> ingest -> draft host trims.
// ---------------------------------------------------------------------------------------------------------------------
inline constexpr uint32_t kQ4DfBatchMaxBLegacy  = 2u;   // pre-P17 DFlash2 speculation cap (c = 1..2)
inline constexpr uint32_t kQ4DfBatchMaxBDefault = 4u;   // P17 default cap (c = 1..4; c >= 5 stays on faster spec=off)
inline constexpr uint32_t kQ4DfBatchMaxBCap     = kQ4GraphMaxRows - 1u;  // 15: largest c whose plain decode is rows_exact

// Default-ON boolean env flag: unset / empty => true; a value starting with '0' => false; anything else => true.
constexpr bool qwen4_env_flag_default_on(const char* s) noexcept {
    return s == nullptr || s[0] == '\0' || s[0] != '0';
}
constexpr bool qwen4_env_flag_default_off(const char* s) noexcept {
    return s != nullptr && s[0] == '1';
}

// [P18-W3] Default-OFF (after P18 A/B pruning; "1" opts in), each read ONCE per process (HipGraph invariance):
//   MAGNETO_Q4_DF_TP2_DEFER_P18  TP = 2 (P2P head) proposals may use the enqueue / collect two-phase path (`propose_deferrable`).
//   MAGNETO_Q4_DF_B1_DEFER_P18   a single-sequence group also defers (enqueue, overlap host prep, ONE collect).
//   MAGNETO_Q4_DF_P2P_RELAX_P18  `k_dflash_p2p_wait_flag` polls RELAXED and acquires once after the loop.
inline bool qwen4_df_tp2_defer_p18() noexcept {
    static const bool v = qwen4_env_flag_default_off(std::getenv("MAGNETO_Q4_DF_TP2_DEFER_P18"));
    return v;
}
inline bool qwen4_df_b1_defer_p18() noexcept {
    static const bool v = qwen4_env_flag_default_off(std::getenv("MAGNETO_Q4_DF_B1_DEFER_P18"));
    return v;
}
inline uint32_t qwen4_df_p2p_relax_p18() noexcept {
    static const uint32_t v = qwen4_env_flag_default_off(std::getenv("MAGNETO_Q4_DF_P2P_RELAX_P18")) ? 1u : 0u;
    return v;
}

// [P17-W3] FITQ-target DFlash2 head: FITQ HeadScreen top-16 instead of full-vocab logits every draft step.
// `legacy_hs` = MAGNETO_Q4_DFLASH_HS: when set and non-empty it wins ("1" => on, anything else => off, as before P17).
// Otherwise `p17_1x_hs` = MAGNETO_Q4_DFLASH_HS_1X_P17 decides, default ON ("0" => off). The drafter's candidates only
// steer speculation (target verifies exactly), so screened top-16 can change acceptance, never T = 0 output.
constexpr bool qwen4_dflash_fitq_hs_enabled(const char* legacy_hs, const char* p17_1x_hs) noexcept {
    if (legacy_hs != nullptr && legacy_hs[0] != '\0') return legacy_hs[0] == '1';
    return qwen4_env_flag_default_on(p17_1x_hs);
}

// [P17-W3] FITQ dense-linear row concatenation (q|k|v, k|v) for the DFlash2 drafter. Pure metadata (no HIP).
//
// LAYOUT PROOF (core/kernels/fitq_wmma.hip, moe_fitq.hip `k_fitq_dense_a8_simt`, weights_fitq.cpp, fitq.hpp):
//   * Plain8 payload : u8 row-major [N, K] (`p8 + row * K`)  => stacking along N is a byte append.
//   * Packed payload : u32 streams, 16-row N-tile outermost (`streams + (row >> 4) * (K / 16) * kW`) => byte append when
//                      rows % 16 == 0, and both parts must have the same bytes per 16-row tile (same code / K).
//   * s_row          : fp16 [rows] (2 B / row), indexed by global output row => append.
//   * out_signs      : u32 bit-packed, ceil(rows / 32) words, indexed by the GLOBAL output column, read only when
//                      rot_out > 1 => append is exact when a.rows % 32 == 0 (we require % 128, the max rot_out block).
//   * sign_in        : INPUT-side signs shared by pointer (`sign_ptr`, deduplicated by record name at load): equal
//                      pointer <=> identical R_in, so one rotate_quant_a8 serves the fused matrix.
//   * Every output column accumulates independently in int32 over K, so a fused [N_a + N_b, K] launch is bit-identical
//     to two launches (the Split-K variants are exact int32 as well).
struct FitqLinConcatMeta {
    bool enabled = false;      // MAGNETO_Q4_DFLASH_FITQ_FUSE_P17 and caller-level preconditions
    bool has_bf16 = false;     // BF16 (safetensors) linear: never concatenated here
    FitqStorageKind kind = FitqStorageKind::Packed;
    FitqCodeType code = FitqCodeType::T6;
    float unit = 1.0f;
    uint32_t rows = 0, cols = 0, rot_in = 1, rot_out = 1;
    const void* sign_ptr = nullptr;  // effective sign_in pointer (nullptr when rot_in <= 1)
    bool has_payload = false, has_s_row = false, has_out_signs = false;
    uint64_t payload_bytes = 0;
};

inline bool qwen4_fitq_can_concat_lin(const FitqLinConcatMeta& a, const FitqLinConcatMeta& b) noexcept {
    if (!a.enabled || !b.enabled || a.has_bf16 || b.has_bf16) return false;
    const auto kind_ok = [](FitqStorageKind k) noexcept { return k == FitqStorageKind::Plain8 || k == FitqStorageKind::Packed; };
    if (!kind_ok(a.kind) || !kind_ok(b.kind) || a.kind != b.kind || a.code != b.code) return false;
    if (a.unit != b.unit || a.cols != b.cols || a.rot_in != b.rot_in || a.rot_out != b.rot_out) return false;
    if (a.sign_ptr != b.sign_ptr) return false;
    const auto pow2 = [](uint32_t v, uint32_t hi) noexcept { return v >= 1u && v <= hi && (v & (v - 1u)) == 0u; };
    if (a.cols == 0u || (a.cols % 16u) != 0u || !pow2(a.rot_in, 4096u) || !pow2(a.rot_out, 128u)) return false;
    if ((a.cols % a.rot_in) != 0u) return false;
    if (a.rot_in > 1u && a.sign_ptr == nullptr) return false;
    if (a.rows == 0u || b.rows == 0u || (a.rows % 128u) != 0u || (b.rows % 128u) != 0u) return false;
    if (uint64_t(a.rows) + b.rows > 0xFFFFFFFFull) return false;
    if (!a.has_payload || !b.has_payload || !a.has_s_row || !b.has_s_row) return false;
    if (a.has_out_signs != b.has_out_signs) return false;
    if (a.rot_out > 1u && !a.has_out_signs) return false;
    if (a.kind == FitqStorageKind::Plain8) {
        return a.payload_bytes == uint64_t(a.rows) * a.cols && b.payload_bytes == uint64_t(b.rows) * b.cols;
    }
    // Packed: identical bytes per 16-row tile (rows % 16 == 0 already guaranteed by % 128).
    const uint64_t ta = a.rows / 16u, tb = b.rows / 16u;
    if (a.payload_bytes == 0u || b.payload_bytes == 0u || (a.payload_bytes % ta) != 0u || (b.payload_bytes % tb) != 0u) return false;
    return a.payload_bytes / ta == b.payload_bytes / tb;
}

// Parses MAGNETO_BATCH_DFLASH_MAX_B: strictly decimal digits only. Returns 0 for unset / empty / invalid / zero /
// overflow (= "no explicit override"), otherwise the value clamped to [1, kQ4DfBatchMaxBCap].
constexpr uint32_t qwen4_dflash_parse_batch_max_b(const char* s) noexcept {
    if (s == nullptr || s[0] == '\0') return 0u;
    uint64_t v = 0;
    for (const char* p = s; *p != '\0'; ++p) {
        if (*p < '0' || *p > '9') return 0u;
        v = v * 10u + uint64_t(*p - '0');
        if (v > 1000000u) v = 1000000u;  // saturate: only the clamp below matters
    }
    if (v == 0u) return 0u;
    // Cap at kQ4GraphMaxRows - 1 = 15: a plain (spec=off) decode of c <= 15 sequences has < 16 rows and is rows_exact, but
    // c = 16 is one 16-row batch on the WMMA / hipBLASLt path while a speculating c = 16 would run exact groups of <= 4,
    // so speculation at c = 16 would break `spec=off == spec=dflash` bit-parity.
    return v > kQ4DfBatchMaxBCap ? kQ4DfBatchMaxBCap : uint32_t(v);
}

// Max concurrent requests that may speculate with DFlash2 (`spec_max_batch`). `p17_env` = MAGNETO_Q4_BATCH_DFLASH_P17,
// `max_b_env` = MAGNETO_BATCH_DFLASH_MAX_B.
constexpr uint32_t qwen4_dflash_resolve_spec_max_batch(const char* p17_env, const char* max_b_env) noexcept {
    if (!qwen4_env_flag_default_on(p17_env)) return kQ4DfBatchMaxBLegacy;
    const uint32_t ov = qwen4_dflash_parse_batch_max_b(max_b_env);
    return ov != 0u ? ov : kQ4DfBatchMaxBDefault;
}

// Per-step batched-DFlash2 bookkeeping, pure (the engine's per-sequence accept / rollback arithmetic).
// A verify row window of `1 + m` rows starts at position `L` (= committed seq_len). `a` drafts are accepted
// (0 <= a <= m); the target commits `a + 1` rows [anchor, d_0 .. d_{a-1}] (the bonus token is the next anchor, not
// processed yet), so the committed length becomes `L + a + 1` and the drafter must ingest exactly `a + 1` rows at
// pos0 = L (its KV then covers [0, L + a + 1)). Rows past that are rolled back (`kv_len` clamp / verify rollback).
struct Qwen4DFlashSlotAdvance {
    uint32_t ingest_pos0 = 0;   // first drafter KV position to (re)write
    uint32_t ingest_rows = 0;   // rows to ingest = accepted + 1
    uint32_t new_len     = 0;   // committed target length == drafter kv_len after the ingest
};
constexpr Qwen4DFlashSlotAdvance qwen4_dflash_slot_advance(uint32_t L, uint32_t m, uint32_t accepted) noexcept {
    const uint32_t a = accepted < m ? accepted : m;
    return Qwen4DFlashSlotAdvance{L, a + 1u, L + a + 1u};
}

// ---------------------------------------------------------------------------------------------------------------------
// [P18-W3] Per-slot acceptance-aware verify-depth trim (`MAGNETO_Q4_DF_TRIM_P18`, default ON, "0" = off). Pure host, CPU-tested.
//
// The DFlash2 block is always drafted in full (one drafter graph per (slot, splits, pack_k, cut) key, untouched here). After the
// proposal the engine may VERIFY only a prefix of it: rows past the first rejection are dead weight that still streams every
// routed MoE expert they touch. A slot whose recent acceptance is low (chat / prose: ~1-2 accepted per step) therefore verifies
// 3-5 rows instead of 8, while json / math / code slots (acceptance 4-7) keep the full depth.
//
// Parity: the engine accepts a draft row only when it equals the target's own argmax and emits target tokens only, so the emitted
// stream is independent of how many drafts are verified (it can only change speed). The trimmed verify never has MORE rows than
// the untrimmed one (the rows_exact SIMT regime is unchanged) and its depth is one of {2, 3, 5, 7} or the untrimmed depth, all
// of which the untrimmed path can already produce (hit-rate: the verify graph keys stay a subset of {T = 1 + m, m <= spec_k}).
//
// Policy: per-slot EMA of accepted drafts (`ema < 0` = no history => full depth). Depth = smallest bucket >= ceil(ema) + headroom,
// capped at the proposed depth. A step whose whole trimmed draft was accepted is CENSORED (a deeper draft could only have gained),
// so the EMA is lifted to at least the verified depth: the next depth is then the next bucket up, and a long run walks back to
// full depth (2 -> 3 -> 5 -> 7 -> m) in <= 4 steps. Reset with the request (`Seq{}`), so a json request never inherits a chat request's state.
// ---------------------------------------------------------------------------------------------------------------------
inline constexpr uint32_t kQ4DfTrimBuckets[4]  = {2u, 3u, 5u, 7u};
inline constexpr float    kQ4DfTrimAlpha       = 0.30f;  // EMA weight of a fresh acceptance sample
inline constexpr uint32_t kQ4DfTrimDefHeadroom = 1u;
inline constexpr uint32_t kQ4DfTrimMaxHeadroom = 4u;

struct Qwen4DfTrim {
    float ema = -1.0f;  // EMA of accepted drafts per speculative step; < 0 = no observation yet (full depth)
};

// MAGNETO_Q4_DF_TRIM_HEADROOM_P18: rows kept above the expected acceptance. Unset / empty / non-digit => default (1); clamped to [0, 4].
constexpr uint32_t qwen4_dflash_trim_parse_headroom(const char* s) noexcept {
    if (s == nullptr || s[0] == '\0') return kQ4DfTrimDefHeadroom;
    uint32_t v = 0;
    for (const char* p = s; *p != '\0'; ++p) {
        if (*p < '0' || *p > '9') return kQ4DfTrimDefHeadroom;
        v = v * 10u + uint32_t(*p - '0');
        if (v > 1000u) v = 1000u;
    }
    return v > kQ4DfTrimMaxHeadroom ? kQ4DfTrimMaxHeadroom : v;
}

// Verify depth for a freshly proposed draft of `m` rows. Result in [min(m, 1), m]; never above `m`.
constexpr uint32_t qwen4_dflash_trim_depth(const Qwen4DfTrim& t, uint32_t m, uint32_t headroom) noexcept {
    if (m <= kQ4DfTrimBuckets[0] || !(t.ema >= 0.0f)) return m;  // nothing to trim / no history: full depth
    // ceil(ema) without <cmath> (constexpr): ema is in [0, kQ4DfGateMaxM].
    uint32_t c = uint32_t(t.ema);
    if (float(c) < t.ema) ++c;
    const uint32_t want = c + headroom;
    for (const uint32_t b : kQ4DfTrimBuckets) {
        if (b >= want) return b < m ? b : m;
    }
    return m;  // expected acceptance beyond the largest bucket: keep everything
}

// Feeds back one verified step: `proposed` drafts were verified (trimmed depth), `accepted` of them matched (<= proposed).
constexpr void qwen4_dflash_trim_record(Qwen4DfTrim& t, uint32_t proposed, uint32_t accepted) noexcept {
    if (proposed == 0u) return;  // no speculative evidence (gated off / empty proposal)
    const uint32_t a = accepted < proposed ? accepted : proposed;
    t.ema = t.ema < 0.0f ? float(a) : t.ema + kQ4DfTrimAlpha * (float(a) - t.ema);
    if (a >= proposed && t.ema < float(proposed)) t.ema = float(proposed);  // censored: at least the verified depth
}

// ---------------------------------------------------------------------------------------------------------------------
// [P19-W3] 2-round chained DFlash2 (`MAGNETO_Q4_DF_CHAIN2_P19`, default ON, "0" disables; read ONCE per process).
//
// A `block_size = B` drafter drafts at most B - 1 tokens per block, while the verify window (and one RDNA 4 WMMA tile) holds
// 16 rows. With the knob ON, a GREEDY proposal on the TP == 1 full-proposal path (output_multiplier == 1) may ask for
// k in (B - 1, min(2 (B - 1), kQ4MaxSpecRows, kMaxDraftTokens)] drafts; it then runs TWO blocks back to back inside ONE
// device launch chain (one HipGraph per key, zero host round-trip between the rounds):
//   Round 1 : block [anchor, mask x (B - 1)] at anchor_pos (d_step_), k1 = B - 1 rows -> selector -> d_out_pack_
//             (bitwise the plain k = B - 1 proposal: same kernels, same arguments, same buffers).
//   prep    : `k_dflash_chain2_prep_p19` (ONE wave) reads Round 1's [nk1 | ids] ON DEVICE: run_r2 = nk1 == k1, every id in
//             [0, V), and (unless ignore_eos) no id is an EOS / stop token (eos_token_, kTokImEnd, kTokEndOfText). It writes
//             Round 2's OWN step block `d_step_r2_` (never d_step_, so the Round-1 block a captured graph reads is never
//             clobbered): anchor_pos2 = anchor_pos + k1, anchor2 = run_r2 ? ids1[k1 - 1] : mask_token_id (always in-vocab),
//             block ids [anchor2, mask x (B - 1)], valid_pos_lo / sampling fields copied from Round 1, plus the run_r2 flag.
//   Round 2 : block [anchor2, mask x (B - 1)] at anchor_pos2, k2 = k - k1 rows -> selector -> d_out_r2_. It ALWAYS runs
//             (fixed graph topology: its kernels are core / graph launches without a skip flag); when !run_r2 it computes
//             on the in-vocab mask anchor and its output is discarded.
//   merge   : `k_dflash_chain2_merge_p19` (ONE wave): !run_r2 => writes nothing (d_out_pack_ == Round 1 alone, bit for bit);
//             run_r2 => d_out_pack_ = [k1 + min(nk2, k2) | ids1[0..k1), ids2[0..min(nk2, k2))] (probs likewise).
// Position bookkeeping (d_i = draft i, predicted by Round-1 row i + 1 at position anchor_pos + 1 + i):
//   d_{k1 - 1} sits at anchor_pos + k1 = anchor_pos2, so it is Round 2's anchor row. Round 2 rewrites ring rows
//   [anchor_pos2, anchor_pos2 + B) layer by layer BEFORE that layer's attention: its row 0 replaces Round 1's last (mask) row
//   at anchor_pos2, and it attends causally to [win_lo2, anchor_pos2 + B) = ingested context + Round 1's block rows
//   [anchor_pos, anchor_pos2) + itself. Highest position written: anchor_pos + 2 B - 2; read span <= window - 1 + B <= 2063 <
//   kKvRingCap = 2112 slots, so no aliasing; the 2 B - 1 <= 64 speculative rows never alias a position a later window reads.
//   NOTE: Round 2 attends to Round 1's BLOCK K/V at [anchor_pos, anchor_pos2), not to ingested target-tap K/V of the drafted
//   tokens (that would need the target forward), so Round 2 is NOT a fresh proposal at anchor_pos2; its acceptance is an
//   empirical quantity. T = 0 parity never depends on it (the target verifies every draft and emits only target tokens).
//   The selector's cumulative confidence cut restarts at 1.0 for Round 2 (core selector state is per launch).
// Rollback: `kv_len` is clamped to anchor_pos on return exactly as before (every row the chain wrote is >= anchor_pos and is
// rewritten by the next hole-free ingest before any window reads it).
// Not chained (k clamped to B - 1, the pre-P19 path / graph key): knob off, T > 0, TP == 2, output_multiplier != 1.
// TP == 2 stays single-round DELIBERATELY: `p2p_replay_recover` feeds exactly one epoch per paired replay, so a two-round
// paired graph whose rank-1 half failed to launch would leave rank 0 spinning on the second exchange.
// ---------------------------------------------------------------------------------------------------------------------
inline constexpr int32_t kQ4DfChain2StopSlots = 3;  // eos_token_, kTokImEnd, kTokEndOfText

// Max drafts per proposal for a `block_size` drafter: B - 1 single-round, 2 (B - 1) chained; capped at kQ4MaxSpecRows (15)
// and kMaxDraftTokens (16). block_size < 2 => 0.
constexpr uint32_t qwen4_dflash_effective_max_k(uint32_t block_size, bool chain2) noexcept {
    if (block_size < 2u) return 0u;
    const uint32_t one = block_size - 1u;
    uint32_t       m   = chain2 ? 2u * one : one;
    if (m > kQ4MaxSpecRows) m = kQ4MaxSpecRows;
    if (m > kMaxDraftTokens) m = kMaxDraftTokens;
    return m;
}

namespace detail_p19 {
inline std::atomic<int>& chain2_override() noexcept {
    static std::atomic<int> v{-1};
    return v;
}
}  // namespace detail_p19
// Test override (host only; -1 = env / default, 0 = off, else on). Takes effect for drafters created AFTERWARDS.
inline void qwen4_dflash_set_chain2_p19_override_for_test(int mode) noexcept {
    detail_p19::chain2_override().store(mode < 0 ? -1 : (mode != 0 ? 1 : 0), std::memory_order_relaxed);
}
inline bool qwen4_df_chain2_p19() noexcept {
    const int ov = detail_p19::chain2_override().load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool v = qwen4_env_flag_default_off(std::getenv("MAGNETO_Q4_DF_CHAIN2_P19"));
    return v;
}
// Engine-facing spellings: `spec_k_ = min(req, effective_max_k(df_cfg.block_size))` (only worth it at TP == 1: a TP == 2 / T > 0
// proposal is clamped to block_size - 1 by the drafter, so a larger spec_k_ there would only cost verify rows).
inline bool     chain2_enabled_p19() noexcept { return qwen4_df_chain2_p19(); }
inline uint32_t effective_max_k(uint32_t block_size) noexcept {
    return qwen4_dflash_effective_max_k(block_size, chain2_enabled_p19());
}

// Pure host reference of `k_dflash_chain2_prep_p19` (the GPU tests byte-compare the kernel against it).
struct Qwen4DfChain2Prep {
    bool     run_r2      = false;
    int32_t  anchor2     = 0;
    uint32_t anchor_pos2 = 0;
};
constexpr Qwen4DfChain2Prep qwen4_dflash_chain2_prep_ref(uint32_t nk1_raw, const int32_t* ids1, uint32_t block_size,
                                                         uint32_t anchor_pos, int32_t mask_id, uint32_t vocab,
                                                         bool ignore_eos, const int32_t* stops, uint32_t n_stops) noexcept {
    Qwen4DfChain2Prep p{};
    const uint32_t    k1 = block_size >= 2u ? block_size - 1u : 0u;
    p.anchor_pos2        = anchor_pos + k1;
    p.anchor2            = mask_id;
    bool ok              = k1 != 0u && ids1 != nullptr && nk1_raw == k1;
    for (uint32_t i = 0u; ok && i < k1; ++i) {
        const int32_t t = ids1[i];
        if (t < 0 || uint32_t(t) >= vocab) ok = false;
        for (uint32_t s = 0u; ok && !ignore_eos && stops != nullptr && s < n_stops; ++s) {
            if (t == stops[s]) ok = false;
        }
    }
    p.run_r2 = ok;
    if (ok) p.anchor2 = ids1[k1 - 1u];
    return p;
}

// Pure host reference of `k_dflash_chain2_merge_p19` applied to the packed outputs: `nk_io` / `ids_io` hold Round 1's
// [nk1 | ids] and are left untouched when !run_r2; otherwise ids2[0..min(nk2, k_total - k1)) are appended after the k1
// Round-1 ids and nk = k1 + that count. Returns the resulting nk (the raw word; the host still clamps it to k).
constexpr uint32_t qwen4_dflash_chain2_merge_ref(bool run_r2, uint32_t k1, uint32_t k_total, uint32_t* nk_io,
                                                 int32_t* ids_io, uint32_t nk2_raw, const int32_t* ids2) noexcept {
    if (!run_r2 || k_total <= k1) return *nk_io;
    const uint32_t k2 = k_total - k1;
    const uint32_t n2 = nk2_raw < k2 ? nk2_raw : k2;
    for (uint32_t i = 0u; i < n2; ++i) ids_io[k1 + i] = ids2[i];
    *nk_io = k1 + n2;
    return *nk_io;
}

// ---------------------------------------------------------------------------------------------------------------------
// [P23-W3] Speculation boost (`MAGNETO_Q4_SPEC_BOOST_P23`, default ON; a value starting with '0' disables every P23 behaviour).
// Fine-grained A/B sub-flags (each default ON, each only effective while the master is on; all read ONCE per process => HipGraph
// keys are process-invariant; test overrides win):
//   MAGNETO_Q4_SPEC_CHAIN2_CONF_P23  confidence-gated 2-round DFlash2 on TP == 1 AND TP == 2 (below)
//   MAGNETO_Q4_SPEC_HYB_P23          high-precision prompt-lookup bypass + gated tail extension (engine; qwen4_verify_util.hpp)
// Tunables (decimal in [0, 1]; malformed => default): MAGNETO_Q4_SPEC_CHAIN2_TAU_P23 (Round-1 cumulative-confidence threshold,
// default 0.85, quantized to 0.05 steps), MAGNETO_Q4_SPEC_CHAIN2_MINFULL_P23 (engine easy-span threshold, default 0.60).
//
// Confidence-gated chain2 (replaces the UNCONDITIONAL P19 in-graph chain when both are on; P19 alone is unchanged):
//   The P19 chain ran Round 2 (+~1.2 ms drafter) inside the same graph on EVERY step and the engine then verified M = 15 rows
//   (+5..7 ms) even when Round 1 was not confident: `chain2_k14=1` lost on lru / code / edit. P23 splits the chain into TWO graphs
//   and decides on the host in between:
//   Round 1 : EXACTLY the single-round k1 = B - 1 full proposal (same block body, selector, head; TP == 2: the paired P2P graph)
//             plus ONE extra selector launch, the "probe": the core candidate selector re-run on the SAME (rank-0, read-only)
//             candidates with cum_cut = tau into the idle Round-2 output block `d_out_r2_`. Greedy selectors write prob 1.0 to
//             `out_probs`, so the downloaded probs carry no confidence; the probe does: it keeps drafting while the running
//             product of the selector's own per-step confidence stays >= tau, hence nk_probe >= k1 <=> prod_{s < k1} conf_s >=
//             tau (it reads but never writes Round 1's outputs, so Round 1's [nk | ids] stays bitwise the plain k1 proposal).
//   decide  : ONE synchronize downloads Round 1's [nk1 | ids] and the probe's nk word. Round 2 runs iff
//             `qwen4_p23_r2_decide`: nk1 == k1 (no early stop), nk_probe >= k1 (confident) and the P19 prep predicate (every id
//             in-vocab, no stop id unless ignore_eos). Low-confidence steps therefore cost exactly ONE tiny selector launch.
//   Round 2 : a SEPARATE graph key (`chain` = 2): `k_dflash_chain2_prep_p19` (reads the still-resident d_step_ / d_out_pack_,
//             writes d_step_r2_ on device: no H2D) -> block_body(d_step_r2_, k2 = k - k1) -> selector projection -> head_and_top16
//             (TP == 2: P2P, exactly ONE exchange per paired graph, so `p2p_replay_recover` stays exact) -> selector into
//             d_out_r2_ -> `k_dflash_chain2_merge_p19` into d_out_pack_ -> second download. Byte-for-byte the P19 chain's output
//             for the same Round 1 (same kernels, same arguments, same buffers, same order).
//   Not chained (k clamped to k1): T > 0, output_multiplier != 1, TP == 2 without the P2P head, the deferred (enqueue /
//   collect) path, which cannot sync between the rounds.
// ---------------------------------------------------------------------------------------------------------------------
namespace detail_p23 {
inline std::atomic<int>& boost_override() noexcept {
    static std::atomic<int> v{-1};
    return v;
}
inline std::atomic<int>& chain2_conf_override() noexcept {
    static std::atomic<int> v{-1};
    return v;
}
inline std::atomic<int>& hyb_override() noexcept {
    static std::atomic<int> v{-1};
    return v;
}
constexpr int norm_override(int mode) noexcept { return mode < 0 ? -1 : (mode != 0 ? 1 : 0); }
}  // namespace detail_p23

// Test overrides (host only; -1 = env / default, 0 = off, else on). Drafter-side flags take effect for drafters created AFTERWARDS.
inline void qwen4_set_spec_boost_p23_override_for_test(int mode) noexcept {
    detail_p23::boost_override().store(detail_p23::norm_override(mode), std::memory_order_relaxed);
}
inline void qwen4_set_spec_chain2_conf_p23_override_for_test(int mode) noexcept {
    detail_p23::chain2_conf_override().store(detail_p23::norm_override(mode), std::memory_order_relaxed);
}
inline void qwen4_set_spec_hyb_p23_override_for_test(int mode) noexcept {
    detail_p23::hyb_override().store(detail_p23::norm_override(mode), std::memory_order_relaxed);
}
inline bool qwen4_spec_boost_p23() noexcept {
    const int ov = detail_p23::boost_override().load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool v = qwen4_env_flag_default_off(std::getenv("MAGNETO_Q4_SPEC_BOOST_P23"));
    return v;
}
inline bool qwen4_spec_chain2_conf_p23() noexcept {
    if (!qwen4_spec_boost_p23()) return false;
    const int ov = detail_p23::chain2_conf_override().load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool v = qwen4_env_flag_default_off(std::getenv("MAGNETO_Q4_SPEC_CHAIN2_CONF_P23"));
    return v;
}
inline bool qwen4_spec_hyb_p23() noexcept {
    if (!qwen4_spec_boost_p23()) return false;
    const int ov = detail_p23::hyb_override().load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool v = qwen4_env_flag_default_off(std::getenv("MAGNETO_Q4_SPEC_HYB_P23"));
    return v;
}

// tau in 0.05 quanta (the probe selector's cum_cut = tau_q * 0.05, part of the Round-1 graph key): round-to-nearest of the
// clamped value; 0 => the probe always passes (gate == nk1 == k1 + prep only).
constexpr uint32_t qwen4_p23_tau_quant(float tau) noexcept {
    const float t = tau < 0.0f ? 0.0f : (tau > 1.0f ? 1.0f : tau);
    return uint32_t(t * 20.0f + 0.5f);
}
inline float qwen4_spec_chain2_tau_p23() noexcept {
    static const float v = float(qwen4_p23_tau_quant(qwen4_p23_parse_unit(std::getenv("MAGNETO_Q4_SPEC_CHAIN2_TAU_P23"),
                                                                           kQ4P23DefTau))) * 0.05f;
    return v;
}
inline float qwen4_spec_chain2_minfull_p23() noexcept {
    static const float v = qwen4_p23_parse_unit(std::getenv("MAGNETO_Q4_SPEC_CHAIN2_MINFULL_P23"), kQ4P23DefMinFull);
    return v;
}

// Does a proposal take the gated 2-round path? (pure; EXACTLY the predicate `propose_tokens` evaluates). `chain2_p23` = the
// drafter's create-time eligibility, `k` = requested depth (already <= max_draft()), `k1` = block_size - 1, `mult_one` =
// output_multiplier == 1, `p2p_ok_k1` = the TP == 2 on-device P2P head can serve k1 rows (both rounds run as paired graphs).
constexpr bool qwen4_p23_gated_eligible(bool chain2_p23, bool sampled, uint32_t k, uint32_t k1, uint32_t tp, bool mult_one,
                                        bool p2p_ok_k1) noexcept {
    if (!chain2_p23 || sampled || k1 == 0u || k <= k1) return false;
    if (tp == 1u) return mult_one;
    if (tp == 2u) return p2p_ok_k1;
    return false;
}

// Host Round-2 decision (pure; mirrors what `propose_tokens` evaluates after Round 1's download). `nk1_raw` / `nk_probe_raw` =
// the raw nk words of Round 1 and of the probe, `prep_run_r2` = qwen4_dflash_chain2_prep_ref(..).run_r2 on Round 1's ids.
enum class Qwen4P23R2Why : uint8_t { Run = 0, Short, LowConf, Prep };
constexpr Qwen4P23R2Why qwen4_p23_r2_decide(uint32_t nk1_raw, uint32_t nk_probe_raw, uint32_t k1, bool prep_run_r2) noexcept {
    if (k1 == 0u || nk1_raw != k1) return Qwen4P23R2Why::Short;
    if (nk_probe_raw < k1) return Qwen4P23R2Why::LowConf;
    if (!prep_run_r2) return Qwen4P23R2Why::Prep;
    return Qwen4P23R2Why::Run;
}

// [P19-W3] `MAGNETO_Q4_DF_FUSE_P19` (default ON, "0" disables; read once per process, test override host side): the
// draft-KV ingest's per-layer K-norm + NeoX RoPE + ring write (5 launches of the core `k_dflash_qk_rope_write_ring`, has_q =
// false) becomes ONE launch over all layers (`k_dflash_p19::launch_dflash_kv_rope_ring_layers_p19`, grid.z = layer, a
// textual IEEE-strict copy of the core kernel => 0-bit-diff). The per-layer k | v linears write disjoint per-layer slices of
// `kv_ingest_` first (they all read the same h_ctx_ activation), so no layer's slice is overwritten before the fused launch.
void     qwen4_dflash_set_fuse_p19_override_for_test(int mode);
bool     q4_dflash_fuse_p19_enabled() noexcept;
uint64_t q4_dflash_fuse_p19_launches_for_test() noexcept;

// Where `Qwen4DFlashConfig::is_causal` came from (printed in the one-line load summary).
enum class Qwen4DFlashCausalSource : uint8_t { Default, Config, Env };

// Parsed `meta.drafter.source.config` (+ `dflash_config`) of the drafter `.fitq`, or the drafter's HF `config.json`.
struct Qwen4DFlashConfig {
    uint32_t hidden_size       = 2048;
    uint32_t num_layers        = 5;
    uint32_t num_q_heads       = 16;
    uint32_t num_kv_heads      = 2;
    uint32_t head_dim          = 128;
    uint32_t intermediate_size = 6144;
    uint32_t vocab_size        = 248320;
    uint32_t sliding_window    = 2048;
    float    rms_norm_eps      = 1e-6f;
    float    rope_theta        = 1.0e7f;
    uint32_t block_size        = 8;
    uint32_t mask_token_id     = 248077;
    uint32_t conv_kernel_size  = 2;
    uint32_t conv_group_size   = 16;
    uint32_t selector_rank     = 256;
    uint32_t selector_top_k    = 16;
    float    output_multiplier = 1.0f;
    float    softcap           = 0.0f;   // final_logit_softcapping; <= 0 => none (null in the checkpoint)
    // Block attention mask. Qwen4 DFlash2 is trained CAUSAL inside the block (query j of [anchor, MASK x 7] sees the
    // context window plus block rows 0..j; reference: `.ref/qwen4-dflash2/verify_dflash2_ref.py`, which has no switch
    // at all). So causal is the DEFAULT and a config only changes it by saying so explicitly: `is_causal` / `causal`
    // (top level or `dflash_config`). Before [12-6] a config without the key silently ran bidirectional.
    bool                    is_causal     = true;
    Qwen4DFlashCausalSource causal_source = Qwen4DFlashCausalSource::Default;
    uint32_t num_taps          = 0;      // == target_layer_ids.size()
    std::array<uint32_t, kQ4DFlashMaxTaps> target_layer_ids{};  // e.g. {19, 23, 27, 31, 35}
};

// ---------------------------------------------------------------------------------------------------------------------
// [P29W5] MAGNETO_Q4_DF_TP2_BODY_P29W5 (default ON: unset / empty / anything not starting with '0'; a leading '0' disables; read
// ONCE per process => HipGraph-invariant; the host test override wins). TP == 2 sharded DFlash2 body.
//
// Before: the paired TP == 2 proposal ran all 5 drafter layers on rank 0 (~775 us) while rank 1 spun in k_dflash_p2p_wait_flag.
// Now (Qwen4DFlashDrafter, `create` with TP == 2 + the P2P head + Q8_0 / Q4_0 linears from EITHER source -- FITQ requantized
// (`MAGNETO_Q4_DFLASH_FITQ_Q4`, the shipped DFlash2-FITQ-t6) or BF16 safetensors -- and `qwen4_df_tp2_shard_ok_p29w5`):
//  * weights, rank r in {0, 1} (cut ONCE at startup from the already-quantized rank-0 matrices, so every shard is bit-identical to
//    the TP == 1 weights; see k_dflash_p29w5 (7b) in ../kernels/qwen4_dflash_q8.hpp):
//      q|k|v : q rows [r qd/2, (r+1) qd/2) | k rows [r kvd/2, ..) | v rows [r kvd/2, ..)   -> [(nq + 2 nkv) / 2 hd, H]
//      o     : COLUMN shard [r qd/2, (r+1) qd/2) of [H, qd]                               -> [H, qd / 2]
//      gate|up: gate rows [r I/2, ..) | up rows [r I/2, ..)                               -> [I, H] (SwiGLU width I / 2)
//      down  : COLUMN shard [r I/2, (r+1) I/2) of [H, I]                                  -> [H, I / 2]
//    replicated on rank 1 (copied once): norms, conv kernel projections + bases, final norm. fc stays on rank 0 (ingest only).
//    Rank 0 KEEPS its full matrices and full KV ring (the TP == 1 / knob-off / P2P-off / sampled paths are unchanged).
//  * KV: each rank owns a HALF ring (nkv / 2 heads: rank r = kv heads [r nkv/2, ..)). Ingest is unchanged on rank 0 (full ring);
//    afterwards the new ring rows are MIRRORED: head block 0 -> rank 0's half ring (copy kernel), head block 1 -> a packed staging
//    block -> hipMemcpyPeerAsync on rank 1's stream (after a cross-stream event; never inside a graph) -> rank 1's half ring. The
//    half rings are therefore byte-identical to the corresponding head columns of the TP == 1 ring.
//  * paired full proposal (graph key `tp2` = 1, g0 on rank 0, g1 on rank 1): rank 0 embeds the block, ONE BF16 P2P AllReduce
//    (rank 1 contributes zeros) gives both ranks the identical x; per layer both ranks run the replicated conv / norm launches and
//    their head / intermediate shard (q|k|v + RoPE + their own half ring write, block attention over nq / 2 heads, o_proj partial,
//    gate|up|SwiGLU over I / 2, down partial), with TWO in-graph `k_p2p::launch_p2p_allreduce` (BF16 [B, H], F32 sum in fixed rank
//    order -> rank0 == rank1 bit-exact) after o_proj and after down. Both ranks end with the identical final-normed rows, so the
//    top-16 / argmax head runs on rank 1 from its LOCAL rows: the hidden push and rank 1's hidden wait are skipped. 1 + 2 L
//    AllReduces per block (11 at L = 5); epochs / parity live in the AllReduce state's device memory (no cross-device hipEvent).
//    Rank 1's step params (anchor_pos only: rank 1 never embeds) are one 64 B H2D on rank 1's stream before the pair launch.
//  * TP == 1 and MAGNETO_Q4_DF_TP2_BODY_P29W5=0 (at create) are byte-for-byte the previous code paths. Numerics vs TP == 1: the
//    shards use identical weights / activations; only o_proj / down are summed as bf16(bf16(p0) + bf16(p1)) instead of one
//    rounding (BF16-level difference, < 2e-2 relative).
//  * [P29W6] (../kernels/qwen4_dflash_q8.hpp (8), both 0-bit-diff): MAGNETO_Q4_DF_SWIGLU_TP2_P29W6 (default ON) runs the I / 2 = 3072
//    gate|up|SwiGLU -> Q8_0 (split-K kW = 8) on the P29 tile chain instead of k_q4_swiglu_gu_q8_w14<8u>; MAGNETO_Q4_DF_TP2_FUSE_AR_P29W6
//    (opt-in, default 0: pruned after A/B #19894) makes each of the 9 per-block "AllReduce(o) + dyn_conv_res_norm_q8" pairs ONE launch
//    (k_dflash_p29w6::launch_dflash_p2p_ar_dyn_conv_res_norm_q8_p29w6, same main-channel epoch: still 1 + 2 L epochs per block).
namespace detail_p29w5 {
inline std::atomic<int>& tp2_body_override() noexcept {
    static std::atomic<int> v{-1};
    return v;
}
}  // namespace detail_p29w5
constexpr bool qwen4_df_tp2_body_p29w5_parse(const char* s) noexcept { return qwen4_p27_flag_on(s); }
inline void    qwen4_set_df_tp2_body_p29w5_override_for_test(int mode) noexcept {
    detail_p29w5::tp2_body_override().store(detail_p27::norm_override(mode), std::memory_order_relaxed);
}
inline bool qwen4_df_tp2_body_p29w5_enabled() noexcept {
    const int ov = detail_p29w5::tp2_body_override().load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool v = qwen4_df_tp2_body_p29w5_parse(std::getenv("MAGNETO_Q4_DF_TP2_BODY_P29W5"));
    return v;
}
// [P30W2] MAGNETO_Q4_DF_TP2_BODY_FITQ_P30W2 (default OFF = opt-in: non-empty and not starting with '0' => ON, `qwen4_p27_opt_in_on`;
// read ONCE per process => HipGraph-invariant; the host test override wins). The P29W5 sharded body measured SLOWER on the shipped
// FITQ drafter (DFlash2-FITQ-t6 requantized to Q4_0 g32 linears, task-34235, TP == 2): TP2_BODY_P29W5=1 g128 370.5 tok/s (al 4.70) /
// g256 388.1 (al 5.00) vs =0 g128 384.1 (al 4.88) / g256 399.2 burst, 395.4 sust (al 5.10). So a drafter whose qkv / o / gate|up / down
// were requantized from FITQ to Q4_0 (`!weights_bf16() && layers_[0].qkv8.bits == 4`) serving a NON-EXL3 target keeps the rank-0
// body + P2P head unless this knob is on. Unchanged (no measurement says they regress): Q8_0 linears (lb == 8), the BF16-safetensors-
// sourced Q4_0 drafter (MAGNETO_Q4_DFLASH_Q4 default) and EVERY drafter of an EXL3 / EXL3-INT8 target (P29 measured the sharded body
// as a win there, e.g. 3.2bpw-moe34 TP=2 df lru +67.5; the FITQ drafter defaults to Q4_0 for any target, so the bits alone would
// not protect it). Decided at create (init_tp2_p29w5: no TP2 resources => zero extra VRAM) and re-checked
// per proposal (run_block), exactly like MAGNETO_Q4_DF_TP2_BODY_P29W5. TP == 1 and the P29W5 knob are untouched.
namespace detail_p30w2 {
inline std::atomic<int>& df_tp2_fitq_override() noexcept {
    static std::atomic<int> v{-1};
    return v;
}
inline std::atomic<uint64_t>& df_tp2_fitq_kept() noexcept {
    static std::atomic<uint64_t> v{0u};
    return v;
}
}  // namespace detail_p30w2
constexpr bool qwen4_df_tp2_body_fitq_p30w2_parse(const char* s) noexcept { return qwen4_p27_opt_in_on(s); }
inline void    qwen4_set_df_tp2_body_fitq_p30w2_override_for_test(int mode) noexcept {
    detail_p30w2::df_tp2_fitq_override().store(detail_p27::norm_override(mode), std::memory_order_relaxed);
}
inline int qwen4_get_df_tp2_body_fitq_p30w2_override_for_test() noexcept {
    return detail_p30w2::df_tp2_fitq_override().load(std::memory_order_relaxed);
}
inline bool qwen4_df_tp2_body_fitq_p30w2_enabled() noexcept {
    const int ov = detail_p30w2::df_tp2_fitq_override().load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool v = qwen4_df_tp2_body_fitq_p30w2_parse(std::getenv("MAGNETO_Q4_DF_TP2_BODY_FITQ_P30W2"));
    return v;
}
// Creates (init_tp2_p29w5) that kept the rank-0 body because of this rule (diagnostics / tests).
inline uint64_t qwen4_df_tp2_body_fitq_p30w2_kept_for_test() noexcept {
    return detail_p30w2::df_tp2_fitq_kept().load(std::memory_order_relaxed);
}
inline void qwen4_reset_df_tp2_body_fitq_p30w2_kept_for_test() noexcept {
    detail_p30w2::df_tp2_fitq_kept().store(0u, std::memory_order_relaxed);
}
// Pure decision (CPU-tested): may the TP == 2 sharded body run? `tp2_body_knob` = MAGNETO_Q4_DF_TP2_BODY_P29W5, `fitq_source` = the
// linears were requantized from FITQ (not BF16 safetensors), `lin_bits` = layers_[0].qkv8.bits (4 = Q4_0, 8 = Q8_0), `target_exl3` =
// the target graph is EXL3 / EXL3-INT8 (Qwen4Config::is_exl3), `fitq_q4_opt_in` = MAGNETO_Q4_DF_TP2_BODY_FITQ_P30W2.
constexpr bool qwen4_df_tp2_body_allowed_p30w2(bool tp2_body_knob, bool fitq_source, uint32_t lin_bits, bool target_exl3,
                                               bool fitq_q4_opt_in) noexcept {
    return tp2_body_knob && !(fitq_source && lin_bits == 4u && !target_exl3 && !fitq_q4_opt_in);
}
static_assert(qwen4_df_tp2_body_allowed_p30w2(true, false, 8u, false, false) && qwen4_df_tp2_body_allowed_p30w2(true, true, 8u, false, false) &&
                  qwen4_df_tp2_body_allowed_p30w2(true, false, 4u, false, false) &&
                  !qwen4_df_tp2_body_allowed_p30w2(true, true, 4u, false, false) &&
                  qwen4_df_tp2_body_allowed_p30w2(true, true, 4u, true, false) &&
                  qwen4_df_tp2_body_allowed_p30w2(true, true, 4u, false, true) &&
                  !qwen4_df_tp2_body_allowed_p30w2(false, true, 8u, true, true),
              "P30W2: a FITQ Q4_0 drafter of a non-EXL3 target keeps the rank-0 body unless opted in; everything else follows "
              "TP2_BODY_P29W5");
static_assert(!qwen4_df_tp2_body_fitq_p30w2_parse(nullptr) && !qwen4_df_tp2_body_fitq_p30w2_parse("") &&
                  !qwen4_df_tp2_body_fitq_p30w2_parse("0") && qwen4_df_tp2_body_fitq_p30w2_parse("1"),
              "P30W2: MAGNETO_Q4_DF_TP2_BODY_FITQ_P30W2 is opt-in (default 0)");

// [P31W1] MAGNETO_Q4_DF_TP2_BODY_FITQ_P31 -- root cause of the P30W2 "FITQ regression" and the (kept) gate.
// Opt-in (default 0 = the P30W2 decision unchanged; non-empty and not starting with '0' => ON, `qwen4_p27_opt_in_on`; read ONCE per
// process => HipGraph-invariant; the host test override wins: -1 = env, 0 = off, else on). ON == MAGNETO_Q4_DF_TP2_BODY_FITQ_P30W2=1:
// the FITQ -> Q4_0 drafter of a non-EXL3 target may run the P29W5 sharded body (decided at create, re-checked per proposal).
// It stays OPT-IN because the Phase-31 analysis found NO bug in the sharded body, the P2P head or the P30W2 gate:
//   (1) The accept-length "drop" is exactly ONE extra proposal (the first token comes from prefill => gen - 1 drafted tokens):
//       127 / 4.88 = 26.0 -> 127 / 4.70 = 27.0 proposals (g128) and 255 / 5.10 = 50.0 -> 255 / 5.00 = 51.0 (g256 shares the g128
//       prefix: the same single flipped draft decision on one deterministic prompt). Cycle time per proposal is flat
//       (127 / 384.1 / 26 = 12.72 ms vs 127 / 370.5 / 27 = 12.70 ms; 384.1 * 4.70 / 4.88 = 369.9 predicted vs 370.5 measured), i.e.
//       the whole -13.6 tok/s is that one flip and the sharded body is cycle-NEUTRAL per proposal on this drafter. The deciding
//       check is a multi-prompt A/B (BetterBench / code / edit) of TP2_BODY on / off, not one lru prompt.
//   (2) Not RNG / sync: the greedy (T == 0) proposal never draws from rng_state (splitmix64 only on the sampled path, launch_select
//       seed 0); the AllReduces are epoch / parity sequenced (rank 0 == rank 1 bit-exact: fixed-order F32 x0 + x1, one RNE); the
//       rank-1 step ring cannot be overwritten before use (the AllReduces couple rank 1's body j to rank 0's synchronized
//       proposal j); the KV mirror is stream-ordered (ev_extract / ev_copied); the Q4_0 row / column shards are byte-exact
//       ([N / 16][G][16] fp16 scales: 16-row tiles are contiguous, 128-column superblock slices); `run_block`'s
//       `qwen4_df_tp2_body_allowed_p30w2(.., tp2_fitq_q4_ ? 4 : 8, /*exl3*/ false, ..)` is equivalent to the create-time check.
//       Both targets also run the SAME head: DFlash2's selector_rank is 256 (the checkpoint's candidate_selector.hidden_projection
//       is [256, 2048]), so MAGNETO_Q4_DF_HEAD_GREEDY_P29W2 mode 1 (default) never takes the greedy argmax head -- EXL3 and FITQ
//       both run the hoisted top-16 + P29W4 fused select.
//   (3) It IS a true numerical difference: the sharded body is not 0-bit-diff vs the rank-0 body (nq 16 / nkv 2 / I 6144 / H 2048):
//         * gate|up|SwiGLU: p29_q4_waves(6144, 2048) = 4 split-K waves on rank 0, p29_q4_waves(3072, 2048) = 8 on a shard (P29W6);
//         * o_proj / down (column shards): kW = 8 over K / 2 (4 resp. 12 groups per wave instead of 8 resp. 24) AND two BF16
//           roundings bf16(bf16(p0) + bf16(p1)) instead of one;
//         * block attention: `tp2_block_splits` picks the KV splits for nq / 2, nkv / 2 heads (different split-combine order);
//         * q|k|v is exact (kW = 8 at N = 2560 and at N = 1280).
//       Any such ULP-level drift flips a near-tie draft decision now and then; on the lru prompt it flipped one decision against
//       FITQ (al 4.88 -> 4.70). The EXL3 "+67.5 tok/s, al 5.29" is the whole P28 -> P29 bundle (W13/W2 NOINV, SWIGLU_TP2,
//       P2P head, spec policy, TP2_BODY), not an isolated TP2_BODY A/B, so it says nothing about this drift either way.
//   (4) Why cycle-neutral: the B = 8 five-layer body is launch / latency-bound (~775 us for ~120 MB of Q4_0 weights that stream in
//       ~190 us), so halving each launch's work barely shortens it, while the sharded body ADDS 1 + 2 L = 11 serialized in-graph
//       P2P AllReduces per block plus the per-ingest KV mirror (2 copy kernels + peer copy + scatter).
// A 0-bit-diff sharded body would need (a) the rank-0 attention split selector on the shards, (b) a forced kW = 4 gate|up shard
// kernel, and (c) for o_proj / down an exchange of per-wave F32 split-K partials with a single left fold + one rounding on both
// ranks (a new AllReduce-fold kernel); (c) alone is a new P2P protocol, so the gate is kept instead (see the P31W1 summary).
namespace detail_p31w1 {
inline std::atomic<int>& df_tp2_fitq_p31_override() noexcept {
    static std::atomic<int> v{-1};
    return v;
}
inline std::atomic<uint64_t>& df_tp2_fitq_p31_optins() noexcept {
    static std::atomic<uint64_t> v{0u};
    return v;
}
}  // namespace detail_p31w1
constexpr bool qwen4_df_tp2_body_fitq_p31_parse(const char* s) noexcept { return qwen4_p27_opt_in_on(s); }
inline void    qwen4_set_df_tp2_body_fitq_p31_override_for_test(int mode) noexcept {
    detail_p31w1::df_tp2_fitq_p31_override().store(detail_p27::norm_override(mode), std::memory_order_relaxed);
}
inline int qwen4_get_df_tp2_body_fitq_p31_override_for_test() noexcept {
    return detail_p31w1::df_tp2_fitq_p31_override().load(std::memory_order_relaxed);
}
inline bool qwen4_df_tp2_body_fitq_p31_enabled() noexcept {
    const int ov = detail_p31w1::df_tp2_fitq_p31_override().load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool v = qwen4_df_tp2_body_fitq_p31_parse(std::getenv("MAGNETO_Q4_DF_TP2_BODY_FITQ_P31"));
    return v;
}
// Creates (init_tp2_p29w5) whose FITQ Q4_0 sharded body was built ONLY because of the P31 opt-in (P30W2 off).
inline uint64_t qwen4_df_tp2_body_fitq_p31_optins_for_test() noexcept {
    return detail_p31w1::df_tp2_fitq_p31_optins().load(std::memory_order_relaxed);
}
inline void qwen4_reset_df_tp2_body_fitq_p31_optins_for_test() noexcept {
    detail_p31w1::df_tp2_fitq_p31_optins().store(0u, std::memory_order_relaxed);
}
// Pure decision (CPU-tested): the P30W2 rule with either opt-in (P30W2 or P31) lifting the FITQ Q4_0 / non-EXL3 gate.
constexpr bool qwen4_df_tp2_body_allowed_p31(bool tp2_body_knob, bool fitq_source, uint32_t lin_bits, bool target_exl3,
                                             bool p30w2_opt_in, bool p31_opt_in) noexcept {
    return qwen4_df_tp2_body_allowed_p30w2(tp2_body_knob, fitq_source, lin_bits, target_exl3, p30w2_opt_in || p31_opt_in);
}
static_assert(!qwen4_df_tp2_body_allowed_p31(true, true, 4u, false, false, false) &&
                  qwen4_df_tp2_body_allowed_p31(true, true, 4u, false, false, true) &&
                  qwen4_df_tp2_body_allowed_p31(true, true, 4u, false, true, false) &&
                  qwen4_df_tp2_body_allowed_p31(true, true, 4u, true, false, false) &&
                  qwen4_df_tp2_body_allowed_p31(true, true, 8u, false, false, false) &&
                  qwen4_df_tp2_body_allowed_p31(true, false, 4u, false, false, false) &&
                  !qwen4_df_tp2_body_allowed_p31(false, true, 4u, false, true, true),
              "P31W1: either opt-in lifts the FITQ Q4_0 / non-EXL3 gate; TP2_BODY_P29W5 off always wins");
static_assert(!qwen4_df_tp2_body_fitq_p31_parse(nullptr) && !qwen4_df_tp2_body_fitq_p31_parse("") &&
                  !qwen4_df_tp2_body_fitq_p31_parse("0") && qwen4_df_tp2_body_fitq_p31_parse("1"),
              "P31W1: MAGNETO_Q4_DF_TP2_BODY_FITQ_P31 is opt-in (default 0: no bug found, the gate stays)");

// [P32] MAGNETO_Q4_DF_TP2_F32_AR_P32 (opt-in default 0 after P32 Slot 1 pruning; only "1" enables; qwen4_dflash_q8.hpp (9)): the sharded body's o_proj / down_proj
// partials are reduced in F32 (ONE BF16 rounding of the sum, like TP == 1) instead of BF16(p0) + BF16(p1) -- the double-rounding drift
// that flipped a FITQ draft token. With it on the FITQ Q4_0 / Q8_0 drafter may run the sharded body WITHOUT the P30W2 / P31 opt-ins.
// Pure decision (CPU-tested): the P32 knob is a third opt-in lifting the FITQ Q4_0 / non-EXL3 gate; TP2_BODY_P29W5 off always wins.
// `f32_ar_usable` = the F32-output linears + the F32 AllReduce are available for this drafter (latched at create).
constexpr bool qwen4_df_tp2_body_allowed_p32(bool tp2_body_knob, bool fitq_source, uint32_t lin_bits, bool target_exl3, bool p30w2_opt_in,
                                             bool p31_opt_in, bool p32_f32_ar, bool f32_ar_usable) noexcept {
    return qwen4_df_tp2_body_allowed_p31(tp2_body_knob, fitq_source, lin_bits, target_exl3, p30w2_opt_in, p31_opt_in || (p32_f32_ar && f32_ar_usable));
}
static_assert(!qwen4_df_tp2_body_allowed_p32(true, true, 4u, false, false, false, false, true) &&
                  !qwen4_df_tp2_body_allowed_p32(true, true, 4u, false, false, false, true, false) &&
                  qwen4_df_tp2_body_allowed_p32(true, true, 4u, false, false, false, true, true) &&
                  qwen4_df_tp2_body_allowed_p32(true, true, 8u, false, false, false, false, false) &&
                  qwen4_df_tp2_body_allowed_p32(true, true, 4u, true, false, false, false, false) &&
                  !qwen4_df_tp2_body_allowed_p32(false, true, 4u, false, true, true, true, true),
              "P32: F32-AR lifts the FITQ Q4_0 / non-EXL3 gate; TP2_BODY_P29W5 off always wins");
// Shard geometry the sharded body supports (pure; CPU-tested): even q / kv heads (each rank keeps whole GQA groups), head_dim 128
// (block attention -> Q8_0), 2 <= B <= 16, H % 512 == 0 && H <= 2048 (rmsnorm / res_norm -> Q8_0), per-rank q_dim and I multiples
// of 512 (Q4_0 / Q8_0 K contract + 128-column Q4_0 superblock slices), gqa <= 8.
constexpr bool qwen4_df_tp2_shard_ok_p29w5(uint32_t nq, uint32_t nkv, uint32_t hd, uint32_t H, uint32_t I, uint32_t B) noexcept {
    return nq != 0u && nkv != 0u && (nq % 2u) == 0u && (nkv % 2u) == 0u && (nq % nkv) == 0u && (nq / nkv) <= 8u && hd == 128u &&
           B >= 2u && B <= 16u && H != 0u && (H % 512u) == 0u && H <= 2048u && I != 0u && (I % 2u) == 0u &&
           ((nq / 2u) * hd) % 512u == 0u && (I / 2u) % 512u == 0u;
}

// Reads ONLY the `.fitq` canonical JSON header (no VRAM, no payload): lets `Qwen4Engine` learn
// `target_layer_ids` BEFORE it creates the `Qwen4Graph` (`Qwen4GraphOptions::dflash_tap_layers`).
// `path` is the `.fitq` file or a directory containing exactly one `*.fitq`. Validates
// `meta.drafter.target.model_type == "qwen4_moe"` and the geometry the kernels support.
Status parse_fitq_dflash_config(const std::string& path, Qwen4DFlashConfig* out);

// Where the drafter weights come from (see "Weight sources" in the file header).
enum class Qwen4DFlashSourceKind : uint8_t { None, Fitq, Safetensors };
struct Qwen4DFlashSource {
    Qwen4DFlashSourceKind kind = Qwen4DFlashSourceKind::None;
    std::string weights_path;       // Fitq: the `.fitq` file. Safetensors: `model.safetensors` (or the one / the passed
                                    // `*.safetensors` file), or the DIRECTORY when the checkpoint is sharded.
    std::string config_path;        // Safetensors only: `config.json` next to the weights
    uint64_t    weights_bytes = 0;  // on-disk size of the weights (VRAM reserve estimate only)
};

// Filesystem-only auto-detection (no VRAM, reads no file contents):
//   regular file `*.safetensors`              -> Safetensors (needs a sibling `config.json`)
//   any other regular file                    -> Fitq (the FITQ reader validates the magic later)
//   directory with exactly one `*.fitq`       -> Fitq (even when `*.safetensors` are present too)
//   directory with several `*.fitq`           -> error (ambiguous)
//   directory with `*.safetensors`, no `.fitq` -> Safetensors (needs `config.json`)
//   anything else                             -> error
Status resolve_qwen4_dflash_source(const std::string& path, Qwen4DFlashSource* out);

// Reads the drafter's HF `config.json` (no VRAM): same keys / geometry checks as the FITQ header config.
Status parse_safetensors_dflash_config(const std::string& config_json_path, Qwen4DFlashConfig* out);

// Parses a drafter config JSON object from memory: the exact parser both sources share (`config.json` text, or the
// FITQ header's `meta.drafter.source.config`). CPU tests use it to pin the FITQ == safetensors config equivalence.
Status parse_qwen4_dflash_config_json(std::string_view json, Qwen4DFlashConfig* out);

// MAGNETO_Q4_DFLASH_CAUSAL override: "0" => bidirectional, "1" => causal, anything else (or null) => unchanged.
void qwen4_dflash_apply_causal_env(const char* env, Qwen4DFlashConfig* cfg) noexcept;

// One-line summary of everything that shapes the drafter's math, printed once at load (`[qwen4_dflash] ...`): diff the
// FITQ line against the BF16 safetensors line and any config / layout divergence between the two sources is visible.
std::string qwen4_dflash_config_summary(const Qwen4DFlashConfig& cfg, std::string_view weights_tier);

// Auto-detecting front end used by `Qwen4Engine` BEFORE the graph exists: resolves the source and parses its config
// (`parse_fitq_dflash_config` or `parse_safetensors_dflash_config`). `src` (optional) receives the resolved source.
Status parse_qwen4_dflash_config(const std::string& path, Qwen4DFlashConfig* out, Qwen4DFlashSource* src = nullptr);

// Header-only validation of a safetensors drafter against `cfg` (no VRAM, no payload read): every tensor of the
// layout documented in the file header must exist, be BF16 and have the expected shape. It walks the very same tensor
// list and applies the very same per-tensor check as the loader. `payload_bytes` (optional) = bytes the loader uploads.
Status validate_qwen4_dflash_safetensors(const Qwen4DFlashSource& src, const Qwen4DFlashConfig& cfg,
                                         uint64_t* payload_bytes = nullptr);

// [P17-W2] DFlash2-FITQ-t6 storage classes of one drafter linear. The shipped `drafter.fitq` stores fc / q,k,v,o /
// gate,up,down as `packed` (t6, rot_in 128) or `plain8`, while candidate_selector.hidden_projection and the two
// {attention,mlp}_conv.kernel_projection linears (plus every norm, base_kernel and both codebooks) are `exact` BF16.
// `allow_bf16` = the linear has a dense `[M, rows]` output, so `lin()`'s BF16 branch can run it (fc, o, down, selector
// projection, conv kernel projections; NOT the stacked-output q / k / v / gate / up).
enum class Qwen4DFlashLinStorage : uint8_t { Quantized, ExactBf16, Reject };
constexpr Qwen4DFlashLinStorage qwen4_dflash_classify_fitq_linear(FitqStorageKind kind, FitqExactDType exact_dtype,
                                                                  bool allow_bf16) noexcept {
    if (kind == FitqStorageKind::Packed || kind == FitqStorageKind::Plain8) return Qwen4DFlashLinStorage::Quantized;
    if (allow_bf16 && kind == FitqStorageKind::Exact && exact_dtype == FitqExactDType::BF16) {
        return Qwen4DFlashLinStorage::ExactBf16;
    }
    return Qwen4DFlashLinStorage::Reject;
}

// Header-only validation of a drafter `.fitq` (no VRAM, no payload read; `path` = the `.fitq` file) against `cfg`: every
// tensor the loader (`Qwen4DFlashDrafter::load_weights`) reads must exist with the storage class / shape the loader
// accepts (see `qwen4_dflash_classify_fitq_linear`). CPU tests pin the DFlash2-FITQ-t6 layout with it.
Status validate_qwen4_dflash_fitq_layout(const std::string& path, const Qwen4DFlashConfig& cfg);

// ---------------------------------------------------------------------------------------------------------------------
// Q8_0 (symmetric, group 32) DFlash2 linears ([13-w4]; kernels in `models/qwen4/kernels/qwen4_dflash.hip`, which
// repeats these prototypes: the device TU cannot see this directory). Pure C++ declarations only.
//   weights     int8 q[N, K] + fp16 s[N, K / 32]          (made at load time from the BF16 safetensors tensors)
//   activations int8 a[Mpad, K] + f32 as[Mpad / 16][K / 32][16]   (Mpad = M rounded up to 16, padded rows are zero)
// Shapes: N % 16 == 0 and K % 512 == 0 (`q8_shape_supported`); any M (16-row tiles on grid.y, fast for M <= 16).
// ---------------------------------------------------------------------------------------------------------------------
namespace k_dflash_q8 {
inline constexpr uint32_t kQ8Group = 32;
inline constexpr uint32_t kQ8MTile = 16;
constexpr uint32_t q8_pad_rows(uint32_t M) noexcept { return (M + kQ8MTile - 1u) / kQ8MTile * kQ8MTile; }
constexpr bool     q8_shape_supported(uint64_t N, uint64_t K) noexcept { return N != 0u && K != 0u && N % 16u == 0u && K % 512u == 0u; }
// Bytes of the activation int8 block / f32 scale block for `M` rows of width `K`.
constexpr uint64_t q8_act_bytes(uint32_t M, uint64_t K) noexcept { return uint64_t(q8_pad_rows(M)) * K; }
constexpr uint64_t q8_act_scale_bytes(uint32_t M, uint64_t K) noexcept { return uint64_t(q8_pad_rows(M)) * (K / kQ8Group) * 4u; }

// Every launcher returns the `hipGetLastError()` code observed right after the launch (0 == hipSuccess, also for an
// empty launch) so callers can fail loudly instead of consuming garbage.
//
// BF16 [rows, K] -> int8 [rows, K] + fp16 scales [rows, K / 32] (stream-ordered; `q8` / `scales_f16` may be offset
// into a bigger stacked matrix by whole rows).
int32_t launch_quantize_weight_q8_0(void* hip_stream, const void* bf16, void* q8, void* scales_f16, uint32_t rows, uint32_t K);
// BF16 [M, K] -> activation block (see above).
int32_t launch_quantize_act_q8_0(void* hip_stream, const void* x_bf16, void* a8, void* a_scales_f32, uint32_t M, uint32_t K);
// out[M, N] BF16 = x @ W^T from a quantized activation block and Q8_0 weights.
int32_t launch_linear_q8_0(void* hip_stream, const void* a8, const void* a_scales_f32, const void* w8,
                           const void* w_scales_f16, void* out_bf16, uint32_t M, uint32_t N, uint32_t K);
// mid[M, I] BF16 = silu(bf16(x @ Wg^T)) * bf16(x @ Wu^T); Wg = rows [0, I), Wu = rows [I, 2I) of ONE [2I, K] matrix.
int32_t launch_swiglu_gu_q8_0(void* hip_stream, const void* a8, const void* a_scales_f32, const void* w8_gu,
                              const void* w_scales_gu_f16, void* out_mid_bf16, uint32_t M, uint32_t I, uint32_t K);

// [P14-W3] Q4_0 (symmetric 4-bit, group 32) weights on the SAME Q8_0 activation block (`launch_quantize_act_q8_0`).
// [P14-W3b] layout (see the .hip for the WMMA mapping):
//   uint8 q[N, K / 2]  row n, group g, half h, j in 0..7: byte 64 (g >> 2) + 32 ((g & 3) >> 1) + 16 h + 8 (g & 1) + j
//                      = u[16 h + j] | u[16 h + 8 + j] << 4 of group g, u = l + 8, l in [-8, 7]
//   fp16  s            TILED [N / 16][K / 32][16]: (n, g) at ((n / 16) * G + g) * 16 + n % 16 (least-squares scale, may
//                      be negative; w ~= l * s). Same size as [N, G] and the same byte offset row0 * G * 2 for 16-aligned
//                      row0, so stacked matrices (q|k|v, gate|up) keep their Q8_0 offset arithmetic.
// Linear / fused gate + up + SwiGLU: per group two exact iu8 WMMAs, acc = fmaf(t, s_w * s_a, acc) in ascending group
// order per wave, split-K over `q4_split_waves(N, K)` waves whose partials are added in wave order (N = I for the fused
// kernel). Shapes: `q4_shape_supported` (the spec gate K % 32 == 0 && K >= 512, AND the kernels' N % 16 == 0 &&
// K % 512 == 0).
constexpr bool q4_shape_supported(uint64_t N, uint64_t K) noexcept {
    return (K % kQ8Group) == 0u && K >= 512u && q8_shape_supported(N, K);
}
// Split-K wave count of the Q4_0 kernels (MUST equal `q4_waves` in qwen4_dflash.hip; the GPU tests replicate the FMA
// order with it bit for bit): 8 when G % 32 == 0 and the 16-column tile grid has < 1024 waves at 4 waves/tile, else 4.
constexpr uint32_t q4_split_waves(uint32_t N, uint32_t K) noexcept {
    return ((K / kQ8Group) % 32u == 0u && (N / 16u) * 4u < 1024u) ? 8u : 4u;
}
constexpr uint64_t q4_weight_bytes(uint64_t rows, uint64_t K) noexcept { return rows * (K / 2u); }
int32_t launch_quantize_weight_q4_0(void* hip_stream, const void* bf16, void* q4, void* scales_f16, uint32_t rows, uint32_t K);
int32_t launch_linear_q4_0(void* hip_stream, const void* a8, const void* a_scales_f32, const void* w4,
                           const void* w_scales_f16, void* out_bf16, uint32_t M, uint32_t N, uint32_t K);
int32_t launch_swiglu_gu_q4_0(void* hip_stream, const void* a8, const void* a_scales_f32, const void* w4_gu,
                              const void* w_scales_gu_f16, void* out_mid_bf16, uint32_t M, uint32_t I, uint32_t K);
int32_t launch_swiglu_gu_q4_0_to_q8(void* hip_stream, const void* a8, const void* a_scales_f32, const void* w4_gu,
                                    const void* w_scales_gu_f16, void* out_mid_q8, void* out_mid_q8_scales,
                                    uint32_t M, uint32_t I, uint32_t K);

// [P16-W15] Fused DFlash2 producer + Q8_0 activation quantization (MAGNETO_Q4_DFLASH_FUSE_ACTQ8_W15). Qwen4-local copies of
// k_dflash::hip_launch_dflash_{rmsnorm, dyn_conv, dyn_conv_res_norm} (core/kernels/dflash_ops.hip, generic H paths) whose BF16
// outputs are bit-identical to the core kernels and which ADDITIONALLY write the Q8_0 activation `launch_quantize_act_q8_0`
// would make of that output: a8 [Mpad, H] int8 + a_scales_f32 [Mpad / 16][H / 32][16] (padded rows zeroed). Contract: H % 512 == 0
// (res_norm: also H <= 2048), a8 16 B aligned, dyn_conv x / base_k / out 16 B aligned, pack_k == 0, rmsnorm src_row_offset == 0.
// Return hipGetLastError(); invalid shapes / alignment return hipErrorInvalidValue WITHOUT launching.
int32_t launch_dflash_rmsnorm_q8(void* hip_stream, const void* src_bf16, const void* norm_w, void* dst_bf16, void* a8,
                                 void* a_scales_f32, uint32_t T, uint32_t dim, float eps);
int32_t launch_dflash_dyn_conv_q8(void* hip_stream, const void* x_bf16, const void* dyn_kp_bf16, const void* base_k_bf16,
                                  void* out_bf16, void* a8, void* a_scales_f32, uint32_t T, uint32_t H, uint32_t G,
                                  uint32_t K_conv, uint32_t branch_idx, uint32_t seq_len);
int32_t launch_dflash_dyn_conv_res_norm_q8(void* hip_stream, const void* x_bf16, const void* dyn_kp_bf16,
                                           const void* base_k_bf16, const void* residual_bf16, const void* norm_w_bf16,
                                           void* out_res_bf16, void* out_norm_bf16, void* a8, void* a_scales_f32,
                                           uint32_t T, uint32_t H, uint32_t G, uint32_t K_conv, uint32_t branch_idx,
                                           uint32_t seq_len, float eps);

// [P16-W16] (MAGNETO_Q4_DFLASH_FUSE_W16) Block attention (stage 1 + split combine, Qwen4-local copies of the core causal kernels)
// that ALSO writes the Q8_0 activation (a8 [Mpad, q_dim], a_scales_f32 [Mpad / 16][q_dim / 32][16], padded rows zeroed) the o_proj
// linear reads; out_attn_bf16_or_null (BF16 [T, q_dim]) is optional. Same arguments as k_dflash::hip_launch_dflash_block_attn
// (d_step_params == core DFlashStepParamsDev*; nullptr => num_splits is re-chosen from the context like the core launcher). Returns
// hipGetLastError(); head_dim != 128, T > 16, q_dim % 512 != 0, gqa > 8, misaligned a8 / scales or the core WMMA configuration
// (!is_causal && gqa <= 4 && gqa * T == 32) return hipErrorInvalidValue WITHOUT launching (caller keeps the unfused pair).
int32_t launch_dflash_block_attn_q8(void* hip_stream, const void* q_rot_bf16, const void* kv_k_ring, const void* kv_v_ring,
                                    void* scratch_ml, void* scratch_acc, void* out_attn_bf16_or_null, void* a8,
                                    void* a_scales_f32, uint32_t T, uint32_t pos0, uint32_t valid_pos_lo,
                                    uint32_t num_q_heads, uint32_t num_kv_heads, uint32_t head_dim, uint32_t ring_cap,
                                    uint32_t window, uint32_t num_splits, const void* d_step_params, bool is_causal);
// launch_dflash_rmsnorm_q8 counted on the W16 counter (ingest rmsnorm + quant_act_q8 pair).
int32_t launch_dflash_rmsnorm_q8_w16(void* hip_stream, const void* src_bf16, const void* norm_w, void* dst_bf16, void* a8,
                                     void* a_scales_f32, uint32_t T, uint32_t dim, float eps);
} // namespace k_dflash_q8
bool q4_dflash_fuse_q8_w14_enabled() noexcept;
// [P16-W15] MAGNETO_Q4_DFLASH_FUSE_ACTQ8_W15 (default 1; "0" disables), read once per process; test override (-1 = env/default).
void     qwen4_dflash_set_fuse_actq8_w15_override_for_test(int mode);
bool     q4_dflash_fuse_actq8_w15_enabled() noexcept;
uint64_t q4_dflash_fuse_actq8_w15_launches_for_test() noexcept;
// [P16-W16] MAGNETO_Q4_DFLASH_FUSE_W16 (default 1; "0" disables), read once per process; test override (-1 = env/default).
void     qwen4_dflash_set_fuse_w16_override_for_test(int mode);
bool     q4_dflash_fuse_w16_enabled() noexcept;
uint64_t q4_dflash_fuse_w16_launches_for_test() noexcept;
void     q4_dflash_reset_fuse_w16_launches_for_test() noexcept;

// ---------------------------------------------------------------------------------------------------------------------
// [P14-W3] TP == 2 DFlash2 head exchange (kernels at the end of `models/qwen4/kernels/qwen4_dflash.hip`). One wave per
// launch, no workgroup barrier; SYSTEM-scope epoch flags in fine-grained VRAM (see the .hip for the protocol).
//   flag  : u64 in the CONSUMER's fine-grained VRAM (written only by the peer)
//   ctrl  : u64[3] in the caller's plain local VRAM: [0] epochs pushed, [1] epochs consumed, [2] error bits (1 = spin
//           timeout). Zero both ranks' flags and ctrl together while nothing is in flight.
// Every launcher returns hipGetLastError() (0 == hipSuccess).
// ---------------------------------------------------------------------------------------------------------------------
namespace k_dflash_p2p {
inline constexpr uint64_t kFlagBytes = 256;  // flag line at the head of every fine-grained receive buffer
inline constexpr uint64_t kCtrlBytes = 256;  // u64[3] (+ padding)
// `bytes` (multiple of 16) local -> peer fine-grained `peer_dst`, then posts the next epoch into `peer_flag_u64`.
int32_t launch_dflash_p2p_push_bf16(void* hip_stream, const void* src, void* peer_dst, uint64_t bytes, void* peer_flag_u64,
                                    void* ctrl_u64);
// Spins until the local flag reaches ctrl[1] + 1 (bounded by `spin_limit` iterations when != 0), acquires, ctrl[1]++.
// [P18-W3] `relax` != 0: poll with relaxed SYSTEM-scope loads + ONE system acquire fence after the loop (default 0 keeps the
// per-poll acquire, so pre-P18 callers / tests are unchanged).
int32_t launch_dflash_p2p_wait_flag(void* hip_stream, const void* local_flag_u64, void* ctrl_u64, uint64_t spin_limit,
                                    uint32_t relax = 0u);
// k rows x 16 (I32 ids, F32 vals) -> peer fine-grained ids / vals, then posts the next epoch.
int32_t launch_dflash_p2p_push_top16(void* hip_stream, const void* ids_i32, const void* vals_f32, void* peer_ids_i32,
                                     void* peer_vals_f32, uint32_t k, void* peer_flag_u64, void* ctrl_u64);
// out[k, 16] = top-16 of {ids0 + base0, vals0} U {ids1 + base1, vals1} (the second set only when n_remote == 16; 0 =
// local only), values `v * output_multiplier` with non-finite -> -3.0e38f, ordered by value descending then global id
// ascending (bit-identical to the host merge of `head_and_top16`).
int32_t launch_dflash_p2p_merge_top16(void* hip_stream, const void* ids0_i32, const void* vals0_f32, int32_t base0,
                                      const void* ids1_i32, const void* vals1_f32, int32_t base1, uint32_t n_remote,
                                      float output_multiplier, void* out_ids_i32, void* out_vals_f32, uint32_t k);
} // namespace k_dflash_p2p

// ---------------------------------------------------------------------------------------------------------------------
// [P19-W3] Kernels at the end of `models/qwen4/kernels/qwen4_dflash.hip` (which repeats these prototypes / this POD). Every
// launcher returns hipGetLastError() (0 == hipSuccess); invalid arguments return hipErrorInvalidValue WITHOUT launching.
// ---------------------------------------------------------------------------------------------------------------------
namespace k_dflash_p19 {
// Step-block layout shared with qwen4_dflash.cpp: [0, 64) DFlashStepParamsDev | [64, 128) I32 block ids (<= 16).
inline constexpr uint64_t kStepIdsOffP19   = 64;
inline constexpr uint64_t kStepBytesP19    = 128;
inline constexpr uint64_t kChain2FlagOff   = 128;  // u32 run_r2 flag inside the Round-2 step buffer
inline constexpr uint64_t kChain2StepBytes = 256;  // Round-2 step buffer size
// Packed selector output layout: [u32 nk | i32 ids[16] | f32 probs[16]].
inline constexpr uint64_t kOutIdsOffP19   = 4;
inline constexpr uint64_t kOutProbsOffP19 = 4 + 16 * 4;
inline constexpr uint32_t kMaxLayersP19   = 8;

// Round-1 step block `step_r1` + packed output `out_pack` -> Round-2 step block + run_r2 flag in `step_r2` (see the
// [P19-W3] chain2 notes above `qwen4_dflash_effective_max_k`). 2 <= block_size <= 16, mask_id in [0, vocab).
int32_t launch_dflash_chain2_prep_p19(void* hip_stream, const void* step_r1, const void* out_pack, void* step_r2,
                                      uint32_t block_size, int32_t mask_id, uint32_t vocab, uint32_t ignore_eos,
                                      int32_t stop0, int32_t stop1, int32_t stop2);
// run_r2 (flag in `step_r2`) ? out_pack = [k1 + min(nk2, k_total - k1) | ids1, ids2 ..] : untouched. 1 <= k1 < k_total <= 16.
int32_t launch_dflash_chain2_merge_p19(void* hip_stream, const void* step_r2, void* out_pack, const void* out_r2,
                                       uint32_t k1, uint32_t k_total);

// Per-layer pointers of the fused ingest RoPE / ring write (by value in kernargs).
struct KvRopeLayersP19 {
    const void* k_norm[kMaxLayersP19] = {};  // BF16 [head_dim]
    void*       k_ring[kMaxLayersP19] = {};  // BF16 [ring_cap, kv_dim]
    void*       v_ring[kMaxLayersP19] = {};
};
// For every layer l < num_layers: exactly `k_dflash::hip_launch_dflash_qk_rope_write_ring(hs, kv_in + l * layer_stride_elems,
// nullptr, k_norm[l], nullptr, k_ring[l], v_ring[l], M, pos0, *, num_kv_heads, head_dim, ring_cap, has_q = false, eps, theta,
// d_step_params)` in ONE launch. kv_in rows are [M, 2 * num_kv_heads * head_dim] (k | v). head_dim % 32 == 0, <= 128.
int32_t launch_dflash_kv_rope_ring_layers_p19(void* hip_stream, const void* kv_in_bf16, uint64_t layer_stride_elems,
                                              const KvRopeLayersP19& layers, uint32_t num_layers, uint32_t M, uint32_t pos0,
                                              uint32_t num_kv_heads, uint32_t head_dim, uint32_t ring_cap, float eps,
                                              float rope_theta, const void* d_step_params);
} // namespace k_dflash_p19

// MAGNETO_Q4_DFLASH_Q8: "0" => keep the BF16 linears (fallback); unset / anything else => Q8_0 (default for BF16
// safetensors drafters).
constexpr bool qwen4_dflash_parse_q8_env(const char* s) noexcept { return !(s != nullptr && s[0] == '0' && s[1] == '\0'); }
// [P14-W3] MAGNETO_Q4_DFLASH_Q4 (only when Q8_0 mode is on): "0" => keep Q8_0 g32; unset / anything else => Q4_0 g32 for
// qkv / o / gate+up / down (and each conv kernel projection whose K passes `q4_shape_supported`).
constexpr bool qwen4_dflash_parse_q4_env(const char* s) noexcept { return !(s != nullptr && s[0] == '0' && s[1] == '\0'); }
// MAGNETO_Q4_DFLASH_FITQ_Q4 (`.fitq` DFlash2 drafters only): load-time requantization of the big linears from the decoded
// FITQ weights. unset / empty / "1" (and any unrecognised value) => 1 (Q4_0 g32); "2" => 2 (Q8_0 g32); "0" => 0 (native FITQ).
constexpr int qwen4_dflash_fitq_q4_mode(const char* env) noexcept {
    if (env == nullptr || env[0] == '\0') return 1;
    if (env[1] == '\0') {
        if (env[0] == '0') return 0;
        if (env[0] == '2') return 2;
    }
    return 1;
}
// Shape eligibility of the Q8_0 / Q4_0 DFlash2 linears (same gates as `load_weights_safetensors`): `kp` = conv kernel
// projection rows (2 * Kc * H / G). Q8_0 needs every matrix `q8_shape_supported` (+ whole 16-row q / kv / I blocks);
// Q4_0 additionally needs qkv / o / gate+up / down to pass `q4_shape_supported` (conv kernel projections fall back to Q8_0
// on their own, see `qwen4_dflash_fitq_kp_bits`).
constexpr bool qwen4_dflash_q8_geometry_ok(uint64_t qd, uint64_t kvd, uint64_t H, uint64_t I, uint64_t kp) noexcept {
    return k_dflash_q8::q8_shape_supported(qd + 2u * kvd, H) && k_dflash_q8::q8_shape_supported(H, qd) &&
           k_dflash_q8::q8_shape_supported(2u * I, H) && k_dflash_q8::q8_shape_supported(H, I) &&
           k_dflash_q8::q8_shape_supported(kp, H) && (qd % 16u) == 0u && (kvd % 16u) == 0u && (I % 16u) == 0u;
}
constexpr bool qwen4_dflash_q4_geometry_ok(uint64_t qd, uint64_t kvd, uint64_t H, uint64_t I) noexcept {
    return k_dflash_q8::q4_shape_supported(qd + 2u * kvd, H) && k_dflash_q8::q4_shape_supported(H, qd) &&
           k_dflash_q8::q4_shape_supported(2u * I, H) && k_dflash_q8::q4_shape_supported(H, I);
}
constexpr uint32_t qwen4_dflash_fitq_kp_bits(bool q4, uint64_t kp, uint64_t H) noexcept {
    return (q4 && k_dflash_q8::q4_shape_supported(kp, H)) ? 4u : 8u;
}
// [P14-W3] MAGNETO_Q4_DFLASH_P2P (TP == 2 only): "0" => host top-16 merge (legacy); otherwise the on-device P2P exchange
// + paired HipGraph whenever the per-rank EXL3 top-16 head is available.
constexpr bool qwen4_dflash_parse_p2p_env(const char* s) noexcept { return !(s != nullptr && s[0] == '0' && s[1] == '\0'); }

struct Qwen4DFlashOptions {
    std::string fitq_path;               // drafter path: `.fitq` file / directory, or a safetensors directory / file
    uint32_t    num_slots        = 16;     // draft KV slots (<= graph max_slots)
    uint32_t    max_k            = 7;      // drafts per proposal, 1..min(block_size - 1, kMaxDraftTokens); [P19-W3] up to
                                           // qwen4_dflash_effective_max_k(block_size, chain2) on a chaining (TP == 1) drafter
    uint32_t    ingest_chunk_rows = 256;   // rows per fc / K / V sub-batch (<= graph max_tokens)
    float       step_tau         = 0.0f;   // selector early-stop thresholds (0 / 0 => never stop early)
};

// [P25] Top-16 candidates per draft row of a proposal (row r = the distribution of draft token r, i.e. of the child of
// chain node r; global vocab ids, merged raw logits * output_multiplier, descending). Piggybacked on the proposal's single
// synchronize (`Qwen4DFlashDrafter::set_tree_table_p25`).
inline constexpr uint32_t kQ4DfTreeTopK = 16u;
static_assert(kQ4P27TopK == kQ4DfTreeTopK && kQ4P27MaxRows == kMaxDraftTokens,
              "P27 confidence helpers read the P25 top-16 table layout (qwen4_verify_util.hpp)");

struct Qwen4DFlashDraft {
    uint32_t                             num_draft = 0;
    std::array<int32_t, kMaxDraftTokens> ids{};
    std::array<float, kMaxDraftTokens>   probs{};   // q(token): 1.0 when greedy
    // [P25] rows of cand_ids / cand_logits that hold the proposal's top-16 table (0 = not fetched / not available).
    uint32_t                                              cand_rows = 0;
    std::array<int32_t, kMaxDraftTokens * kQ4DfTreeTopK> cand_ids{};
    std::array<float, kMaxDraftTokens * kQ4DfTreeTopK>   cand_logits{};
};

// =====================================================================================================================
// [P25] Multi-branch speculative tree (`dflash-tree`, c = 1, T = 0). Pure host (no HIP); pinned by the CPU / GPU tests.
//
// MAGNETO_Q4_DF_TREE_P25 (default 0; "1" enables on plain `--spec dflash`; `--spec dflash-tree` always forces it on):
//   c = 1, T = 0 DFlash2 steps verify a token TREE of up to MAGNETO_Q4_DF_TREE_NODES_P25 nodes (default 16, clamped to
//   [8, 16]) inside the existing 16-row verify window. B > 1, T > 0, prompt-lookup / suffix / tail-extended drafts keep the
//   linear verify.
// Tree construction (`qwen4_dflash_build_tree_p25`, deterministic):
//   * node 0 = anchor; nodes 1 .. n = the candidate_selector greedy chain d_0 .. d_{n-1} (node i's parent = i - 1), so the
//     linear chain is a strict subset of the tree (accepted_tree >= accepted_linear always);
//   * the remaining slots take the highest joint-probability ALTERNATIVE children of chain nodes r = 0 .. n (row r of the
//     top-16 table): score = sum_{j < r} log p_j(d_j) + log p_r(c), p_r = softmax over row r's (softcapped) top-16 logits;
//     a chain token absent from its row's top-16 gets the row's lowest probability. Never the chain child itself, never a
//     duplicate sibling, never an out-of-vocab id; ties -> lower row, then lower rank. Alternatives follow the chain in
//     selection order (topological: every parent is a chain node with a smaller index).
// =====================================================================================================================
inline constexpr uint32_t kQ4DfTreeDefNodesP25 = 16u;
inline constexpr uint32_t kQ4DfTreeMinNodesP25 = 8u;
static_assert(kQ4DfTreeDefNodesP25 == kQ4TreeMaxNodes, "the default tree fills the BM = 16 verify window");

constexpr bool qwen4_df_tree_parse_p25(const char* s) noexcept { return s != nullptr && s[0] == '1' && s[1] == '\0'; }
constexpr uint32_t qwen4_df_tree_parse_nodes_p25(const char* s) noexcept {
    if (s == nullptr || s[0] == '\0') return kQ4DfTreeDefNodesP25;
    uint32_t v = 0u;
    for (const char* p = s; *p != '\0'; ++p) {
        if (*p < '0' || *p > '9') return kQ4DfTreeDefNodesP25;
        v = v * 10u + uint32_t(*p - '0');
        if (v > 1000u) v = 1000u;
    }
    return v < kQ4DfTreeMinNodesP25 ? kQ4DfTreeMinNodesP25 : (v > kQ4TreeMaxNodes ? kQ4TreeMaxNodes : v);
}
static_assert(qwen4_df_tree_parse_nodes_p25(nullptr) == 16u && qwen4_df_tree_parse_nodes_p25("") == 16u &&
                  qwen4_df_tree_parse_nodes_p25("4") == 8u && qwen4_df_tree_parse_nodes_p25("12") == 12u &&
                  qwen4_df_tree_parse_nodes_p25("99") == 16u && qwen4_df_tree_parse_nodes_p25("x") == 16u,
              "P25: tree node knob parsing");
static_assert(!qwen4_df_tree_parse_p25(nullptr) && qwen4_df_tree_parse_p25("1") && !qwen4_df_tree_parse_p25("0") &&
                  !qwen4_df_tree_parse_p25("00"),
              "P25: tree knob parsing");
// Read ONCE per process (HipGraph invariance).
inline bool qwen4_df_tree_p25() noexcept {
    static const bool v = qwen4_df_tree_parse_p25(std::getenv("MAGNETO_Q4_DF_TREE_P25"));
    return v;
}
inline uint32_t qwen4_df_tree_nodes_p25() noexcept {
    static const uint32_t v = qwen4_df_tree_parse_nodes_p25(std::getenv("MAGNETO_Q4_DF_TREE_NODES_P25"));
    return v;
}

struct Qwen4DfTreeBuild {
    Qwen4TreeSpec                          spec{};
    std::array<int32_t, kQ4TreeMaxNodes>   tok{};          // tok[0] = anchor, tok[1 .. chain_len] = the chain
    uint32_t                               chain_len = 0;  // chain drafts kept (nodes 1 .. chain_len)
    uint32_t                               alts      = 0;  // alternative nodes (num_nodes - 1 - chain_len)
};

// Builds the tree (see above). `chain` [n_chain] = the selector's greedy draft, `cand_ids` / `cand_logits` = the top-16
// table [cand_rows, 16] (row r: candidates for the child of chain node r), `m_tree` in [1, 16] = max nodes. `softcap` > 0
// applies softcap * tanh(v / softcap) before the softmax (as the selector does). Returns false only on invalid arguments;
// with no usable candidates the result is the plain chain (alts == 0).
inline bool qwen4_dflash_build_tree_p25(int32_t anchor, const int32_t* chain, uint32_t n_chain, const int32_t* cand_ids,
                                        const float* cand_logits, uint32_t cand_rows, uint32_t m_tree, float softcap,
                                        uint32_t vocab, Qwen4DfTreeBuild* out) noexcept {
    if (out == nullptr) return false;
    *out = Qwen4DfTreeBuild{};
    if (m_tree == 0u || m_tree > kQ4TreeMaxNodes || (n_chain > 0u && chain == nullptr)) return false;
    const uint32_t nc = std::min<uint32_t>(n_chain, m_tree - 1u);
    out->tok[0]           = anchor;
    out->spec.parent[0]   = -1;
    for (uint32_t i = 0; i < nc; ++i) {
        out->tok[1u + i]         = chain[i];
        out->spec.parent[1u + i] = int32_t(i);
    }
    out->chain_len      = nc;
    out->spec.num_nodes = 1u + nc;
    const uint32_t slots = m_tree - 1u - nc;
    const uint32_t rows  = (cand_ids != nullptr && cand_logits != nullptr) ? std::min<uint32_t>(cand_rows, nc + 1u) : 0u;
    if (slots > 0u && rows > 0u) {
        // Per-row log-softmax over the (softcapped) top-16 logits, in double (host only, deterministic).
        std::array<double, kMaxDraftTokens * kQ4DfTreeTopK> lp{};
        std::array<double, kMaxDraftTokens + 1u>             lp_chain{};  // log joint prob of chain prefix ending at node r
        lp_chain[0] = 0.0;
        for (uint32_t r = 0; r < rows; ++r) {
            double mx = -1.0e300;
            for (uint32_t j = 0; j < kQ4DfTreeTopK; ++j) {
                double v = double(cand_logits[size_t(r) * kQ4DfTreeTopK + j]);
                if (!std::isfinite(v)) v = -1.0e30;
                if (softcap > 0.0f) v = double(softcap) * std::tanh(v / double(softcap));
                lp[size_t(r) * kQ4DfTreeTopK + j] = v;
                mx                                = std::max(mx, v);
            }
            double s = 0.0;
            for (uint32_t j = 0; j < kQ4DfTreeTopK; ++j) s += std::exp(lp[size_t(r) * kQ4DfTreeTopK + j] - mx);
            const double lse = mx + std::log(s);
            double       lo  = 0.0;
            for (uint32_t j = 0; j < kQ4DfTreeTopK; ++j) {
                double& x = lp[size_t(r) * kQ4DfTreeTopK + j];
                x         = x - lse;
                lo        = (j == 0u) ? x : std::min(lo, x);
            }
            if (r < nc) {  // chain child of node r
                double lc = lo;
                for (uint32_t j = 0; j < kQ4DfTreeTopK; ++j) {
                    if (cand_ids[size_t(r) * kQ4DfTreeTopK + j] == chain[r]) {
                        lc = lp[size_t(r) * kQ4DfTreeTopK + j];
                        break;
                    }
                }
                lp_chain[r + 1u] = lp_chain[r] + lc;
            }
        }
        struct Cand {
            double   score;
            uint32_t row, rank;
            int32_t  id;
        };
        std::array<Cand, kMaxDraftTokens * kQ4DfTreeTopK> cands{};
        uint32_t                                          ncand = 0u;
        for (uint32_t r = 0; r < rows; ++r) {
            for (uint32_t j = 0; j < kQ4DfTreeTopK; ++j) {
                const int32_t id = cand_ids[size_t(r) * kQ4DfTreeTopK + j];
                if (id < 0 || uint32_t(id) >= vocab) continue;
                if (r < nc && id == chain[r]) continue;  // the chain child already exists
                bool dup = false;                         // duplicate sibling inside the row
                for (uint32_t q = 0; q < j && !dup; ++q) dup = cand_ids[size_t(r) * kQ4DfTreeTopK + q] == id;
                if (dup) continue;
                cands[ncand++] = Cand{lp_chain[r] + lp[size_t(r) * kQ4DfTreeTopK + j], r, j, id};
            }
        }
        // Deterministic total order: score desc, row asc, rank asc (rank is unique within a row).
        std::sort(cands.begin(), cands.begin() + ncand, [](const Cand& a, const Cand& b) {
            if (a.score != b.score) return a.score > b.score;
            if (a.row != b.row) return a.row < b.row;
            return a.rank < b.rank;
        });
        const uint32_t take = std::min<uint32_t>(slots, ncand);
        for (uint32_t c = 0; c < take; ++c) {
            const uint32_t n         = out->spec.num_nodes++;
            out->tok[n]              = cands[c].id;
            out->spec.parent[n]      = int32_t(cands[c].row);  // chain node r == node index r
        }
        out->alts = take;
    }
    return qwen4_tree_finalize(&out->spec);
}

struct Qwen4DFlashStats {
    uint64_t proposals      = 0;
    uint64_t drafted_tokens = 0;
    uint64_t accepted_tokens = 0;   // via on_verify / note_verify
    uint64_t ingests        = 0;
    uint64_t ingested_rows  = 0;
    uint64_t block_graph_launches         = 0;  // run_block replays: block-only or full-proposal (incl. the launch right after a capture)
    uint64_t block_graph_captures         = 0;
    uint64_t block_graph_capture_failures = 0;  // that key then stays eager
    uint64_t block_eager_runs             = 0;
    // opt-in graphed ingest (MAGNETO_Q4_DFLASH_INGEST_GRAPH=1); all 0 when off
    uint64_t ingest_graph_launches         = 0;
    uint64_t ingest_graph_captures         = 0;
    uint64_t ingest_graph_capture_failures = 0;  // that key then stays eager
    uint64_t ingest_eager_runs             = 0;  // eager ingests while the graphed path is enabled (warmup / disabled keys)
    // Prompt-lookup bypass (MAGNETO_Q4_DFLASH_PL_BYPASS=1 legacy 4-gram / =2 adaptive 6-gram, [P15-W3] default 0 = off); all
    // 0 when off. Never counted in
    // proposals / drafted_tokens / accepted_tokens, so those stay pure GPU-drafter numbers.
    uint64_t pl_bypass_proposals = 0;  // GPU proposals skipped
    uint64_t pl_bypass_tokens    = 0;  // tokens proposed by the lookup instead
    uint64_t pl_bypass_accepted  = 0;  // of those, accepted by verify
    // [P14-W3] TP == 2 on-device head exchange (MAGNETO_Q4_DFLASH_P2P); all 0 with TP == 1 or the host merge.
    uint64_t p2p_head_runs       = 0;  // proposals whose lm_head top-16 merge ran on-device over P2P (eager or graphed)
    uint64_t p2p_enqueue_failures = 0; // enqueue errors (P2P then stays off for the rest of the process)
    // [P15-W3] proposals whose step-block H2D was folded into the preceding graphed ingest's H2D (`Qwen4DFlashStepHint`)
    uint64_t step_uploads_folded = 0;
    // [P23-W3] confidence-gated chain2 (MAGNETO_Q4_SPEC_CHAIN2_CONF_P23); all 0 when off. attempts == runs + skip_*.
    uint64_t p23_r2_attempts      = 0;  // greedy proposals asked for k > block_size - 1 on the gated path
    uint64_t p23_r2_runs          = 0;  // ... whose Round 2 ran
    uint64_t p23_r2_tokens        = 0;  // Round-2 tokens appended (after the merge)
    uint64_t p23_r2_skip_short    = 0;  // Round 1 stopped early (nk1 < k1)
    uint64_t p23_r2_skip_lowconf  = 0;  // Round-1 cumulative confidence < tau (probe nk < k1)
    uint64_t p23_r2_skip_prep     = 0;  // a Round-1 id is out of vocab / a stop token
    // [P27-A] host-table Round-2 decisions (MAGNETO_Q4_DF_CHAIN2_P27; P23 counters above still count attempts / runs / skips).
    uint64_t p27_r2_host          = 0;  // gated proposals decided from Round 1's top-16 table (no probe launch)
    uint64_t p27_r2_skip_notable  = 0;  // ... skipped because the table did not cover Round 1 (tree table off)
    uint64_t p27_r2_tab_rows      = 0;  // Round-2 table rows fetched behind Round 2's synchronize
    // [P29W5] TP == 2 sharded body (MAGNETO_Q4_DF_TP2_BODY_P29W5).
    uint64_t p29w5_tp2_blocks     = 0;  // sharded block bodies enqueued (eager runs + captures; replays not counted)
    uint64_t p29w5_tp2_mirrors    = 0;  // KV ring mirrors (ingests / imports copied into both half rings)
};

// [P29W2] Head variant of one DFlash2 proposal (MAGNETO_Q4_DF_HEAD_GREEDY_P29W2; knob, kernels and the exactness contract:
// models/qwen4/kernels/qwen4_dflash_q8.hpp (5)). `Qwen4DFlashDrafter::run_block` evaluates it ONCE per proposal, bakes it into
// the HipGraph key (`BlockGraphKey::head`) and every body reads that same value.
inline constexpr uint32_t kQ4DfHeadLegacyP29W2 = 0u;  // the exact pre-Wave-2 head
inline constexpr uint32_t kQ4DfHeadHoistP29W2  = 1u;  // top-16 head; TP == 2: hidden push before sel_proj_ + fused wait / merge
inline constexpr uint32_t kQ4DfHeadGreedyP29W2 = 2u;  // greedy argmax head (no sel_proj_ / top-16 / cand_select)
struct Qwen4DfHeadCtxP29W2 {
    bool     single_round  = false;  // `proposal_body`: full greedy proposal, no chain, no gated round, no probe
    uint32_t cut_q         = 0;      // quantized confidence cut (0 = none)
    float    step_tau      = 0.0f;   // Qwen4DFlashOptions::step_tau (> 0: the selector stops on top-16 confidence)
    bool     tree_tab      = false;  // [P25] the proposal downloads the top-16 table (needs cand_ids_dev_ / cand_base_dev_)
    uint32_t selector_rank = 0;      // 0: cand_select is the identity on its top-1
    float    softcap       = 0.0f;   // > 0: cand_select compares softcapped logits (mode 1 keeps the selector then)
    bool     argmax_ready  = false;  // ArgmaxProjectFn bound, or the target's per-rank EXL3 / [P30] FITQ argmax head usable for k rows
    bool     tp_ready      = false;  // TP == 1 direct head (output_multiplier == 1) or TP == 2 with the P2P head up for k rows
};
constexpr uint32_t qwen4_df_head_variant_p29w2(int mode, const Qwen4DfHeadCtxP29W2& c) noexcept {
    if (mode <= 0) return kQ4DfHeadLegacyP29W2;
    const bool greedy = c.single_round && c.cut_q == 0u && !(c.step_tau > 0.0f) && !c.tree_tab && c.argmax_ready && c.tp_ready &&
                        (mode >= 2 || (c.selector_rank == 0u && !(c.softcap > 0.0f)));
    return greedy ? kQ4DfHeadGreedyP29W2 : kQ4DfHeadHoistP29W2;
}

// [P15-W3] What the NEXT proposal of a slot will most likely use (the bonus token just delivered and the committed
// seq_len). `ingest_rows` writes the matching step block into the same H2D as the ingest's own params; `run_block`
// skips its step-block H2D only when its (anchor, anchor_pos) equal the staged ones EXACTLY (the step block content is
// a pure function of those two values, independent of the slot), otherwise it uploads as before.
struct Qwen4DFlashStepHint {
    int32_t  anchor     = 0;
    uint32_t anchor_pos = 0;
};

class Qwen4DFlashDrafter final : public ISpecDrafter {
public:
    static constexpr uint32_t kKvRingCap = 2112;   // 2048 SWA window + 64 rows of speculative-block slack
    static constexpr uint32_t kMaxBlock  = 16;

    // [P19-W3] Chained DFlash2 (see the notes above `qwen4_dflash_effective_max_k`). `effective_max_k` is what the engine may
    // size `spec_k_` with (min(req, effective_max_k(df_cfg.block_size))); a proposal that cannot chain (T > 0, TP == 2,
    // output_multiplier != 1, knob off) is clamped to block_size - 1 inside the drafter.
    static bool     chain2_enabled_p19() noexcept { return ::magneto::qwen4::chain2_enabled_p19(); }
    static uint32_t effective_max_k(uint32_t block_size) noexcept { return ::magneto::qwen4::effective_max_k(block_size); }
    // This drafter instance chains (knob read at create, TP == 1, output_multiplier == 1).
    bool            chain2_active() const noexcept { return chain2_; }
    // [P23-W3] This drafter instance runs the confidence-gated 2-round chain (MAGNETO_Q4_SPEC_CHAIN2_CONF_P23 at create,
    // output_multiplier == 1, TP == 1 or TP == 2 with the P2P head). `single_round_depth` = block_size - 1 (k1),
    // `chained_max_k` = the deepest proposal the gated path serves (min(max_draft(), 2 k1, 15)).
    bool            chain2_p23_active() const noexcept { return chain2_p23_; }
    uint32_t        single_round_depth() const noexcept { return single_round_k(); }
    uint32_t        chained_max_k() const noexcept { return chain2_p23_ ? max_k_ : std::min<uint32_t>(max_k_, single_round_k()); }
    // [P27-A] The gated chain above is driven by MAGNETO_Q4_DF_CHAIN2_P27 (P23's knob unset): Round 2 is decided on the host from
    // Round 1's top-16 table (`qwen4_p27_r2_decide`, tau = MAGNETO_Q4_DF_CHAIN2_TAU_P27: the TARGET-HEAD probability of the selected
    // ids, not the selector's own codebook-adjusted confidence the P23 probe thresholds) instead of the probe selector launch, so
    // Round 1 is the plain k1 proposal graph key, and Round 2's table rows are fetched too (cand_rows = k1 + k2). Needs the tree
    // table on (`set_tree_table_p25(true)`); without it every gated proposal stays single-round (p27_r2_skip_notable).
    bool            chain2_p27_active() const noexcept { return chain2_p27_; }
    // [P23-W3] Engine sizing: the max draft depth to create the drafter with when the gated chain is on (2 (B - 1) capped).
    static uint32_t p23_chained_cap(uint32_t block_size) noexcept {
        return qwen4_spec_chain2_conf_p23() ? qwen4_dflash_effective_max_k(block_size, true) : 0u;
    }
    // [P27-A] Same sizing when the P27 chain may drive the gated chain (the engine takes the max of both). TP-agnostic upper bound:
    // `create` may still decline (TP > 2, output_multiplier != 1 at TP == 1, an explicit P19 fused chain winning at TP == 1).
    static uint32_t p27_chained_cap(uint32_t block_size) noexcept {
        return qwen4_df_chain2_p27() ? qwen4_dflash_effective_max_k(block_size, true) : 0u;
    }

    ~Qwen4DFlashDrafter() override;
    Qwen4DFlashDrafter(const Qwen4DFlashDrafter&) = delete;
    Qwen4DFlashDrafter& operator=(const Qwen4DFlashDrafter&) = delete;

    // `graph` must outlive the drafter and was created with `dflash_num_taps == cfg.num_taps` and
    // `dflash_tap_layers == cfg.target_layer_ids`. Loads weights onto rank 0 and allocates every buffer.
    static Status create(Qwen4Graph& graph, const Qwen4DFlashOptions& opts, std::unique_ptr<Qwen4DFlashDrafter>* out);

    // ---------------- ISpecDrafter ----------------
    DrafterKind kind() const noexcept override { return DrafterKind::DFlash2; }
    uint32_t    max_draft() const noexcept override { return max_k_; }
    // `stream` is ignored: all work runs on the graph's rank-0 compute stream.
    // `in.taps` invalid => graph.dflash_taps_rank0(); rows [in.tap_row_offset, +in.num_commit) at `in.pos0`.
    Status ingest(HipStream& stream, const DrafterIngest& in) override;
    // Host proposal (on_device == false). Greedy for temperature == 0.
    Status propose(HipStream& stream, const DraftRequest& req, DraftProposal* out) override;
    void   on_verify(SlotHandle slot, uint32_t proposed, uint32_t accepted) override;
    void   reset_slot(SlotHandle slot) override { reset_slot_index(slot.slot_index); }

    // ---------------- standalone API for Qwen4Engine ----------------
    // Ingests taps rows [tap_row_offset, tap_row_offset + num_rows) of `graph.dflash_taps_rank0()` as the target
    // hidden states of positions [pos0, pos0 + num_rows). Requires pos0 <= kv_len(slot) (no holes). Async on rank 0's
    // stream (the caller must have sync'd the producing forward). Sets kv_len = pos0 + num_rows.
    // [P15-W3] `next` (optional): see `Qwen4DFlashStepHint`. Only the graphed ingest (which issues an H2D anyway) stages
    // it; it never changes what is computed, only whether the next `run_block` needs its own step-block H2D.
    Status ingest_rows(uint32_t slot, uint32_t pos0, uint32_t num_rows, uint32_t tap_row_offset,
                       const Qwen4DFlashStepHint* next = nullptr);

    // Drafts up to `k` (<= max_draft()) tokens for anchor token `anchor` at `anchor_pos` (requires
    // kv_len(slot) >= anchor_pos: every position < anchor_pos ingested). temperature == 0 => greedy; otherwise
    // `*rng_state` seeds the selector's Philox sampler and is advanced. `confidence_cut` > 0 stops the chain once the
    // cumulative draft probability drops below it. Synchronous. Afterwards kv_len(slot) == anchor_pos (the block's
    // speculative KV at >= anchor_pos is garbage until the next ingest rewrites it).
    // [P19-W3] Greedy k > block_size - 1 on a chaining drafter runs the 2-round chain (still ONE launch chain / graph and
    // ONE download); otherwise k is clamped to block_size - 1. The kv_len clamp above covers both rounds' rows.
    // [P23-W3] On a gated drafter (`chain2_p23_active()`, TP == 1 or TP == 2 + P2P head) a greedy k > block_size - 1 runs Round 1
    // (+ the confidence probe), ONE synchronize, and Round 2 (its own graph, second synchronize) only when
    // `qwen4_p23_r2_decide` == Run; otherwise the result is exactly the single-round k1 proposal.
    Status propose_tokens(uint32_t slot, int32_t anchor, uint32_t anchor_pos, uint32_t k, float temperature,
                          uint64_t* rng_state, float confidence_cut, Qwen4DFlashDraft* out,
                          bool ignore_eos = false);

    // [P17-W2] Two-phase GREEDY proposal for a group of slots: `propose_enqueue` queues one slot's whole proposal
    // (step-block H2D from the pinned step ring, the full-proposal HipGraph / eager chain, an async D2H of its
    // `[nk | ids]` block into ITS OWN pinned output slot) on rank 0's stream and returns WITHOUT synchronizing;
    // `propose_collect` does ONE synchronize for every ticket queued since the last collect and decodes all drafts.
    // Why this is race-free: everything is on one in-order stream, so the fixed-address device buffers (`d_step_`,
    // `d_out_pack_`, block scratch) are consumed by proposal i before proposal i + 1 touches them; every host-written
    // pinned slot (step ring, ingest ring, output slots) is distinct per in-flight proposal (<= kMaxPendingProposals,
    // <= kPinStepSlots) and is only read after the collect's synchronize. Graph keys, kernel args and every uploaded byte
    // are the same as `propose_tokens`. Only valid when `propose_deferrable()` (TP == 1, no output multiplier, pinned
    // staging); anything else keeps the synchronous `propose_tokens`.
    static constexpr uint32_t kMaxPendingProposals = 8;
    struct ProposeTicket {
        uint32_t slot = 0, anchor_pos = 0, k = 0, pin_slot = 0;
    };
    // [P18-W3] TP == 2 qualifies too (MAGNETO_Q4_DF_TP2_DEFER_P18, default on) when the on-device P2P head can serve the deepest
    // proposal: the enqueue then launches the PAIRED full-proposal graph (rank 0 + rank 1, no host sync), and the collect
    // synchronizes both ranks. Several proposals in flight stay race-free: the single-buffered P2P payloads are stream-ordered
    // (rank 0 pushes hidden e + 1 only after its merge e, which waited for rank 1's top-16 e; see the P2P section in the .cpp).
    // [P19-W3] The TP == 2 test uses the single-round depth (min(k, block_size - 1)): TP == 2 never chains, so a proposal
    // there is clamped to that depth before it runs.
    bool   propose_deferrable() const noexcept {
        return pin_.valid() && ((tp_ == 1u && cfg_.output_multiplier == 1.0f) ||
                                (qwen4_df_tp2_defer_p18() && p2p_head_ok(std::min<uint32_t>(max_k_, single_round_k()))));
    }
    // Same, for one proposal of depth `k` (what `propose_enqueue` actually requires).
    bool   propose_deferrable_k(uint32_t k) const noexcept {
        return pin_.valid() && ((tp_ == 1u && cfg_.output_multiplier == 1.0f) ||
                                (qwen4_df_tp2_defer_p18() && p2p_head_ok(std::min<uint32_t>(k, single_round_k()))));
    }
    Status propose_enqueue(uint32_t slot, int32_t anchor, uint32_t anchor_pos, uint32_t k, float confidence_cut,
                           bool ignore_eos, ProposeTicket* ticket);
    // `outs[i]` receives the draft of `tickets[i]` (value-initialised first). Drains the pending queue even on error.
    Status propose_collect(std::span<const ProposeTicket> tickets, std::span<Qwen4DFlashDraft> outs);

    // [P25] When on, every GREEDY single-round `propose_tokens` (also Round 1 of a gated P23 proposal) also downloads the
    // merged top-16 table `cand_ids_dev_` / `cand_base_dev_` ([k, 16], rank 0; written by the direct, P2P and host-merge heads
    // alike) into `Qwen4DFlashDraft::cand_*` behind the SAME synchronize (two extra async D2H, no extra sync). The P19 chained
    // proposal (its Round 2 overwrites the table rows) and the deferred enqueue / collect path report cand_rows = 0.
    void     set_tree_table_p25(bool on) noexcept { tree_tab_ = on; }
    bool     tree_table_p25() const noexcept { return tree_tab_; }

    // Short-vocab drafter head (`COMMON_IDS = 98304` + rare-token EMA fallback from `cheaper-rounds.patch`).
    // Knob: `MAGNETO_Q4_DF_SHORT_VOCAB` (default 1, "0" disables). Caller toggles per-request based on `Qwen4RareTokenEma`.
    static constexpr uint32_t kCommonVocabIds = 98304u;
    void     set_short_vocab(bool on) noexcept { short_vocab_req_ = on; }
    bool     short_vocab_requested() const noexcept { return short_vocab_req_; }
    bool     last_short_vocab() const noexcept { return short_vocab_run_; }

    // SampledWindow (T > 0) candidate fetch: runs the drafter block + lm_head top-16 (honouring short-vocab when active)
    // and downloads the raw `[k, 16]` candidate IDs & pre-softcap logits into `out->cand_ids` / `out->cand_logits` (`out->cand_rows = k`).
    // Does not touch the T == 0 greedy selector / P2P / tree paths.
    Status   propose_sampled_cands(uint32_t slot, int32_t anchor, uint32_t anchor_pos, uint32_t k,
                                   Qwen4DFlashDraft* out);

    // Keyed Gumbel-Max stochastic DFlash-2 proposal (`MAGNETO_SPEC_GUMBEL_KEYED=1`, opt-in default OFF):
    // Scores top-K candidates with `logit / T + 0.7f * g(key(seq_seed, anchor_pos + 1 + d), tok)` and writes
    // ids + post-Gumbel margin confidences into `out`. MUST be verified compare-only via `spec_verify_chain_keyed`
    // (NEVER passed to `spec_reject_step`!).
    Status   propose_gumbel_keyed(uint32_t slot, int32_t anchor, uint32_t anchor_pos, uint32_t k,
                                  float temperature, uint64_t seq_seed, bool ignore_eos, Qwen4DFlashDraft* out);

    // Clamps kv_len to `committed_len` (ring entries >= it are simply rewritten by the next ingest).
    void     rollback_slot(uint32_t slot, uint32_t committed_len) noexcept;
    void     reset_slot_index(uint32_t slot) noexcept { rollback_slot(slot, 0u); }
    uint32_t kv_len(uint32_t slot) const noexcept { return slot < slots_.size() ? slots_[slot].kv_len : 0u; }
    void     note_verify(uint32_t slot, uint32_t proposed, uint32_t accepted) noexcept;

    // ---------------- prompt-lookup bypass (Phase 12 [12-4]) ----------------
    // The engine found a strict 4-gram prompt-lookup draft (`qwen4_pl4_lookup`) for the anchor at `anchor_pos` and will
    // NOT call `propose_tokens` this step. Host-only, no GPU work. Returns false (and changes nothing) when the draft KV
    // does not cover [0, anchor_pos) -- the precondition `propose_tokens` enforces -- in which case the caller must
    // treat it like a failed proposal.
    //
    // AUDIT: what a skipped GPU proposal leaves undone, and why nothing downstream depends on it.
    //  1. Per-slot HOST state is `kv_len` and nothing else. This drafter has no accepted-token ring, no pending-ingest
    //     queue and no cached anchor / hidden state (there is no `on_accepted`; `on_verify` / `note_verify` only bump
    //     counters). The draft KV is built exclusively from TARGET taps by `ingest_rows`, which the engine issues after
    //     every forward for the processed rows [anchor, d_0 .. d_{a-1}] regardless of who drafted them. So the context
    //     a later GPU proposal attends is identical whether earlier steps were drafted by the GPU or by the lookup.
    //  2. `propose_tokens` ends with `kv_len = min(kv_len, anchor_pos)`. The engine only drafts with
    //     kv_len == anchor_pos (== the slot's seq_len: every ingest ends exactly there), so that clamp is a no-op;
    //     this function still applies the identical precondition + clamp, so the host state after a bypass equals the
    //     state after a GPU proposal.
    //  3. Device KV: the block's speculative K/V rows at [anchor_pos, anchor_pos + block_size) are simply not written.
    //     Only that block's own attention ever reads them. Rows left behind by EARLIER blocks stay harmless for the
    //     usual reason: they sit at positions >= kv_len (ingests are hole-free, so the ingest that advances kv_len
    //     past a row rewrites it first) or alias positions below the window (64 slack rows); no later window reads one.
    //  4. Per-proposal scratch (`d_step_`, `d_out_pack_`, block activations, `pack_k_`, the target logits shards /
    //     top-16 workspaces used by the lm_head projection) is fully rewritten by the next proposal; none carries over.
    //  5. Stream ordering: the proposal's `download_sync` used to be a sync point between the async post-verify ingest
    //     and the next forward. Nothing relied on it: the ingest and the forward's rank-0 work share rank 0's compute
    //     stream (tap rows are consumed before the forward overwrites them), and `forward_tokens` is synchronous, so the
    //     pinned ingest step ring (>= one entry per slot per step) is drained before the next step's ingests reuse it.
    //  6. T = 0 parity (spec=off == spec=dflash): every draft token, whatever its source, is verified against the
    //     target's own argmax in the same forward and only target tokens are emitted, so the output is independent of
    //     the draft; the lookup only ever supplies ids taken from the slot's own history.
    //  7. Precedent: "a decode step with no GPU proposal while the slot keeps ingesting" is not a new drafter state.
    //     The engine's (B, m) profit gate already produces it on every gated-off / t_dec-refresh step (k == 0), followed
    //     later by normal proposals. The bypass adds no new state transition, only another reason to take that one.
    bool note_propose_bypassed(uint32_t slot, uint32_t anchor_pos, uint32_t num_tokens) noexcept;
    // Verify outcome of a bypassed step (`accepted` = lookup tokens accepted). Counters only.
    void note_bypass_verify(uint32_t accepted) noexcept { stats_.pl_bypass_accepted += accepted; }

    // true: weights loaded directly from safetensors (BF16, or Q8_0 quantized at load time, see weights_q8()); false: FITQ.
    bool        weights_bf16() const noexcept { return bf16_weights_; }
    // true: qkv / o / gate+up / down / conv kernel projections run as Q8_0 g32 (MAGNETO_Q4_DFLASH_Q8, default on).
    bool        weights_q8() const noexcept { return q8_; }
    // [P14-W3] true: the q8_ linears are Q4_0 g32 instead (MAGNETO_Q4_DFLASH_Q4, default on; conv kernel projections
    // only when their K passes `k_dflash_q8::q4_shape_supported`, else they stay Q8_0).
    bool        weights_q4() const noexcept { return q4_; }
    // "q4_0" / "q8_0": load-time quantized (safetensors OR `.fitq` via MAGNETO_Q4_DFLASH_FITQ_Q4); else "bf16" | "fitq".
    const char* weights_tier() const noexcept {
        return q8_ ? (q4_ ? "q4_0" : "q8_0") : (bf16_weights_ ? "bf16" : "fitq");
    }
    // [P14-W3] TP == 2: the on-device P2P head exchange (+ paired full-proposal HipGraph) is set up.
    bool        p2p_head_enabled() const noexcept { return p2p_; }
    // [P29W5] TP == 2 sharded body resources are up (MAGNETO_Q4_DF_TP2_BODY_P29W5 at create); paired greedy proposals then run
    // it whenever the knob (or its test override) is on at proposal time and the P2P head is still up.
    bool        tp2_body_ready() const noexcept { return tp2_ready_; }
    // [P32] the sharded body reduces o_proj / down partials in F32 (MAGNETO_Q4_DF_TP2_F32_AR_P32 latched at create; false if !ready).
    bool        tp2_f32_ar_p32() const noexcept { return tp2_ready_ && tp2_f32ar_; }
    // [P29W5] The last run_block issued the sharded body (diagnostics / tests).
    bool        last_tp2_body() const noexcept { return tp2_run_; }
    // [P30W2] create kept the rank-0 body: FITQ -> Q4_0 linears, non-EXL3 target, MAGNETO_Q4_DF_TP2_BODY_FITQ_P30W2 off
    // ([P31W1] and MAGNETO_Q4_DF_TP2_BODY_FITQ_P31 off).
    bool        tp2_body_kept_fitq_q4_p30w2() const noexcept { return tp2_fitq_kept_; }

    // [P29W2] Target exact argmax head for the greedy head (MAGNETO_Q4_DF_HEAD_GREEDY_P29W2, qwen4_dflash_q8.hpp (5)). Contract:
    // rank `rank`'s vocab shard, launched on `stream` (== the graph's rank-`rank` compute stream, hipStream_t as void*; device
    // `rank` is current when it is called), `x_bf16` = [M, H] BF16 final-normed rows already resident on rank `rank`; writes M
    // rank-LOCAL int32 ids in [0, vocab_shard_size) to `out_ids_i32` and the M matching raw F32 logits (before
    // output_multiplier / softcap; ties -> lower id) to `out_vals_f32`, both on rank `rank`. Launches only: no host sync, no
    // allocation, graph-capturable (it is captured into the proposal graphs). M <= block_size.
    // Unbound => `Qwen4Graph::project_lm_head_argmax_exl3_rank(r, hidden, M, ids, vals)` when that API exists (same contract,
    // HasExl3RankArgmax in qwen4_dflash.cpp), MAGNETO_EXL3_DFLASH_HS is on and the target's EXL3 HeadScreen tables are built.
    // Bind it once at startup, before the first proposal (captured graphs keep the callee they were captured with).
    using ArgmaxProjectFn = std::function<Status(uint32_t rank, void* stream, const void* x_bf16, void* out_ids_i32,
                                                 void* out_vals_f32, uint32_t M)>;
    void        set_argmax_project_fn(ArgmaxProjectFn fn);
    bool        has_argmax_project_fn() const noexcept { return static_cast<bool>(argmax_project_fn_); }
    // [P29W2] Head variant (kQ4DfHead*P29W2) of the last full proposal run_block issued (diagnostics / tests).
    uint32_t    last_head_p29w2() const noexcept { return head_p29w2_; }

    const Qwen4DFlashConfig& config() const noexcept { return cfg_; }
    const Qwen4DFlashOptions& options() const noexcept { return opts_; }
    const Qwen4DFlashStats&  stats() const noexcept { return stats_; }
    uint64_t weight_vram_bytes() const noexcept { return weight_bytes_; }
    uint64_t scratch_vram_bytes() const noexcept { return scratch_bytes_; }

    // Prefix cache ring export/import (rank 0 only).
    uint64_t prefix_kv_bytes(uint32_t token_count) const noexcept {
        const uint32_t rows = std::min<uint32_t>(token_count, kKvRingCap);
        return uint64_t(cfg_.num_layers) * 2u * uint64_t(rows) * cfg_.num_kv_heads * cfg_.head_dim * 2u;
    }
    Status   export_slot_kv(uint32_t slot, uint32_t token_count, const PinnedBuffer& stage,
                            std::vector<uint8_t>* out) const;
    Status   import_slot_kv(uint32_t slot, uint32_t token_count, const PinnedBuffer& stage,
                            std::span<const uint8_t> bytes);

private:
    // One matrix on rank 0: FITQ (t6 packed; `rot_in` from the record, `rot_out` normally 1) or BF16 (safetensors).
    struct FLin {
        DeviceBuffer    payload, s_row, sign_in, out_signs;
        // BF16 only: the dense `[*, cols]` BF16 matrix this linear lives in -- its own `payload`, or the layer's
        // stacked q|k|v buffer -- and its first row inside it. nullptr for FITQ linears.
        const void*     bf16      = nullptr;
        uint32_t        bf16_row0 = 0;
        // Effective `sign_in` pointer: linears referencing the SAME `sign_in` record share the first-loaded copy, so
        // equal pointers <=> identical input rotation (enables the rotate_quant_a8 dedup in `lin`).
        const void*     sign_ptr = nullptr;
        uint32_t        rows = 0, cols = 0, rot_in = 1, rot_out = 1;
        float           unit = 1.0f;
        FitqStorageKind kind = FitqStorageKind::Packed;
        FitqCodeType    code = FitqCodeType::T6;
    };
    // One Q8_0 / Q4_0 g32 matrix (BF16 safetensors source, `q8_` mode): `bits == 8`: int8 `w` [rows, cols];
    // `bits == 4` ([P14-W3]): packed Q4_0 `w` [rows, cols / 2] (superblock layout). Both: fp16 `s`, rows * cols / 32
    // halves ([rows, G] for Q8_0, tiled [rows / 16][G][16] for Q4_0; the byte offset of a 16-aligned row0 is row0 * G * 2
    // in both).
    struct Q8Lin {
        DeviceBuffer w, s;
        uint32_t     rows = 0, cols = 0;
        uint32_t     bits = 8;
        uint64_t     row_bytes() const noexcept { return bits == 4u ? uint64_t(cols) / 2u : uint64_t(cols); }
        bool         valid() const noexcept { return w.valid() && s.valid() && rows != 0u && cols != 0u; }
    };
    struct Layer {
        DeviceBuffer ln1, ln2, q_norm, k_norm;          // BF16 [H] / [H] / [hd] / [hd]
        FLin         q, k, v, o, gate, up, down;
        // [P17-W3] FITQ row-concatenated copies (built once in create()): `qkv_f` = q | k | v ([qd + 2 * kvd, H]) or
        // `kv_f` = k | v only when q differs; `fuse_mode` 0 none, 1 q|k|v, 2 k|v. Originals stay (ingest uses k, v).
        FLin         qkv_f, kv_f;
        uint32_t     fuse_mode = 0;
        DeviceBuffer qkv_bf16;                          // BF16 source only: stacked [q_dim + 2 * kv_dim, H] (q | k | v)
        FLin         a_kp, m_kp;                        // conv kernel projections [2*Kc*G, H]
        DeviceBuffer a_base, m_base;                    // BF16 [2, Kc, H]
        // `q8_` mode: the FLins / qkv_bf16 above stay empty and these hold the quantized matrices instead.
        Q8Lin        qkv8;                              // stacked [q_dim + 2 * kv_dim, H] (q | k | v)
        Q8Lin        o8, gu8, down8, akp8, mkp8;        // gu8 = [2 * I, H]: gate rows then up rows
    };
    struct SlotState {
        uint32_t kv_len = 0;
    };
    struct RankScratch {                                // per TP rank: top-16 of that rank's logits shard
        DeviceBuffer s1_ids, s1_vals, cand_ids, cand_vals;
    };
    // run_block HipGraph cache (rank 0 only). Everything else the body bakes in is fixed per drafter.
    // `full` == 0: block body only (ignore_eos / cut_q are 0); `full` == 1: whole greedy proposal incl. the selector
    // (ignore_eos and the quantized confidence cut `cut_q` in 0.05 steps are baked into the selector launch).
    // [P19-W3] `chain` == 1: the 2-round chained proposal (full == 1, pack_k = total depth > block_size - 1); `splits2` = Round
    // 2's attention splits (0 when not chained).
    // [P23-W3] `chain` == 2: the gated Round-2 graph (prep -> block_body(d_step_r2_) -> head -> selector -> merge; pack_k = k2,
    // `splits` = Round 2's splits, no step-block H2D). `probe` = tau_q + 1 of the Round-1 confidence probe (0 = no probe).
    // [P29W2] `head` = the kQ4DfHead*P29W2 variant the body issued (legacy / hoisted + fused top-16 / greedy argmax); 0 for
    // block-only graphs. Keeps graphs of different head topologies apart when the knob override flips at run time.
    // [P29W5] `tp2` = 1: the paired graphs run the sharded TP == 2 body (`splits` then counts the per-rank heads).
    struct BlockGraphKey {
        uint32_t slot = 0, splits = 0, pack_k = 0, ignore_eos = 0, cut_q = 0, full = 0, chain = 0, splits2 = 0, probe = 0, head = 0;
        uint32_t tp2 = 0, short_vocab = 0;
        bool operator==(const BlockGraphKey&) const noexcept = default;
    };
    // `full` == 2 ([P14-W3], TP == 2 + P2P head): a PAIR of single-device graphs, `exec` on rank 0 and `exec1` on rank 1,
    // captured together and always replayed together (rank 0 first, then rank 1; the only cross-rank sync are the
    // SYSTEM-scope epoch flags of `k_dflash_p2p`).
    struct BlockGraphEntry {
        BlockGraphKey                 key{};
        uint32_t                      seen     = 0;      // eager executions so far (warmup before capture)
        bool                          disabled = false;  // capture failed: this key stays eager
        std::unique_ptr<HipGraphExec> exec;
        std::unique_ptr<HipGraphExec> exec1;             // full == 2 only: rank 1's half of the pair
    };
    // [P17-W2] 128 (was 64): batched DFlash2 cycles up to 8+ slots, each with its own (slot, splits, pack_k, ..) keys; a
    // cache sized for c = 1..2 would FIFO-evict and re-capture every proposal.
    static constexpr size_t kMaxBlockGraphs = 128;
    // ingest HipGraph cache (rank 0 only, opt-in). The body bakes slot (ring addresses), row count (kernel selection /
    // grids) and the tap row offset (source pointer); pos0 comes from `d_step_ + 128` (the ingest params).
    struct IngestGraphKey {
        uint32_t slot = 0, rows = 0, tap_row = 0;
        bool operator==(const IngestGraphKey&) const noexcept = default;
    };
    struct IngestGraphEntry {
        IngestGraphKey                key{};
        uint32_t                      seen     = 0;
        bool                          disabled = false;
        std::unique_ptr<HipGraphExec> exec;
    };
    // [P17-W2] 256 (was 64): keys are (slot, rows = accepted + 1, tap_row); the cache never evicts, so a full cache leaves
    // every new key eager. 8 slots x ~8 row counts x a few tap offsets needs headroom (reserved once at startup).
    static constexpr size_t kMaxIngestGraphs = 256;

    // Direct-indexed 64-entry slotless ingest graph cache (`MAGNETO_Q4_DFLASH_INGEST_SLOTLESS=1`, opt-in default OFF):
    // keyed strictly by `rows - 1` in [0..63]; `slot`, `pos0`, and `tap_row` flow via fixed-address device metadata.
    static constexpr size_t kMaxSlotlessIngestGraphs = 64;
    struct SlotlessIngestGraphEntry {
        uint32_t                      seen     = 0;
        bool                          disabled = false;
        std::unique_ptr<HipGraphExec> exec;
    };

    explicit Qwen4DFlashDrafter(Qwen4Graph& g) : g_(g) {}

    Status load_weights(const std::string& fitq_path);
    // BF16 safetensors source: `pread` -> PinnedPool staging -> `hipMemcpyAsync` per tensor (never mmap'ed).
    Status load_weights_safetensors(const Qwen4DFlashSource& src);
    Status alloc_buffers();
    // y[M, rows] = x[M, cols] @ w^T (+ `col_off` columns into a row of `out_stride` elements). Rank-0 stream.
    // `prev_same_x`: the linear issued IMMEDIATELY before this one on the SAME `x` rows (nothing in between rewrote `x`
    // or the a8 / amax / suma scratch). When it has the same (cols, rot_in, effective sign_in) the rotate_quant_a8
    // launch is skipped and its quantized activations are reused (bit-identical); otherwise the full path runs.
    // BF16 linears ignore `prev_same_x` and only write contiguous outputs (`out_stride == rows`, `col_off == 0`).
    Status lin(const FLin& w, const void* x, void* out, uint32_t M, bool out_f32, uint32_t out_stride,
               uint32_t col_off, const FLin* prev_same_x = nullptr);
    // [P17-W3] `lin()` minus the rotate_quant_a8: consumes a8_ / amax_ / suma_ already holding w.cols-wide activations
    // rotated with w.rot_in / w.sign_ptr (e.g. from launch_fitq_swiglu_rot_quant_a8). FITQ linears only.
    Status lin_prequant(const FLin& w, void* out, uint32_t M, bool out_f32, uint32_t out_stride, uint32_t col_off);
    // [P17-W3] FitqLinConcatMeta view of a linear / concatenation of rows of FITQ linears into `dst` (startup only).
    static FitqLinConcatMeta concat_meta(const FLin& w, bool enabled) noexcept;
    Status concat_lins(const FLin& a, const FLin& b, const FLin* c, FLin* dst);
    Status fuse_fitq_layers();
    // Q8_0 linears (`q8_` mode, rank-0 compute stream). `quant_act_q8` quantizes x[M, K] into the a8_ / a8s_ scratch;
    // `linear_q8` / `swiglu_gu_q8` consume the CURRENT scratch (callers reuse one quantization for several linears of
    // the same x). `row0` / `rows` select a row range of a stacked matrix (whole 16-row tiles).
    Status quant_act_q8(const void* x, uint32_t M, uint32_t K);
    Status linear_q8(const Q8Lin& w, uint32_t row0, uint32_t rows, void* out, uint32_t M);
    Status swiglu_gu_q8(const Q8Lin& gu, void* mid, uint32_t M);

    // Uploads the block ids + step params (one H2D), then runs either the 5 drafter layers (`full == false`; the
    // final-norm rows 1..pack_k_ land packed in `h_final_[0..pack_k_)`) or the ENTIRE greedy proposal
    // (`full == true`, TP == 1: block body + selector projection + lm_head + top-16 + candidate_selector, results in
    // `d_out_pack_`) on rank 0 (HipGraph replay when enabled). `cut_q` = confidence cut in 0.05 steps (full only).
    // [P19-W3] `chain` == 1: the 2-round chained proposal (requires `full`, TP == 1; pack_k_ = total depth).
    // [P23-W3] `chain` == 2: the gated Round-2 graph (requires `full` and chain2_p23_; pack_k_ = k2; `anchor_pos` = Round 1's;
    // no step-block H2D: d_step_r2_ is written on device by the prep kernel). `probe_q` (> 0 only with chain == 0 && full):
    // append the Round-1 confidence probe (selector with cum_cut = (probe_q - 1) * 0.05 into d_out_r2_).
    // [P29W2] `greedy_ok` == false keeps the greedy argmax head off for this proposal (the gated P23 / P27 Round 1).
    Status run_block(uint32_t slot, int32_t anchor, uint32_t anchor_pos, bool full, bool ignore_eos, uint32_t cut_q,
                     uint32_t chain = 0u, uint32_t probe_q = 0u, bool greedy_ok = true);
    // The graph-capturable rank-0 body of run_block (reads anchor_pos / ids from the step block `step_dev` -- d_step_, or
    // [P19-W3] d_step_r2_ for chained Round 2; launches only). The last layer packs rows 1..pack_k into h_final_.
    Status block_body(uint32_t slot, uint32_t anchor_pos, uint32_t splits, const void* step_dev, uint32_t pack_k);
    // Graph-capturable greedy full proposal on rank 0 (TP == 1, output_multiplier == 1): block_body + selector
    // projection + head_and_top16 + candidate_selector launch.
    Status proposal_body(uint32_t slot, uint32_t anchor_pos, uint32_t splits, bool ignore_eos, uint32_t cut_q);
    // [P19-W3] Graph-capturable 2-round chained proposal (TP == 1): Round 1 (== proposal_body at k1 = B - 1) -> prep ->
    // Round 2 (k2 = pack_k_ - k1 rows, step block d_step_r2_, output d_out_r2_) -> merge into d_out_pack_.
    Status chain2_body(uint32_t slot, uint32_t anchor_pos, uint32_t splits, uint32_t splits2, bool ignore_eos, uint32_t cut_q);
    // [P23-W3] Graph-capturable gated Round 2 (see the P23 notes): prep -> block_body(d_step_r2_, pack_k_) -> selector projection
    // -> head_and_top16 -> selector (d_out_r2_) -> merge into d_out_pack_ (total depth k1 + pack_k_). `anchor_pos` = Round 1's.
    Status r2_body(uint32_t slot, uint32_t anchor_pos, uint32_t splits2, bool ignore_eos, uint32_t cut_q);
    // [P23-W3] The Round-1 confidence probe: selector over the current [k1, 16] candidates with cum_cut = probe_cut into d_out_r2_.
    void   launch_probe(uint32_t k1, uint32_t anchor_pos, bool ignore_eos, float probe_cut);
    uint32_t single_round_k() const noexcept { return cfg_.block_size >= 2u ? cfg_.block_size - 1u : 1u; }
    // Attention splits of a block at `anchor_pos` (same bucketed selector as the kernel-side eager choice).
    uint32_t block_splits(uint32_t anchor_pos) const noexcept;
    Status head_and_top16(uint32_t k);
    // [P14-W3] TP == 2 P2P head exchange. `init_p2p` (create) allocates and zeroes the fine-grained receive buffers /
    // ctrl words (keeps `p2p_` false when anything is missing: then the host merge stays in use). `p2p_head_ok(k)`: the
    // per-rank EXL3 top-16 head can serve `k` rows. `head_and_top16_p2p` enqueues, graph-capturable and without any host
    // sync, on BOTH ranks: rank 0 pushes the k final-normed rows -> rank 1 waits, runs its lm_head top-16 and pushes it
    // back -> rank 0 runs its own top-16, waits and merges into `cand_ids_dev_` / `cand_base_dev_`. Every wait is enqueued
    // only after its matching push, so an enqueue failure can never leave a kernel spinning; it turns P2P off for good.
    Status init_p2p();
    bool   p2p_head_ok(uint32_t k) const noexcept;
    // [P29W2] `hid_pushed`: rank 0 already pushed h_final_[0, k) (`p2p_push_hidden`, hoisted before sel_proj_). With
    // head_p29w2_ != legacy rank 0's wait + merge is the fused single launch.
    // [P29W4] (1B) `sel` != nullptr (only with head_p29w2_ != legacy): rank 0's wait + merge + candidate selector is ONE launch
    // (`k_dflash_p29w4::launch_dflash_p2p_wait_merge_select_p29w4`) writing `sel`'s packed output; the caller then skips
    // launch_select.
    Status head_and_top16_p2p(uint32_t k, bool hid_pushed = false, const k_dflash_p29w4::DfSelArgsP29W4* sel = nullptr);
    // [P29W2] rank 0: push h_final_[0, k) to rank 1 (posts rank 1's hidden epoch); failure => p2p_fail. Leaves device 0 current.
    Status p2p_push_hidden(uint32_t k);
    // [P29W2] selector projection + top-16 head (+ the TP == 2 hoist when head_p29w2_ != legacy and the P2P head serves k):
    // the one sequence proposal_body / chain2_body / r2_body / the eager propose path issue before the selector.
    Status sel_and_top16(uint32_t k);
    // [P29W2] Greedy argmax head: per-rank argmax -> (TP == 2: P2P exchange) -> packed selector output in d_out_pack_.
    // Replaces sel_proj_ + head_and_top16 + launch_select of proposal_body (head_p29w2_ == kQ4DfHeadGreedyP29W2 only).
    Status head_greedy(uint32_t k, bool ignore_eos);
    // [P29W2] One rank's argmax (argmax_project_fn_ or the graph's EXL3 argmax head; [P30] or the graph's FITQ exact argmax head
    // `project_lm_head_argmax_fitq_rank`, MAGNETO_Q4_DF_FITQ_ARGMAX_P30); makes device r current first.
    Status call_rank_argmax(uint32_t r, const DeviceView& hidden, uint32_t k, const DeviceView& ids, const DeviceView& vals);
    // [P29W2] The greedy argmax head can serve k rows (bound fn / graph API: EXL3, [P30] or FITQ).
    bool   argmax_head_ready(uint32_t k) const noexcept;
    bool   greedy_tp_ready(uint32_t k) const noexcept;
    // [P29W2] kQ4DfHead*P29W2 variant of a full proposal of depth k (`single_round` = proposal_body path, greedy allowed).
    uint32_t pick_head_p29w2(uint32_t k, uint32_t cut_q, bool single_round) const noexcept;
    Status p2p_fail(const Status& why);
    // [P14-W3b] A paired replay queued rank 0's half but rank 1's launch failed: rank 0's graph pushes the hidden rows and
    // then waits for rank 1's top-16 epoch. Enqueues on rank 1 the matching wait (consumes the hidden epoch) + a top-16
    // push (stale rows; that proposal is discarded) so rank 0's wait completes and both epoch counters stay balanced.
    Status p2p_replay_recover();
    // [P14-W3b] Reads both ranks' ctrl error words (bit 0 = a bounded wait timed out) with a sync D2H each; turns P2P off
    // and returns an error when any is set. Called only when the waits are bounded (`p2p_spin_ != 0`) or on an error
    // path, never on the unbounded hot path.
    Status p2p_check_errors();
    // Graph-capturable draft-KV ingest of one chunk (`dsp` != nullptr => pos0 read from the device step block).
    Status ingest_body(uint32_t slot, uint32_t pos0, uint32_t chunk, uint32_t tap_row, const void* dsp);
    // Single-chunk ingest via the per-(slot, rows, tap_row) HipGraph cache (opt-in).
    Status ingest_graphed(uint32_t slot, uint32_t pos0, uint32_t rows, uint32_t tap_row,
                          const Qwen4DFlashStepHint* next);
    // Slot-independent 64-entry width-keyed ingest body & graphed launcher (`MAGNETO_Q4_DFLASH_INGEST_SLOTLESS=1`).
    Status ingest_body_slotless(uint32_t rows);
    Status ingest_graphed_slotless(uint32_t slot, uint32_t pos0, uint32_t rows, uint32_t tap_row,
                                   const Qwen4DFlashStepHint* next);
    // [P15-W3] Writes the 128 B step block of a proposal (DFlashStepParamsDev + block ids [anchor, mask x (B - 1)], zero
    // tail) into pinned memory: the ONE definition shared by run_block's upload and the ingest-folded upload.
    void   fill_step_block(uint8_t* dst, int32_t anchor, uint32_t anchor_pos) const noexcept;
    // Launches the candidate selector on rank 0's stream, writing the packed `out_pack` block (nullptr => `d_out_pack_`); the
    // anchor (predecessor of draft 0) is block id 0 of `step_dev` (nullptr => `d_step_`).
    // [P29W4] `args_only` != nullptr: fill it with the fused-select view of the SAME arguments and launch nothing.
    void launch_select(uint32_t k, uint32_t anchor_pos, float temperature, uint64_t seed, float cum_cut,
                       bool ignore_eos, const void* step_dev = nullptr, void* out_pack = nullptr,
                       k_dflash_p29w4::DfSelArgsP29W4* args_only = nullptr);
    // [P29W4] (1B) `sel_and_top16(k)` + (device 0 current) + `launch_select(...)` with the SAME arguments: when
    // MAGNETO_Q4_DF_SEL_FAST_P29W4 is on, the TP == 2 hoisted P2P head serves k (head_p29w2_ != legacy) and the selector call is
    // greedy with k <= 8 / top_k 16 (`k_dflash_p29w4::p29w4_sel_fast_supported`), the rank-0 wait + merge and the selector are
    // ONE launch; otherwise exactly the legacy sequence. Same bytes in cand_ids_dev_ / cand_base_dev_ / the packed output.
    // Leaves device 0 current on success.
    Status sel_top16_select(uint32_t k, uint32_t anchor_pos, float temperature, uint64_t seed, float cum_cut, bool ignore_eos,
                            const void* step_dev = nullptr, void* out_pack = nullptr);

    // ---- [P29W5] TP == 2 sharded body (see the MAGNETO_Q4_DF_TP2_BODY_P29W5 notes above Qwen4DFlashConfig) ----
    struct Tp2P29W5;  // per-rank shard weights / half rings / workspaces / AllReduce pair (defined in qwen4_dflash.cpp)
    struct Tp2DeleterP29W5 {  // out-of-line deleter: the header never needs the complete type
        void operator()(Tp2P29W5* p) const noexcept;
    };
    // create(), after init_p2p(): builds everything when TP == 2, the P2P head is up, the knob is on and the geometry fits; any
    // failure leaves the sharded body off (logged) and the drafter fully functional.
    Status init_tp2_p29w5();
    Status tp2_build_p29w5(Tp2P29W5& t);
    // The drafter block of one proposal: `block_body` (rank 0) or, when tp2_run_, the sharded body on both ranks (leaves device 0
    // current). Same arguments as block_body; `step_dev` is rank 0's step block (rank 1 reads its own uploaded params).
    Status block_any(uint32_t slot, uint32_t anchor_pos, uint32_t splits, const void* step_dev, uint32_t pack_k);
    // Rank r's half of the sharded block (launches only, graph-capturable, device r current on return). `*n_ar` counts the
    // AllReduces enqueued so a failure can be balanced on the other rank.
    Status tp2_body_p29w5(uint32_t r, uint32_t slot, uint32_t anchor_pos, uint32_t splits, const void* step_dev, uint32_t pack_k,
                          uint32_t* n_ar);
    // One BF16 [B, H] AllReduce on rank r (in may alias out exactly).
    Status tp2_ar_p29w5(uint32_t r, const void* in, void* out);
    // `count` zero-contribution AllReduces on rank r: completes a peer's pending AllReduces after a partial enqueue failure.
    // [P32] `first_epoch` = the body's AllReduce index of the first balancing call (epoch 0 = BF16 block input; with tp2_f32ar_ every
    // later epoch is an F32 -> BF16 reduction): each balancing call must use the dtype / size the peer used for that epoch.
    Status tp2_balance_p29w5(uint32_t r, uint32_t count, uint32_t first_epoch = 0u);
    // [P32] one AllReduce of the body: epoch 0 / !tp2_f32ar_ => BF16 [B, H] in -> out; else F32 partial `in` -> BF16 `out`.
    Status tp2_ar_epoch_p32(uint32_t r, uint32_t epoch, const void* in, void* out);
    // Rank 1's step params (anchor_pos) for the next pair: one 64 B H2D on rank 1's stream (pinned ring on device 1).
    Status tp2_upload_step1_p29w5(uint32_t anchor_pos);
    // Mirrors ring rows [row0, row0 + n) (mod kKvRingCap, n <= kKvRingCap) of `slot`'s full rank-0 ring into both half rings.
    Status tp2_mirror_p29w5(uint32_t slot, uint32_t row0, uint32_t n);
    // Per-rank attention split count of a sharded block at `anchor_pos`.
    uint32_t tp2_block_splits(uint32_t anchor_pos) const noexcept;

    Qwen4Graph&         g_;
    Qwen4DFlashOptions  opts_;
    Qwen4DFlashConfig   cfg_;
    uint32_t            max_k_ = 1, tp_ = 1, num_slots_ = 0, ingest_rows_cap_ = 0, pack_k_ = 0;
    int32_t             eos_token_ = -1;
    uint64_t            weight_bytes_ = 0, scratch_bytes_ = 0;

    // weights (rank 0)
    FLin                fc_, sel_proj_;
    Q8Lin               fc8_;                            // optional Q8_0 fc [H, num_taps * H] (`.fitq` source + q8_ only)
    DeviceBuffer        hidden_norm_, final_norm_, pred_cb_, succ_cb_;
    std::vector<Layer>  layers_;

    // KV rings: [num_slots, num_layers, 2 (k|v), kKvRingCap, kv_dim] BF16
    DeviceBuffer        kv_slab_;
    uint64_t            slot_bytes_ = 0, plane_bytes_ = 0;

    // rank-0 workspaces
    DeviceBuffer        a8_, amax_, suma_;               // FITQ activation quantization scratch (a8_ also: Q8_0 int8 acts)
    DeviceBuffer        a8s_;                            // Q8_0 f32 activation group scales [Mpad / 16][K / 32][16]
    DeviceBuffer        splitk_;                         // FITQ dense SIMT Split-K int32 partials (>= 2 MiB)
    DeviceBuffer        h_ctx_, kv_ingest_;              // ingest: [chunk, H] / [chunk, 2 * kv_dim]
    DeviceBuffer        x_[2], n_, dyn_, c_, qkv_, q_rot_, attn_ml_, attn_acc_, attn_out_, o_out_, mid_, up_, h_final_;
    DeviceBuffer        dyn2_;                           // [P23-W3] MEGA: MLP conv kernels (attention ones stay in dyn_)
    DeviceBuffer        sel_proj_f32_;                   // [block, selector_rank] F32
    // [P29W4] (1A) self-resetting split-arrival counters of the one-pass block attention (u32, zeroed once at create; every
    // completed launch leaves them zero). `attn_cnt_cap_p29w4_` = k_dflash_p29w4::p29w4_attn_counters_needed(num_q_heads).
    DeviceBuffer        attn_cnt_p29w4_;
    uint32_t            attn_cnt_cap_p29w4_ = 0;
    // Fixed-address step block: [0, 64) DFlashStepParamsDev | [64, 128) I32 block ids [anchor, mask x (B - 1)] |
    // [P15-W3] [128, 192) DFlashStepParamsDev of a graphed ingest (pos0; formerly the separate `d_ing_step_`), so ONE
    // H2D can refresh both the ingest params and the next proposal's step block.
    DeviceBuffer        d_step_;
    // [P15-W3] Host mirror of what the LAST enqueued H2D left in d_step_[0, 128) (stream order on rank 0 == what every
    // later kernel / graph replay on that stream reads). Invalidated before every upload, set after a successful one.
    struct StagedStep {
        bool     valid      = false;
        int32_t  anchor     = 0;
        uint32_t anchor_pos = 0;
    };
    StagedStep          staged_step_{};
    // [P15-W3] Per-rank pinned staging (allocated on THAT rank's device) for the host top-16 merge: async D2H of
    // cand ids | vals, then ONE synchronize per rank.
    std::array<PinnedBuffer, kQ4MaxTpRanks> pin_dl_{};
    // Selector output, ONE contiguous block (single download_sync):
    // [uint32 nk | int32 ids[kMaxDraftTokens] | float probs[kMaxDraftTokens]].
    DeviceBuffer        d_out_pack_;
    // [P19-W3] chained Round 2: its own step block [DFlashStepParamsDev | ids | u32 run_r2 @ 128] (written ON DEVICE by the
    // prep kernel only) and its own packed selector output (merged into d_out_pack_ on device).
    DeviceBuffer        d_step_r2_, d_out_r2_;
    bool                tree_tab_ = false;               // [P25] fetch the top-16 table with greedy proposals
    bool                chain2_ = false;                 // knob at create && TP == 1 && output_multiplier == 1
    bool                chain2_p23_ = false;             // [P23-W3] gated chain (knob at create, TP 1 / 2); chain2_ then false
    bool                chain2_p27_ = false;             // [P27-A] the gated chain is P27's (host-table Round-2 decision, no probe)
    float               p27_tau_    = kQ4P27DefTauChain2;  // [P27-A] Round-2 cumulative-confidence threshold (read at create)
    uint32_t            p23_probe_q_ = 0;                // [P23-W3] tau quanta + 1 of the Round-1 probe (read at create)
    bool                fuse_p19_ = false;               // fused ingest RoPE / ring write (kv_ingest_ sized per layer)
    DeviceBuffer        cand_ids_dev_, cand_base_dev_;    // [block, 16] I32 / F32 on rank 0 (selector inputs)
    std::vector<RankScratch> rs_;                        // per rank
    PinnedBuffer        pin_;                            // 4 KiB staging (step-block ring, merged candidates)
    uint32_t            step_ring_ = 0;                  // rotating pinned step-block slot
    uint32_t            pend_n_    = 0;                  // [P17-W2] proposals enqueued and not yet collected
    bool                use_block_graphs_ = false;       // graph opts && !MAGNETO_Q4_DFLASH_GRAPH=0
    bool                use_ingest_graphs_ = false;      // use_block_graphs_ && !MAGNETO_Q4_DFLASH_INGEST_GRAPH=0
    bool                bf16_weights_ = false;           // weights came from safetensors (BF16 on disk)
    bool                q8_           = false;           // ... and the big linears were quantized to Q8_0 g32 at load
    bool                q4_           = false;           // ... to Q4_0 g32 instead ([P14-W3], MAGNETO_Q4_DFLASH_Q4)
    uint32_t            ing_ring_ = 0;                   // rotating pinned ingest-step slot

    // [P14-W3] TP == 2 P2P head exchange (see `init_p2p`).
    bool                p2p_ = false;
    uint64_t            p2p_spin_ = 0;                   // spin bound of the waits (graph options' p2p_spin_limit; 0 = forever)
    DeviceBuffer        p2p_hid_recv_;                   // rank 1, fine-grained: [flag line | B x H BF16]
    DeviceBuffer        p2p_top_recv_;                   // rank 0, fine-grained: [flag line | ids B x 16 | vals B x 16]
    std::array<DeviceBuffer, 2> p2p_ctrl_{};             // per rank, plain VRAM: u64 [pushed, consumed, error]
    bool                p2p_orphan_wait_ = false;        // a rank-0 wait may lack its push (recovery failed): never sync on it
    // [P29W2] greedy argmax head (see set_argmax_project_fn) + the head variant of the proposal being built (run_block sets it
    // before the body / key, like pack_k_). The TP == 2 argmax return rides the top-16 epoch channel (p2p_top_recv_ parity
    // slots), so it needs no buffer of its own.
    ArgmaxProjectFn     argmax_project_fn_;
    uint32_t            head_p29w2_ = 0;

    // host scratch (reserved in create)
    std::vector<int32_t> h_ids_[kQ4MaxTpRanks];
    std::vector<float>   h_vals_[kQ4MaxTpRanks];
    std::vector<int32_t> m_ids_;
    std::vector<float>   m_vals_;
    std::vector<std::pair<float, int32_t>> m_pairs_;

    std::vector<SlotState> slots_;
    Qwen4DFlashStats       stats_;

    // [P29W5] sharded TP == 2 body (null unless tp2_ready_). Declared before the graph caches: graphs die first.
    std::unique_ptr<Tp2P29W5, Tp2DeleterP29W5> tp2_;
    bool tp2_ready_ = false;  // resources built at create (half rings are mirrored on every ingest)
    bool tp2_run_   = false;  // the proposal run_block is building runs the sharded body
    // [P30W2] the sharded body was built for (tp2_fitq_q4_) / kept off on (tp2_fitq_kept_) a FITQ-sourced Q4_0 drafter.
    bool tp2_fitq_q4_   = false;
    bool tp2_fitq_kept_ = false;
    // [P32] MAGNETO_Q4_DF_TP2_F32_AR_P32 latched at create (the AllReduce payload / F32 partial buffers are sized by it).
    bool tp2_f32ar_ = false;

    // Short-vocab head (`COMMON_IDS = 98304`) & host-RAM `embed_tokens` HipGraph staging.
    bool         short_vocab_req_ = true;
    bool         short_vocab_run_ = false;
    DeviceBuffer d_embed_in_;    // [B, H] BF16 fixed-address input when g_.embed_host_enabled()
    PinnedBuffer pin_embed_;     // [kPinStepSlots, B, H] BF16 H2D staging ring when g_.embed_host_enabled()

    // Slotless 64-entry ingest graph cache resources (allocated only when `MAGNETO_Q4_DFLASH_INGEST_SLOTLESS=1`).
    bool         slotless_ingest_   = false;
    DeviceBuffer d_slotless_ing_args_;   // 64 B fixed-address DFlashSlotlessIngestArgsDev
    DeviceBuffer d_slotless_taps_;       // [<=64, num_taps * H] BF16 gathered tap rows
    PinnedBuffer pin_slotless_ing_;      // 64 rotating 64 B H2D staging slots
    uint32_t     slotless_ing_ring_ = 0;

    // Declared last: graph execs are destroyed before any buffer they reference.
    std::vector<BlockGraphEntry>                                           block_graphs_;
    std::vector<IngestGraphEntry>                                          ingest_graphs_;
    std::array<SlotlessIngestGraphEntry, kMaxSlotlessIngestGraphs>         slotless_ingest_graphs_{};
};

// Rare-token EMA tracker (`cheaper-rounds.patch`): switches DFlash-2 head from COMMON_IDS (98304) to full vocab when rare > 0.03.
struct Qwen4RareTokenEma {
    static constexpr uint32_t kCommonIds = Qwen4DFlashDrafter::kCommonVocabIds;
    static constexpr float    kAlpha     = 0.03f;
    static constexpr float    kThreshold = 0.03f;

    float ema = 0.0f;

    void reset() noexcept { ema = 0.0f; }
    void observe(int32_t token_id) noexcept {
        const float is_rare = (token_id < 0 || static_cast<uint32_t>(token_id) >= kCommonIds) ? 1.0f : 0.0f;
        ema += kAlpha * (is_rare - ema);
    }
    bool needs_full_vocab() const noexcept { return ema > kThreshold; }
};

bool qwen4_df_short_vocab_enabled() noexcept;
void qwen4_set_df_short_vocab_override_for_test(int mode) noexcept;

} // namespace magneto::qwen4
