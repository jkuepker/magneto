#pragma once

// include/magneto/spec.hpp — Frozen pure-C++20 `ISpecDrafter` contract (spec §2.3.3)
//
// Drafters:
//   - SuffixAutomaton: arch-agnostic Stage-0 CPU prompt-lookup drafter (<5 us), host-side proposals.
//   - DFlash2:         inkling2 QAT block-diffusion drafter (dflash2-nvfp4-qat / FITQ DFlash2-6.00bpw).
//   - Mtp:             qwen4 native MTP head (`mtp.*`), shares the target lm_head + paired HipGraphs.
//
// The cascade controller (`AdaptiveSpecState`, `cut(r) = clamp(1.34 * sqrt(r), 0.30, 0.80)`) and Mode B
// Plackett-Luce rejection (`norm(max(0, p - q))`) live in `magneto_core_runtime` and are drafter-agnostic.
// GPU drafters write proposals to device buffers (HipGraph-invariant); CPU drafters fill host arrays.

#include "magneto/hip_ctx.hpp"
#include "magneto/state_pool.hpp"
#include "magneto/types.hpp"

#include <array>
#include <cstdint>
#include <memory>
#include <span>
#include <vector>

namespace magneto {

// Max draft tokens in one proposal (== `StepParams::draft_ids` capacity). Suffix automaton <= 16,
// DFlash2 <= 7, MTP K default 1..3. A verify step emits at most `kMaxSpecEmitTokens` tokens.
inline constexpr uint32_t kMaxDraftTokens = 16;

enum class DrafterKind : uint8_t {
    SuffixAutomaton = 0,
    DFlash2         = 1,
    Mtp             = 2,
};

// Newly committed context for one slot, delivered after every accepted step.
struct DrafterIngest {
    SlotHandle               slot;
    std::span<const int32_t> tokens;            // Newly committed token ids (host; used by CPU drafters)
    uint32_t                 pos0        = 0;   // Absolute position of tokens[0]
    uint32_t                 num_commit  = 0;   // Rows committed this step (== tokens.size() normally)
    // GPU drafter inputs produced by the target forward (`ForwardOutputs::drafter_taps`):
    //   inkling2 DFlash2: taps from visits {5, 23, 41, 48}, [rows, 4, 2304] BF16
    //   qwen4 MTP:        hc_hidden_states, [rows, 8192] BF16
    DeviceView               taps;
    uint32_t                 tap_rows    = 0;
    uint32_t                 tap_row_offset = 0; // First accepted row within `taps`
    DeviceView               step_params;       // Fixed-address device StepParams (HipGraph-invariant)
    IStatePool*              pool        = nullptr; // Drafter-owned per-slot regions live in the pool
};

struct DraftRequest {
    SlotHandle  slot;
    int32_t     anchor_token     = 0;    // Last committed (or bonus) token
    uint32_t    anchor_pos       = 0;
    uint32_t    max_k            = 0;    // <= min(max_draft(), kMaxDraftTokens)
    float       temperature      = 0.0f; // 0 = greedy drafting
    uint64_t    rng_seed         = 0;
    bool        ignore_eos       = false;
    bool        tree_mode        = false;
    bool        want_candidates  = false; // Mode B / tree verify: emit top-`cand_top_k` per position
    uint32_t    cand_top_k       = 0;
    float       confidence_cut   = 0.0f;  // Cascade cumulative-probability cut (0 = disabled)
    DeviceView  step_params;
    IStatePool* pool             = nullptr;
};

struct DraftProposal {
    // Host-side proposal (CPU drafters, or after an explicit download).
    uint32_t                               num_draft = 0;
    std::array<int32_t, kMaxDraftTokens>   draft_ids{};
    std::array<float, kMaxDraftTokens>     draft_probs{};  // q(token); 1.0 for deterministic CPU drafts

    // Device-side proposal (GPU drafters; consumed in-graph by the verify sampler).
    bool       on_device       = false;
    DeviceView dev_draft_ids;     // [max_k] I32
    DeviceView dev_draft_probs;   // [max_k] F32
    DeviceView dev_draft_k;       // [1] U32 actual draft count
    DeviceView dev_cand_ids;      // Optional [max_k, cand_stride] I32
    DeviceView dev_cand_probs;    // Optional [max_k, cand_stride] F32
    uint32_t   cand_stride     = 0;
};

class ISpecDrafter {
public:
    virtual ~ISpecDrafter() = default;

    virtual DrafterKind kind() const noexcept = 0;
    virtual uint32_t    max_draft() const noexcept = 0;   // DFlash2 <= 7, MTP K (default 1..3), suffix <= 16

    // Per-slot state the drafter needs in the pool (e.g. DFlash2 5x2048 KV rings, MTP KV layer).
    // Appended to the model's `StateLayout` before `IStatePool::create()`. Default: none.
    virtual void append_state_regions(std::vector<SlotRegionDesc>* /*regions*/) const {}

    virtual Status ingest(HipStream& stream, const DrafterIngest& in) = 0;
    virtual Status propose(HipStream& stream, const DraftRequest& req, DraftProposal* out) = 0;
    virtual void   on_verify(SlotHandle slot, uint32_t proposed, uint32_t accepted) = 0;

    // Slot lifecycle hooks (default no-op).
    virtual void reset_slot(SlotHandle /*slot*/) {}

    // Captures the drafter's HipGraphs at startup (100.0% hit rate from token 1). Default: nothing to capture.
    virtual Status prewarm_graphs(IStatePool& /*pool*/) { return Status::Ok(); }
};

// Arch-agnostic Stage-0 CPU suffix-automaton drafter (implemented in `core/runtime/`).
std::unique_ptr<ISpecDrafter> make_suffix_automaton_drafter(const SpecConfig& cfg);

} // namespace magneto
