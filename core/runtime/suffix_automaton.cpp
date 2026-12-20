// core/runtime/suffix_automaton.cpp — `ISpecDrafter` wrapper (spec.hpp) around the Stage-0 CPU suffix automaton.
// The automaton itself (`SuffixAutomaton`, stop-id truncation, hysteresis) is `armature::cache`; this TU only
// adapts it to magneto's per-slot `ISpecDrafter` contract (HipStream / SlotHandle live here, never in armature).

#include "suffix_automaton.hpp"

#include <algorithm>
#include <cstdint>
#include <memory>
#include <span>
#include <utility>
#include <vector>

#include "armature/cache.hpp"

namespace magneto {

namespace {

// ISpecDrafter wrapper: one automaton per slot index (grown on demand), host-side proposals only.
class SuffixAutomatonDrafter final : public ISpecDrafter {
public:
    SuffixAutomatonDrafter(const SpecConfig& cfg, std::vector<int32_t> stop_ids)
        : cfg_(cfg), stop_ids_(std::move(stop_ids)) {}

    DrafterKind kind() const noexcept override { return DrafterKind::SuffixAutomaton; }

    uint32_t max_draft() const noexcept override {
        return std::min<uint32_t>(std::max<uint32_t>(1u, cfg_.suffix_max_k), kMaxDraftTokens);
    }

    Status ingest(HipStream& /*stream*/, const DrafterIngest& in) override {
        if (!in.slot.valid()) {
            return Status::Err(ErrorCode::InvalidArgument, "SuffixAutomatonDrafter::ingest: invalid slot");
        }
        SuffixAutomaton* sa = automaton_for(in.slot.slot_index);
        if (sa == nullptr) {
            return Status::Err(ErrorCode::InvalidArgument, "SuffixAutomatonDrafter::ingest: slot index too large");
        }
        if (in.pos0 == 0) {
            sa->reset(); // New sequence in this slot.
        }
        if (!in.tokens.empty()) {
            sa->ingest(in.tokens.data(), in.tokens.size());
        }
        return Status::Ok();
    }

    Status propose(HipStream& /*stream*/, const DraftRequest& req, DraftProposal* out) override {
        if (out == nullptr) {
            return Status::Err(ErrorCode::InvalidArgument, "SuffixAutomatonDrafter::propose: null out");
        }
        *out = DraftProposal{};
        if (!req.slot.valid()) {
            return Status::Err(ErrorCode::InvalidArgument, "SuffixAutomatonDrafter::propose: invalid slot");
        }
        SuffixAutomaton* sa = automaton_for(req.slot.slot_index);
        if (sa == nullptr) {
            return Status::Err(ErrorCode::InvalidArgument, "SuffixAutomatonDrafter::propose: slot index too large");
        }
        const uint32_t k = std::min(req.max_k, max_draft());
        if (k == 0) return Status::Ok();
        out->num_draft = sa->propose(out->draft_ids.data(), k);
        for (uint32_t i = 0; i < out->num_draft; ++i) {
            out->draft_probs[i] = 1.0f; // Deterministic CPU draft.
        }
        out->on_device = false;
        return Status::Ok();
    }

    void on_verify(SlotHandle slot, uint32_t proposed, uint32_t accepted) override {
        if (!slot.valid() || slot.slot_index >= automata_.size() || !automata_[slot.slot_index]) return;
        automata_[slot.slot_index]->record_outcome(proposed, accepted);
    }

    void reset_slot(SlotHandle slot) override {
        if (!slot.valid() || slot.slot_index >= automata_.size() || !automata_[slot.slot_index]) return;
        automata_[slot.slot_index]->reset();
    }

private:
    static constexpr uint32_t kMaxSlots = 4096;

    SuffixAutomaton* automaton_for(uint32_t slot_index) {
        if (slot_index >= kMaxSlots) return nullptr;
        if (slot_index >= automata_.size()) automata_.resize(static_cast<size_t>(slot_index) + 1u);
        if (!automata_[slot_index]) {
            automata_[slot_index] = create_suffix_automaton_with_stop(
                cfg_.suffix_min_ngram, cfg_.suffix_confident_match, cfg_.suffix_max_k,
                cfg_.suffix_cooldown_steps, std::span<const int32_t>(stop_ids_));
        }
        return automata_[slot_index].get();
    }

    SpecConfig                                     cfg_;
    std::vector<int32_t>                           stop_ids_;
    std::vector<std::unique_ptr<SuffixAutomaton>>  automata_;
};

} // namespace

std::unique_ptr<SuffixAutomaton> create_suffix_automaton_with_stop(uint32_t min_ngram,
                                                                   uint32_t confident_match,
                                                                   uint32_t max_copy_k,
                                                                   uint32_t cooldown_steps,
                                                                   std::span<const int32_t> stop_token_ids) {
    return armature::cache::create_suffix_automaton(
        min_ngram, confident_match, max_copy_k, cooldown_steps,
        std::vector<int32_t>(stop_token_ids.begin(), stop_token_ids.end()));
}

std::unique_ptr<ISpecDrafter> make_suffix_automaton_drafter_with_stop(const SpecConfig& cfg,
                                                                      std::span<const int32_t> stop_token_ids) {
    return std::make_unique<SuffixAutomatonDrafter>(
        cfg, std::vector<int32_t>(stop_token_ids.begin(), stop_token_ids.end()));
}

std::unique_ptr<ISpecDrafter> make_suffix_automaton_drafter(const SpecConfig& cfg) {
    return make_suffix_automaton_drafter_with_stop(cfg, std::span<const int32_t>{});
}

} // namespace magneto
