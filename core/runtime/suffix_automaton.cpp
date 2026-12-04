// core/runtime/suffix_automaton.cpp — Stage-0 <5 us Online Suffix Automaton Prompt-Lookup Drafter
// Implements `magneto::SuffixAutomaton` (engine.hpp) and the `ISpecDrafter` wrapper (spec.hpp).
// Zero GPU overhead; cascades into the Stage-1 native drafter on miss or hysteresis cooldown.

#include "suffix_automaton.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <memory>
#include <span>
#include <utility>
#include <vector>

namespace magneto {

namespace {

class SuffixAutomatonImpl final : public SuffixAutomaton {
public:
    SuffixAutomatonImpl(uint32_t min_ngram,
                        uint32_t confident_match,
                        uint32_t max_copy_k,
                        uint32_t cooldown_steps,
                        std::vector<int32_t> stop_ids)
        : min_ngram_(std::max<uint32_t>(1u, min_ngram)),
          confident_match_(std::max(min_ngram_, confident_match)),
          max_copy_k_(std::max<uint32_t>(1u, max_copy_k)),
          cooldown_steps_(cooldown_steps),
          stop_ids_(std::move(stop_ids)) {
        reset();
    }

    void reset() override {
        tokens_.clear();
        states_.clear();
        states_.reserve(1024);
        State root{};
        root.len        = 0;
        root.link       = -1;
        root.latest_end = -1;
        root.match_len  = 0;
        root.match_end  = -1;
        states_.push_back(std::move(root));
        last_                     = 0;
        consecutive_full_rejects_ = 0;
        cooldown_remaining_       = 0;
        hysteresis_bonus_         = 0;
    }

    void ingest(const int32_t* tokens, size_t count) override {
        if (!tokens || count == 0) return;
        tokens_.reserve(tokens_.size() + count);
        states_.reserve(states_.size() + count * 2);
        for (size_t i = 0; i < count; ++i) {
            extend(tokens[i]);
        }
    }

    uint32_t propose(int32_t* out_draft_ids, uint32_t max_k) const override {
        if (!out_draft_ids || max_k == 0 || tokens_.empty()) return 0;

        const State& st = states_[static_cast<size_t>(last_)];
        const uint32_t mlen = st.match_len;
        const int64_t  mend = st.match_end;
        if (mend < 0) return 0;

        if (cooldown_remaining_ > 0 && mlen < confident_match_) {
            return 0;
        }
        const uint32_t req_min = min_ngram_ + hysteresis_bonus_;
        if (mlen < req_min) {
            return 0;
        }

        const size_t start = static_cast<size_t>(mend) + 1;
        if (start >= tokens_.size()) {
            return 0;
        }

        uint32_t limit = std::min({max_k, max_copy_k_,
                                   static_cast<uint32_t>(tokens_.size() - start)});
        if (mlen < confident_match_) {
            limit = std::min(limit, std::max<uint32_t>(4u, mlen));
        }

        uint32_t emitted = 0;
        for (uint32_t i = 0; i < limit; ++i) {
            const int32_t tok = tokens_[start + i];
            // Always truncate strictly before a stop (EOS) token.
            if (is_stop(tok)) {
                break;
            }
            out_draft_ids[emitted++] = tok;
        }
        return emitted;
    }

    void record_outcome(uint32_t proposed, uint32_t accepted) override {
        if (proposed == 0) {
            if (cooldown_remaining_ > 0) {
                --cooldown_remaining_;
            }
            return;
        }

        if (accepted == 0) {
            ++consecutive_full_rejects_;
            if (consecutive_full_rejects_ >= 2) {
                cooldown_remaining_ = cooldown_steps_;
                hysteresis_bonus_   = std::min<uint32_t>(hysteresis_bonus_ + 2u, 6u);
            }
        } else {
            consecutive_full_rejects_ = 0;
            cooldown_remaining_       = 0;
            hysteresis_bonus_         = 0;
        }
    }

private:
    struct State {
        uint32_t len        = 0;
        int32_t  link       = -1;
        int64_t  latest_end = -1;
        uint32_t match_len  = 0;
        int64_t  match_end  = -1;

        uint8_t inline_count = 0;
        std::array<std::pair<int32_t, int32_t>, 2> inline_next{};
        std::vector<std::pair<int32_t, int32_t>>   overflow_next;

        int32_t find_next(int32_t c) const noexcept {
            for (uint8_t i = 0; i < inline_count; ++i) {
                if (inline_next[i].first == c) return inline_next[i].second;
            }
            for (const auto& kv : overflow_next) {
                if (kv.first == c) return kv.second;
            }
            return -1;
        }

        void set_next(int32_t c, int32_t target) {
            for (uint8_t i = 0; i < inline_count; ++i) {
                if (inline_next[i].first == c) {
                    inline_next[i].second = target;
                    return;
                }
            }
            for (auto& kv : overflow_next) {
                if (kv.first == c) {
                    kv.second = target;
                    return;
                }
            }
            if (inline_count < 2) {
                inline_next[inline_count++] = {c, target};
            } else {
                overflow_next.emplace_back(c, target);
            }
        }
    };

    bool is_stop(int32_t tok) const noexcept {
        for (int32_t s : stop_ids_) {
            if (s == tok) return true;
        }
        return false;
    }

    void extend(int32_t c) {
        const int64_t pos = static_cast<int64_t>(tokens_.size());
        tokens_.push_back(c);

        const int32_t cur = static_cast<int32_t>(states_.size());
        State cur_st{};
        cur_st.len        = states_[static_cast<size_t>(last_)].len + 1u;
        cur_st.link       = 0;
        cur_st.latest_end = pos;
        cur_st.match_len  = 0;
        cur_st.match_end  = -1;
        states_.push_back(std::move(cur_st));

        int32_t p = last_;
        while (p != -1 && states_[static_cast<size_t>(p)].find_next(c) == -1) {
            states_[static_cast<size_t>(p)].set_next(c, cur);
            p = states_[static_cast<size_t>(p)].link;
        }

        if (p == -1) {
            states_[static_cast<size_t>(cur)].link      = 0;
            states_[static_cast<size_t>(cur)].match_len = 0;
            states_[static_cast<size_t>(cur)].match_end = -1;
        } else {
            const int32_t q = states_[static_cast<size_t>(p)].find_next(c);
            if (states_[static_cast<size_t>(p)].len + 1u == states_[static_cast<size_t>(q)].len) {
                states_[static_cast<size_t>(cur)].link      = q;
                states_[static_cast<size_t>(cur)].match_len = states_[static_cast<size_t>(q)].len;
                states_[static_cast<size_t>(cur)].match_end = states_[static_cast<size_t>(q)].latest_end;
                states_[static_cast<size_t>(q)].latest_end  = pos;
            } else {
                const int32_t clone = static_cast<int32_t>(states_.size());
                State cl = states_[static_cast<size_t>(q)];
                cl.len = states_[static_cast<size_t>(p)].len + 1u;
                const int64_t prev_end = cl.latest_end;
                cl.latest_end = pos;
                states_.push_back(std::move(cl));

                while (p != -1 && states_[static_cast<size_t>(p)].find_next(c) == q) {
                    states_[static_cast<size_t>(p)].set_next(c, clone);
                    p = states_[static_cast<size_t>(p)].link;
                }
                states_[static_cast<size_t>(q)].link        = clone;
                states_[static_cast<size_t>(cur)].link      = clone;
                states_[static_cast<size_t>(cur)].match_len = states_[static_cast<size_t>(clone)].len;
                states_[static_cast<size_t>(cur)].match_end = prev_end;
            }
        }

        last_ = cur;
    }

    uint32_t min_ngram_;
    uint32_t confident_match_;
    uint32_t max_copy_k_;
    uint32_t cooldown_steps_;
    std::vector<int32_t> stop_ids_;

    std::vector<int32_t> tokens_;
    std::vector<State>   states_;
    int32_t              last_                     = 0;
    uint32_t             consecutive_full_rejects_ = 0;
    uint32_t             cooldown_remaining_       = 0;
    uint32_t             hysteresis_bonus_         = 0;
};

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

std::unique_ptr<SuffixAutomaton> SuffixAutomaton::create(uint32_t min_ngram,
                                                         uint32_t confident_match,
                                                         uint32_t max_copy_k,
                                                         uint32_t cooldown_steps) {
    return std::make_unique<SuffixAutomatonImpl>(min_ngram, confident_match, max_copy_k, cooldown_steps,
                                                 std::vector<int32_t>{});
}

std::unique_ptr<SuffixAutomaton> create_suffix_automaton_with_stop(uint32_t min_ngram,
                                                                   uint32_t confident_match,
                                                                   uint32_t max_copy_k,
                                                                   uint32_t cooldown_steps,
                                                                   std::span<const int32_t> stop_token_ids) {
    return std::make_unique<SuffixAutomatonImpl>(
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
