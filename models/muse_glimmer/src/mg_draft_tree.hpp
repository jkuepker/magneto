#pragma once

// models/muse_glimmer/src/mg_draft_tree.hpp — Pure-C++20 DFlash-2 16-node speculative draft tree,
// suffix-automaton ContextCopy proposer, and rare-token EMA tracker for Muse-Glimmer-1.5.
// Ported from enigma-labz `draft-tree.patch`, `context-copy.patch`, and `cheaper-rounds.patch`.
// Zero HIP headers.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <span>
#include <unordered_map>
#include <utility>
#include <vector>

namespace magneto::muse_glimmer {

// ============================================================================
// 1. DFlash-2 Candidate Lattice & 16-Node Draft Tree
// ============================================================================

struct MgDFlashLattice {
    static constexpr uint32_t kCandidates = 16u;
    static constexpr uint32_t kMaxDepth   = 15u;

    uint32_t             depth = 0; // Proposal depths (1..15)
    std::vector<int32_t> cand_ids;  // [depth * 16] candidate token IDs per depth
    std::vector<float>   scores;    // [depth * 16 * 16] transition scores: ((level * 16) + pred_col) * 16 + succ_col
};

struct MgTreeFollowResult {
    std::vector<uint32_t> path;        // Accepted tree node indices (starts with 0, strictly ascending)
    int32_t               next_id = 0; // Bonus/corrected token sampled after path.back()
};

struct MgDFlashTree {
    static constexpr uint32_t kMaxNodes           = 16u;
    static constexpr uint32_t kCandidates         = MgDFlashLattice::kCandidates;
    static constexpr float    kDefaultTemperature = 1.5f;

    std::vector<int32_t>  ids;       // [N] token IDs in verification order; ids[0] is the anchor
    std::vector<int32_t>  parents;   // [N] parents[0] == -1; for i > 0: 0 <= parents[i] < i
    std::vector<uint32_t> depths;    // [N] absolute positions: depths[0] == pos0, depths[i] == depths[parents[i]] + 1
    std::vector<uint32_t> ancestors; // [N] bitmask: ancestors[0] == 1, ancestors[i] == ancestors[parents[i]] | (1u << i)

    uint32_t size() const noexcept { return static_cast<uint32_t>(ids.size()); }

    bool is_linear() const noexcept {
        for (uint32_t i = 1u; i < size(); ++i) {
            if (parents[i] != static_cast<int32_t>(i - 1u)) return false;
        }
        return true;
    }

    static bool is_contiguous_prefix(std::span<const uint32_t> path) noexcept {
        if (path.empty()) return true;
        if (path.front() != 0u) return false;
        return path.back() + 1u == static_cast<uint32_t>(path.size());
    }

    // Builds a linear chain tree [anchor, draft_ids[0], ..., draft_ids[k-1]] starting at pos0.
    static MgDFlashTree from_linear(int32_t anchor, std::span<const int32_t> draft_ids, uint32_t pos0) {
        const uint32_t n = std::min<uint32_t>(kMaxNodes, 1u + static_cast<uint32_t>(draft_ids.size()));
        MgDFlashTree t;
        t.ids.reserve(n);
        t.parents.reserve(n);
        t.depths.reserve(n);
        t.ancestors.reserve(n);
        t.ids.push_back(anchor);
        t.parents.push_back(-1);
        t.depths.push_back(pos0);
        t.ancestors.push_back(1u);
        for (uint32_t i = 1u; i < n; ++i) {
            t.ids.push_back(draft_ids[i - 1u]);
            t.parents.push_back(static_cast<int32_t>(i - 1u));
            t.depths.push_back(pos0 + i);
            t.ancestors.push_back(t.ancestors.back() | (1u << i));
        }
        return t;
    }

    // Builds up to `max_nodes` (1..16) highest-reach nodes from a DFlash-2 candidate lattice,
    // reordered `likeliest_first` so the primary greedy path occupies contiguous rows [0..L-1].
    static MgDFlashTree build(int32_t anchor, const MgDFlashLattice& lattice,
                              uint32_t max_nodes, uint32_t pos0,
                              float temperature = kDefaultTemperature) {
        const uint32_t target_size = std::clamp(max_nodes, 1u, kMaxNodes);
        const uint32_t depth       = std::min<uint32_t>(lattice.depth, MgDFlashLattice::kMaxDepth);
        const float    temp        = (std::isfinite(temperature) && temperature > 0.0f)
                                         ? temperature
                                         : kDefaultTemperature;

        MgDFlashTree out;
        if (depth == 0u || target_size <= 1u ||
            lattice.cand_ids.size() < static_cast<size_t>(depth) * kCandidates ||
            lattice.scores.size() < static_cast<size_t>(depth) * kCandidates * kCandidates) {
            out.ids       = {anchor};
            out.parents   = {-1};
            out.depths    = {pos0};
            out.ancestors = {1u};
            return out;
        }

        struct Choice {
            double   prob = 0.0;
            uint32_t col  = 0u;
        };
        struct FrontierEntry {
            double              chance = 0.0;
            uint32_t            parent = 0u;
            std::vector<Choice> choices;
            uint32_t            rank  = 0u;
            double              reach = 0.0;
        };

        auto make_candidate = [&](uint32_t parent_row, uint32_t level, uint32_t pred_col,
                                  double reach, FrontierEntry* entry) -> bool {
            const size_t id_base    = static_cast<size_t>(level) * kCandidates;
            const size_t score_base = (static_cast<size_t>(level) * kCandidates + pred_col) * kCandidates;

            std::array<float, kCandidates> raw_scores{};
            std::array<bool, kCandidates>  valid{};
            float peak = -std::numeric_limits<float>::infinity();
            uint32_t n_valid = 0u;

            for (uint32_t c = 0u; c < kCandidates; ++c) {
                const int32_t id = lattice.cand_ids[id_base + c];
                const float   sc = lattice.scores[score_base + c];
                if (id < 0 || !std::isfinite(sc)) continue;
                // Deduplicate identical token IDs at the same level if a synthetic lattice contains them.
                bool dup = false;
                for (uint32_t prev = 0u; prev < c; ++prev) {
                    if (valid[prev] && lattice.cand_ids[id_base + prev] == id) {
                        if (sc > raw_scores[prev]) {
                            valid[prev] = false;
                        } else {
                            dup = true;
                        }
                        break;
                    }
                }
                if (dup) continue;
                valid[c]      = true;
                raw_scores[c] = sc;
                if (sc > peak) peak = sc;
                ++n_valid;
            }
            if (n_valid == 0u) return false;

            std::array<double, kCandidates> weights{};
            double sum = 0.0;
            const double inv_t = 1.0 / static_cast<double>(temp);
            for (uint32_t c = 0u; c < kCandidates; ++c) {
                if (!valid[c]) continue;
                weights[c] = std::exp(static_cast<double>(raw_scores[c] - peak) * inv_t);
                sum += weights[c];
            }
            if (!(sum > 0.0) || !std::isfinite(sum)) return false;

            entry->choices.clear();
            entry->choices.reserve(n_valid);
            for (uint32_t c = 0u; c < kCandidates; ++c) {
                if (!valid[c]) continue;
                entry->choices.push_back(Choice{weights[c] / sum, c});
            }
            std::sort(entry->choices.begin(), entry->choices.end(),
                      [](const Choice& a, const Choice& b) {
                          return (a.prob > b.prob) || (a.prob == b.prob && a.col < b.col);
                      });
            entry->parent = parent_row;
            entry->rank   = 0u;
            entry->reach  = reach;
            entry->chance = reach * entry->choices[0].prob;
            return true;
        };

        std::vector<int32_t>  raw_ids;
        std::vector<int32_t>  raw_parents;
        std::vector<uint32_t> raw_levels;
        std::vector<int32_t>  first_child(target_size, -1);
        raw_ids.reserve(target_size);
        raw_parents.reserve(target_size);
        raw_levels.reserve(target_size);

        raw_ids.push_back(anchor);
        raw_parents.push_back(-1);
        raw_levels.push_back(0u);

        std::vector<FrontierEntry> frontier;
        frontier.reserve(target_size * 2u);
        FrontierEntry init_entry;
        if (make_candidate(0u, 0u, 0u, 1.0, &init_entry)) {
            frontier.push_back(std::move(init_entry));
        }

        while (raw_ids.size() < target_size && !frontier.empty()) {
            size_t best_idx = 0u;
            for (size_t i = 1u; i < frontier.size(); ++i) {
                if (frontier[i].chance > frontier[best_idx].chance) {
                    best_idx = i;
                }
            }
            FrontierEntry best = std::move(frontier[best_idx]);
            frontier.erase(frontier.begin() + static_cast<std::ptrdiff_t>(best_idx));

            const uint32_t col   = best.choices[best.rank].col;
            const uint32_t level = raw_levels[best.parent];
            const uint32_t row   = static_cast<uint32_t>(raw_ids.size());

            raw_ids.push_back(lattice.cand_ids[static_cast<size_t>(level) * kCandidates + col]);
            raw_parents.push_back(static_cast<int32_t>(best.parent));
            raw_levels.push_back(level + 1u);
            if (first_child[best.parent] < 0) {
                first_child[best.parent] = static_cast<int32_t>(row);
            }

            if (best.rank + 1u < static_cast<uint32_t>(best.choices.size())) {
                FrontierEntry sibling;
                sibling.parent  = best.parent;
                sibling.rank    = best.rank + 1u;
                sibling.reach   = best.reach;
                sibling.chance  = best.reach * best.choices[sibling.rank].prob;
                sibling.choices = std::move(best.choices);
                frontier.push_back(std::move(sibling));
            }
            if (raw_levels[row] < depth) {
                FrontierEntry child;
                if (make_candidate(row, raw_levels[row], col, best.chance, &child)) {
                    frontier.push_back(std::move(child));
                }
            }
        }

        // Likeliest-first reordering: put the primary chain (0 -> first[0] -> ...) at rows 0..L-1
        // so accepting the primary chain requires zero K/V compaction.
        const uint32_t n = static_cast<uint32_t>(raw_ids.size());
        std::vector<uint32_t> order;
        std::vector<uint8_t>  in_order(n, 0u);
        order.reserve(n);
        uint32_t cur = 0u;
        order.push_back(cur);
        in_order[cur] = 1u;
        while (first_child[cur] >= 0) {
            cur = static_cast<uint32_t>(first_child[cur]);
            order.push_back(cur);
            in_order[cur] = 1u;
        }
        for (uint32_t i = 0u; i < n; ++i) {
            if (!in_order[i]) order.push_back(i);
        }

        std::vector<uint32_t> place(n, 0u);
        for (uint32_t new_i = 0u; new_i < n; ++new_i) {
            place[order[new_i]] = new_i;
        }

        out.ids.resize(n);
        out.parents.resize(n);
        out.depths.resize(n);
        out.ancestors.resize(n);
        for (uint32_t i = 0u; i < n; ++i) {
            const uint32_t old_i = order[i];
            out.ids[i] = raw_ids[old_i];
            if (raw_parents[old_i] < 0) {
                out.parents[i]   = -1;
                out.depths[i]    = pos0;
                out.ancestors[i] = 1u;
            } else {
                const uint32_t new_p = place[static_cast<uint32_t>(raw_parents[old_i])];
                out.parents[i]   = static_cast<int32_t>(new_p);
                out.depths[i]    = out.depths[new_p] + 1u;
                out.ancestors[i] = out.ancestors[new_p] | (1u << i);
            }
        }
        return out;
    }

    // Walks the verified tree from root (row 0) using `sample_row(uint32_t row) -> int32_t`.
    // Every emitted token is an exact sample (or argmax at T=0) from the target distribution
    // conditioned on the exact ancestor history of `row`, guaranteeing 0-bias at T > 0 and
    // 100% bitwise parity with `spec=off` at T == 0.
    template <typename SampleRowFn>
    MgTreeFollowResult follow(SampleRowFn&& sample_row) const {
        MgTreeFollowResult res;
        if (ids.empty()) return res;
        const uint32_t n = static_cast<uint32_t>(ids.size());
        res.path.reserve(n);
        res.path.push_back(0u);
        while (true) {
            const uint32_t cur = res.path.back();
            const int32_t  id  = sample_row(cur);
            uint32_t child = n;
            for (uint32_t i = cur + 1u; i < n; ++i) {
                if (parents[i] == static_cast<int32_t>(cur) && ids[i] == id) {
                    child = i;
                    break;
                }
            }
            if (child == n) {
                res.next_id = id;
                return res;
            }
            res.path.push_back(child);
        }
    }
};

// ============================================================================
// 2. Suffix-Automaton / N-gram ContextCopy Proposer (`context-copy.patch`)
// ============================================================================
// Indexes every `kGram`-th position by the `kGram` preceding tokens, which finds
// every repeat of `kMatch` tokens in O(1) without running the neural drafter.
class MgContextCopy {
public:
    static constexpr uint32_t kGram           = 8u;
    static constexpr uint32_t kMatch          = 16u;
    static constexpr uint32_t kMatchAfterMiss = 24u;
    static constexpr uint32_t kShortest       = 4u;
    static constexpr uint32_t kReach          = 65536u;

    MgContextCopy() = default;

    explicit MgContextCopy(std::span<const int32_t> prompt_ids) { reset(prompt_ids); }

    void reset(std::span<const int32_t> prompt_ids) {
        tokens_.clear();
        index_.clear();
        previous_  = 0u;
        match_len_ = kMatch;

        const size_t take  = std::min<size_t>(prompt_ids.size(), kReach);
        const size_t start = prompt_ids.size() - take;
        tokens_.reserve(take + 512u);
        tokens_.insert(tokens_.end(), prompt_ids.begin() + static_cast<std::ptrdiff_t>(start), prompt_ids.end());
        index_.reserve(take / kGram + 64u);
        for (uint32_t stop = kGram; stop <= static_cast<uint32_t>(tokens_.size()); stop += kGram) {
            index_at(stop);
        }
    }

    void push(int32_t token_id) {
        tokens_.push_back(token_id);
        const uint32_t sz = static_cast<uint32_t>(tokens_.size());
        if ((sz % kGram) == 0u) {
            index_at(sz);
        }
    }

    // Attempts to propose `kShortest..limit` copied tokens following the matching context suffix.
    bool propose(uint32_t limit, std::vector<int32_t>* out) const {
        if (!out) return false;
        out->clear();
        if (limit < kShortest) return false;
        const uint32_t sz = static_cast<uint32_t>(tokens_.size());
        for (uint32_t shift = 0u; shift < kGram; ++shift) {
            if (sz < kGram + shift) break;
            const uint32_t stop = sz - shift;
            const auto it = index_.find(make_gram(stop));
            if (it == index_.end()) continue;
            uint32_t source = it->second;
            // When `stop` was the most recently indexed multiple of kGram, recover the prior occurrence.
            if (source == stop) source = previous_;
            if (source == 0u) continue;
            const uint32_t from = source + shift;
            if (from >= sz || !matches(from)) continue;
            const uint32_t count = std::min<uint32_t>(limit, sz - from);
            if (count >= kShortest) {
                out->assign(tokens_.begin() + static_cast<std::ptrdiff_t>(from),
                            tokens_.begin() + static_cast<std::ptrdiff_t>(from + count));
                return true;
            }
        }
        return false;
    }

    void observe(uint32_t accepted) noexcept {
        match_len_ = (accepted < kShortest) ? kMatchAfterMiss : kMatch;
    }

    uint32_t match_len() const noexcept { return match_len_; }
    size_t   size() const noexcept { return tokens_.size(); }

private:
    struct GramKey {
        std::array<int32_t, kGram> v{};
        bool operator==(const GramKey&) const noexcept = default;
    };
    struct GramHash {
        size_t operator()(const GramKey& k) const noexcept {
            uint64_t h = 0x9E3779B97F4A7C15ULL;
            for (int32_t x : k.v) {
                uint64_t u = static_cast<uint32_t>(x);
                h ^= u + 0x9E3779B97F4A7C15ULL + (h << 6) + (h >> 2);
            }
            return static_cast<size_t>(h);
        }
    };

    GramKey make_gram(uint32_t stop) const noexcept {
        GramKey k;
        const size_t base = static_cast<size_t>(stop - kGram);
        for (uint32_t i = 0u; i < kGram; ++i) k.v[i] = tokens_[base + i];
        return k;
    }

    void index_at(uint32_t stop) {
        const GramKey key = make_gram(stop);
        auto [it, inserted] = index_.emplace(key, stop);
        if (inserted) {
            previous_ = 0u;
        } else {
            previous_  = it->second;
            it->second = stop;
        }
    }

    bool matches(uint32_t from) const noexcept {
        const uint32_t sz = static_cast<uint32_t>(tokens_.size());
        if (from < match_len_ || sz < match_len_) return false;
        const size_t a = static_cast<size_t>(from - match_len_);
        const size_t b = static_cast<size_t>(sz - match_len_);
        for (uint32_t i = 0u; i < match_len_; ++i) {
            if (tokens_[a + i] != tokens_[b + i]) return false;
        }
        return true;
    }

    std::vector<int32_t>                    tokens_;
    std::unordered_map<GramKey, uint32_t, GramHash> index_;
    uint32_t                                previous_  = 0u;
    uint32_t                                match_len_ = kMatch;
};

// ============================================================================
// 3. Short-Vocab Drafter Rare-Token EMA (`cheaper-rounds.patch`)
// ============================================================================
// Scores only the first 98,304 BPE token IDs unless recent emitted tokens
// push the rare-token EMA above 0.03.
struct MgRareTokenEma {
    static constexpr uint32_t kCommonIds = 98304u;
    static constexpr float    kAlpha     = 0.03f;
    static constexpr float    kThreshold = 0.03f;

    float rare = 0.0f;

    void reset() noexcept { rare = 0.0f; }

    void observe(int32_t token_id) noexcept {
        const float is_rare = (token_id < 0 || static_cast<uint32_t>(token_id) >= kCommonIds) ? 1.0f : 0.0f;
        rare += kAlpha * (is_rare - rare);
    }

    bool needs_full_vocab() const noexcept { return rare > kThreshold; }
};

} // namespace magneto::muse_glimmer
