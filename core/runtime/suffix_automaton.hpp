#pragma once

// core/runtime/suffix_automaton.hpp — runtime-private extensions of the Stage-0 suffix drafter.
//
// The public `SuffixAutomaton::create()` / `make_suffix_automaton_drafter()` (engine.hpp / spec.hpp) know no
// arch-specific ids. Engines that must truncate proposals before end-of-sequence tokens (inkling2 stops at
// its EOS id) use the `_with_stop` variants and pass `ITokenizer::eos_token_ids()`.

#include "magneto/engine.hpp"
#include "magneto/spec.hpp"

#include <cstdint>
#include <memory>
#include <span>

namespace magneto {

std::unique_ptr<SuffixAutomaton> create_suffix_automaton_with_stop(uint32_t min_ngram,
                                                                   uint32_t confident_match,
                                                                   uint32_t max_copy_k,
                                                                   uint32_t cooldown_steps,
                                                                   std::span<const int32_t> stop_token_ids);

std::unique_ptr<ISpecDrafter> make_suffix_automaton_drafter_with_stop(const SpecConfig& cfg,
                                                                      std::span<const int32_t> stop_token_ids);

} // namespace magneto
