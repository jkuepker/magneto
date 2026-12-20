#pragma once

// core/tokenizer/armature_backed.hpp — marker interface for magneto tokenizers whose storage IS an
// `armature::Tokenizer` (+ chat renderer). Deliberately tiny and in its own namespace (not `magneto::detail`)
// so model public headers can include it without perturbing name lookup in model code / tests.

#include "armature/tokenizer.hpp"

namespace magneto::armature_bridge {

struct ArmatureBacked {
    virtual ~ArmatureBacked() = default;
    virtual const armature::Tokenizer&            armature_tokenizer() const noexcept = 0;
    virtual const armature::ChatTemplateRenderer* armature_renderer() const noexcept  = 0; // may be null
};

} // namespace magneto::armature_bridge
