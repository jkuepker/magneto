#pragma once

// models/muse_glimmer/include/muse_glimmer/register_model.hpp — Explicit registration hook for the
// `muse_glimmer` model module. Called at startup by `magneto-serve` and `magneto-bench`.

#include "magneto/model.hpp"

namespace magneto::muse_glimmer {

void register_model(ModelRegistry& reg);

} // namespace magneto::muse_glimmer
