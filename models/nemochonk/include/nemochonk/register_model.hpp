#pragma once

// models/nemochonk/include/nemochonk/register_model.hpp — Explicit registration of the nemochonk model module
// (`mistralai/NemoChonk-Nano-95B-A7B-Preview`, Mistral consolidated `params.json` + `tekken.json`) with
// `magneto_core_runtime`.
//
// Apps call `magneto::nemochonk::register_model(magneto::ModelRegistry::global())` at the start of `main`
// (static-initializer self-registration is forbidden; see `include/magneto/model.hpp`).

#include "magneto/model.hpp"

namespace magneto::nemochonk {

void register_model(ModelRegistry& reg);

} // namespace magneto::nemochonk
