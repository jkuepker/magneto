#pragma once

// models/inkling2/include/inkling2/register_model.hpp — Explicit registration of the inkling2 model module
// (`thinkingmachines/Inkling-2-Mini`, `inkling2_loop`) with `magneto_core_runtime`.
//
// Apps call `magneto::inkling2::register_model(magneto::ModelRegistry::global())` at the start of `main`
// (static-initializer self-registration is forbidden; see `include/magneto/model.hpp`).

#include "magneto/engine.hpp"
#include "magneto/model.hpp"
#include "magneto/types.hpp"

#include <memory>

namespace magneto::inkling2 {

// Registers the inkling2 `IModelGraph` factory and the migrated v0.5.0 inkling2 engine factory
// for `ModelArch::Inkling2`.
void register_model(ModelRegistry& reg);

// Migrated inkling-2-mini-magneto v0.5.0 engine (formerly `Engine::create`): `.dynamo` v1 / FITQ
// checkpoint, KVCacheManager, DFlash2 cascade, HipGraph-captured decode/verify.
Status create_inkling2_engine(const EngineConfig& cfg, std::unique_ptr<Engine>* out);

} // namespace magneto::inkling2
