// models/nemochonk/src/register_model.cpp — Explicit registration of the nemochonk model module.
//
// Registers the NemoChonk engine factory (`create_nemochonk_engine`, defined by the engine TU of this module) for
// `ModelArch::NemoChonk`, so `Engine::create()` on a probed Mistral `params.json` checkpoint builds the TP=1 / TP=2
// NemoChonk engine. No `IModelGraph` factory is registered.

#include "nemochonk/register_model.hpp"

#include "magneto/engine.hpp"
#include "magneto/model.hpp"
#include "magneto/types.hpp"

#include <memory>

namespace magneto::nemochonk {

// Defined in the nemochonk engine TU (no public header: the factory is only reachable through the registry).
Status create_nemochonk_engine(const EngineConfig& cfg, std::unique_ptr<Engine>* out);

void register_model(ModelRegistry& reg) {
    reg.add_engine(ModelArch::NemoChonk, &create_nemochonk_engine);
}

} // namespace magneto::nemochonk
