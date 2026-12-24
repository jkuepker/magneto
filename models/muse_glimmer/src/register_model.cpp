// models/muse_glimmer/src/register_model.cpp — Explicit registration of MuseGlimmerEngine into ModelRegistry.

#include "muse_glimmer/register_model.hpp"

#include "magneto/engine.hpp"
#include "magneto/model.hpp"
#include "magneto/types.hpp"

#include <memory>

namespace magneto::muse_glimmer {

Status create_muse_glimmer_engine(const EngineConfig& cfg, std::unique_ptr<Engine>* out);

void register_model(ModelRegistry& reg) {
    reg.add_engine(ModelArch::MuseGlimmer, &create_muse_glimmer_engine);
}

} // namespace magneto::muse_glimmer
