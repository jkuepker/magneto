// models/qwen4/src/register_model.cpp — Explicit registration of the qwen4 model module.
//
// Registers the real `Qwen4Engine` factory (`create_qwen4_engine`, defined in qwen4_engine.cpp) for
// `ModelArch::Qwen4`, so `Engine::create()` on a probed `qwen4_moe` / `qwen4_moe_text` checkpoint builds the
// TP=1 / TP=2 qwen4 engine. No `IModelGraph` factory is registered: qwen4 is served by its own engine.

#include "qwen4/register_model.hpp"

#include "magneto/engine.hpp"
#include "magneto/model.hpp"
#include "magneto/types.hpp"

#include <memory>

namespace magneto::qwen4 {

// Defined in qwen4_engine.cpp (no public header: the factory is only reachable through the registry).
Status create_qwen4_engine(const EngineConfig& cfg, std::unique_ptr<Engine>* out);

void register_model(ModelRegistry& reg) {
    reg.add_engine(ModelArch::Qwen4, &create_qwen4_engine);
}

} // namespace magneto::qwen4
