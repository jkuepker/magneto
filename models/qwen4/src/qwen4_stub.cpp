// models/qwen4/src/qwen4_stub.cpp — Phase 1 placeholder registration for the qwen4 model module.
//
// Registers an engine factory for `ModelArch::Qwen4` that fails cleanly with `ErrorCode::Unsupported`, so
// a probed Qwen4 checkpoint (`config.json` `model_type` = `qwen4_moe` / `qwen4_moe_text`) produces an
// explicit "not implemented yet" error instead of a generic "no engine registered" one. No `IModelGraph`
// factory is registered yet: `ModelRegistry::create_graph()` keeps returning `Unsupported` for qwen4.
// Replaced by the real graph / engine in Phase 2.

#include "qwen4/register_model.hpp"

#include "magneto/engine.hpp"
#include "magneto/model.hpp"
#include "magneto/types.hpp"

#include <memory>

namespace magneto::qwen4 {

namespace {

Status create_qwen4_engine_unsupported(const EngineConfig& cfg, std::unique_ptr<Engine>* out) {
    if (out != nullptr) out->reset();
    return Status::Err(ErrorCode::Unsupported,
                       "qwen4: model '" + cfg.model_path +
                           "' detected as qwen4 (qwen4_moe / qwen4_moe_text), but the qwen4 engine is a "
                           "Phase 2 placeholder in this build");
}

} // namespace

void register_model(ModelRegistry& reg) {
    reg.add_engine(ModelArch::Qwen4, &create_qwen4_engine_unsupported);
}

} // namespace magneto::qwen4
