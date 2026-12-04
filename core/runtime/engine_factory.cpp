// core/runtime/engine_factory.cpp — `Engine::create`: probe the checkpoint, then build the engine through
// the explicit `ModelRegistry::global()` (apps register arch factories before calling this).

#include "magneto/model.hpp"

#include <memory>

namespace magneto {

Status Engine::create(const EngineConfig& cfg, std::unique_ptr<Engine>* out) {
    if (out == nullptr) {
        return Status::Err(ErrorCode::InvalidArgument, "Engine::create: null out pointer");
    }
    out->reset();

    ModelProbe probe;
    if (Status st = probe_model(cfg.model_path, &probe); !st.ok()) {
        return st;
    }
    return ModelRegistry::global().create_engine(probe, cfg, out);
}

} // namespace magneto
