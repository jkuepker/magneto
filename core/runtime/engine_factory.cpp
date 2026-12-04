// core/runtime/engine_factory.cpp — `Engine::create`: probe the checkpoint, then build the engine through
// the explicit `ModelRegistry::global()` (apps register arch factories before calling this).

#include "magneto/model.hpp"

#include <memory>
#include <string>

namespace magneto {

namespace {

// Arch-neutral multi-GPU topology validation (per-arch support is checked by each arch's factory).
Status validate_topology(const EngineConfig& cfg) {
    if (cfg.tp_size != 1u && cfg.tp_size != 2u) {
        return Status::Err(ErrorCode::InvalidArgument,
                           "Engine::create: tp_size must be 1 or 2, got " + std::to_string(cfg.tp_size));
    }
    if (cfg.tp_size > 1u && cfg.ep_size > 1u) {
        return Status::Err(ErrorCode::InvalidArgument,
                           "Engine::create: tp_size=2 and ep_size=2 are mutually exclusive (both use the GPU pair)");
    }
    if (cfg.tp_size > 1u && cfg.tp_peer_device_id >= 0 && cfg.tp_peer_device_id == cfg.device_id) {
        return Status::Err(ErrorCode::InvalidArgument,
                           "Engine::create: tp_peer_device_id must differ from device_id (" +
                               std::to_string(cfg.device_id) + ")");
    }
    return Status::Ok();
}

} // namespace

Status Engine::create(const EngineConfig& cfg, std::unique_ptr<Engine>* out) {
    if (out == nullptr) {
        return Status::Err(ErrorCode::InvalidArgument, "Engine::create: null out pointer");
    }
    out->reset();
    if (Status st = validate_topology(cfg); !st.ok()) {
        return st;
    }

    ModelProbe probe;
    if (Status st = probe_model(cfg.model_path, &probe); !st.ok()) {
        return st;
    }
    return ModelRegistry::global().create_engine(probe, cfg, out);
}

} // namespace magneto
