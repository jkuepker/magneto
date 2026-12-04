#pragma once

// models/qwen4/include/qwen4/register_model.hpp — Explicit registration of the qwen4 model module
// (`Qwen/Qwen4-35B-A3B-FP8`, `qwen4_moe` / `qwen4_moe_text`) with `magneto_core_runtime`.
//
// Apps call `magneto::qwen4::register_model(magneto::ModelRegistry::global())` at the start of `main`
// (static-initializer self-registration is forbidden; see `include/magneto/model.hpp`).
//
// Phase 1: placeholder only. The registered engine factory returns `ErrorCode::Unsupported` until the
// qwen4 graph (mHC, PLE, GDN, GQA+QSA, FP8 MoE, MTP) lands in Phases 2-4.

#include "magneto/model.hpp"

namespace magneto::qwen4 {

void register_model(ModelRegistry& reg);

} // namespace magneto::qwen4
