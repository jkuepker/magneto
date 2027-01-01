// models/muse_glimmer/src/mg_w7_plan.hpp — Wave 7 dispatch plan: rollback flags and the pure predicates that
// pick fused vs unfused kernels. Pure C++20 (no HIP) so `ctest -L cpu` covers every decision.
//
//   MAGNETO_NO_MG_W7_DECODE_FUSE=1  -> unfused decode / verify launch chain (A/B baseline).
//   MAGNETO_NO_MG_W7_FP8_PREFILL=1  -> BF16-activation WMMA MLP prefill (A/B baseline).
// Both are read once, at graph construction.
#pragma once

#include "mg_c2r1_plan.hpp"
#include "mg_c2r2_plan.hpp"

#include <cstdint>
#include <cstdlib>

namespace magneto::muse_glimmer {

// Rows <= this use the exact NVFP4 GEMV tiles (decode / verify); more rows use the WMMA prefill GEMM.
inline constexpr uint32_t kMgW7ExactMaxRows = 16;

struct MgW7Flags {
    bool decode_fuse = true;
    bool fp8_prefill = true;
};

// A rollback variable is "set" when it is non-empty and not exactly "0".
constexpr bool mg_w7_rollback_set(const char* v) noexcept {
    return v != nullptr && v[0] != '\0' && !(v[0] == '0' && v[1] == '\0');
}

inline MgW7Flags mg_w7_flags_from_env() noexcept {
    MgW7Flags f;
    f.decode_fuse = !mg_w7_rollback_set(std::getenv("MAGNETO_NO_MG_W7_DECODE_FUSE"));
    f.fp8_prefill = !mg_w7_rollback_set(std::getenv("MAGNETO_NO_MG_W7_FP8_PREFILL"));
    return f;
}

// GEMV variant choice (split-K BN=16 tile vs BN=64 tile). It fixes the FP32 accumulation order, so the fused and
// unfused paths MUST share it. It depends on the weight shape only, never on the row count.
// [C2R1] out_n <= 8192 by default (MAGNETO_NO_MG_C2R1_DECODE_SK=1 restores 4096).
inline bool mg_w7_gemv_uses_splitk(uint32_t out_n, uint32_t in_k) noexcept {
    return mg_c2r1_gemv_splitk(out_n, in_k, mg_c2r1_decode_sk_enabled());
}

// K-splits of the GEMV tile for a weight shape: 4 (BN=16), 2 (BN=32, [C2R2] 8192 < out_n <= 10240) or 1 (BN=64).
inline uint32_t mg_w7_gemv_split_k(uint32_t out_n, uint32_t in_k) noexcept {
    if (mg_w7_gemv_uses_splitk(out_n, in_k)) return 4u;
    return mg_c2r2_gemv_sk2(out_n, in_k, mg_c2r2_gu_sk2_enabled()) ? 2u : 1u;
}

constexpr bool mg_w7_fuse_rows(const MgW7Flags& f, uint32_t rows) noexcept {
    return f.decode_fuse && rows > 0u && rows <= kMgW7ExactMaxRows;
}

// The fused gate/up/SwiGLU kernel mirrors the BN=64 and BN=32 (SK=2) tiles.
inline bool mg_w7_fuse_gate_up(const MgW7Flags& f, uint32_t rows, uint32_t out_n, uint32_t in_k) noexcept {
    return mg_w7_fuse_rows(f, rows) && !mg_w7_gemv_uses_splitk(out_n, in_k);
}

// The fused AllReduce / RMSNorm kernel pushes 16 B vectors, so H must be a multiple of 8.
constexpr bool mg_w7_fuse_norm(const MgW7Flags& f, uint32_t rows, uint32_t hidden) noexcept {
    return mg_w7_fuse_rows(f, rows) && hidden != 0u && (hidden % 8u) == 0u;
}

// FP8-activation MLP prefill: only where the unfused path would already use the (inexact) WMMA prefill GEMM.
constexpr bool mg_w7_fp8_mlp(const MgW7Flags& f, bool commit_kv, uint32_t rows) noexcept {
    return f.fp8_prefill && commit_kv && rows > kMgW7ExactMaxRows;
}

// [C2R2] FP8-activation q / gate / k / v / o prefill projections: same rows as the FP8 MLP, and the same rollback.
constexpr bool mg_w7_fp8_attn(const MgW7Flags& f, const MgC2r2Flags& c, bool commit_kv, uint32_t rows) noexcept {
    return c.attn_fp8 && mg_w7_fp8_mlp(f, commit_kv, rows);
}

} // namespace magneto::muse_glimmer
