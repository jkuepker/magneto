#pragma once

// models/qwen4/src/qwen4_embed_host.hpp — Opt-in host-RAM `embed_tokens` table (`MAGNETO_Q4_EMBED_HOST=1`, default 0).
//
// Pure C++20 (ZERO <hip/...> headers). Keeps `embed_tokens.weight` in host RAM instead of allocating ~970 MiB/card
// (BF16/FP8/EXL3) or ~508 MiB/card (FITQ int8row) of discrete GPU VRAM. Per step, the host gathers the step's `T`
// BF16 rows into a small pinned staging buffer and streams them async H2D into fixed-address `x_embed` before
// `hipGraphLaunch` — 0-bit-diff vs GPU gather and 100% HipGraph-invariant.

#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <span>
#include <string_view>
#include <vector>

namespace magneto::qwen4 {

namespace detail {

inline std::atomic<int> g_q4_embed_host_override{-1};

// Exact IEEE-754 binary16 -> binary32 conversion (matches GPU `__half2float` bit-for-bit on all normals/subnormals/zeros).
inline float q4_eh_f16_to_f32(uint16_t h) noexcept {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    uint32_t       exp  = (h >> 10) & 0x1Fu;
    uint32_t       mant = h & 0x03FFu;
    uint32_t       bits = 0u;
    if (exp == 0u) {
        if (mant == 0u) {
            bits = sign;
        } else {
            int32_t e = -14;
            while ((mant & 0x0400u) == 0u) {
                mant <<= 1;
                --e;
            }
            mant &= 0x03FFu;
            bits = sign | (static_cast<uint32_t>(e + 127) << 23) | (mant << 13);
        }
    } else if (exp == 31u) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

// Exact FP32 -> BF16 round-to-nearest-even (matches GPU `f2bf_rne` in `k_fitq_embed_int8row` bit-for-bit).
inline uint16_t q4_eh_f32_to_bf16_rne(float f) noexcept {
    uint32_t u = 0u;
    std::memcpy(&u, &f, sizeof(u));
    if ((u & 0x7F800000u) == 0x7F800000u && (u & 0x007FFFFFu) != 0u) {
        return static_cast<uint16_t>((u >> 16) | 0x0040u);
    }
    u += 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

} // namespace detail

// MAGNETO_Q4_EMBED_HOST (default 0, opt-in: non-empty != "0" enables). Test override wins when >= 0.
inline bool qwen4_embed_host_enabled() noexcept {
    const int ov = detail::g_q4_embed_host_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool enabled = []() {
        const char* e = std::getenv("MAGNETO_Q4_EMBED_HOST");
        return e != nullptr && e[0] != '\0' && std::string_view(e) != "0";
    }();
    return enabled;
}

inline void qwen4_set_embed_host_override_for_test(int mode) noexcept {
    detail::g_q4_embed_host_override.store(mode < 0 ? -1 : (mode != 0 ? 1 : 0), std::memory_order_relaxed);
}

struct Qwen4HostEmbedTable {
    enum class Kind : uint8_t { Empty = 0, Bf16 = 1, FitqInt8Row = 2 };

    Kind                  kind        = Kind::Empty;
    uint32_t              vocab_size  = 0;
    uint32_t              hidden_size = 0;
    std::vector<uint16_t> bf16;       // [vocab_size * hidden_size] when Kind::Bf16
    std::vector<uint8_t>  u8;         // [vocab_size * hidden_size] when Kind::FitqInt8Row
    std::vector<uint16_t> scale_f16;  // [vocab_size] FP16 scales when Kind::FitqInt8Row

    bool valid() const noexcept {
        if (vocab_size == 0u || hidden_size == 0u) return false;
        const uint64_t n = uint64_t(vocab_size) * hidden_size;
        if (kind == Kind::Bf16) return bf16.size() == n;
        if (kind == Kind::FitqInt8Row) return u8.size() == n && scale_f16.size() == vocab_size;
        return false;
    }

    uint64_t host_bytes() const noexcept {
        if (kind == Kind::Bf16) return uint64_t(bf16.size()) * sizeof(uint16_t);
        if (kind == Kind::FitqInt8Row) return uint64_t(u8.size()) + uint64_t(scale_f16.size()) * sizeof(uint16_t);
        return 0u;
    }

    // Gathers one BF16 row for `token_id` into `dst_bf16[0..hidden_size)`.
    // Out-of-range `token_id` clamps to 0 (identical to `k_embed_gather` / `k_fitq_embed_int8row`).
    void gather_row(int32_t token_id, uint16_t* dst_bf16) const noexcept {
        if (!valid() || dst_bf16 == nullptr) return;
        const uint32_t id = (token_id >= 0 && static_cast<uint32_t>(token_id) < vocab_size)
                                ? static_cast<uint32_t>(token_id)
                                : 0u;
        const uint64_t off = uint64_t(id) * hidden_size;
        if (kind == Kind::Bf16) {
            std::memcpy(dst_bf16, bf16.data() + off, uint64_t(hidden_size) * sizeof(uint16_t));
        } else if (kind == Kind::FitqInt8Row) {
            const float    sc  = detail::q4_eh_f16_to_f32(scale_f16[id]);
            const uint8_t* src = u8.data() + off;
            for (uint32_t i = 0u; i < hidden_size; ++i) {
                dst_bf16[i] = detail::q4_eh_f32_to_bf16_rne(sc * static_cast<float>(static_cast<int32_t>(src[i]) - 128));
            }
        }
    }

    void gather_rows(std::span<const int32_t> token_ids, uint16_t* dst_bf16) const noexcept {
        for (size_t t = 0; t < token_ids.size(); ++t) {
            gather_row(token_ids[t], dst_bf16 + t * hidden_size);
        }
    }
};

} // namespace magneto::qwen4
