// src/cache/kv_pool.cpp — Discrete-VRAM Paged Global KV Pool, Asymmetric WHT-128 Quantizer,
// Per-Sequence SWA/Conv/DFlash2/DSpark Rings, Open-Verify Zero-Rollback Cursor, and KVCacheManagerImpl.
//
// ZERO host_ptr on GPU tensors! All page-table updates, COW clones, and RAM/SSD tier transfers
// use explicit HipStream DMA (`upload_async`, `download_async`, `copy_d2d_async`, `memset_async`)
// through bounded PinnedBuffer staging allocated from `HipDevice::pinned_pool()`.

#include "cache_internal.hpp"
#include "kv_pool_views.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <limits>

namespace magneto::cache {

// ============================================================================
// 1. Exact KV Geometry & Byte Sizing
// ============================================================================
KVPoolGeometry KVPoolGeometry::compute(KVDtype dtype, uint32_t page_toks) noexcept {
    KVPoolGeometry g{};
    g.kv_dtype        = dtype;
    g.page_tokens     = (page_toks > 0) ? page_toks : kDefaultGlobalPageTokens;
    g.swa_ring_cap    = kSlidingWindow + kRingMargin; // 1040
    g.conv_ring_rows  = kSConvHistory + kRingMargin;  // 19
    g.conv_row_elems  = kKVDim + kKVDim + kHiddenSize + kHiddenSize; // 6656
    g.dflash_ring_cap = kDFlashKvRingCap;             // 2112

    switch (dtype) {
        case KVDtype::BF16:
            g.k_data_tok_bytes  = kKVDim * sizeof(uint16_t); // 2048 B
            g.v_data_tok_bytes  = kKVDim * sizeof(uint16_t); // 2048 B
            g.k_scale_tok_bytes = 0;
            g.v_scale_tok_bytes = 0;
            break;
        case KVDtype::Q8_B32:
            g.k_data_tok_bytes  = kKVDim;                              // 1024 B
            g.v_data_tok_bytes  = kKVDim;                              // 1024 B
            g.k_scale_tok_bytes = (kKVDim / 32ULL) * sizeof(uint16_t); // 64 B
            g.v_scale_tok_bytes = (kKVDim / 32ULL) * sizeof(uint16_t); // 64 B
            break;
        case KVDtype::WHT_KQ8B16_VQ8B32:
            g.k_data_tok_bytes  = kKVDim;                              // 1024 B
            g.v_data_tok_bytes  = kKVDim;                              // 1024 B
            g.k_scale_tok_bytes = (kKVDim / 16ULL) * sizeof(uint16_t); // 128 B
            g.v_scale_tok_bytes = (kKVDim / 32ULL) * sizeof(uint16_t); // 64 B
            break;
        case KVDtype::WHT_KQ8B16_VQ4B32:
            g.k_data_tok_bytes  = kKVDim;                              // 1024 B
            g.v_data_tok_bytes  = kKVDim / 2ULL;                       // 512 B (2x int4)
            g.k_scale_tok_bytes = (kKVDim / 16ULL) * sizeof(uint16_t); // 128 B
            g.v_scale_tok_bytes = (kKVDim / 32ULL) * sizeof(uint16_t); // 64 B
            break;
    }

    g.visit_token_bytes      = g.k_data_tok_bytes + g.v_data_tok_bytes +
                               g.k_scale_tok_bytes + g.v_scale_tok_bytes;
    g.full_token_bytes       = static_cast<uint64_t>(kNumFullVisits) * g.visit_token_bytes;
    g.global_page_bytes      = static_cast<uint64_t>(g.page_tokens) * g.full_token_bytes;
    g.global_page_disk_bytes = align_up(g.global_page_bytes, kSsdFileAlign);

    g.dspark_l1_init_cap    = 4096u + kRingMargin;
    g.swa_rings_bytes       = static_cast<uint64_t>(kNumLocalVisits) * g.swa_ring_cap * g.visit_token_bytes;
    g.conv_rings_bytes      = static_cast<uint64_t>(kNumVisits) * g.conv_ring_rows * g.conv_row_elems * sizeof(uint16_t);
    g.dflash_kv_rings_bytes = static_cast<uint64_t>(kDFlashNumLayers) * 2ULL * g.dflash_ring_cap *
                              (static_cast<uint64_t>(kDFlashNumKVHeads) * kDFlashHeadDim * sizeof(uint16_t));
    g.dspark_kv_rings_bytes = (2ULL * g.swa_ring_cap + g.dspark_l1_init_cap) * (2ULL * kKVDim * sizeof(uint16_t));
    g.dspark_f_rnn_bytes    = static_cast<uint64_t>(kDsparkFRnnRingLen) * kHiddenSize * sizeof(uint16_t);
    g.full_hot_bf16_bytes   = static_cast<uint64_t>(kNumFullVisits) * (kSinkAnchorTokens + kHotTailTokens) *
                              (2ULL * kKVDim * sizeof(uint16_t));
    const uint64_t max_draft_bytes = std::max(g.dflash_kv_rings_bytes,
                                              g.dspark_kv_rings_bytes + g.dspark_f_rnn_bytes);
    g.max_snapshot_bytes    = align_up(g.swa_rings_bytes + g.conv_rings_bytes +
                                       max_draft_bytes + g.full_hot_bf16_bytes + g.global_page_bytes,
                                       kSsdFileAlign);
    return g;
}

// ============================================================================
// 2. Asymmetric WHT-128 & Block Quantization Codec (Portable IEEE-754 FP16/BF16)
// ============================================================================
namespace quant {

namespace {

// FP64 WHT-128 for rows whose FP32 butterflies could overflow (|x| * 128 > FLT_MAX). Infinities are clamped first so
// `Inf - Inf` can never create a NaN; the result saturates at +-FLT_MAX.
void wht128_inplace_fp64(float x[128]) noexcept {
    constexpr double kMax = static_cast<double>(std::numeric_limits<float>::max());
    double d[128];
    for (size_t i = 0; i < 128; ++i) {
        d[i] = std::clamp(static_cast<double>(x[i]), -kMax, kMax);
    }
    for (size_t len = 1; len < 128; len <<= 1) {
        for (size_t i = 0; i < 128; i += (len << 1)) {
            for (size_t j = 0; j < len; ++j) {
                const double u = d[i + j];
                const double v = d[i + len + j];
                d[i + j]       = u + v;
                d[i + len + j] = u - v;
            }
        }
    }
    constexpr double kInvSqrt128 = 0.088388347648318440550; // 1.0 / sqrt(128.0)
    for (size_t i = 0; i < 128; ++i) {
        x[i] = static_cast<float>(std::clamp(d[i] * kInvSqrt128, -kMax, kMax));
    }
}

} // namespace

void wht128_inplace(float x[128]) noexcept {
    float amax = 0.0f;
    for (size_t i = 0; i < 128; ++i) {
        amax = std::max(amax, std::fabs(x[i]));
    }
    if (amax >= 1e36f) {
        wht128_inplace_fp64(x);
        return;
    }
    for (size_t len = 1; len < 128; len <<= 1) {
        for (size_t i = 0; i < 128; i += (len << 1)) {
            for (size_t j = 0; j < len; ++j) {
                float u = x[i + j];
                float v = x[i + len + j];
                x[i + j]       = u + v;
                x[i + len + j] = u - v;
            }
        }
    }
    constexpr float kInvSqrt128 = 0.08838834764831845f; // 1.0f / sqrt(128.0f)
    for (size_t i = 0; i < 128; ++i) {
        x[i] *= kInvSqrt128;
    }
}

uint16_t fp32_to_bf16(float f) noexcept {
    uint32_t bits = 0;
    std::memcpy(&bits, &f, sizeof(bits));
    if ((bits & 0x7F800000u) == 0x7F800000u) {
        if ((bits & 0x007FFFFFu) != 0u) {
            return static_cast<uint16_t>((bits >> 16) | 0x0040u);
        }
        return static_cast<uint16_t>(bits >> 16);
    }
    uint32_t lsb = (bits >> 16) & 1u;
    uint32_t rounding_bias = 0x00007FFFu + lsb;
    bits += rounding_bias;
    return static_cast<uint16_t>(bits >> 16);
}

float bf16_to_fp32(uint16_t b) noexcept {
    uint32_t bits = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

// Exact portable IEEE-754 binary32 -> binary16 (round-to-nearest-even).
uint16_t fp32_to_fp16(float f) noexcept {
    uint32_t bits = 0;
    std::memcpy(&bits, &f, sizeof(bits));
    const uint16_t sign = static_cast<uint16_t>((bits >> 16) & 0x8000u);
    const uint32_t exp  = (bits >> 23) & 0xFFu;
    const uint32_t mant = bits & 0x007FFFFFu;

    if (exp == 0xFFu) {
        if (mant != 0u) {
            return static_cast<uint16_t>(sign | 0x7E00u | static_cast<uint16_t>(mant >> 13));
        }
        return static_cast<uint16_t>(sign | 0x7C00u);
    }

    int32_t new_exp = static_cast<int32_t>(exp) - 127 + 15;
    if (new_exp >= 31) {
        return static_cast<uint16_t>(sign | 0x7C00u); // Overflow -> Inf
    }
    if (new_exp <= 0) {
        if (new_exp < -10) {
            return sign; // Underflow -> signed zero
        }
        // Subnormal binary16
        uint32_t m = mant | 0x00800000u;
        uint32_t shift = static_cast<uint32_t>(14 - new_exp);
        uint32_t half_ulp = 1u << (shift - 1u);
        uint32_t round_bit = (m >> shift) & 1u;
        uint32_t rounded = (m + half_ulp - 1u + round_bit) >> shift;
        return static_cast<uint16_t>(sign | rounded);
    }

    uint32_t lsb = (mant >> 13) & 1u;
    uint32_t rounded_mant = mant + 0x00000FFFu + lsb;
    if (rounded_mant & 0x00800000u) {
        rounded_mant = 0u;
        ++new_exp;
        if (new_exp >= 31) {
            return static_cast<uint16_t>(sign | 0x7C00u);
        }
    }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(new_exp) << 10) | (rounded_mant >> 13));
}

// Exact portable IEEE-754 binary16 -> binary32.
float fp16_to_fp32(uint16_t h) noexcept {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp  = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x03FFu;
    uint32_t bits = 0;

    if (exp == 0u) {
        if (mant == 0u) {
            bits = sign;
        } else {
            uint32_t m = mant;
            int32_t e = -14;
            while ((m & 0x0400u) == 0u) {
                m <<= 1;
                --e;
            }
            m &= 0x03FFu;
            bits = sign | (static_cast<uint32_t>(e + 127) << 23) | (m << 13);
        }
    } else if (exp == 31u) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 127u - 15u) << 23) | (mant << 13);
    }

    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

namespace {

// Largest finite binary16. A block scale above it would encode as +Inf and dequantize as `0 * +Inf = NaN`.
inline constexpr float kFp16Max = 65504.0f;

inline uint16_t block_scale_fp16(float amax, float denom) noexcept {
    return fp32_to_fp16(std::min(amax / denom, kFp16Max));
}

void quantize_q8_blocks(const float* in, uint32_t num_elems, uint32_t block_size,
                        int8_t* out_codes, uint16_t* out_scales) noexcept {
    uint32_t num_blocks = num_elems / block_size;
    for (uint32_t b = 0; b < num_blocks; ++b) {
        const float* blk = in + b * block_size;
        float amax = 0.0f;
        for (uint32_t i = 0; i < block_size; ++i) {
            float a = std::fabs(blk[i]);
            if (a > amax) amax = a;
        }
        uint16_t s_fp16 = block_scale_fp16(amax, 127.0f);
        out_scales[b] = s_fp16;
        float s_f32 = fp16_to_fp32(s_fp16);
        float inv = (s_f32 > 0.0f) ? (1.0f / s_f32) : 0.0f;
        int8_t* q_blk = out_codes + b * block_size;
        for (uint32_t i = 0; i < block_size; ++i) {
            float scaled = std::rint(blk[i] * inv);
            scaled = std::clamp(scaled, -127.0f, 127.0f);
            q_blk[i] = static_cast<int8_t>(scaled);
        }
    }
}

void dequantize_q8_blocks(const int8_t* in_codes, const uint16_t* in_scales,
                          uint32_t num_elems, uint32_t block_size,
                          float* out) noexcept {
    uint32_t num_blocks = num_elems / block_size;
    for (uint32_t b = 0; b < num_blocks; ++b) {
        float s = fp16_to_fp32(in_scales[b]);
        const int8_t* q_blk = in_codes + b * block_size;
        float* dst_blk = out + b * block_size;
        for (uint32_t i = 0; i < block_size; ++i) {
            dst_blk[i] = static_cast<float>(q_blk[i]) * s;
        }
    }
}

void quantize_q4_b32(const float* in, uint32_t num_elems,
                     uint8_t* out_packed, uint16_t* out_scales) noexcept {
    constexpr uint32_t kBlock = 32;
    uint32_t num_blocks = num_elems / kBlock;
    for (uint32_t b = 0; b < num_blocks; ++b) {
        const float* blk = in + b * kBlock;
        float amax = 0.0f;
        for (uint32_t i = 0; i < kBlock; ++i) {
            float a = std::fabs(blk[i]);
            if (a > amax) amax = a;
        }
        uint16_t s_fp16 = block_scale_fp16(amax, 7.0f);
        out_scales[b] = s_fp16;
        float s_f32 = fp16_to_fp32(s_fp16);
        float inv = (s_f32 > 0.0f) ? (1.0f / s_f32) : 0.0f;
        uint8_t* p_blk = out_packed + b * (kBlock / 2);
        for (uint32_t i = 0; i < kBlock; i += 2) {
            int q0 = static_cast<int>(std::clamp(std::rint(blk[i] * inv), -8.0f, 7.0f)) + 8;
            int q1 = static_cast<int>(std::clamp(std::rint(blk[i + 1] * inv), -8.0f, 7.0f)) + 8;
            p_blk[i / 2] = static_cast<uint8_t>((q0 & 0xFu) | ((q1 & 0xFu) << 4));
        }
    }
}

void dequantize_q4_b32(const uint8_t* in_packed, const uint16_t* in_scales,
                       uint32_t num_elems, float* out) noexcept {
    constexpr uint32_t kBlock = 32;
    uint32_t num_blocks = num_elems / kBlock;
    for (uint32_t b = 0; b < num_blocks; ++b) {
        float s = fp16_to_fp32(in_scales[b]);
        const uint8_t* p_blk = in_packed + b * (kBlock / 2);
        float* dst_blk = out + b * kBlock;
        for (uint32_t i = 0; i < kBlock; i += 2) {
            uint8_t byte = p_blk[i / 2];
            int q0 = static_cast<int>(byte & 0xFu) - 8;
            int q1 = static_cast<int>((byte >> 4) & 0xFu) - 8;
            dst_blk[i]     = static_cast<float>(q0) * s;
            dst_blk[i + 1] = static_cast<float>(q1) * s;
        }
    }
}

} // namespace

void quantize_kv_row(const float in_f32[kKVDim],
                     KVDtype dtype,
                     bool is_key,
                     uint8_t* out_packed) noexcept {
    if (dtype == KVDtype::BF16) {
        auto* dst = reinterpret_cast<uint16_t*>(out_packed);
        for (uint32_t i = 0; i < kKVDim; ++i) {
            dst[i] = fp32_to_bf16(in_f32[i]);
        }
        return;
    }

    float work[kKVDim];
    std::memcpy(work, in_f32, sizeof(work));

    if (is_key && (dtype == KVDtype::WHT_KQ8B16_VQ8B32 || dtype == KVDtype::WHT_KQ8B16_VQ4B32)) {
        for (uint32_t h = 0; h < kNumKVHeads; ++h) {
            wht128_inplace(work + h * kHeadDim);
        }
    }

    if (dtype == KVDtype::Q8_B32) {
        auto* codes  = reinterpret_cast<int8_t*>(out_packed);
        auto* scales = reinterpret_cast<uint16_t*>(out_packed + kKVDim);
        quantize_q8_blocks(work, kKVDim, 32, codes, scales);
    } else if (dtype == KVDtype::WHT_KQ8B16_VQ8B32) {
        uint32_t blk = is_key ? 16u : 32u;
        auto* codes  = reinterpret_cast<int8_t*>(out_packed);
        auto* scales = reinterpret_cast<uint16_t*>(out_packed + kKVDim);
        quantize_q8_blocks(work, kKVDim, blk, codes, scales);
    } else if (dtype == KVDtype::WHT_KQ8B16_VQ4B32) {
        if (is_key) {
            auto* codes  = reinterpret_cast<int8_t*>(out_packed);
            auto* scales = reinterpret_cast<uint16_t*>(out_packed + kKVDim);
            quantize_q8_blocks(work, kKVDim, 16, codes, scales);
        } else {
            auto* packed = out_packed;
            auto* scales = reinterpret_cast<uint16_t*>(out_packed + (kKVDim / 2));
            quantize_q4_b32(work, kKVDim, packed, scales);
        }
    }
}

void dequantize_kv_row(const uint8_t* in_packed,
                       KVDtype dtype,
                       bool is_key,
                       float out_f32[kKVDim]) noexcept {
    if (dtype == KVDtype::BF16) {
        const auto* src = reinterpret_cast<const uint16_t*>(in_packed);
        for (uint32_t i = 0; i < kKVDim; ++i) {
            out_f32[i] = bf16_to_fp32(src[i]);
        }
        return;
    }

    if (dtype == KVDtype::Q8_B32) {
        const auto* codes  = reinterpret_cast<const int8_t*>(in_packed);
        const auto* scales = reinterpret_cast<const uint16_t*>(in_packed + kKVDim);
        dequantize_q8_blocks(codes, scales, kKVDim, 32, out_f32);
    } else if (dtype == KVDtype::WHT_KQ8B16_VQ8B32) {
        uint32_t blk = is_key ? 16u : 32u;
        const auto* codes  = reinterpret_cast<const int8_t*>(in_packed);
        const auto* scales = reinterpret_cast<const uint16_t*>(in_packed + kKVDim);
        dequantize_q8_blocks(codes, scales, kKVDim, blk, out_f32);
    } else if (dtype == KVDtype::WHT_KQ8B16_VQ4B32) {
        if (is_key) {
            const auto* codes  = reinterpret_cast<const int8_t*>(in_packed);
            const auto* scales = reinterpret_cast<const uint16_t*>(in_packed + kKVDim);
            dequantize_q8_blocks(codes, scales, kKVDim, 16, out_f32);
        } else {
            const auto* packed = in_packed;
            const auto* scales = reinterpret_cast<const uint16_t*>(in_packed + (kKVDim / 2));
            dequantize_q4_b32(packed, scales, kKVDim, out_f32);
        }
    }

    if (is_key && (dtype == KVDtype::WHT_KQ8B16_VQ8B32 || dtype == KVDtype::WHT_KQ8B16_VQ4B32)) {
        for (uint32_t h = 0; h < kNumKVHeads; ++h) {
            wht128_inplace(out_f32 + h * kHeadDim);
        }
    }
}

} // namespace quant

// ============================================================================
// 3. KVCacheManagerImpl (Discrete-VRAM Paged Global Pool + Rings + Radix + SSD)
// ============================================================================
namespace {

inline constexpr uint64_t kAutoSizeHeadroomBytes  = 1536ULL << 20; // >= 1.5 GiB for arena + graphs + driver
inline constexpr uint32_t kPageTablePinnedRing    = 4u;            // 4x tiny pinned ring per slot (zero H2D races)
// Persisted metadata inside `LeafRingSnapshotData::has_draft_state` (verbatim in `.idt` SSD header):
//   - bit 0:     `kDraftStateDSpark`
//   - bit 1:     `kDraftStateDFlash2`
//   - bits 2..6: `safe_max_backoff = kRingMargin - m` (5-bit unsigned in [0..16]) when bit 7 is set
//   - bit 7:     `kDraftStateDeferredFlag` (1 => snapshot captured after m >= 1 deferred ring rows)
inline constexpr uint8_t  kDraftStateDeferredFlag = 1u << 7;
inline constexpr uint8_t  kDraftStateBackoffShift = 2u;
inline constexpr uint8_t  kDraftStateBackoffMask  = 0x1Fu;

} // namespace

struct SlotInternal {
    bool             in_use              = false;
    bool             buffers_allocated   = false;
    uint32_t         slot_index          = 0;
    SequenceKVState  state{};

    bool             open_verify_active  = false;
    uint32_t         open_base_len       = 0;
    uint32_t         open_candidate_rows = 0;
    uint32_t         max_written_len     = 0; // High-water ring position written on GPU for this slot
    uint32_t         dspark_l1_cap       = 0;

    // Discrete-VRAM DeviceBuffers owned by this slot (ZERO host_ptr!)
    DeviceBuffer     page_table_buf;
    DeviceBuffer     hot_bf16_buf;
    DeviceBuffer     swa_rings_buf;
    DeviceBuffer     conv_rings_buf;
    DeviceBuffer     dflash_kv_buf;
    DeviceBuffer     dspark_kv_buf;
    DeviceBuffer     dspark_frnn_buf;

    // Tiny pinned ring staging for async page-table uploads (e.g. 4 x 1 KiB = 4 KiB/slot)
    PinnedBuffer     page_table_pinned;
    uint64_t         page_table_stride   = 0;
    uint32_t         page_table_ring_idx = 0;

    std::vector<Hash256> pinned_page_hashes;
};

struct PhysicalPage {
    int32_t  page_id    = -1;
    uint32_t ref_count  = 0;
    bool     in_radix   = false;
    Hash256  radix_hash{};
};

class KVCacheManagerImpl final : public KVCacheManager {
public:
    KVCacheManagerImpl(HipDevice& device,
                       const EngineConfig& cfg,
                       const Hash256& build_fp)
        : device_(device),
          cfg_(cfg),
          build_fp_(build_fp),
          geom_(KVPoolGeometry::compute(cfg.kv_dtype, cfg.kv_page_tokens)),
          max_pages_per_seq_((cfg.max_model_len + geom_.page_tokens - 1u) / geom_.page_tokens),
          radix_(build_fp, geom_.page_tokens,
                 std::min<uint64_t>(cfg.ram_cache_max_bytes > 0 ? (cfg.ram_cache_max_bytes / 2ULL)
                                                                : (512ULL * 1024 * 1024),
                                    512ULL * 1024 * 1024)) {
        want_dflash_ = !cfg_.dflash_model_dir.empty() ||
                       cfg_.spec.mode == SpecMode::DFlash2 ||
                       cfg_.spec.mode == SpecMode::DFlash2Tree;
        want_dspark_ = !cfg_.skip_unused_mtp && !want_dflash_ &&
                       (cfg_.spec.mode == SpecMode::DSpark || cfg_.spec.mode == SpecMode::Cascade);
    }

    ~KVCacheManagerImpl() override {
        shutdown_async_snapshot_worker();
        ssd_.shutdown();
    }

    Status init() {
        const uint32_t num_slots = std::max<uint32_t>(1u, cfg_.max_num_seqs);
        slots_.resize(num_slots);
        for (uint32_t i = 0; i < num_slots; ++i) {
            slots_[i].slot_index     = i;
            slots_[i].state.kv_dtype = cfg_.kv_dtype;
        }

        // Auto-size full_pool_pages from device.mem_info().free_bytes leaving >= 1.5 GiB headroom
        // plus fixed per-slot ring VRAM when cfg.kv_budget_mb == 0.
        uint64_t page_pool_budget = 0;
        if (cfg_.kv_budget_mb > 0) {
            page_pool_budget = static_cast<uint64_t>(cfg_.kv_budget_mb) << 20;
        } else {
            HipMemInfo mi{};
            Status mi_st = device_.mem_info(&mi);
            if (mi_st.ok() && mi.free_bytes > 0) {
                const uint64_t per_slot_vram = geom_.per_slot_fixed_vram_bytes(
                    want_dflash_, want_dspark_, max_pages_per_seq_);
                const uint64_t reserved = kAutoSizeHeadroomBytes +
                                          static_cast<uint64_t>(num_slots) * per_slot_vram;
                if (mi.free_bytes > reserved) {
                    page_pool_budget = mi.free_bytes - reserved;
                } else {
                    page_pool_budget = 4ULL * geom_.global_page_bytes;
                }
            } else {
                page_pool_budget = 2ULL << 30;
            }
        }

        const uint64_t computed_pages = page_pool_budget / std::max<uint64_t>(1ULL, geom_.global_page_bytes);
        total_pages_ = static_cast<uint32_t>(std::clamp<uint64_t>(computed_pages, 4ULL, 65536ULL));

        pages_.resize(total_pages_);
        ssd_pins_ = std::make_unique<std::atomic<uint32_t>[]>(total_pages_);
        free_pages_.reserve(total_pages_);
        for (uint32_t i = 0; i < total_pages_; ++i) {
            pages_[i].page_id = static_cast<int32_t>(i);
            free_pages_.push_back(static_cast<int32_t>(total_pages_ - 1u - i));
        }

        // Allocate discrete-VRAM contiguous global full-attention KV slabs:
        //   full_kv_slab_k_        : [8, total_pages_, page_tokens * k_data_tok_bytes]
        //   full_kv_slab_v_        : [8, total_pages_, page_tokens * v_data_tok_bytes]
        //   full_kv_scales_k_ / v_ : [8, total_pages_, page_tokens * scale_tok_bytes] (if quantized)
        const uint64_t total_full_toks = static_cast<uint64_t>(kNumFullVisits) * total_pages_ * geom_.page_tokens;
        Status st = device_.alloc_device(total_full_toks * geom_.k_data_tok_bytes, &full_kv_slab_k_);
        if (!st.ok()) return st;

        st = device_.alloc_device(total_full_toks * geom_.v_data_tok_bytes, &full_kv_slab_v_);
        if (!st.ok()) return st;

        if (geom_.k_scale_tok_bytes > 0) {
            st = device_.alloc_device(total_full_toks * geom_.k_scale_tok_bytes, &full_kv_scales_k_);
            if (!st.ok()) return st;
        }
        if (geom_.v_scale_tok_bytes > 0) {
            st = device_.alloc_device(total_full_toks * geom_.v_scale_tok_bytes, &full_kv_scales_v_);
            if (!st.ok()) return st;
        }

        // Allocate bounded reusable PinnedBuffer staging for KV page & ring-snapshot DMA transfers
        // (up to 64 MiB for 2x32 MiB double-buffered D2H/H2D overlap, well within PinnedPool's 512 MiB cap).
        uint64_t staging_bytes = std::max<uint64_t>(geom_.global_page_bytes, 64ULL << 20);
        const uint64_t pool_cap = device_.pinned_pool().capacity_bytes();
        if (pool_cap > 0) {
            const uint64_t max_allowed = std::max<uint64_t>(1ULL << 20, pool_cap / 4ULL);
            staging_bytes = std::min(staging_bytes, max_allowed);
        }
        staging_bytes = align_up(staging_bytes, kSsdFileAlign);
        st = device_.alloc_pinned(staging_bytes, &kv_staging_pinned_);
        if (!st.ok() && staging_bytes > (16ULL << 20)) {
            st = device_.alloc_pinned(16ULL << 20, &kv_staging_pinned_);
        }
        if (!st.ok()) {
            // Fall back to smaller 4 MiB staging if PinnedPool is tightly bounded
            st = device_.alloc_pinned(4ULL << 20, &kv_staging_pinned_);
            if (!st.ok()) return st;
        }

        // Pre-allocate all sequence slot VRAM buffers at startup (zero runtime hipMalloc in serving!)
        for (uint32_t s_idx = 0; s_idx < num_slots; ++s_idx) {
            st = ensure_slot_buffers_allocated_locked(slots_[s_idx]);
            if (!st.ok()) return st;
        }

        // Pre-warm host AlignedBuffer pool for ring snapshots and SSD page I/O
        if (cfg_.enable_prefix_cache && cfg_.enable_ring_snapshots) {
            const uint64_t draft_est = want_dflash_
                ? geom_.dflash_kv_rings_bytes
                : (want_dspark_ ? (geom_.dspark_kv_rings_bytes + geom_.dspark_f_rnn_bytes) : 0ULL);
            const uint64_t tail_est = align_up(
                geom_.swa_rings_bytes + geom_.conv_rings_bytes + draft_est + geom_.full_hot_bf16_bytes,
                kSsdFileAlign);
            if (snap_pool_opt_enabled()) {
                if (cfg_.ram_cache_max_bytes == 0 || cfg_.ram_cache_max_bytes >= (512ULL * 1024 * 1024)) {
                    AlignedBuffer::prewarm(tail_est, 2u);
                    AlignedBuffer::prewarm(64ULL * 1024 * 1024, 2u);
                } else {
                    AlignedBuffer::prewarm(tail_est, 1u);
                }
            } else {
                AlignedBuffer::prewarm(tail_est, 1u);
            }
        }

        if (!cfg_.ssd_cache_dir.empty() && cfg_.enable_prefix_cache) {
            // The page geometry is fixed for the lifetime of the store (persisted in every `.ips` header).
            st = ssd_.init(cfg_.ssd_cache_dir, build_fp_,
                           cfg_.ssd_cache_max_bytes, cfg_.ssd_io_threads,
                           geom_.page_tokens, cfg_.kv_dtype);
            if (!st.ok()) return st;
            AlignedBuffer::prewarm(geom_.global_page_bytes, 4);
        }

        // Start lightweight background snapshot drain thread + pre-create HipEvents on this GPU
        // so prompt-boundary ring unroll (`0.35 ms` GPU->GPU) NEVER stalls `compute_stream` with
        // synchronous 217 MiB D2H copies during decode!
        if (cfg_.enable_prefix_cache) {
            (void)device_.set_current();
            std::unique_ptr<HipEvent> ue, d0, d1;
            if (HipEvent::create(false, &ue).ok()) {
                unroll_done_ev_ = std::move(ue);
                if (HipEvent::create(false, &d0).ok() && HipEvent::create(false, &d1).ok()) {
                    drain_ev_[0] = std::move(d0);
                    drain_ev_[1] = std::move(d1);
                }
                snap_drain_thread_ = std::thread([this]() { snap_drain_loop(); });
            }
        }

        return Status::Ok();
    }

    Status acquire_slot(uint32_t seq_id, SequenceKVState** out_slot) override {
        if (out_slot == nullptr) {
            return Status::Err(ErrorCode::InvalidArgument, "acquire_slot: out_slot is null");
        }
        std::lock_guard<std::mutex> lock(mu_);

        auto it = seq_to_slot_.find(seq_id);
        if (it != seq_to_slot_.end()) {
            *out_slot = &slots_[it->second].state;
            return Status::Ok();
        }

        SlotInternal* chosen = nullptr;
        for (auto& s : slots_) {
            if (!s.in_use) {
                chosen = &s;
                break;
            }
        }
        if (chosen == nullptr) {
            return Status::Err(ErrorCode::Busy, "No free KV sequence slots available");
        }

        Status st = ensure_slot_buffers_allocated_locked(*chosen);
        if (!st.ok()) return st;

        chosen->in_use              = true;
        chosen->open_verify_active  = false;
        chosen->open_base_len       = 0;
        chosen->open_candidate_rows = 0;
        chosen->max_written_len     = 0;
        chosen->state.seq_id        = seq_id;
        chosen->state.slot_index    = chosen->slot_index;
        chosen->state.seq_len       = 0;
        chosen->state.snapshot_len  = 0;
        chosen->state.kv_dtype      = cfg_.kv_dtype;
        chosen->state.full_page_ids.clear();
        chosen->pinned_page_hashes.clear();

        if (chosen->state.full_page_table_gpu.valid()) {
            st = device_.compute_stream().memset_async(
                chosen->state.full_page_table_gpu, 0xFF, chosen->state.full_page_table_gpu.size);
            if (!st.ok()) return st;
        }

        seq_to_slot_[seq_id] = chosen->slot_index;
        *out_slot = &chosen->state;
        return Status::Ok();
    }

    void release_slot(uint32_t seq_id) override {
        std::lock_guard<std::mutex> lock(mu_);
        auto it = seq_to_slot_.find(seq_id);
        if (it == seq_to_slot_.end()) return;

        SlotInternal& s = slots_[it->second];
        release_slot_pages_locked(s);
        s.in_use              = false;
        s.open_verify_active  = false;
        s.open_base_len       = 0;
        s.open_candidate_rows = 0;
        s.max_written_len     = 0;
        s.state.seq_id        = 0;
        s.state.seq_len       = 0;
        s.state.snapshot_len  = 0;
        seq_to_slot_.erase(it);
    }

    Status ensure_capacity(SequenceKVState& slot, HipStream& stream, uint32_t target_len) override {
        if (target_len > cfg_.max_model_len) {
            return Status::Err(ErrorCode::ContextOverflow,
                               "ensure_capacity: target_len exceeds max_model_len");
        }
        std::unique_lock<std::mutex> lock(mu_);
        const uint32_t needed_pages = (target_len + geom_.page_tokens - 1u) / geom_.page_tokens;

        // Copy-On-Write (COW) any tail page that will be written at or after slot.seq_len and is shared with another
        // slot OR published in the radix tree: a canonical page is immutable even when this slot is its only holder.
        auto needs_cow = [this](int32_t pid) {
            return pid >= 0 && static_cast<size_t>(pid) < pages_.size() &&
                   (pages_[pid].ref_count > 1 || pages_[pid].in_radix);
        };
        if (!slot.full_page_ids.empty()) {
            const uint32_t active_write_page = slot.seq_len / geom_.page_tokens;
            if (active_write_page < slot.full_page_ids.size()) {
                for (size_t idx = active_write_page; idx < slot.full_page_ids.size(); ++idx) {
                    int32_t pid = slot.full_page_ids[idx];
                    if (needs_cow(pid)) {
                        int32_t cow_pid = -1;
                        Status st = alloc_physical_page_locked(&cow_pid);
                        if (!st.ok() && st.code == ErrorCode::OutOfMemory &&
                            (ssd_.pending_write_bytes() > 0 || has_pending_snapshot_drain())) {
                            lock.unlock();
                            wait_pending_snapshot_drain();
                            ssd_.flush_pending();
                            lock.lock();
                            if (idx >= slot.full_page_ids.size()) break;
                            pid = slot.full_page_ids[idx];
                            if (!needs_cow(pid)) continue;
                            st = alloc_physical_page_locked(&cow_pid);
                        }
                        if (!st.ok() && st.code == ErrorCode::OutOfMemory && pages_[pid].ref_count == 1) {
                            // Pool exhausted and this slot is the page's only holder: withdraw it from the radix tree
                            // (an SSD copy, if any, stays valid) and write in place instead of failing the request.
                            detach_sole_owner_radix_page_locked(find_slot_locked(slot.seq_id), pid);
                            continue;
                        }
                        if (!st.ok()) return st;

                        st = copy_physical_page_d2d(stream, pid, cow_pid);
                        if (!st.ok()) {
                            decrement_page_ref_locked(cow_pid);
                            return st;
                        }
                        drop_slot_page_locked(find_slot_locked(slot.seq_id), pid);
                        slot.full_page_ids[idx] = cow_pid;
                    }
                }
            }
        }

        while (slot.full_page_ids.size() < needed_pages) {
            int32_t pid = -1;
            Status st = alloc_physical_page_locked(&pid);
            if (!st.ok() && st.code == ErrorCode::OutOfMemory &&
                (ssd_.pending_write_bytes() > 0 || has_pending_snapshot_drain())) {
                lock.unlock();
                wait_pending_snapshot_drain();
                ssd_.flush_pending();
                lock.lock();
                st = alloc_physical_page_locked(&pid);
            }
            if (!st.ok()) return st;
            slot.full_page_ids.push_back(pid);
        }

        SlotInternal* s_int = find_slot_locked(slot.seq_id);
        if (s_int != nullptr && s_int->dspark_l1_cap > 0 && (target_len + kRingMargin) > s_int->dspark_l1_cap) {
            Status dst = grow_dspark_l1_locked(*s_int, stream, target_len + kRingMargin);
            if (!dst.ok()) return dst;
        }

        if (s_int != nullptr) {
            s_int->max_written_len = std::max<uint32_t>(s_int->max_written_len, target_len);
            return sync_page_table_to_gpu_locked(*s_int, stream);
        }
        return Status::Ok();
    }

    Status lookup_and_restore(SequenceKVState& slot,
                              HipStream& stream,
                              const int32_t* token_ids,
                              uint32_t num_tokens,
                              PrefixMatch* out_match) override {
        if (out_match == nullptr) {
            return Status::Err(ErrorCode::InvalidArgument, "lookup_and_restore: out_match is null");
        }
        *out_match = PrefixMatch{};

        if (!cfg_.enable_prefix_cache || token_ids == nullptr || num_tokens <= kMinPrefillPassRows) {
            return Status::Ok();
        }

        // Ensure any in-flight async `transfer_stream()` snapshot drain is committed to `radix_`
        // (and `ring_snap_dev_buf_` / `kv_staging_pinned_` are free) before prefix lookup/restore!
        wait_pending_snapshot_drain();

        RadixLookupResult r = radix_.lookup(token_ids, num_tokens,
                                            ssd_.is_enabled() ? &ssd_ : nullptr,
                                            cfg_.enable_ring_snapshots);
        if (r.effective_resume == 0) {
            return Status::Ok();
        }

        const uint32_t pages_to_restore = std::min<uint32_t>(
            r.matched_full_pages,
            (r.effective_resume + geom_.page_tokens - 1u) / geom_.page_tokens);

        std::vector<int32_t> restored_page_ids(pages_to_restore, -1);
        std::vector<Hash256> ssd_hashes_to_load;
        std::vector<size_t>  ssd_page_indices;

        {
            std::unique_lock<std::mutex> lock(mu_);
            SlotInternal* s_int = find_slot_locked(slot.seq_id);
            if (s_int != nullptr) {
                release_slot_pages_locked(*s_int);
            }

            for (uint32_t i = 0; i < pages_to_restore; ++i) {
                int32_t ram_pid = (i < r.ram_page_ids.size()) ? r.ram_page_ids[i] : -1;
                if (s_int != nullptr && ram_pid >= 0 && static_cast<size_t>(ram_pid) < pages_.size() &&
                    pages_[ram_pid].in_radix && pages_[ram_pid].radix_hash == r.page_hashes[i]) {
                    pages_[ram_pid].ref_count += 1;
                    radix_.add_page_ref(r.page_hashes[i]);
                    s_int->pinned_page_hashes.push_back(r.page_hashes[i]);
                    restored_page_ids[i] = ram_pid;
                    out_match->from_ram  = true;
                } else {
                    int32_t new_pid = -1;
                    Status st = alloc_physical_page_locked(&new_pid);
                    if (!st.ok() && st.code == ErrorCode::OutOfMemory && ssd_.pending_write_bytes() > 0) {
                        lock.unlock();
                        ssd_.flush_pending();
                        lock.lock();
                        s_int = find_slot_locked(slot.seq_id);
                        st = alloc_physical_page_locked(&new_pid);
                    }
                    if (!st.ok()) {
                        if (s_int != nullptr) release_slot_pages_locked(*s_int);
                        for (int32_t pid : restored_page_ids) {
                            decrement_page_ref_locked(pid);
                        }
                        restored_page_ids.clear();
                        *out_match = PrefixMatch{};
                        return st;
                    }
                    restored_page_ids[i] = new_pid;

                    ssd_hashes_to_load.push_back(r.page_hashes[i]);
                    ssd_page_indices.push_back(i);
                    out_match->from_ssd = true;
                }
            }
        }

        auto rollback_restored = [&]() {
            std::lock_guard<std::mutex> lock(mu_);
            SlotInternal* s_int = find_slot_locked(slot.seq_id);
            if (s_int != nullptr) {
                release_slot_pages_locked(*s_int);
                s_int->max_written_len = 0;
            } else {
                for (int32_t pid : slot.full_page_ids) {
                    decrement_page_ref_locked(pid);
                }
                slot.full_page_ids.clear();
            }
            for (int32_t pid : restored_page_ids) {
                decrement_page_ref_locked(pid);
            }
            restored_page_ids.clear();
            slot.seq_len      = 0;
            slot.snapshot_len = 0;
            *out_match        = PrefixMatch{};
        };

        // Load missing pages from NVMe SSD (`O_DIRECT`) in parallel into host AlignedBuffers,
        // then upload each page to discrete VRAM via bounded `kv_staging_pinned_`.
        if (!ssd_hashes_to_load.empty()) {
            const size_t n_ssd = ssd_page_indices.size();
            std::vector<AlignedBuffer> host_pages(n_ssd);
            std::vector<void*> dst_ptrs(n_ssd, nullptr);
            for (size_t k = 0; k < n_ssd; ++k) {
                Status st = AlignedBuffer::allocate(geom_.global_page_bytes, &host_pages[k]);
                if (!st.ok()) {
                    rollback_restored();
                    return st;
                }
                dst_ptrs[k] = host_pages[k].ptr;
            }

            uint64_t batch_bytes = 0;
            double   batch_ms    = 0.0;
            Status read_st = ssd_.read_global_pages_batch(
                ssd_hashes_to_load,
                geom_.page_tokens,
                cfg_.kv_dtype,
                dst_ptrs,
                geom_.global_page_bytes,
                &batch_bytes,
                &batch_ms);

            if (!read_st.ok()) {
                rollback_restored();
                return Status::Ok();
            }

            for (size_t k = 0; k < n_ssd; ++k) {
                const size_t  idx = ssd_page_indices[k];
                const int32_t pid = restored_page_ids[idx];
                Status up_st = scatter_host_to_physical_page(stream, host_pages[k].ptr, pid);
                if (!up_st.ok()) {
                    rollback_restored();
                    return up_st;
                }
            }

            out_match->ssd_read_bytes += batch_bytes;
            out_match->ssd_load_ms    += batch_ms;

            // Hydrate PageNode entries in RAM without clobbering any existing resident page owner.
            radix_.insert_pages(token_ids, pages_to_restore, nullptr, /*on_ssd=*/true);

            std::lock_guard<std::mutex> lock(mu_);
            SlotInternal* s_int = find_slot_locked(slot.seq_id);
            for (size_t k = 0; k < ssd_page_indices.size(); ++k) {
                const size_t  idx = ssd_page_indices[k];
                const int32_t pid = restored_page_ids[idx];
                publish_radix_page_locked(s_int, pid, ssd_hashes_to_load[k]);
            }
        }

        std::shared_ptr<LeafRingSnapshotData> snap_ptr;
        if (r.has_leaf_snapshot) {
            if (r.leaf_in_ram) {
                snap_ptr = radix_.get_ram_leaf_snapshot(r.leaf_entry_hash);
                if (snap_ptr != nullptr) {
                    out_match->from_ram = true;
                }
            }
            if (snap_ptr == nullptr && r.leaf_on_ssd && ssd_.is_enabled()) {
                auto loaded = std::make_shared<LeafRingSnapshotData>();
                uint64_t tail_bytes = 0;
                double   tail_ms    = 0.0;
                Status st = ssd_.read_leaf_tail(r.leaf_entry_hash, cfg_.kv_dtype,
                                                loaded.get(), &tail_bytes, &tail_ms);
                if (st.ok()) {
                    snap_ptr = loaded;
                    out_match->from_ssd        = true;
                    out_match->ssd_read_bytes += tail_bytes;
                    out_match->ssd_load_ms    += tail_ms;
                    radix_.insert_leaf_snapshot(token_ids, r.snapshot_len, snap_ptr, true);
                } else if (cfg_.enable_ring_snapshots) {
                    rollback_restored();
                    return Status::Ok();
                }
            }
        }

        // Check persisted deferred-capture margin (`safe_max_backoff = kRingMargin - m` packed in
        // bits `[2..6]` of `has_draft_state` when bit 7 `kDraftStateDeferredFlag` is set):
        //   - For `backoff == 0` (multi-turn `rem >= 17`): ALWAYS 100% bit-exact for all `m <= 16`.
        //   - For `1 <= backoff <= safe_max_backoff`: 100% bit-exact (`[P-backoff-1024..P-backoff)`,
        //     `[P-backoff-3..P-backoff)`, `[P-backoff-48..P-backoff)` untouched by `m` decode rows!).
        //   - Reject ONLY when `backoff > safe_max_backoff` (survives RAM eviction & SSD restarts!).
        if (snap_ptr != nullptr &&
            (snap_ptr->has_draft_state & kDraftStateDeferredFlag) != 0u) {
            const uint32_t safe_max_backoff =
                static_cast<uint32_t>((snap_ptr->has_draft_state >> kDraftStateBackoffShift) & kDraftStateBackoffMask);
            const uint32_t backoff = (snap_ptr->prompt_len > r.effective_resume)
                                         ? (snap_ptr->prompt_len - r.effective_resume)
                                         : 0u;
            if (backoff > safe_max_backoff) {
                rollback_restored();
                return Status::Ok();
            }
        }

        {
            std::lock_guard<std::mutex> lock(mu_);
            slot.full_page_ids = std::move(restored_page_ids);
            restored_page_ids.clear();
            if (SlotInternal* s_int = find_slot_locked(slot.seq_id); s_int != nullptr) {
                s_int->max_written_len = r.effective_resume;
            }
        }
        slot.seq_len = r.effective_resume;
        Status cap_st = ensure_capacity(slot, stream, r.effective_resume);
        if (!cap_st.ok()) {
            rollback_restored();
            return cap_st;
        }

        if (snap_ptr != nullptr) {
            Status st;
            {
                std::lock_guard<std::mutex> tlk(transfer_mu_);
                const RingTransferHooks* active_hooks = ring_hooks_.has_reroll() ? &ring_hooks_ : nullptr;
                if (active_hooks != nullptr && ring_snap_dev_buf_.valid() && !slot.swa_ring_snapshot.valid()) {
                    slot.swa_ring_snapshot = ring_snap_dev_buf_.view();
                }
                st = restore_leaf_ring_snapshot(slot, geom_, stream, kv_staging_pinned_.view(),
                                                *snap_ptr, r.effective_resume, active_hooks);
            }
            if (!st.ok()) {
                rollback_restored();
                return st;
            }
            slot.snapshot_len            = snap_ptr->prompt_len;
            out_match->has_leaf_snapshot = true;
            out_match->has_draft_state =
                (snap_ptr->has_draft_state & (kDraftStateDFlash2 | kDraftStateDSpark)) != 0u;
        }

        out_match->matched_tokens        = r.effective_resume;
        out_match->raw_matched           = r.raw_matched_tokens;
        out_match->matched_full_page_ids = slot.full_page_ids;
        return Status::Ok();
    }

    Status capture_prompt_snapshot(SequenceKVState& slot,
                                   HipStream& stream,
                                   const int32_t* token_ids,
                                   uint32_t prompt_len) override {
        if (token_ids == nullptr || prompt_len == 0) {
            return Status::Err(ErrorCode::InvalidArgument, "capture_prompt_snapshot: empty prompt");
        }
        if (!cfg_.enable_prefix_cache) {
            return Status::Ok();
        }

        uint32_t full_pages = prompt_len / geom_.page_tokens;
        std::vector<Hash256> page_hashes;
        std::vector<int32_t> page_ids_snapshot;
        bool all_already_in_radix = true;
        uint32_t active_slots_now = 1;
        uint32_t high_water_len   = slot.seq_len;

        {
            std::lock_guard<std::mutex> lock(mu_);
            active_slots_now = static_cast<uint32_t>(seq_to_slot_.size());
            if (SlotInternal* s_int = find_slot_locked(slot.seq_id); s_int != nullptr) {
                high_water_len = std::max<uint32_t>(high_water_len, s_int->max_written_len);
            }
            if (slot.full_page_ids.size() < full_pages) {
                full_pages = static_cast<uint32_t>(slot.full_page_ids.size());
            }
            page_ids_snapshot.assign(slot.full_page_ids.begin(),
                                     slot.full_page_ids.begin() + full_pages);
            for (uint32_t i = 0; i < full_pages; ++i) {
                int32_t pid = page_ids_snapshot[i];
                if (pid < 0 || static_cast<size_t>(pid) >= pages_.size() || !pages_[pid].in_radix) {
                    all_already_in_radix = false;
                    break;
                }
            }
        }

        const bool high_concurrency_burst = (active_slots_now >= 4u);
        if (high_concurrency_burst && cfg_.enable_ring_snapshots) {
            return Status::Ok();
        }
        const bool skip_redundant_tail =
            (slot.snapshot_len > 0 && prompt_len >= slot.snapshot_len &&
             (prompt_len - slot.snapshot_len) < kMinPrefillPassRows);

        const uint32_t ring_rows_past_prompt =
            (high_water_len > prompt_len) ? (high_water_len - prompt_len) : 0u;
        const bool ring_margin_intact = (ring_rows_past_prompt <= kRingMargin);

        // Reserve the single async snapshot-drain slot atomically BEFORE touching `ring_snap_dev_buf_`
        // or `unroll_done_ev_` so `compute_stream` ONLY launches the `0.35 ms` GPU->GPU unroll and
        // returns immediately while `snap_drain_thread_` drains on `transfer_stream()`!
        bool reserved_async_slot = false;
        if (snap_drain_thread_.joinable()) {
            std::unique_lock<std::mutex> lk(async_snap_mu_);
            async_snap_cv_.wait(lk, [this]() { return !async_snap_busy_; });
            async_snap_busy_    = true;
            reserved_async_slot = true;
        }
        struct AsyncSlotGuard {
            KVCacheManagerImpl* self   = nullptr;
            bool                active = false;
            void disarm() noexcept { active = false; }
            ~AsyncSlotGuard() {
                if (active && self != nullptr) {
                    {
                        std::lock_guard<std::mutex> lk(self->async_snap_mu_);
                        self->async_snap_busy_ = false;
                    }
                    self->async_snap_cv_.notify_all();
                }
            }
        } async_guard{this, reserved_async_slot};

        AsyncSnapJob async_job{};
        bool         unroll_event_recorded = false;
        std::shared_ptr<LeafRingSnapshotData> sync_snap;

        if (cfg_.enable_ring_snapshots && !skip_redundant_tail && ring_margin_intact) {
            bool queued_async_snap = false;
            if (reserved_async_slot && unroll_done_ev_ != nullptr) {
                auto snap = std::make_shared<LeafRingSnapshotData>();
                KvRingSnapshotDispatch disp{};
                bool can_gpu_unroll = false;
                Status pst = prepare_leaf_ring_snapshot_unroll(
                    slot, geom_, token_ids, prompt_len, build_fp_,
                    snap.get(), &disp, &can_gpu_unroll);
                const uint64_t total_bytes = pst.ok() ? snap->total_payload_bytes() : 0ULL;
                if (pst.ok() && can_gpu_unroll && total_bytes > 0ULL) {
                    Status ev_st = Status::Err(ErrorCode::Unsupported, "unroll hooks unavailable");
                    {
                        std::lock_guard<std::mutex> tlk(transfer_mu_);
                        if (ring_hooks_.has_unroll() && ring_snap_dev_buf_.valid() &&
                            ring_snap_dev_buf_.size() >= total_bytes) {
                            if (!slot.swa_ring_snapshot.valid()) {
                                slot.swa_ring_snapshot = ring_snap_dev_buf_.view();
                            }
                            disp.flat_snapshot = ring_snap_dev_buf_.view(0ULL, total_bytes);
                            ring_hooks_.unroll_gpu(stream, disp);
                            ev_st = stream.record_event(*unroll_done_ev_);
                            if (ev_st.ok()) {
                                ev_st = device_.transfer_stream().wait_event(*unroll_done_ev_);
                            }
                        }
                    }
                    if (ev_st.ok()) {
                        if (ring_rows_past_prompt > 0u) {
                            const uint32_t safe_max_backoff = kRingMargin - ring_rows_past_prompt;
                            snap->has_draft_state |=
                                kDraftStateDeferredFlag |
                                static_cast<uint8_t>((safe_max_backoff & kDraftStateBackoffMask)
                                                     << kDraftStateBackoffShift);
                        }
                        slot.snapshot_len          = prompt_len;
                        async_job.snap             = std::move(snap);
                        async_job.snap_bytes       = total_bytes;
                        async_job.prompt_tokens.assign(token_ids, token_ids + prompt_len);
                        async_job.prompt_len       = prompt_len;
                        async_job.offload_snap_ssd = ssd_.is_enabled() && !high_concurrency_burst;
                        unroll_event_recorded      = true;
                        queued_async_snap          = true;
                    }
                }
            }

            if (!queued_async_snap) {
                if (snap_pool_opt_enabled()) {
                    const uint64_t expected_bytes = compute_leaf_ring_snapshot_bytes(slot, geom_, prompt_len);
                    const uint64_t bucket_bytes   = AlignedBuffer::bucket_capacity(expected_bytes);
                    radix_.evict_ram_snapshots_for_incoming(bucket_bytes);
                }
                sync_snap = std::make_shared<LeafRingSnapshotData>();
                {
                    std::lock_guard<std::mutex> tlk(transfer_mu_);
                    const RingTransferHooks* active_hooks = ring_hooks_.has_unroll() ? &ring_hooks_ : nullptr;
                    if (active_hooks != nullptr && ring_snap_dev_buf_.valid() && !slot.swa_ring_snapshot.valid()) {
                        slot.swa_ring_snapshot = ring_snap_dev_buf_.view();
                    }
                    Status st = capture_leaf_ring_snapshot(slot, geom_, stream, kv_staging_pinned_.view(),
                                                           token_ids, prompt_len, build_fp_,
                                                           sync_snap.get(), active_hooks);
                    if (!st.ok()) return st;
                }
                if (ring_rows_past_prompt > 0u) {
                    const uint32_t safe_max_backoff = kRingMargin - ring_rows_past_prompt;
                    sync_snap->has_draft_state |=
                        kDraftStateDeferredFlag |
                        static_cast<uint8_t>((safe_max_backoff & kDraftStateBackoffMask)
                                             << kDraftStateBackoffShift);
                }
                slot.snapshot_len = prompt_len;
                radix_.insert_leaf_snapshot(token_ids, prompt_len, sync_snap, false);
            }
        }

        if (full_pages > 0 && !all_already_in_radix) {
            // Create / refresh radix nodes without page IDs; canonical residency is decided under `mu_`.
            radix_.insert_pages(token_ids, full_pages, nullptr,
                                false, &page_hashes);
            {
                std::lock_guard<std::mutex> lock(mu_);
                SlotInternal* s_int = find_slot_locked(slot.seq_id);
                for (uint32_t i = 0; i < full_pages; ++i) {
                    publish_radix_page_locked(s_int, page_ids_snapshot[i], page_hashes[i]);
                }
            }

            // Offload full pages to NVMe SSD: prefer async `transfer_stream()` drain on
            // `snap_drain_thread_` (0.0 ms compute-stream stall!), falling back to sync when needed.
            if (ssd_.is_enabled() && !high_concurrency_burst) {
                bool can_async_pages = reserved_async_slot && (unroll_done_ev_ != nullptr);
                if (can_async_pages && !unroll_event_recorded) {
                    Status ev_st = stream.record_event(*unroll_done_ev_);
                    if (ev_st.ok()) {
                        ev_st = device_.transfer_stream().wait_event(*unroll_done_ev_);
                    }
                    if (ev_st.ok()) {
                        unroll_event_recorded = true;
                    } else {
                        can_async_pages = false;
                    }
                }

                const uint32_t ptoks  = geom_.page_tokens;
                const KVDtype  dt     = cfg_.kv_dtype;
                const uint64_t pbytes = geom_.global_page_bytes;
                for (uint32_t i = 0; i < full_pages; ++i) {
                    Hash256 ph = page_hashes[i];
                    if (ssd_.has_global_page(ph)) {
                        radix_.mark_page_on_ssd(ph);
                    } else if (ssd_.try_claim_async_write(ph)) {
                        int32_t pid = page_ids_snapshot[i];
                        bool pinned = false;
                        {
                            std::lock_guard<std::mutex> lock(mu_);
                            if (pid >= 0 && static_cast<size_t>(pid) < pages_.size() &&
                                pages_[pid].in_radix && pages_[pid].radix_hash == ph) {
                                pages_[pid].ref_count += 1u;
                                radix_.add_page_ref(ph);
                                ssd_pins_[pid].fetch_add(1u, std::memory_order_relaxed);
                                pinned = true;
                            }
                        }
                        if (!pinned) {
                            ssd_.release_async_write_claim(ph);
                            continue;
                        }
                        if (can_async_pages) {
                            async_job.ssd_pages.emplace_back(pid, ph);
                        } else {
                            auto page_copy = std::make_shared<AlignedBuffer>();
                            Status alloc_st = AlignedBuffer::allocate(pbytes, page_copy.get());
                            Status dl_st = alloc_st.ok()
                                ? gather_physical_page_to_host(stream, pid, page_copy->ptr)
                                : alloc_st;
                            // The staged copy is private, so the physical ref drops now; the logical radix pin stays
                            // until the SSD write lands so RAM eviction cannot prune the node mid-write.
                            auto pin = std::make_shared<SsdWritePin>(*this, ph, pid);
                            {
                                std::lock_guard<std::mutex> lock(mu_);
                                decrement_page_ref_locked(pid);
                            }

                            if (dl_st.ok()) {
                                if (!ssd_.try_enqueue_async_write(
                                        pbytes, [this, ph, page_copy, ptoks, dt, pbytes, pin]() {
                                            if (ssd_.write_global_page(ph, ptoks, dt, page_copy->ptr, pbytes).ok()) {
                                                radix_.mark_page_on_ssd(ph);
                                            } else {
                                                ssd_.release_async_write_claim(ph);
                                            }
                                            pin->release();
                                        })) {
                                    ssd_.release_async_write_claim(ph);
                                }
                            } else {
                                ssd_.release_async_write_claim(ph);
                            }
                        }
                    }
                }
            }
        }

        if (sync_snap != nullptr && ssd_.is_enabled() && !high_concurrency_burst) {
            Hash256 eh = sync_snap->entry_hash;
            if (ssd_.has_leaf_tail(eh)) {
                radix_.mark_leaf_on_ssd(eh);
            } else if (ssd_.try_claim_async_write(eh)) {
                uint64_t snap_bytes = sync_snap->payload.size;
                if (!ssd_.try_enqueue_async_write(snap_bytes, [this, sync_snap, eh]() {
                        if (ssd_.write_leaf_tail(*sync_snap).ok()) {
                            radix_.mark_leaf_on_ssd(eh);
                        } else {
                            ssd_.release_async_write_claim(eh);
                        }
                    })) {
                    ssd_.release_async_write_claim(eh);
                }
            }
        }

        if (async_job.snap != nullptr || !async_job.ssd_pages.empty()) {
            {
                std::lock_guard<std::mutex> lk(async_snap_mu_);
                async_snap_job_ = std::move(async_job);
            }
            async_guard.disarm();
            async_snap_cv_.notify_one();
        }

        return Status::Ok();
    }

    Status open_verify(SequenceKVState& slot, uint32_t candidate_rows) override {
        if (candidate_rows == 0 || candidate_rows > kRingMargin) {
            return Status::Err(ErrorCode::InvalidArgument,
                               "open_verify: candidate_rows must be in [1, kRingMargin(16)]");
        }
        const uint32_t target_len = slot.seq_len + candidate_rows;
        if (target_len > cfg_.max_model_len) {
            return Status::Err(ErrorCode::ContextOverflow,
                               "open_verify: seq_len + candidate_rows exceeds max_model_len");
        }

        Status st = ensure_capacity(slot, device_.compute_stream(), target_len);
        if (!st.ok()) return st;

        std::lock_guard<std::mutex> lock(mu_);
        SlotInternal* s_int = find_slot_locked(slot.seq_id);
        if (s_int != nullptr) {
            s_int->open_verify_active  = true;
            s_int->open_base_len       = slot.seq_len;
            s_int->open_candidate_rows = candidate_rows;
            s_int->max_written_len     = std::max<uint32_t>(s_int->max_written_len, target_len);
        }
        return Status::Ok();
    }

    void commit_open(SequenceKVState& slot, uint32_t accepted_plus_bonus) noexcept override {
        std::lock_guard<std::mutex> lock(mu_);
        SlotInternal* s_int = find_slot_locked(slot.seq_id);
        if (s_int != nullptr && s_int->open_verify_active) {
            uint32_t delta = std::min(accepted_plus_bonus, s_int->open_candidate_rows);
            slot.seq_len               = s_int->open_base_len + delta;
            s_int->open_verify_active  = false;
            s_int->open_candidate_rows = 0;
        } else {
            slot.seq_len += accepted_plus_bonus;
        }
    }

    void truncate(SequenceKVState& slot, uint32_t new_len) noexcept override {
        std::lock_guard<std::mutex> lock(mu_);
        SlotInternal* s_int = find_slot_locked(slot.seq_id);
        if (s_int != nullptr) {
            s_int->open_verify_active  = false;
            s_int->open_candidate_rows = 0;
        }
        if (new_len < slot.seq_len) {
            slot.seq_len = new_len;
            const uint32_t keep_pages = (new_len + geom_.page_tokens - 1u) / geom_.page_tokens;
            while (slot.full_page_ids.size() > keep_pages) {
                int32_t pid = slot.full_page_ids.back();
                slot.full_page_ids.pop_back();
                drop_slot_page_locked(s_int, pid);
            }
            if (s_int != nullptr) {
                (void)sync_page_table_to_gpu_locked(*s_int, device_.compute_stream());
            }
        }
    }

    DeviceView full_kv_slab_k() const noexcept override { return full_kv_slab_k_.view(); }
    DeviceView full_kv_slab_v() const noexcept override { return full_kv_slab_v_.view(); }
    DeviceView full_kv_scales_k() const noexcept override { return full_kv_scales_k_.view(); }
    DeviceView full_kv_scales_v() const noexcept override { return full_kv_scales_v_.view(); }

    uint32_t pages_free() const noexcept override {
        std::lock_guard<std::mutex> lock(mu_);
        uint32_t n = static_cast<uint32_t>(free_pages_.size());
        for (size_t i = 0; i < pages_.size(); ++i) {
            // Radix-only pages are recyclable unless an SSD write still pins them.
            if (pages_[i].in_radix && pages_[i].ref_count == 0 && ssd_pins_[i].load(std::memory_order_acquire) == 0) {
                ++n;
            }
        }
        return n;
    }

    uint32_t pages_used() const noexcept override {
        return pages_used_.load(std::memory_order_relaxed);
    }

    uint32_t pages_total() const noexcept override {
        return total_pages_;
    }

    uint64_t ssd_hits_total() const noexcept override {
        return ssd_.hits_total();
    }

    uint64_t ssd_read_bytes_total() const noexcept override {
        return ssd_.read_bytes_total();
    }

    double ssd_read_seconds_total() const noexcept override {
        return ssd_.read_seconds_total();
    }

    void set_ring_transfer_hooks(RingTransferHooks hooks) {
        wait_pending_snapshot_drain();
        std::lock_guard<std::mutex> tlk(transfer_mu_);
        ring_hooks_ = std::move(hooks);
        if ((ring_hooks_.has_unroll() || ring_hooks_.has_reroll()) && !ring_snap_dev_buf_.valid()) {
            const uint64_t draft_est = want_dflash_ ? geom_.dflash_kv_rings_bytes : 0ULL;
            const uint64_t snap_vram = align_up(
                geom_.swa_rings_bytes + geom_.conv_rings_bytes + draft_est + geom_.full_hot_bf16_bytes,
                kDeviceArenaAlign);
            if (snap_vram > 0) {
                (void)device_.alloc_device(snap_vram, &ring_snap_dev_buf_);
            }
        }
    }

    void wait_pending_snapshot_drain() {
        if (!snap_drain_thread_.joinable()) return;
        std::unique_lock<std::mutex> lk(async_snap_mu_);
        async_snap_cv_.wait(lk, [this]() { return !async_snap_busy_; });
    }

    bool has_pending_snapshot_drain() const noexcept {
        if (!snap_drain_thread_.joinable()) return false;
        std::lock_guard<std::mutex> lk(async_snap_mu_);
        return async_snap_busy_;
    }

    SsdStore& ssd_store() noexcept { return ssd_; }
    RadixPrefixTree& radix_tree() noexcept { return radix_; }
    const KVPoolGeometry& geometry() const noexcept { return geom_; }

private:
    SlotInternal* find_slot_locked(uint32_t seq_id) noexcept {
        auto it = seq_to_slot_.find(seq_id);
        if (it == seq_to_slot_.end()) return nullptr;
        return &slots_[it->second];
    }

    Status ensure_slot_buffers_allocated_locked(SlotInternal& s) {
        if (s.buffers_allocated) return Status::Ok();

        const uint64_t page_table_bytes = align_up(
            static_cast<uint64_t>(max_pages_per_seq_) * sizeof(int32_t), kDeviceArenaAlign);

        Status st = device_.alloc_device(page_table_bytes, &s.page_table_buf);
        if (!st.ok()) return st;

        st = device_.alloc_pinned(page_table_bytes * kPageTablePinnedRing, &s.page_table_pinned);
        if (!st.ok()) return st;
        s.page_table_stride   = page_table_bytes;
        s.page_table_ring_idx = 0;

        st = device_.alloc_device(geom_.full_hot_bf16_bytes, &s.hot_bf16_buf);
        if (!st.ok()) return st;

        st = device_.alloc_device(geom_.swa_rings_bytes, &s.swa_rings_buf);
        if (!st.ok()) return st;

        st = device_.alloc_device(geom_.conv_rings_bytes, &s.conv_rings_buf);
        if (!st.ok()) return st;

        if (want_dflash_) {
            st = device_.alloc_device(geom_.dflash_kv_rings_bytes, &s.dflash_kv_buf);
            if (!st.ok()) return st;
        }

        if (want_dspark_) {
            const uint32_t init_l1_cap = std::min<uint32_t>(cfg_.max_model_len, 4096u) + kRingMargin;
            const uint64_t dspark_kv_bytes = (2ULL * geom_.swa_ring_cap + init_l1_cap) *
                                             (2ULL * kKVDim * sizeof(uint16_t));
            st = device_.alloc_device(dspark_kv_bytes, &s.dspark_kv_buf);
            if (!st.ok()) return st;
            s.dspark_l1_cap = init_l1_cap;

            st = device_.alloc_device(geom_.dspark_f_rnn_bytes, &s.dspark_frnn_buf);
            if (!st.ok()) return st;
        } else {
            s.dspark_l1_cap = 0;
        }

        s.state.full_page_table_gpu = s.page_table_buf.view();
        s.state.full_hot_bf16       = s.hot_bf16_buf.view();
        s.state.swa_kv_rings        = s.swa_rings_buf.view();
        s.state.swa_ring_snapshot   = DeviceView{};
        s.state.conv_rings          = s.conv_rings_buf.view();
        s.state.dflash_kv_rings     = s.dflash_kv_buf.valid() ? s.dflash_kv_buf.view() : DeviceView{};
        s.state.dspark_kv_rings     = s.dspark_kv_buf.valid() ? s.dspark_kv_buf.view() : DeviceView{};
        s.state.dspark_f_rnn_ring   = s.dspark_frnn_buf.valid() ? s.dspark_frnn_buf.view() : DeviceView{};
        s.buffers_allocated         = true;
        return Status::Ok();
    }

    Status grow_dspark_l1_locked(SlotInternal& s, HipStream& stream, uint32_t required_l1_cap) {
        const uint32_t max_cap = cfg_.max_model_len + kRingMargin;
        uint32_t new_cap = std::max(required_l1_cap, s.dspark_l1_cap * 2u);
        new_cap = std::min(new_cap, std::max(required_l1_cap, max_cap));

        constexpr uint64_t kRowBytes = kKVDim * sizeof(uint16_t); // 2048 B
        const uint64_t l0_l2_bytes = 4ULL * geom_.swa_ring_cap * kRowBytes;
        const uint64_t new_total   = l0_l2_bytes + 2ULL * new_cap * kRowBytes;

        DeviceBuffer new_buf;
        Status st = device_.alloc_device(new_total, &new_buf);
        if (!st.ok()) return st;

        if (s.dspark_kv_buf.valid()) {
            const DeviceView src = s.dspark_kv_buf.view();
            const DeviceView dst = new_buf.view();

            // Copy L0 K,V and L2 K,V rings verbatim via D2D DMA
            st = stream.copy_d2d_async(src.slice(0, l0_l2_bytes),
                                       dst.slice(0, l0_l2_bytes),
                                       l0_l2_bytes);
            if (!st.ok()) return st;

            const uint64_t copy_rows = std::min<uint64_t>(s.state.seq_len, s.dspark_l1_cap);
            if (copy_rows > 0) {
                const uint64_t copy_bytes = copy_rows * kRowBytes;
                st = stream.copy_d2d_async(
                    src.slice(l0_l2_bytes, copy_bytes),
                    dst.slice(l0_l2_bytes, copy_bytes),
                    copy_bytes);
                if (!st.ok()) return st;

                st = stream.copy_d2d_async(
                    src.slice(l0_l2_bytes + static_cast<uint64_t>(s.dspark_l1_cap) * kRowBytes, copy_bytes),
                    dst.slice(l0_l2_bytes + static_cast<uint64_t>(new_cap) * kRowBytes, copy_bytes),
                    copy_bytes);
                if (!st.ok()) return st;
            }
            // Wait for D2D copies before releasing old DeviceBuffer VRAM!
            st = stream.synchronize();
            if (!st.ok()) return st;
        }

        s.dspark_kv_buf         = std::move(new_buf);
        s.dspark_l1_cap         = new_cap;
        s.state.dspark_kv_rings = s.dspark_kv_buf.view();
        return Status::Ok();
    }

    // Logical radix pin held from SSD-write claim until the write lands (or the job is dropped). release() does not
    // take mu_, so the SSD writer thread can run it while another thread blocks in flush_pending().
    struct SsdWritePin {
        KVCacheManagerImpl& self;
        Hash256             ph;
        int32_t             pid;
        bool                held = true;

        SsdWritePin(KVCacheManagerImpl& s, const Hash256& h, int32_t p) : self(s), ph(h), pid(p) {}
        SsdWritePin(const SsdWritePin&) = delete;
        SsdWritePin& operator=(const SsdWritePin&) = delete;
        ~SsdWritePin() { release(); }

        void release() {
            if (!held) return;
            held = false;
            self.radix_.release_page_ref(ph);
            self.ssd_pins_[pid].fetch_sub(1u, std::memory_order_release);
        }
    };

    Status alloc_physical_page_locked(int32_t* out_pid) {
        int32_t pid       = -1;
        bool    from_free = false;
        if (!free_pages_.empty()) {
            pid = free_pages_.back();
            free_pages_.pop_back();
            from_free = true;
        } else {
            Hash256 evict_hash{};
            int32_t evict_pid = -1;
            while (radix_.select_evictable_ram_page(&evict_hash, &evict_pid)) {
                radix_.mark_page_evicted_from_ram(evict_hash);
                radix_owner_.erase(evict_hash);
                if (evict_pid >= 0 && static_cast<size_t>(evict_pid) < pages_.size()) {
                    pages_[evict_pid].in_radix = false;
                    if (pages_[evict_pid].ref_count == 0) {
                        pid = evict_pid;
                        break;
                    }
                }
            }
        }

        if (pid < 0) {
            return Status::Err(ErrorCode::OutOfMemory, "KV global page pool exhausted");
        }

        PhysicalPage& pg = pages_[pid];
        // An evicted radix page never left the "used" set, so only free-list pages add to it.
        if (from_free) {
            pages_used_.fetch_add(1, std::memory_order_relaxed);
        }
        pg.ref_count = 1;
        pg.in_radix  = false;
        *out_pid     = pid;
        return Status::Ok();
    }

    // Publish `pid` as the canonical resident radix page for `page_hash` and pin it for `s_int`.
    // First-writer-wins: if another resident physical page already backs `page_hash`, `pid` stays
    // private to its slot and returns to `free_pages_` on its last decrement.
    void publish_radix_page_locked(SlotInternal* s_int, int32_t pid, const Hash256& page_hash) {
        if (s_int == nullptr || pid < 0 || static_cast<size_t>(pid) >= pages_.size()) return;
        PhysicalPage& pg = pages_[pid];
        if (pg.ref_count == 0 || pg.in_radix) return;
        auto [it, inserted] = radix_owner_.try_emplace(page_hash, pid);
        if (!inserted) {
            const int32_t cur_pid = it->second;
            if (cur_pid >= 0 && static_cast<size_t>(cur_pid) < pages_.size() &&
                pages_[cur_pid].in_radix && pages_[cur_pid].radix_hash == page_hash) {
                return;
            }
            it->second = pid;
        }
        pg.in_radix   = true;
        pg.radix_hash = page_hash;
        radix_.mark_page_in_ram(page_hash, pid);
        radix_.add_page_ref(page_hash);
        s_int->pinned_page_hashes.push_back(page_hash);
    }

    void decrement_page_ref_locked(int32_t pid) noexcept {
        if (pid < 0 || static_cast<size_t>(pid) >= pages_.size()) return;
        PhysicalPage& pg = pages_[pid];
        if (pg.ref_count > 0) {
            pg.ref_count -= 1;
            if (pg.ref_count == 0 && !pg.in_radix) {
                free_pages_.push_back(pid);
                pages_used_.fetch_sub(1, std::memory_order_relaxed);
            }
        }
    }

    // Release one radix pin `s_int` holds on `page_hash` (each slot pins a published page it maps exactly once).
    void unpin_radix_hash_locked(SlotInternal* s_int, const Hash256& page_hash) noexcept {
        if (s_int == nullptr) return;
        auto& pins = s_int->pinned_page_hashes;
        const auto it = std::find(pins.rbegin(), pins.rend(), page_hash);
        if (it == pins.rend()) return;
        pins.erase(std::next(it).base());
        radix_.release_page_ref(page_hash);
    }

    // One slot stops mapping `pid` (COW / truncate): drop its radix pin together with its page reference.
    void drop_slot_page_locked(SlotInternal* s_int, int32_t pid) noexcept {
        if (pid < 0 || static_cast<size_t>(pid) >= pages_.size()) return;
        if (pages_[pid].in_radix) unpin_radix_hash_locked(s_int, pages_[pid].radix_hash);
        decrement_page_ref_locked(pid);
    }

    // Make a published page private again. Only valid while the caller's slot is its single holder (`ref_count == 1`).
    void detach_sole_owner_radix_page_locked(SlotInternal* s_int, int32_t pid) {
        PhysicalPage& pg = pages_[pid];
        if (!pg.in_radix) return;
        unpin_radix_hash_locked(s_int, pg.radix_hash);
        radix_.mark_page_evicted_from_ram(pg.radix_hash);
        radix_owner_.erase(pg.radix_hash);
        pg.in_radix = false;
    }

    void release_slot_pages_locked(SlotInternal& s) noexcept {
        for (const auto& h : s.pinned_page_hashes) {
            radix_.release_page_ref(h);
        }
        s.pinned_page_hashes.clear();

        for (int32_t pid : s.state.full_page_ids) {
            decrement_page_ref_locked(pid);
        }
        s.state.full_page_ids.clear();
    }

    // Upload updated page table from a rotating PinnedBuffer ring slice -> VRAM via `upload_async`.
    Status sync_page_table_to_gpu_locked(SlotInternal& s, HipStream& stream) {
        if (!s.state.full_page_table_gpu.valid() || !s.page_table_pinned.valid()) {
            return Status::Ok();
        }
        const uint32_t ring_idx  = (s.page_table_ring_idx++) % kPageTablePinnedRing;
        const uint64_t slice_off = static_cast<uint64_t>(ring_idx) * s.page_table_stride;
        PinnedView     pv        = s.page_table_pinned.view(slice_off, s.page_table_stride);

        const uint32_t count = std::min<uint32_t>(
            static_cast<uint32_t>(s.state.full_page_ids.size()), max_pages_per_seq_);
        const uint64_t valid_bytes = static_cast<uint64_t>(count) * sizeof(int32_t);
        if (valid_bytes > 0) {
            std::memcpy(pv.host_ptr, s.state.full_page_ids.data(), static_cast<size_t>(valid_bytes));
        }
        if (s.page_table_stride > valid_bytes) {
            std::memset(static_cast<uint8_t*>(pv.host_ptr) + valid_bytes,
                        0xFF,
                        static_cast<size_t>(s.page_table_stride - valid_bytes));
        }
        return stream.upload_async(pv, s.state.full_page_table_gpu, s.page_table_stride);
    }

    // Clone physical page `src_pid` -> `dst_pid` across all 8 full visits on device via `copy_d2d_async`.
    Status copy_physical_page_d2d(HipStream& stream, int32_t src_pid, int32_t dst_pid) {
        if (src_pid == dst_pid || src_pid < 0 || dst_pid < 0) return Status::Ok();
        const uint64_t ptoks  = geom_.page_tokens;
        const uint64_t npages = total_pages_;

        auto copy_slab = [&](const DeviceBuffer& slab, uint64_t tok_bytes) -> Status {
            if (!slab.valid() || tok_bytes == 0) return Status::Ok();
            const uint64_t page_bytes  = ptoks * tok_bytes;
            const uint64_t visit_bytes = npages * page_bytes;
            for (uint32_t fv = 0; fv < kNumFullVisits; ++fv) {
                const uint64_t fv_base = static_cast<uint64_t>(fv) * visit_bytes;
                const uint64_t s_off   = fv_base + static_cast<uint64_t>(src_pid) * page_bytes;
                const uint64_t d_off   = fv_base + static_cast<uint64_t>(dst_pid) * page_bytes;
                Status st = stream.copy_d2d_async(slab.view(s_off, page_bytes),
                                                  slab.view(d_off, page_bytes),
                                                  page_bytes);
                if (!st.ok()) return st;
            }
            return Status::Ok();
        };

        Status st = copy_slab(full_kv_slab_k_, geom_.k_data_tok_bytes);
        if (!st.ok()) return st;
        st = copy_slab(full_kv_slab_v_, geom_.v_data_tok_bytes);
        if (!st.ok()) return st;
        st = copy_slab(full_kv_scales_k_, geom_.k_scale_tok_bytes);
        if (!st.ok()) return st;
        return copy_slab(full_kv_scales_v_, geom_.v_scale_tok_bytes);
    }

    // Gather physical page `pid` from discrete VRAM slabs across 8 full visits into contiguous host `.ips` layout.
    Status gather_physical_page_to_host(HipStream& stream, int32_t pid, uint8_t* host_dst) {
        std::lock_guard<std::mutex> tlk(transfer_mu_);
        return gather_physical_page_to_host_locked(stream, pid, host_dst);
    }

    Status gather_physical_page_to_host_locked(HipStream& stream, int32_t pid, uint8_t* host_dst) {
        if (pid < 0 || static_cast<uint32_t>(pid) >= total_pages_ || host_dst == nullptr) {
            return Status::Err(ErrorCode::InvalidArgument, "gather_physical_page_to_host: invalid args");
        }
        const PinnedView staging = kv_staging_pinned_.view();
        if (!staging.valid()) {
            return Status::Err(ErrorCode::OutOfMemory, "KV pinned staging not initialized");
        }

        const uint64_t ptoks  = geom_.page_tokens;
        const uint64_t npages = total_pages_;
        const DeviceBuffer* slabs[4] = {
            &full_kv_slab_k_, &full_kv_slab_v_, &full_kv_scales_k_, &full_kv_scales_v_
        };
        const uint64_t tok_bytes[4] = {
            geom_.k_data_tok_bytes, geom_.v_data_tok_bytes,
            geom_.k_scale_tok_bytes, geom_.v_scale_tok_bytes
        };

        uint64_t dst_off   = 0;
        uint64_t stage_cur = 0;
        struct CopyRec { uint64_t stage_off; uint64_t dst_off; uint64_t len; };
        std::vector<CopyRec> pending;
        pending.reserve(32);

        auto flush = [&]() -> Status {
            if (pending.empty()) return Status::Ok();
            Status st = stream.synchronize();
            if (!st.ok()) return st;
            const auto* sbase = static_cast<const uint8_t*>(staging.host_ptr);
            for (const auto& rec : pending) {
                std::memcpy(host_dst + rec.dst_off, sbase + rec.stage_off, static_cast<size_t>(rec.len));
            }
            pending.clear();
            stage_cur = 0;
            return Status::Ok();
        };

        for (uint32_t fv = 0; fv < kNumFullVisits; ++fv) {
            for (int p = 0; p < 4; ++p) {
                const uint64_t page_bytes = ptoks * tok_bytes[p];
                if (page_bytes == 0 || !slabs[p]->valid()) continue;
                const uint64_t src_base = (static_cast<uint64_t>(fv) * npages + static_cast<uint64_t>(pid)) * page_bytes;

                uint64_t rem = page_bytes;
                uint64_t rel = 0;
                while (rem > 0) {
                    if (stage_cur == staging.size) {
                        Status st = flush();
                        if (!st.ok()) return st;
                    }
                    const uint64_t chunk = std::min(rem, staging.size - stage_cur);
                    Status st = stream.download_async(slabs[p]->view(src_base + rel, chunk),
                                                      staging.slice(stage_cur, chunk),
                                                      chunk);
                    if (!st.ok()) return st;
                    pending.push_back(CopyRec{stage_cur, dst_off, chunk});
                    stage_cur += chunk;
                    dst_off   += chunk;
                    rel       += chunk;
                    rem       -= chunk;
                }
            }
        }
        return flush();
    }

    // Scatter contiguous host `.ips` page buffer into physical page `pid` across 8 full visits in VRAM.
    Status scatter_host_to_physical_page(HipStream& stream, const uint8_t* host_src, int32_t pid) {
        if (pid < 0 || static_cast<uint32_t>(pid) >= total_pages_ || host_src == nullptr) {
            return Status::Err(ErrorCode::InvalidArgument, "scatter_host_to_physical_page: invalid args");
        }
        std::lock_guard<std::mutex> tlk(transfer_mu_);
        const PinnedView staging = kv_staging_pinned_.view();
        if (!staging.valid()) {
            return Status::Err(ErrorCode::OutOfMemory, "KV pinned staging not initialized");
        }

        const uint64_t ptoks  = geom_.page_tokens;
        const uint64_t npages = total_pages_;
        const DeviceBuffer* slabs[4] = {
            &full_kv_slab_k_, &full_kv_slab_v_, &full_kv_scales_k_, &full_kv_scales_v_
        };
        const uint64_t tok_bytes[4] = {
            geom_.k_data_tok_bytes, geom_.v_data_tok_bytes,
            geom_.k_scale_tok_bytes, geom_.v_scale_tok_bytes
        };

        auto*    sbase     = static_cast<uint8_t*>(staging.host_ptr);
        uint64_t src_off   = 0;
        uint64_t stage_cur = 0;

        auto flush = [&]() -> Status {
            if (stage_cur == 0) return Status::Ok();
            Status st = stream.synchronize();
            stage_cur = 0;
            return st;
        };

        for (uint32_t fv = 0; fv < kNumFullVisits; ++fv) {
            for (int p = 0; p < 4; ++p) {
                const uint64_t page_bytes = ptoks * tok_bytes[p];
                if (page_bytes == 0 || !slabs[p]->valid()) continue;
                const uint64_t dst_base = (static_cast<uint64_t>(fv) * npages + static_cast<uint64_t>(pid)) * page_bytes;

                uint64_t rem = page_bytes;
                uint64_t rel = 0;
                while (rem > 0) {
                    if (stage_cur == staging.size) {
                        Status st = flush();
                        if (!st.ok()) return st;
                    }
                    const uint64_t chunk = std::min(rem, staging.size - stage_cur);
                    std::memcpy(sbase + stage_cur, host_src + src_off, static_cast<size_t>(chunk));
                    Status st = stream.upload_async(staging.slice(stage_cur, chunk),
                                                    slabs[p]->view(dst_base + rel, chunk),
                                                    chunk);
                    if (!st.ok()) return st;
                    stage_cur += chunk;
                    src_off   += chunk;
                    rel       += chunk;
                    rem       -= chunk;
                }
            }
        }
        return flush();
    }

    struct AsyncSnapJob {
        std::shared_ptr<LeafRingSnapshotData>    snap;
        uint64_t                                 snap_bytes       = 0;
        std::vector<int32_t>                     prompt_tokens;
        uint32_t                                 prompt_len       = 0;
        bool                                     offload_snap_ssd = false;
        std::vector<std::pair<int32_t, Hash256>> ssd_pages;
    };

    void shutdown_async_snapshot_worker() {
        if (!snap_drain_thread_.joinable()) return;
        {
            std::unique_lock<std::mutex> lk(async_snap_mu_);
            async_snap_cv_.wait(lk, [this]() { return !async_snap_busy_; });
            async_snap_stop_ = true;
        }
        async_snap_cv_.notify_all();
        snap_drain_thread_.join();
    }

    void snap_drain_loop() {
        (void)device_.set_current();
        for (;;) {
            AsyncSnapJob job{};
            {
                std::unique_lock<std::mutex> lk(async_snap_mu_);
                async_snap_cv_.wait(lk, [this]() {
                    return async_snap_job_.has_value() || async_snap_stop_;
                });
                if (!async_snap_job_.has_value()) {
                    if (async_snap_stop_) break;
                    continue;
                }
                job = std::move(*async_snap_job_);
                async_snap_job_.reset();
            }

            (void)device_.set_current();
            {
                std::lock_guard<std::mutex> tlk(transfer_mu_);

                if (job.snap != nullptr && job.snap_bytes > 0ULL &&
                    ring_snap_dev_buf_.valid() && ring_snap_dev_buf_.size() >= job.snap_bytes) {
                    if (snap_pool_opt_enabled()) {
                        const uint64_t bucket_bytes = AlignedBuffer::bucket_capacity(job.snap_bytes);
                        radix_.evict_ram_snapshots_for_incoming(bucket_bytes);
                    }
                    Status alloc_st = AlignedBuffer::allocate(job.snap_bytes, &job.snap->payload);
                    if (alloc_st.ok()) {
                        Status dl_st = download_flat_snapshot_to_host(
                            device_.transfer_stream(),
                            kv_staging_pinned_.view(),
                            ring_snap_dev_buf_.view(0ULL, job.snap_bytes),
                            job.snap->payload.ptr,
                            job.snap_bytes,
                            drain_ev_[0].get(),
                            drain_ev_[1].get());
                        if (dl_st.ok()) {
                            radix_.insert_leaf_snapshot(
                                job.prompt_tokens.data(), job.prompt_len, job.snap, false);
                            if (job.offload_snap_ssd && ssd_.is_enabled()) {
                                const Hash256 eh = job.snap->entry_hash;
                                if (ssd_.has_leaf_tail(eh)) {
                                    radix_.mark_leaf_on_ssd(eh);
                                } else if (ssd_.try_claim_async_write(eh)) {
                                    const uint64_t sbytes = job.snap->payload.size;
                                    std::shared_ptr<LeafRingSnapshotData> s_copy = job.snap;
                                    if (!ssd_.try_enqueue_async_write(sbytes, [this, s_copy, eh]() {
                                            if (ssd_.write_leaf_tail(*s_copy).ok()) {
                                                radix_.mark_leaf_on_ssd(eh);
                                            } else {
                                                ssd_.release_async_write_claim(eh);
                                            }
                                        })) {
                                        ssd_.release_async_write_claim(eh);
                                    }
                                }
                            }
                        }
                    }
                }

                if (!job.ssd_pages.empty()) {
                    const uint32_t ptoks  = geom_.page_tokens;
                    const KVDtype  dt     = cfg_.kv_dtype;
                    const uint64_t pbytes = geom_.global_page_bytes;
                    for (const auto& [pid, ph] : job.ssd_pages) {
                        auto pin       = std::make_shared<SsdWritePin>(*this, ph, pid);
                        auto page_copy = std::make_shared<AlignedBuffer>();
                        Status alloc_st = AlignedBuffer::allocate(pbytes, page_copy.get());
                        Status dl_st = alloc_st.ok()
                            ? gather_physical_page_to_host_locked(
                                  device_.transfer_stream(), pid, page_copy->ptr)
                            : alloc_st;
                        if (dl_st.ok()) {
                            if (!ssd_.try_enqueue_async_write(
                                    pbytes, [this, ph, page_copy, ptoks, dt, pbytes, pin]() {
                                        if (ssd_.write_global_page(ph, ptoks, dt, page_copy->ptr, pbytes).ok()) {
                                            radix_.mark_page_on_ssd(ph);
                                        } else {
                                            ssd_.release_async_write_claim(ph);
                                        }
                                        pin->release();
                                    })) {
                                ssd_.release_async_write_claim(ph);
                            }
                        } else {
                            ssd_.release_async_write_claim(ph);
                        }

                        {
                            std::lock_guard<std::mutex> lock(mu_);
                            decrement_page_ref_locked(pid);
                        }
                    }
                }
            }

            {
                std::lock_guard<std::mutex> lk(async_snap_mu_);
                async_snap_busy_ = false;
            }
            async_snap_cv_.notify_all();
        }
    }

    HipDevice&     device_;
    EngineConfig   cfg_;
    Hash256        build_fp_{};
    KVPoolGeometry geom_{};
    uint32_t       max_pages_per_seq_ = 256;
    uint32_t       total_pages_       = 0;
    bool           want_dflash_       = false;
    bool           want_dspark_       = false;

    // Discrete-VRAM global full-attention KV slabs (ZERO host_ptr!)
    DeviceBuffer   full_kv_slab_k_;
    DeviceBuffer   full_kv_slab_v_;
    DeviceBuffer   full_kv_scales_k_;
    DeviceBuffer   full_kv_scales_v_;

    // Bounded reusable PinnedBuffer staging & optional GPU ring-snapshot staging buffer
    mutable std::mutex transfer_mu_;
    PinnedBuffer       kv_staging_pinned_;
    DeviceBuffer       ring_snap_dev_buf_;
    RingTransferHooks  ring_hooks_{};

    // Async background `transfer_stream()` snapshot drain state (0.0 ms compute-stream D2H stall!)
    mutable std::mutex          async_snap_mu_;
    std::condition_variable     async_snap_cv_;
    bool                        async_snap_busy_ = false;
    bool                        async_snap_stop_ = false;
    std::optional<AsyncSnapJob> async_snap_job_;
    std::unique_ptr<HipEvent>   unroll_done_ev_;
    std::unique_ptr<HipEvent>   drain_ev_[2];
    std::thread                 snap_drain_thread_;

    mutable std::mutex                      mu_;
    std::vector<SlotInternal>               slots_;
    std::unordered_map<uint32_t, uint32_t>  seq_to_slot_;
    std::vector<PhysicalPage>               pages_;
    std::unique_ptr<std::atomic<uint32_t>[]> ssd_pins_;  // per pid; outlives ssd_ (write jobs release it)
    std::vector<int32_t>                    free_pages_;
    std::unordered_map<Hash256, int32_t, Hash256Hasher> radix_owner_;
    std::atomic<uint32_t>                   pages_used_{0};

    RadixPrefixTree                         radix_;
    SsdStore                                ssd_;

public:
    bool check_invariants(std::string* out_reason) const {
        auto fail = [&](const std::string& msg) {
            if (out_reason != nullptr) *out_reason = msg;
            return false;
        };

        std::lock_guard<std::mutex> lock(mu_);
        const size_t n = pages_.size();
        if (n != total_pages_) {
            return fail("pages_.size() != total_pages_");
        }
        if (free_pages_.size() > n) {
            return fail("free_pages_.size() > total_pages_");
        }
        const uint32_t expected_used = static_cast<uint32_t>(n - free_pages_.size());
        const uint32_t actual_used   = pages_used_.load(std::memory_order_relaxed);
        if (actual_used != expected_used) {
            return fail("pages_used (" + std::to_string(actual_used) +
                        ") != total_pages - free_pages (" + std::to_string(expected_used) + ")");
        }

        std::vector<uint8_t> in_free(n, 0);
        for (int32_t pid : free_pages_) {
            if (pid < 0 || static_cast<size_t>(pid) >= n) {
                return fail("out-of-range pid in free_pages_");
            }
            if (in_free[static_cast<size_t>(pid)] != 0) {
                return fail("duplicate pid in free_pages_");
            }
            in_free[static_cast<size_t>(pid)] = 1;
            const PhysicalPage& pg = pages_[static_cast<size_t>(pid)];
            if (pg.ref_count != 0 || pg.in_radix) {
                return fail("free list page has non-zero ref_count or in_radix=true");
            }
        }

        std::vector<uint32_t> slot_refs(n, 0);
        for (const auto& s : slots_) {
            if (!s.in_use) {
                if (!s.state.full_page_ids.empty() || !s.pinned_page_hashes.empty()) {
                    return fail("inactive slot holds full_page_ids or pinned_page_hashes");
                }
                continue;
            }
            for (int32_t pid : s.state.full_page_ids) {
                if (pid < 0 || static_cast<size_t>(pid) >= n) {
                    return fail("active slot holds out-of-range pid");
                }
                slot_refs[static_cast<size_t>(pid)] += 1u;
            }
            // Pin conservation: a slot pins exactly the published pages it currently maps, once each.
            std::vector<Hash256> want_pins;
            for (int32_t pid : s.state.full_page_ids) {
                const PhysicalPage& pg = pages_[static_cast<size_t>(pid)];
                if (pg.in_radix) want_pins.push_back(pg.radix_hash);
            }
            std::vector<Hash256> have_pins = s.pinned_page_hashes;
            std::sort(want_pins.begin(), want_pins.end());
            std::sort(have_pins.begin(), have_pins.end());
            if (want_pins != have_pins) {
                return fail("slot holds " + std::to_string(have_pins.size()) + " radix pins for " +
                            std::to_string(want_pins.size()) + " mapped radix pages");
            }
        }

        uint32_t resident_count = 0;
        for (size_t i = 0; i < n; ++i) {
            const PhysicalPage& pg = pages_[i];
            if (in_free[i] != 0) continue;
            if (pg.ref_count == 0 && !pg.in_radix) {
                return fail("leaked unreferenced non-radix page missing from free_pages_: pid=" +
                            std::to_string(i));
            }
            if (!has_pending_snapshot_drain() && pg.ref_count != slot_refs[i]) {
                return fail("page ref_count (" + std::to_string(pg.ref_count) +
                            ") != active slot refs (" + std::to_string(slot_refs[i]) +
                            ") for pid=" + std::to_string(i));
            }
            if (pg.in_radix) {
                ++resident_count;
                auto it = radix_owner_.find(pg.radix_hash);
                if (it == radix_owner_.end() || it->second != static_cast<int32_t>(i)) {
                    return fail("orphaned in_radix page not canonical in radix_owner_: pid=" +
                                std::to_string(i));
                }
            }
        }

        if (radix_owner_.size() != resident_count) {
            return fail("radix_owner_.size() != resident_count");
        }
        if (radix_.cached_ram_pages_count() != resident_count) {
            return fail("radix_.cached_ram_pages_count() (" +
                        std::to_string(radix_.cached_ram_pages_count()) +
                        ") != resident_count (" + std::to_string(resident_count) + ")");
        }
        for (const auto& [h, pid] : radix_owner_) {
            if (pid < 0 || static_cast<size_t>(pid) >= n ||
                !pages_[static_cast<size_t>(pid)].in_radix ||
                pages_[static_cast<size_t>(pid)].radix_hash != h) {
                return fail("stale radix_owner_ entry");
            }
        }
        return true;
    }
};

bool check_kv_cache_invariants(const KVCacheManager& mgr, std::string* out_reason) {
    return static_cast<const KVCacheManagerImpl&>(mgr).check_invariants(out_reason);
}

SsdStore& kv_cache_ssd_store(KVCacheManager& mgr) {
    return static_cast<KVCacheManagerImpl&>(mgr).ssd_store();
}

void flush_kv_cache_async_writes(KVCacheManager& mgr) {
    auto& impl = static_cast<KVCacheManagerImpl&>(mgr);
    impl.wait_pending_snapshot_drain();
    impl.ssd_store().flush_async_writes();
}

void set_kv_cache_ring_transfer_hooks(KVCacheManager& mgr, RingTransferHooks hooks) {
    static_cast<KVCacheManagerImpl&>(mgr).set_ring_transfer_hooks(std::move(hooks));
}

} // namespace magneto::cache

namespace magneto {

// Inkling-default geometry constants live in `cache_internal.hpp` (magneto::cache::geom).
using namespace cache::geom;

Status KVCacheManager::create(HipDevice& device,
                              const EngineConfig& cfg,
                              const Hash256& build_fp,
                              std::unique_ptr<KVCacheManager>* out) {
    if (out == nullptr) {
        return Status::Err(ErrorCode::InvalidArgument, "KVCacheManager::create: out is null");
    }
    auto mgr = std::make_unique<cache::KVCacheManagerImpl>(device, cfg, build_fp);
    Status st = mgr->init();
    if (!st.ok()) return st;
    *out = std::move(mgr);
    return Status::Ok();
}

VisitKVViews get_visit_kv_views(const KVCacheManager& mgr,
                                const SequenceKVState& slot,
                                uint32_t visit_idx) {
    VisitKVViews v{};
    if (visit_idx >= kNumVisits) return v;

    const auto& impl = static_cast<const cache::KVCacheManagerImpl&>(mgr);
    const cache::KVPoolGeometry& g = impl.geometry();

    // 1. Conv rings per visit v in 0..47: 4 contiguous [19, C] BF16 buffers (252,928 B/visit)
    constexpr uint64_t kConvKBytes     = static_cast<uint64_t>(kSConvHistory + kRingMargin) * kKVDim * sizeof(uint16_t);
    constexpr uint64_t kConvVBytes     = static_cast<uint64_t>(kSConvHistory + kRingMargin) * kKVDim * sizeof(uint16_t);
    constexpr uint64_t kConvAttnBytes  = static_cast<uint64_t>(kSConvHistory + kRingMargin) * kHiddenSize * sizeof(uint16_t);
    constexpr uint64_t kConvMlpBytes   = static_cast<uint64_t>(kSConvHistory + kRingMargin) * kHiddenSize * sizeof(uint16_t);
    constexpr uint64_t kConvVisitBytes = kConvKBytes + kConvVBytes + kConvAttnBytes + kConvMlpBytes;

    if (slot.conv_rings.valid()) {
        const uint64_t conv_base = static_cast<uint64_t>(visit_idx) * kConvVisitBytes;
        v.conv_ring_k    = slot.conv_rings.slice(conv_base, kConvKBytes);
        v.conv_ring_v    = slot.conv_rings.slice(conv_base + kConvKBytes, kConvVBytes);
        v.conv_ring_attn = slot.conv_rings.slice(conv_base + kConvKBytes + kConvVBytes, kConvAttnBytes);
        v.conv_ring_mlp  = slot.conv_rings.slice(conv_base + kConvKBytes + kConvVBytes + kConvAttnBytes, kConvMlpBytes);
    }

    // 2. Full visit vs SWA local visit
    if (cache::geom::is_full_visit(visit_idx)) {
        const uint32_t fv = cache::geom::full_visit_index(visit_idx);
        if (fv < kNumFullVisits) {
            const uint64_t n_tok    = static_cast<uint64_t>(impl.pages_total()) * g.page_tokens;
            const uint64_t k_bytes  = n_tok * g.k_data_tok_bytes;
            const uint64_t v_bytes  = n_tok * g.v_data_tok_bytes;
            const uint64_t ks_bytes = n_tok * g.k_scale_tok_bytes;
            const uint64_t vs_bytes = n_tok * g.v_scale_tok_bytes;

            const DeviceView slab_k  = impl.full_kv_slab_k();
            const DeviceView slab_v  = impl.full_kv_slab_v();
            const DeviceView slab_ks = impl.full_kv_scales_k();
            const DeviceView slab_vs = impl.full_kv_scales_v();

            if (slab_k.valid()) {
                v.kv_cache_k = slab_k.slice(static_cast<uint64_t>(fv) * k_bytes, k_bytes);
            }
            if (slab_v.valid()) {
                v.kv_cache_v = slab_v.slice(static_cast<uint64_t>(fv) * v_bytes, v_bytes);
            }
            if (ks_bytes > 0 && slab_ks.valid()) {
                v.kv_scales_k = slab_ks.slice(static_cast<uint64_t>(fv) * ks_bytes, ks_bytes);
            }
            if (vs_bytes > 0 && slab_vs.valid()) {
                v.kv_scales_v = slab_vs.slice(static_cast<uint64_t>(fv) * vs_bytes, vs_bytes);
            }
        }
        if (slot.full_hot_bf16.valid() && fv < kNumFullVisits) {
            const uint64_t hot_visit_bytes = static_cast<uint64_t>(kSinkAnchorTokens + kHotTailTokens) *
                                             (2ULL * kKVDim * sizeof(uint16_t));
            v.kv_hot_bf16 = slot.full_hot_bf16.slice(static_cast<uint64_t>(fv) * hot_visit_bytes, hot_visit_bytes);
        }
        v.page_table = slot.full_page_table_gpu;
    } else {
        const uint32_t lv = cache::geom::local_visit_index(visit_idx);
        if (slot.swa_kv_rings.valid() && lv < kNumLocalVisits) {
            const uint64_t cap      = g.swa_ring_cap;
            const uint64_t k_bytes  = cap * g.k_data_tok_bytes;
            const uint64_t v_bytes  = cap * g.v_data_tok_bytes;
            const uint64_t ks_bytes = cap * g.k_scale_tok_bytes;
            const uint64_t vs_bytes = cap * g.v_scale_tok_bytes;
            const uint64_t lv_base  = static_cast<uint64_t>(lv) * (k_bytes + v_bytes + ks_bytes + vs_bytes);

            v.kv_cache_k = slot.swa_kv_rings.slice(lv_base, k_bytes);
            v.kv_cache_v = slot.swa_kv_rings.slice(lv_base + k_bytes, v_bytes);
            if (ks_bytes > 0) {
                v.kv_scales_k = slot.swa_kv_rings.slice(lv_base + k_bytes + v_bytes, ks_bytes);
            }
            if (vs_bytes > 0) {
                v.kv_scales_v = slot.swa_kv_rings.slice(lv_base + k_bytes + v_bytes + ks_bytes, vs_bytes);
            }
        }
    }

    return v;
}

DFlashKVViews get_dflash_kv_views(const SequenceKVState& slot) {
    DFlashKVViews dfv{};
    dfv.ring_cap = cache::kDFlashKvRingCap;
    constexpr uint64_t kRowBytes   = static_cast<uint64_t>(kDFlashNumKVHeads) * kDFlashHeadDim * sizeof(uint16_t);
    constexpr uint64_t kPlaneBytes = static_cast<uint64_t>(cache::kDFlashKvRingCap) * kRowBytes;
    constexpr uint64_t kLayerBytes = 2ULL * kPlaneBytes;
    constexpr uint64_t kTotalBytes = static_cast<uint64_t>(kDFlashNumLayers) * kLayerBytes;

    if (slot.dflash_kv_rings.valid() && slot.dflash_kv_rings.size >= kTotalBytes) {
        for (uint32_t l = 0; l < kDFlashNumLayers; ++l) {
            const uint64_t base = static_cast<uint64_t>(l) * kLayerBytes;
            dfv.kv_k[l] = slot.dflash_kv_rings.slice(base, kPlaneBytes);
            dfv.kv_v[l] = slot.dflash_kv_rings.slice(base + kPlaneBytes, kPlaneBytes);
        }
    }
    return dfv;
}

DSparkKVViews get_dspark_kv_views(const SequenceKVState& slot) {
    DSparkKVViews dv{};
    constexpr uint64_t kRingCap        = kSlidingWindow + kRingMargin; // 1040 (for L0 & L2)
    constexpr uint64_t kRowBytes       = kKVDim * sizeof(uint16_t);    // 2048 B
    constexpr uint64_t kRingPlaneBytes = kRingCap * kRowBytes;         // 2,129,920 B
    constexpr uint64_t kL0L2TotalBytes = 4ULL * kRingPlaneBytes;       // 8,519,680 B

    dv.dspark_ring_cap = static_cast<uint32_t>(kRingCap);
    if (slot.dspark_kv_rings.valid() && slot.dspark_kv_rings.size >= kL0L2TotalBytes) {
        dv.kv_k[0] = slot.dspark_kv_rings.slice(0, kRingPlaneBytes);
        dv.kv_v[0] = slot.dspark_kv_rings.slice(kRingPlaneBytes, kRingPlaneBytes);
        dv.kv_k[2] = slot.dspark_kv_rings.slice(2ULL * kRingPlaneBytes, kRingPlaneBytes);
        dv.kv_v[2] = slot.dspark_kv_rings.slice(3ULL * kRingPlaneBytes, kRingPlaneBytes);

        const uint64_t rem_bytes = slot.dspark_kv_rings.size - kL0L2TotalBytes;
        const uint32_t l1_cap    = static_cast<uint32_t>(rem_bytes / (2ULL * kRowBytes));
        const uint64_t l1_plane  = static_cast<uint64_t>(l1_cap) * kRowBytes;
        dv.dspark_l1_cap = l1_cap;
        if (l1_plane > 0) {
            dv.kv_k[1] = slot.dspark_kv_rings.slice(kL0L2TotalBytes, l1_plane);
            dv.kv_v[1] = slot.dspark_kv_rings.slice(kL0L2TotalBytes + l1_plane, l1_plane);
        }
    }
    dv.f_rnn_ring = slot.dspark_f_rnn_ring;
    return dv;
}

} // namespace magneto
