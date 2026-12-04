// tests/test_dflash_drafter.cpp — G0 Discrete-VRAM GPU Unit & Parity Test Suite for QAT DFlash2
//
// Pure C++20 host test (ZERO <hip/hip_runtime.h> inclusion, ZERO host_ptr on GPU tensors).
// Verifies:
//   1. Synthetic end-to-end ModelOpt NVFP4 QAT safetensors streaming + 32K-style shortlist gather +
//      CPU FP64 reference parity (concat/fc/rmsnorm, 2-layer NVFP4 attention+conv+SwiGLU,
//      QK-norm+NeoX RoPE, SWA non-causal attention, shortlist FP8 LM head, Top-16 remap,
//      CandidateSelector `after_correction` softcap-30 greedy & Philox T>0 Mode B probs,
//      TreeBuild invariants, and hazard-free CompactTaps).
//   2. BF16 checkpoint path + BF16 (`QuantKind::None`) & target NVFP4 (`QuantKind::NVFP4_G16`) LM heads.
//   3. Zero-rollback `commit_open` cursor invariants & external `dflash_kv_rings` ring isolation.
//   4. Real `/models/magneto/weights/dflash2-nvfp4-qat/` VRAM streaming load (when present):
//      bounded PinnedPool verification, 5-layer forward `T=0` bit-identical determinism,
//      finite logits, valid 32K -> 200,058 shortlist token IDs, and tree plan invariants.

#include "magneto/format.hpp"
#include "magneto/hip_ctx.hpp"
#include "magneto/kernels.hpp"
#include "magneto/kv_cache.hpp"
#include "magneto/types.hpp"
#include "inkling2/constants.hpp"

#include "dflash_launchers.hpp"
#include "dflash_drafter.hpp"

#include <unistd.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <numeric>
#include <sstream>
#include <string>
#include <unordered_set>
#include <vector>

namespace magneto::test {
using namespace magneto::inkling2;

namespace {

struct TestStats {
    int passed = 0;
    int failed = 0;
};
static TestStats g_stats;

#define CHECK(cond, msg)                                                                           \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, (msg));                 \
            ++g_stats.failed;                                                                      \
            return false;                                                                          \
        }                                                                                          \
    } while (0)

#define CHECK_STATUS(st, msg)                                                                      \
    do {                                                                                           \
        const magneto::Status _s = (st);                                                           \
        if (!_s.ok()) {                                                                            \
            std::fprintf(stderr, "[FAIL] %s:%d: %s (%s)\n", __FILE__, __LINE__, (msg),             \
                         _s.message.c_str());                                                      \
            ++g_stats.failed;                                                                      \
            return false;                                                                          \
        }                                                                                          \
    } while (0)

struct Rng {
    uint64_t state;
    explicit Rng(uint64_t seed) : state(seed) {}
    uint64_t next_u64() {
        uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }
    uint32_t next_u32() { return static_cast<uint32_t>(next_u64()); }
    double uniform(double lo = -1.0, double hi = 1.0) {
        const double u = static_cast<double>(next_u64() >> 11) * (1.0 / 9007199254740992.0);
        return lo + (hi - lo) * u;
    }
    float uniform_f(float lo = -1.0f, float hi = 1.0f) { return static_cast<float>(uniform(lo, hi)); }
};

struct TempDirGuard {
    std::filesystem::path dir;
    explicit TempDirGuard(std::filesystem::path p) : dir(std::move(p)) {
        std::error_code ec;
        std::filesystem::remove_all(dir, ec);
        std::filesystem::create_directories(dir, ec);
    }
    ~TempDirGuard() {
        std::error_code ec;
        std::filesystem::remove_all(dir, ec);
    }
};

// ============================================================================
// Exact IEEE-754 BF16, FP8 E4M3FN, ModelOpt NVFP4 E2M1 & Philox CPU References
// ============================================================================
inline uint16_t f32_to_bf16(float x) {
    uint32_t u = 0;
    std::memcpy(&u, &x, sizeof(u));
    if ((u & 0x7F800000u) == 0x7F800000u && (u & 0x007FFFFFu) != 0u) {
        return static_cast<uint16_t>((u >> 16) | 0x0040u);
    }
    const uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return static_cast<uint16_t>(u >> 16);
}

inline float bf16_to_f32(uint16_t b) {
    const uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

inline double rA_d(double x) {
    return static_cast<double>(bf16_to_f32(f32_to_bf16(static_cast<float>(x))));
}

inline double fp8_e4m3_to_d(uint8_t byte) {
    const uint32_t sign = (static_cast<uint32_t>(byte) >> 7) & 1u;
    const uint32_t exp  = (static_cast<uint32_t>(byte) >> 3) & 0xFu;
    const uint32_t mant = static_cast<uint32_t>(byte) & 0x7u;
    if (exp == 0xFu && mant == 0x7u) return 0.0; // E4M3FN NaN guard matching GPU
    double val = 0.0;
    if (exp == 0u) {
        val = std::ldexp(static_cast<double>(mant), -9);
    } else {
        val = std::ldexp(1.0 + static_cast<double>(mant) * 0.125, static_cast<int>(exp) - 7);
    }
    return sign ? -val : val;
}

inline uint8_t encode_fp8_e4m3(float x) {
    if (!std::isfinite(x) || x == 0.0f) return 0u;
    const uint8_t sign = (x < 0.0f) ? 0x80u : 0x00u;
    const double  ax   = std::min<double>(std::fabs(static_cast<double>(x)), 448.0);
    uint8_t best = 0u;
    double  err  = std::numeric_limits<double>::infinity();
    for (uint32_t b = 0u; b < 127u; ++b) {
        const double v = fp8_e4m3_to_d(static_cast<uint8_t>(b));
        const double d = std::fabs(v - ax);
        if (d < err) {
            err  = d;
            best = static_cast<uint8_t>(b);
        }
    }
    return static_cast<uint8_t>(sign | best);
}

inline constexpr double kE2M1Lut[16] = {
     0.0,  0.5,  1.0,  1.5,  2.0,  3.0,  4.0,  6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
};

inline float nv_global_scale_ref(float amax, float outer_denom) {
    return (amax * 2688.0f / outer_denom) / 2688.0f;
}

inline double softcap_d(double x, double cap) {
    return cap * std::tanh(x / cap);
}

// ============================================================================
// Synthetic Safetensors Writer + In-Memory FP64 Mirror
// ============================================================================
struct SyntheticTensorEntry {
    std::string           name;
    std::string           dtype;
    std::vector<uint64_t> shape;
    std::vector<uint8_t>  bytes;
};

bool write_safetensors_file(const std::filesystem::path& path,
                            const std::vector<SyntheticTensorEntry>& entries) {
    std::ostringstream hdr;
    hdr << "{";
    uint64_t cur = 0u;
    for (size_t i = 0u; i < entries.size(); ++i) {
        if (i > 0u) hdr << ",";
        const auto& e = entries[i];
        const uint64_t end = cur + e.bytes.size();
        hdr << "\"" << e.name << "\":{\"dtype\":\"" << e.dtype << "\",\"shape\":[";
        for (size_t d = 0u; d < e.shape.size(); ++d) {
            if (d > 0u) hdr << ",";
            hdr << e.shape[d];
        }
        hdr << "],\"data_offsets\":[" << cur << "," << end << "]}";
        cur = end;
    }
    hdr << "}";
    const std::string hdr_str = hdr.str();
    const uint64_t hdr_len = hdr_str.size();

    std::ofstream ofs(path, std::ios::binary);
    if (!ofs.is_open()) return false;
    ofs.write(reinterpret_cast<const char*>(&hdr_len), sizeof(hdr_len));
    ofs.write(hdr_str.data(), static_cast<std::streamsize>(hdr_str.size()));
    for (const auto& e : entries) {
        if (!e.bytes.empty()) {
            ofs.write(reinterpret_cast<const char*>(e.bytes.data()), static_cast<std::streamsize>(e.bytes.size()));
        }
    }
    return ofs.good();
}

struct RefLinear {
    uint32_t            N = 0u;
    uint32_t            K = 0u;
    std::vector<double> w_f64; // Exact decoded weight matrix [N, K]
};

RefLinear add_nvfp4_linear(std::vector<SyntheticTensorEntry>& out,
                           const std::string& prefix,
                           uint32_t N,
                           uint32_t K,
                           float sc2,
                           Rng& rng) {
    const uint32_t K_bytes  = K / 2u;
    const uint32_t K_blocks = K / 16u;
    std::vector<uint8_t> w_u8(static_cast<size_t>(N) * K_bytes);
    std::vector<uint8_t> sc_u8(static_cast<size_t>(N) * K_blocks);
    RefLinear ref{N, K, std::vector<double>(static_cast<size_t>(N) * K, 0.0)};

    for (uint32_t n = 0u; n < N; ++n) {
        for (uint32_t b = 0u; b < K_blocks; ++b) {
            // Avoid 0x7F/0xFF NaN sentinel; pick clean positive FP8 block scales in [0.25, 2.0]
            const float sf_raw = rng.uniform_f(0.25f, 2.0f);
            const uint8_t sb = encode_fp8_e4m3(sf_raw);
            sc_u8[static_cast<size_t>(n) * K_blocks + b] = sb;
            const double sf = fp8_e4m3_to_d(sb) * static_cast<double>(sc2);
            for (uint32_t j = 0u; j < 8u; ++j) {
                const uint32_t lo = rng.next_u32() & 0xFu;
                const uint32_t hi = rng.next_u32() & 0xFu;
                w_u8[static_cast<size_t>(n) * K_bytes + b * 8u + j] = static_cast<uint8_t>(lo | (hi << 4u));
                ref.w_f64[static_cast<size_t>(n) * K + b * 16u + 2u * j + 0u] = kE2M1Lut[lo] * sf;
                ref.w_f64[static_cast<size_t>(n) * K + b * 16u + 2u * j + 1u] = kE2M1Lut[hi] * sf;
            }
        }
    }

    std::vector<uint8_t> sc2_bytes(sizeof(float));
    std::memcpy(sc2_bytes.data(), &sc2, sizeof(float));

    out.push_back({prefix + ".weight", "U8", {N, K_bytes}, std::move(w_u8)});
    out.push_back({prefix + ".weight_scale", "F8_E4M3", {N, K_blocks}, std::move(sc_u8)});
    out.push_back({prefix + ".weight_scale_2", "F32", {1u}, std::move(sc2_bytes)});
    return ref;
}

std::vector<double> add_bf16_tensor(std::vector<SyntheticTensorEntry>& out,
                                    const std::string& name,
                                    const std::vector<uint64_t>& shape,
                                    float lo,
                                    float hi,
                                    Rng& rng) {
    uint64_t elems = 1u;
    for (uint64_t d : shape) elems *= d;
    std::vector<uint8_t> bytes(static_cast<size_t>(elems) * 2u);
    std::vector<double>  vals(static_cast<size_t>(elems));
    for (uint64_t i = 0u; i < elems; ++i) {
        const uint16_t bf = f32_to_bf16(rng.uniform_f(lo, hi));
        std::memcpy(bytes.data() + i * 2u, &bf, 2u);
        vals[static_cast<size_t>(i)] = static_cast<double>(bf16_to_f32(bf));
    }
    out.push_back({name, "BF16", shape, std::move(bytes)});
    return vals;
}

RefLinear add_bf16_linear(std::vector<SyntheticTensorEntry>& out,
                          const std::string& prefix,
                          uint32_t N,
                          uint32_t K,
                          float scale,
                          Rng& rng) {
    RefLinear ref{N, K, add_bf16_tensor(out, prefix + ".weight", {N, K}, -scale, scale, rng)};
    return ref;
}

// CPU FP64 reference primitives matching GPU rounding boundaries
void ref_linear_f64(const std::vector<double>& x,
                    const RefLinear& w,
                    uint32_t M,
                    bool round_bf16,
                    std::vector<double>* out) {
    out->assign(static_cast<size_t>(M) * w.N, 0.0);
    for (uint32_t m = 0u; m < M; ++m) {
        for (uint32_t n = 0u; n < w.N; ++n) {
            double acc = 0.0;
            for (uint32_t k = 0u; k < w.K; ++k) {
                acc += x[static_cast<size_t>(m) * w.K + k] * w.w_f64[static_cast<size_t>(n) * w.K + k];
            }
            (*out)[static_cast<size_t>(m) * w.N + n] = round_bf16 ? rA_d(acc) : acc;
        }
    }
}

void ref_rmsnorm_f64(const std::vector<double>& x,
                     const std::vector<double>& w,
                     uint32_t M,
                     uint32_t H,
                     double eps,
                     std::vector<double>* out) {
    out->assign(static_cast<size_t>(M) * H, 0.0);
    for (uint32_t m = 0u; m < M; ++m) {
        double ss = 0.0;
        for (uint32_t i = 0u; i < H; ++i) {
            const double v = x[static_cast<size_t>(m) * H + i];
            ss += v * v;
        }
        const double inv = 1.0 / std::sqrt(ss / static_cast<double>(H) + eps);
        for (uint32_t i = 0u; i < H; ++i) {
            (*out)[static_cast<size_t>(m) * H + i] = rA_d(x[static_cast<size_t>(m) * H + i] * inv * w[i]);
        }
    }
}

void ref_dyn_conv_f64(const std::vector<double>& x,
                      const std::vector<double>& dyn,
                      const std::vector<double>& base_k,
                      uint32_t T,
                      uint32_t H,
                      uint32_t G,
                      uint32_t K_conv,
                      uint32_t branch,
                      const std::vector<double>* residual,
                      bool round_bf16,
                      std::vector<double>* out) {
    out->assign(static_cast<size_t>(T) * H, 0.0);
    const uint32_t kp_stride = 2u * K_conv * G;
    const size_t   base_off  = static_cast<size_t>(branch) * K_conv * H;
    for (uint32_t t = 0u; t < T; ++t) {
        const size_t dyn_off = static_cast<size_t>(t) * kp_stride + static_cast<size_t>(branch) * K_conv * G;
        for (uint32_t c = 0u; c < H; ++c) {
            const uint32_t g  = c / 16u;
            const double   v0 = x[static_cast<size_t>(t) * H + c];
            double acc = base_k[base_off + c] * v0 + dyn[dyn_off + g] * v0;
            if (K_conv >= 2u && t > 0u) {
                const double v1 = x[static_cast<size_t>(t - 1u) * H + c];
                acc += base_k[base_off + H + c] * v1 + dyn[dyn_off + G + g] * v1;
            }
            if (residual != nullptr) {
                acc += (*residual)[static_cast<size_t>(t) * H + c];
            }
            (*out)[static_cast<size_t>(t) * H + c] = round_bf16 ? rA_d(acc) : acc;
        }
    }
}

void ref_qk_norm_rope(const std::vector<double>& in_vec,
                      const std::vector<double>& norm_w,
                      uint32_t pos,
                      uint32_t head_dim,
                      double eps,
                      double theta,
                      std::vector<double>* out_vec) {
    out_vec->assign(head_dim, 0.0);
    double ss = 0.0;
    for (uint32_t d = 0u; d < head_dim; ++d) ss += in_vec[d] * in_vec[d];
    const double inv = 1.0 / std::sqrt(ss / static_cast<double>(head_dim) + eps);
    std::vector<double> xn(head_dim);
    for (uint32_t d = 0u; d < head_dim; ++d) xn[d] = in_vec[d] * inv * norm_w[d];

    const uint32_t half = head_dim / 2u;
    for (uint32_t d = 0u; d < head_dim; ++d) {
        const uint32_t pair_idx = d % half;
        const uint32_t partner  = (d < half) ? (d + half) : (d - half);
        const double   sign     = (d < half) ? -1.0 : 1.0;
        const double   inv_freq = std::exp(-std::log(theta) * static_cast<double>(2u * pair_idx) / static_cast<double>(head_dim));
        const double   angle    = static_cast<double>(pos) * inv_freq;
        (*out_vec)[d] = rA_d(xn[d] * std::cos(angle) + sign * xn[partner] * std::sin(angle));
    }
}

struct RefLayer {
    std::vector<double> ln1, ln2, q_norm, k_norm;
    RefLinear           q, k, v, o, gate, up, down;
    RefLinear           aconv_kp, mconv_kp;
    std::vector<double> aconv_base, mconv_base;
};

struct RefModel {
    DFlashConfig          cfg;
    RefLinear             fc, sel_proj;
    std::vector<double>   hidden_norm, final_norm;
    std::vector<double>   pred_cb, succ_cb;
    std::vector<RefLayer> layers;
    std::vector<uint32_t> shortlist;
};

bool build_synthetic_checkpoint(const std::filesystem::path& dir,
                                bool nvfp4_weights,
                                bool write_shortlist,
                                uint64_t seed,
                                RefModel* ref_out,
                                uint32_t sliding_window = 32u) {
    Rng rng(seed);
    DFlashConfig cfg{};
    cfg.hidden_size       = 256u;
    cfg.num_layers        = 2u;
    cfg.num_q_heads       = 8u;
    cfg.num_kv_heads      = 2u;
    cfg.head_dim          = 128u;
    cfg.intermediate_size = 512u;
    cfg.vocab_size_padded = 512u;
    cfg.vocab_size_real   = 480u;
    cfg.block_size        = 8u;
    cfg.conv_group_size   = 16u;
    cfg.conv_kernel_size  = 2u;
    cfg.sliding_window    = sliding_window;
    cfg.mask_token_id     = 478u;
    cfg.selector_rank     = 64u;
    cfg.selector_top_k    = 16u;
    cfg.rms_norm_eps      = 1e-6f;
    cfg.rope_theta        = 10000.0f;
    cfg.softcap           = 30.0f;
    cfg.after_correction  = true;

    // Write config.json matching real DFlash2 schema (including nested rope_parameters!)
    {
        std::ofstream cf(dir / "config.json");
        if (!cf.is_open()) return false;
        cf << "{\n"
           << "  \"architectures\": [\"DFlash2DraftModel\"],\n"
           << "  \"hidden_size\": " << cfg.hidden_size << ",\n"
           << "  \"num_hidden_layers\": " << cfg.num_layers << ",\n"
           << "  \"num_attention_heads\": " << cfg.num_q_heads << ",\n"
           << "  \"num_key_value_heads\": " << cfg.num_kv_heads << ",\n"
           << "  \"head_dim\": " << cfg.head_dim << ",\n"
           << "  \"intermediate_size\": " << cfg.intermediate_size << ",\n"
           << "  \"sliding_window\": " << cfg.sliding_window << ",\n"
           << "  \"vocab_size\": " << cfg.vocab_size_padded << ",\n"
           << "  \"vocab_size_real\": " << cfg.vocab_size_real << ",\n"
           << "  \"rms_norm_eps\": 1e-6,\n"
           << "  \"rope_parameters\": {\"rope_theta\": 10000.0, \"rope_type\": \"default\"},\n"
           << "  \"dflash_config\": {\n"
           << "    \"block_size\": " << cfg.block_size << ",\n"
           << "    \"conv_group_size\": " << cfg.conv_group_size << ",\n"
           << "    \"conv_kernel_size\": " << cfg.conv_kernel_size << ",\n"
           << "    \"final_logit_softcapping\": 30.0,\n"
           << "    \"mask_token_id\": " << cfg.mask_token_id << ",\n"
           << "    \"selector_rank\": " << cfg.selector_rank << ",\n"
           << "    \"selector_softcap_mode\": \"after_correction\",\n"
           << "    \"selector_top_k\": " << cfg.selector_top_k << ",\n"
           << "    \"target_layer_ids\": [5, 23, 41, 48]\n"
           << "  }\n"
           << "}\n";
        if (!cf.good()) return false;
    }

    const uint32_t H      = cfg.hidden_size;
    const uint32_t I      = cfg.intermediate_size;
    const uint32_t G      = H / cfg.conv_group_size;
    const uint32_t kp_dim = 2u * cfg.conv_kernel_size * G;
    const uint32_t q_dim  = cfg.num_q_heads * cfg.head_dim;
    const uint32_t kv_dim = cfg.num_kv_heads * cfg.head_dim;

    std::vector<SyntheticTensorEntry> entries;
    RefModel ref{};
    ref.cfg = cfg;

    auto make_lin = [&](const std::string& pfx, uint32_t N, uint32_t K, float sc2, float bf_sc) {
        return nvfp4_weights ? add_nvfp4_linear(entries, pfx, N, K, sc2, rng)
                             : add_bf16_linear(entries, pfx, N, K, bf_sc, rng);
    };

    ref.fc          = make_lin("fc", H, 4u * H, 0.008f, 0.04f);
    ref.hidden_norm = add_bf16_tensor(entries, "hidden_norm.weight", {H}, 0.8f, 1.2f, rng);
    ref.final_norm  = add_bf16_tensor(entries, "norm.weight", {H}, 0.8f, 1.2f, rng);
    ref.sel_proj    = make_lin("candidate_selector.hidden_projection", cfg.selector_rank, H, 0.015f, 0.06f);
    ref.pred_cb     = add_bf16_tensor(entries, "candidate_selector.predecessor_codebook",
                                      {cfg.vocab_size_padded, cfg.selector_rank}, -0.15f, 0.15f, rng);
    ref.succ_cb     = add_bf16_tensor(entries, "candidate_selector.successor_codebook",
                                      {cfg.vocab_size_padded, cfg.selector_rank}, -0.15f, 0.15f, rng);

    ref.layers.resize(cfg.num_layers);
    for (uint32_t l = 0u; l < cfg.num_layers; ++l) {
        const std::string lp = "layers." + std::to_string(l) + ".";
        RefLayer& rl = ref.layers[l];
        rl.ln1        = add_bf16_tensor(entries, lp + "input_layernorm.weight", {H}, 0.8f, 1.2f, rng);
        rl.ln2        = add_bf16_tensor(entries, lp + "post_attention_layernorm.weight", {H}, 0.8f, 1.2f, rng);
        rl.q_norm     = add_bf16_tensor(entries, lp + "self_attn.q_norm.weight", {cfg.head_dim}, 0.8f, 1.2f, rng);
        rl.k_norm     = add_bf16_tensor(entries, lp + "self_attn.k_norm.weight", {cfg.head_dim}, 0.8f, 1.2f, rng);
        rl.q          = make_lin(lp + "self_attn.q_proj", q_dim, H, 0.012f, 0.05f);
        rl.k          = make_lin(lp + "self_attn.k_proj", kv_dim, H, 0.014f, 0.05f);
        rl.v          = make_lin(lp + "self_attn.v_proj", kv_dim, H, 0.011f, 0.05f);
        rl.o          = make_lin(lp + "self_attn.o_proj", H, q_dim, 0.008f, 0.04f);
        rl.gate       = make_lin(lp + "mlp.gate_proj", I, H, 0.012f, 0.05f);
        rl.up         = make_lin(lp + "mlp.up_proj", I, H, 0.013f, 0.05f);
        rl.down       = make_lin(lp + "mlp.down_proj", H, I, 0.009f, 0.04f);
        rl.aconv_kp   = add_bf16_linear(entries, lp + "attention_conv.kernel_projection", kp_dim, H, 0.04f, rng);
        rl.aconv_base = add_bf16_tensor(entries, lp + "attention_conv.base_kernel", {2u, cfg.conv_kernel_size, H}, -0.25f, 0.25f, rng);
        rl.mconv_kp   = add_bf16_linear(entries, lp + "mlp_conv.kernel_projection", kp_dim, H, 0.04f, rng);
        rl.mconv_base = add_bf16_tensor(entries, lp + "mlp_conv.base_kernel", {2u, cfg.conv_kernel_size, H}, -0.25f, 0.25f, rng);
    }

    if (!write_safetensors_file(dir / "model.safetensors", entries)) return false;

    if (write_shortlist) {
        // 128 unique token IDs spanning [0, 480)
        ref.shortlist.resize(128u);
        for (uint32_t i = 0u; i < 128u; ++i) {
            ref.shortlist[i] = i * 3u + (i & 1u); // strictly in [0, 383] < 480
        }
        std::ofstream slf(dir / "df2-vocab-32k.u32", std::ios::binary);
        if (!slf.is_open()) return false;
        slf.write(reinterpret_cast<const char*>(ref.shortlist.data()),
                  static_cast<std::streamsize>(ref.shortlist.size() * sizeof(uint32_t)));
        if (!slf.good()) return false;
    }

    *ref_out = std::move(ref);
    return true;
}

// ============================================================================
// Test 1: Synthetic End-to-End ModelOpt NVFP4 QAT + Exact FP64 Parity + Tree + CompactTaps
// ============================================================================
bool test_synthetic_nvfp4_exact_fp64_parity(HipDevice& dev) {
    std::printf("[TEST] test_synthetic_nvfp4_exact_fp64_parity...\n");
    TempDirGuard tmp(std::filesystem::temp_directory_path() /
                     ("magneto_test_dflash_nv4_" + std::to_string(static_cast<long>(::getpid()))));

    RefModel ref{};
    CHECK(build_synthetic_checkpoint(tmp.dir, /*nvfp4_weights=*/true, /*write_shortlist=*/true, 0xD1F20001ULL, &ref),
          "build synthetic NVFP4 checkpoint");

    const uint64_t pinned_before = dev.pinned_pool().used_bytes();
    DFlash2Drafter drafter;
    CHECK_STATUS(drafter.load_and_init(tmp.dir.string(), dev, /*max_seqs=*/4u), "load_and_init NVFP4");
    CHECK(drafter.is_ready(), "drafter ready");
    CHECK(drafter.loaded_nvfp4_qat(), "loaded_nvfp4_qat == true");
    CHECK(drafter.shortlist_vocab() == 128u, "shortlist_vocab == 128");
    CHECK(dev.pinned_pool().used_bytes() - pinned_before <= (64ULL << 10),
          "load staging PinnedBuffer released after load_and_init");

    const DFlashConfig& cfg = drafter.config();
    const uint32_t H        = cfg.hidden_size;
    const uint32_t I        = cfg.intermediate_size;
    const uint32_t G        = H / cfg.conv_group_size;
    const uint32_t q_dim    = cfg.num_q_heads * cfg.head_dim;
    const uint32_t kv_dim   = cfg.num_kv_heads * cfg.head_dim;
    const uint32_t N_ctx    = 12u;
    const uint32_t K_draft  = 7u;
    const uint32_t T_blk    = K_draft + 1u;

    HipStream& stream = dev.compute_stream();
    Rng rng(0xD1F20002ULL);

    // 1a. Verify lookup_embed GPU vs host BF16 exact 0-bit-diff
    {
        std::vector<uint16_t> h_emb(static_cast<size_t>(cfg.vocab_size_padded) * H);
        for (auto& v : h_emb) v = f32_to_bf16(rng.uniform_f(-0.5f, 0.5f));
        const std::vector<int32_t> h_ids = {0, 7, 127, 478};

        DeviceBuffer d_emb, d_ids, d_out;
        CHECK_STATUS(dev.alloc_device(h_emb.size() * 2u, &d_emb), "alloc d_emb");
        CHECK_STATUS(dev.alloc_device(h_ids.size() * 4u, &d_ids), "alloc d_ids");
        CHECK_STATUS(dev.alloc_device(h_ids.size() * H * 2u, &d_out), "alloc d_out");
        CHECK_STATUS(stream.upload_sync(h_emb.data(), d_emb.view(), h_emb.size() * 2u), "up emb");
        CHECK_STATUS(stream.upload_sync(h_ids.data(), d_ids.view(), h_ids.size() * 4u), "up ids");

        drafter.lookup_embed(stream, d_ids.view(), static_cast<uint32_t>(h_ids.size()), d_emb.view(), d_out.view());
        std::vector<uint16_t> got_emb(h_ids.size() * H);
        CHECK_STATUS(stream.download_sync(d_out.view(), got_emb.data(), got_emb.size() * 2u), "dn emb");
        for (size_t r = 0u; r < h_ids.size(); ++r) {
            for (uint32_t c = 0u; c < H; ++c) {
                CHECK(got_emb[r * H + c] == h_emb[static_cast<size_t>(h_ids[r]) * H + c],
                      "lookup_embed 0-bit-diff");
            }
        }
    }

    // 1b. Synthesize 4 target tap buffers [N_ctx, H], anchor_embed [1, H], mask_embed [H],
    //     and full-vocab FP8_PerRow [480, H] target LM head (exercising zero-copy shortlist gather!)
    std::vector<uint16_t> h_taps[4];
    std::vector<double>   taps_d[4];
    DeviceBuffer          d_taps[4];
    for (int i = 0; i < 4; ++i) {
        h_taps[i].resize(static_cast<size_t>(N_ctx) * H);
        taps_d[i].resize(static_cast<size_t>(N_ctx) * H);
        for (size_t j = 0u; j < h_taps[i].size(); ++j) {
            h_taps[i][j] = f32_to_bf16(rng.uniform_f(-0.4f, 0.4f));
            taps_d[i][j] = static_cast<double>(bf16_to_f32(h_taps[i][j]));
        }
        CHECK_STATUS(dev.alloc_device(h_taps[i].size() * 2u, &d_taps[i]), "alloc tap");
        CHECK_STATUS(stream.upload_sync(h_taps[i].data(), d_taps[i].view(), h_taps[i].size() * 2u), "up tap");
    }

    std::vector<uint16_t> h_anchor(H), h_mask(H);
    std::vector<double>   anchor_d(H), mask_d(H);
    for (uint32_t c = 0u; c < H; ++c) {
        h_anchor[c] = f32_to_bf16(rng.uniform_f(-0.5f, 0.5f));
        h_mask[c]   = f32_to_bf16(rng.uniform_f(-0.5f, 0.5f));
        anchor_d[c] = static_cast<double>(bf16_to_f32(h_anchor[c]));
        mask_d[c]   = static_cast<double>(bf16_to_f32(h_mask[c]));
    }
    DeviceBuffer d_anchor, d_mask;
    CHECK_STATUS(dev.alloc_device(H * 2u, &d_anchor), "alloc anchor");
    CHECK_STATUS(dev.alloc_device(H * 2u, &d_mask), "alloc mask");
    CHECK_STATUS(stream.upload_sync(h_anchor.data(), d_anchor.view(), H * 2u), "up anchor");
    CHECK_STATUS(stream.upload_sync(h_mask.data(), d_mask.view(), H * 2u), "up mask");

    // Full-vocab FP8_PerRow target head [vocab_size_real, H]
    const uint32_t V_real = cfg.vocab_size_real;
    std::vector<uint8_t> h_head_fp8(static_cast<size_t>(V_real) * H);
    std::vector<float>   h_head_sc(V_real);
    std::vector<double>  head_f64(static_cast<size_t>(V_real) * H);
    for (uint32_t v = 0u; v < V_real; ++v) {
        h_head_sc[v] = rng.uniform_f(0.05f, 0.20f);
        for (uint32_t c = 0u; c < H; ++c) {
            const uint8_t b = encode_fp8_e4m3(rng.uniform_f(-2.0f, 2.0f));
            h_head_fp8[static_cast<size_t>(v) * H + c] = b;
            head_f64[static_cast<size_t>(v) * H + c]   = fp8_e4m3_to_d(b) * static_cast<double>(h_head_sc[v]);
        }
    }
    DeviceBuffer d_head_w, d_head_sc;
    CHECK_STATUS(dev.alloc_device(h_head_fp8.size(), &d_head_w), "alloc head_w");
    CHECK_STATUS(dev.alloc_device(h_head_sc.size() * 4u, &d_head_sc), "alloc head_sc");
    CHECK_STATUS(stream.upload_sync(h_head_fp8.data(), d_head_w.view(), h_head_fp8.size()), "up head_w");
    CHECK_STATUS(stream.upload_sync(h_head_sc.data(), d_head_sc.view(), h_head_sc.size() * 4u), "up head_sc");

    QuantWeightView w_head{};
    w_head.data       = d_head_w.view();
    w_head.scales     = d_head_sc.view();
    w_head.quant_kind = QuantKind::FP8_PerRow;
    w_head.rows       = V_real;
    w_head.cols       = H;
    drafter.bind_target_head(w_head);
    drafter.set_mask_embed(d_mask.view());
    drafter.set_stopping_thresholds(/*step_tau=*/0.0f, /*cum_cut=*/0.0f, /*min_draft_k=*/K_draft);

    // External `dflash_kv_rings` buffer `[num_layers, 2, ring_cap, kv_dim]` BF16
    const uint32_t ring_cap  = 64u;
    const uint64_t kv_bytes  = static_cast<uint64_t>(cfg.num_layers) * 2ULL * ring_cap * kv_dim * 2ULL;
    DeviceBuffer   d_kv_rings;
    CHECK_STATUS(dev.alloc_device(kv_bytes, &d_kv_rings), "alloc d_kv_rings");
    CHECK_STATUS(stream.memset_async(d_kv_rings.view(), 0u, kv_bytes), "zero d_kv_rings");

    // Run GPU ingest
    DFlashIngestDispatch ing{};
    for (int i = 0; i < 4; ++i) ing.tap_bufs[i] = d_taps[i].view();
    ing.dflash_kv_rings = d_kv_rings.view();
    ing.slot_idx        = 0u;
    ing.pos0            = 0u;
    ing.num_commit      = N_ctx;
    CHECK_STATUS(drafter.ingest(stream, ing), "drafter.ingest");

    // Run GPU draft_linear (T=0 greedy, full K=7)
    DeviceBuffer d_out_ids, d_out_probs, d_out_k, d_out_cids, d_out_cprobs;
    CHECK_STATUS(dev.alloc_device(K_draft * sizeof(int32_t), &d_out_ids), "alloc out_ids");
    CHECK_STATUS(dev.alloc_device(K_draft * sizeof(float), &d_out_probs), "alloc out_probs");
    CHECK_STATUS(dev.alloc_device(sizeof(uint32_t), &d_out_k), "alloc out_k");
    CHECK_STATUS(dev.alloc_device(16u * 16u * sizeof(int32_t), &d_out_cids), "alloc out_cids");
    CHECK_STATUS(dev.alloc_device(16u * 16u * sizeof(float), &d_out_cprobs), "alloc out_cprobs");

    const int32_t anchor_tok = static_cast<int32_t>(ref.shortlist[5]);
    DFlashDraftDispatch dr{};
    dr.anchor_embed    = d_anchor.view();
    dr.dflash_kv_rings = d_kv_rings.view();
    dr.out_draft_ids   = d_out_ids.view();
    dr.out_draft_probs = d_out_probs.view();
    dr.out_draft_k     = d_out_k.view();
    dr.out_cand_ids    = d_out_cids.view();
    dr.out_cand_probs  = d_out_cprobs.view();
    dr.slot_idx        = 0u;
    dr.anchor_pos      = N_ctx;
    dr.anchor_tok      = anchor_tok;
    dr.max_k           = K_draft;
    dr.temperature     = 0.0f;
    dr.ignore_eos      = true;
    CHECK_STATUS(drafter.draft_linear(stream, dr), "drafter.draft_linear T=0");

    uint32_t got_k = 0u;
    std::vector<int32_t> got_ids(K_draft);
    std::vector<float>   got_logits(static_cast<size_t>(K_draft) * ref.shortlist.size());
    std::vector<float>   got_sel_proj(static_cast<size_t>(K_draft) * cfg.selector_rank);
    std::vector<int32_t> got_cids(static_cast<size_t>(K_draft) * 16u);
    CHECK_STATUS(stream.download_sync(d_out_k.view(), &got_k, sizeof(got_k)), "dn k");
    CHECK_STATUS(stream.download_sync(d_out_ids.view(), got_ids.data(), got_ids.size() * 4u), "dn ids");
    CHECK_STATUS(stream.download_sync(drafter.base_logits_view().slice(0, got_logits.size() * 4u),
                                      got_logits.data(), got_logits.size() * 4u), "dn base_logits");
    CHECK_STATUS(stream.download_sync(drafter.sel_proj_view().slice(0, got_sel_proj.size() * 4u),
                                      got_sel_proj.data(), got_sel_proj.size() * 4u), "dn sel_proj");
    CHECK_STATUS(stream.download_sync(d_out_cids.view().slice(0, got_cids.size() * 4u),
                                      got_cids.data(), got_cids.size() * 4u), "dn cids");
    CHECK(got_k == K_draft, "got_k == 7");

    // Exact CPU FP64 Reference Forward Pass
    std::vector<std::vector<double>> ref_kv_k(cfg.num_layers, std::vector<double>(static_cast<size_t>(ring_cap) * kv_dim, 0.0));
    std::vector<std::vector<double>> ref_kv_v(cfg.num_layers, std::vector<double>(static_cast<size_t>(ring_cap) * kv_dim, 0.0));
    {
        std::vector<double> cat(static_cast<size_t>(N_ctx) * 4u * H);
        for (uint32_t r = 0u; r < N_ctx; ++r) {
            for (int t = 0; t < 4; ++t) {
                std::copy_n(&taps_d[t][static_cast<size_t>(r) * H], H,
                            &cat[static_cast<size_t>(r) * 4u * H + static_cast<size_t>(t) * H]);
            }
        }
        std::vector<double> h_fc, h_ctx;
        ref_linear_f64(cat, ref.fc, N_ctx, true, &h_fc);
        ref_rmsnorm_f64(h_fc, ref.hidden_norm, N_ctx, H, cfg.rms_norm_eps, &h_ctx);

        for (uint32_t l = 0u; l < cfg.num_layers; ++l) {
            std::vector<double> kr, vr;
            ref_linear_f64(h_ctx, ref.layers[l].k, N_ctx, true, &kr);
            ref_linear_f64(h_ctx, ref.layers[l].v, N_ctx, true, &vr);
            for (uint32_t m = 0u; m < N_ctx; ++m) {
                const uint32_t slot = m % ring_cap;
                for (uint32_t hk = 0u; hk < cfg.num_kv_heads; ++hk) {
                    std::vector<double> k_h(cfg.head_dim), k_rot;
                    std::copy_n(&kr[static_cast<size_t>(m) * kv_dim + hk * cfg.head_dim], cfg.head_dim, k_h.data());
                    ref_qk_norm_rope(k_h, ref.layers[l].k_norm, m, cfg.head_dim, cfg.rms_norm_eps, cfg.rope_theta, &k_rot);
                    std::copy_n(k_rot.data(), cfg.head_dim,
                                &ref_kv_k[l][static_cast<size_t>(slot) * kv_dim + hk * cfg.head_dim]);
                    std::copy_n(&vr[static_cast<size_t>(m) * kv_dim + hk * cfg.head_dim], cfg.head_dim,
                                &ref_kv_v[l][static_cast<size_t>(slot) * kv_dim + hk * cfg.head_dim]);
                }
            }
        }
    }

    std::vector<double> x(static_cast<size_t>(T_blk) * H);
    std::copy_n(anchor_d.data(), H, x.data());
    for (uint32_t t = 1u; t < T_blk; ++t) {
        std::copy_n(mask_d.data(), H, &x[static_cast<size_t>(t) * H]);
    }
    std::vector<double> n_buf;
    ref_rmsnorm_f64(x, ref.layers[0].ln1, T_blk, H, cfg.rms_norm_eps, &n_buf);

    std::vector<double> h_final(static_cast<size_t>(K_draft) * H);
    for (uint32_t l = 0u; l < cfg.num_layers; ++l) {
        const RefLayer& rl = ref.layers[l];
        std::vector<double> dyn, c_buf, qr, kr, vr;
        ref_linear_f64(n_buf, rl.aconv_kp, T_blk, true, &dyn);
        ref_dyn_conv_f64(n_buf, dyn, rl.aconv_base, T_blk, H, G, cfg.conv_kernel_size, 0u, nullptr, true, &c_buf);

        ref_linear_f64(c_buf, rl.q, T_blk, true, &qr);
        ref_linear_f64(c_buf, rl.k, T_blk, true, &kr);
        ref_linear_f64(c_buf, rl.v, T_blk, true, &vr);

        std::vector<double> q_rot(static_cast<size_t>(T_blk) * q_dim);
        for (uint32_t m = 0u; m < T_blk; ++m) {
            const uint32_t pos = N_ctx + m;
            for (uint32_t hq = 0u; hq < cfg.num_q_heads; ++hq) {
                std::vector<double> qh(cfg.head_dim), qh_r;
                std::copy_n(&qr[static_cast<size_t>(m) * q_dim + hq * cfg.head_dim], cfg.head_dim, qh.data());
                ref_qk_norm_rope(qh, rl.q_norm, pos, cfg.head_dim, cfg.rms_norm_eps, cfg.rope_theta, &qh_r);
                std::copy_n(qh_r.data(), cfg.head_dim, &q_rot[static_cast<size_t>(m) * q_dim + hq * cfg.head_dim]);
            }
            const uint32_t slot = pos % ring_cap;
            for (uint32_t hk = 0u; hk < cfg.num_kv_heads; ++hk) {
                std::vector<double> kh(cfg.head_dim), kh_r;
                std::copy_n(&kr[static_cast<size_t>(m) * kv_dim + hk * cfg.head_dim], cfg.head_dim, kh.data());
                ref_qk_norm_rope(kh, rl.k_norm, pos, cfg.head_dim, cfg.rms_norm_eps, cfg.rope_theta, &kh_r);
                std::copy_n(kh_r.data(), cfg.head_dim, &ref_kv_k[l][static_cast<size_t>(slot) * kv_dim + hk * cfg.head_dim]);
                std::copy_n(&vr[static_cast<size_t>(m) * kv_dim + hk * cfg.head_dim], cfg.head_dim,
                            &ref_kv_v[l][static_cast<size_t>(slot) * kv_dim + hk * cfg.head_dim]);
            }
        }

        // Non-causal SWA attention over [0 .. N_ctx + T_blk - 1]
        const uint32_t gqa = cfg.num_q_heads / cfg.num_kv_heads;
        const double attn_scale = 1.0 / std::sqrt(static_cast<double>(cfg.head_dim));
        std::vector<double> attn_out(static_cast<size_t>(T_blk) * q_dim, 0.0);
        for (uint32_t r = 0u; r < T_blk; ++r) {
            const uint32_t q_pos = N_ctx + r;
            for (uint32_t hq = 0u; hq < cfg.num_q_heads; ++hq) {
                const uint32_t hk = hq / gqa;
                double max_s = -std::numeric_limits<double>::infinity();
                std::vector<double> scores;
                std::vector<uint32_t> kpos_list;
                for (uint32_t kp = 0u; kp < N_ctx + T_blk; ++kp) {
                    const bool vis = (kp >= N_ctx) || ((kp + cfg.sliding_window) > q_pos);
                    if (!vis) continue;
                    const uint32_t slot = kp % ring_cap;
                    double dot = 0.0;
                    for (uint32_t d = 0u; d < cfg.head_dim; ++d) {
                        dot += q_rot[static_cast<size_t>(r) * q_dim + hq * cfg.head_dim + d] *
                               ref_kv_k[l][static_cast<size_t>(slot) * kv_dim + hk * cfg.head_dim + d];
                    }
                    const double sc = dot * attn_scale;
                    max_s = std::max(max_s, sc);
                    scores.push_back(sc);
                    kpos_list.push_back(kp);
                }
                double sum_e = 0.0;
                std::vector<double> o(cfg.head_dim, 0.0);
                for (size_t i = 0u; i < scores.size(); ++i) {
                    const double w = std::exp(scores[i] - max_s);
                    sum_e += w;
                    const uint32_t slot = kpos_list[i] % ring_cap;
                    for (uint32_t d = 0u; d < cfg.head_dim; ++d) {
                        o[d] += w * ref_kv_v[l][static_cast<size_t>(slot) * kv_dim + hk * cfg.head_dim + d];
                    }
                }
                for (uint32_t d = 0u; d < cfg.head_dim; ++d) {
                    attn_out[static_cast<size_t>(r) * q_dim + hq * cfg.head_dim + d] = rA_d(o[d] / sum_e);
                }
            }
        }

        std::vector<double> o_out, x1_f64, x1_bf;
        ref_linear_f64(attn_out, rl.o, T_blk, true, &o_out);
        ref_dyn_conv_f64(o_out, dyn, rl.aconv_base, T_blk, H, G, cfg.conv_kernel_size, 1u, &x, false, &x1_f64);
        x1_bf.resize(x1_f64.size());
        for (size_t i = 0u; i < x1_f64.size(); ++i) x1_bf[i] = rA_d(x1_f64[i]);
        ref_rmsnorm_f64(x1_f64, rl.ln2, T_blk, H, cfg.rms_norm_eps, &n_buf);

        std::vector<double> mdyn, mc, gm, um, mid(static_cast<size_t>(T_blk) * I);
        ref_linear_f64(n_buf, rl.mconv_kp, T_blk, true, &mdyn);
        ref_dyn_conv_f64(n_buf, mdyn, rl.mconv_base, T_blk, H, G, cfg.conv_kernel_size, 0u, nullptr, true, &mc);
        ref_linear_f64(mc, rl.gate, T_blk, false, &gm);
        ref_linear_f64(mc, rl.up, T_blk, false, &um);
        for (size_t i = 0u; i < mid.size(); ++i) {
            const double sig = 1.0 / (1.0 + std::exp(-gm[i]));
            mid[i] = rA_d((gm[i] * sig) * um[i]);
        }

        std::vector<double> dn_out, x2_f64;
        ref_linear_f64(mid, rl.down, T_blk, true, &dn_out);
        ref_dyn_conv_f64(dn_out, mdyn, rl.mconv_base, T_blk, H, G, cfg.conv_kernel_size, 1u, &x1_bf, false, &x2_f64);
        x.resize(x2_f64.size());
        for (size_t i = 0u; i < x2_f64.size(); ++i) x[i] = rA_d(x2_f64[i]);

        if (l + 1u < cfg.num_layers) {
            ref_rmsnorm_f64(x2_f64, ref.layers[l + 1u].ln1, T_blk, H, cfg.rms_norm_eps, &n_buf);
        } else {
            std::vector<double> full_norm;
            ref_rmsnorm_f64(x2_f64, ref.final_norm, T_blk, H, cfg.rms_norm_eps, &full_norm);
            std::copy_n(&full_norm[H], static_cast<size_t>(K_draft) * H, h_final.data());
        }
    }

    std::vector<double> ref_sel_proj;
    ref_linear_f64(h_final, ref.sel_proj, K_draft, false, &ref_sel_proj);

    double max_sel_err = 0.0;
    for (size_t i = 0u; i < got_sel_proj.size(); ++i) {
        CHECK(std::isfinite(got_sel_proj[i]), "sel_proj finite");
        max_sel_err = std::max(max_sel_err, std::fabs(static_cast<double>(got_sel_proj[i]) - ref_sel_proj[i]));
    }

    const uint32_t V_sl = static_cast<uint32_t>(ref.shortlist.size());
    std::vector<double> ref_logits(static_cast<size_t>(K_draft) * V_sl, 0.0);
    double max_logit_err = 0.0;
    double logit_err_sq  = 0.0;
    double logit_ref_sq  = 0.0;
    for (uint32_t s = 0u; s < K_draft; ++s) {
        for (uint32_t vi = 0u; vi < V_sl; ++vi) {
            const uint32_t gid = ref.shortlist[vi];
            double acc = 0.0;
            for (uint32_t c = 0u; c < H; ++c) {
                acc += h_final[static_cast<size_t>(s) * H + c] * head_f64[static_cast<size_t>(gid) * H + c];
            }
            ref_logits[static_cast<size_t>(s) * V_sl + vi] = acc;
            const float gv = got_logits[static_cast<size_t>(s) * V_sl + vi];
            CHECK(std::isfinite(gv), "base_logit finite");
            const double diff = static_cast<double>(gv) - acc;
            max_logit_err = std::max(max_logit_err, std::fabs(diff));
            logit_err_sq += diff * diff;
            logit_ref_sq += acc * acc;
        }
    }
    const double rel_l2_logit = std::sqrt(logit_err_sq / std::max(logit_ref_sq, 1e-12));
    std::printf("  [INFO] NVFP4 2-layer FP64 parity: max_sel_err=%.3e max_logit_err=%.3e rel_l2_logit=%.3e\n",
                max_sel_err, max_logit_err, rel_l2_logit);
    CHECK(max_sel_err < 2e-2, "sel_proj matches FP64 reference");
    CHECK(max_logit_err < 4e-2 && rel_l2_logit < 1e-2, "base_logits match FP64 reference");

    // Verify Top-16 shortlist remap & CandidateSelector greedy tokens against CPU FP64 reference!
    std::unordered_set<int32_t> sl_set(ref.shortlist.begin(), ref.shortlist.end());
    int32_t prev_id = anchor_tok;
    for (uint32_t s = 0u; s < K_draft; ++s) {
        CHECK(sl_set.count(got_ids[s]) == 1u, "emitted draft token belongs to shortlist");
        // Verify candidate selector on GPU's exact top-16 candidates vs CPU FP64
        double best_l = -std::numeric_limits<double>::infinity();
        int32_t best_id = -1;
        for (uint32_t j = 0u; j < 16u; ++j) {
            const int32_t vid = got_cids[static_cast<size_t>(s) * 16u + j];
            CHECK(sl_set.count(vid) == 1u, "cand_id belongs to shortlist");
            // Find shortlist slot for base logit
            auto it = std::find(ref.shortlist.begin(), ref.shortlist.end(), static_cast<uint32_t>(vid));
            CHECK(it != ref.shortlist.end(), "cand_id found in shortlist");
            const size_t vi = static_cast<size_t>(it - ref.shortlist.begin());
            double corr = 0.0;
            for (uint32_t d = 0u; d < cfg.selector_rank; ++d) {
                corr += ref.pred_cb[static_cast<size_t>(prev_id) * cfg.selector_rank + d] *
                        ref_sel_proj[static_cast<size_t>(s) * cfg.selector_rank + d] *
                        ref.succ_cb[static_cast<size_t>(vid) * cfg.selector_rank + d];
            }
            const double raw = static_cast<double>(got_logits[static_cast<size_t>(s) * V_sl + vi]) + corr;
            const double sc  = softcap_d(raw, cfg.softcap);
            if (sc > best_l || (sc == best_l && vid < best_id)) {
                best_l  = sc;
                best_id = vid;
            }
        }
        CHECK(got_ids[s] == best_id, "CandidateSelector greedy token matches FP64 ref");
        prev_id = best_id;
    }

    // 1c. Sampled T=0.8 Philox4x32-10 + Mode B candidate probabilities + repeatability
    dr.temperature = 0.8f;
    dr.rng_seed    = 0x123456789ABCDEF0ULL;
    CHECK_STATUS(drafter.draft_linear(stream, dr), "draft_linear T=0.8 run 1");
    std::vector<int32_t> samp1(K_draft);
    std::vector<float>   cprobs(static_cast<size_t>(K_draft) * 16u);
    CHECK_STATUS(stream.download_sync(d_out_ids.view(), samp1.data(), samp1.size() * 4u), "dn samp1");
    CHECK_STATUS(stream.download_sync(d_out_cprobs.view().slice(0, cprobs.size() * 4u), cprobs.data(), cprobs.size() * 4u),
                 "dn cprobs");
    for (uint32_t s = 0u; s < K_draft; ++s) {
        double psum = 0.0;
        for (uint32_t j = 0u; j < 16u; ++j) {
            const float pj = cprobs[static_cast<size_t>(s) * 16u + j];
            CHECK(std::isfinite(pj) && pj >= 0.0f && pj <= 1.0f, "Mode B cand_prob in [0,1]");
            psum += static_cast<double>(pj);
        }
        CHECK(std::fabs(psum - 1.0) < 1e-4, "Mode B cand_probs sum to 1.0");
    }
    CHECK_STATUS(drafter.draft_linear(stream, dr), "draft_linear T=0.8 run 2");
    std::vector<int32_t> samp2(K_draft);
    CHECK_STATUS(stream.download_sync(d_out_ids.view(), samp2.data(), samp2.size() * 4u), "dn samp2");
    CHECK(samp1 == samp2, "Philox T>0 draft bit-identical for same seed");

    // 1d. Adaptive Multi-Branch Tree Builder + Explicit D2H `download_tree_plan`
    DFlashTreeConfig tcfg{};
    tcfg.max_tree_rows    = 8u;
    tcfg.tree_enabled     = true;
    tcfg.tau_branch_top1  = 0.99f; // encourage branching on synthetic flat logits
    tcfg.tau_alt          = 0.01f;
    tcfg.tau_branch_path  = 0.001f;
    dr.temperature        = 0.0f;
    dr.tree_mode          = true;
    CHECK_STATUS(drafter.draft_tree(stream, dr, tcfg), "draft_tree");
    uint32_t trunk_k = 0u;
    CHECK_STATUS(stream.download_sync(d_out_k.view(), &trunk_k, sizeof(trunk_k)), "dn trunk_k");
    DFlashTreePlan plan{};
    CHECK_STATUS(drafter.download_tree_plan(stream, N_ctx, trunk_k, &plan), "download_tree_plan");
    CHECK(plan.R >= 2u && plan.R <= tcfg.max_tree_rows, "tree R in [2, max_tree_rows]");
    CHECK(plan.parent[0] == -1 && plan.depth[0] == 0u && plan.ancestor_mask[0] == 1u, "tree root invariants");
    CHECK(plan.token_ids[0] == anchor_tok, "tree root token == anchor_tok");
    CHECK(plan.is_tree, "tree branching fired under relaxed thresholds");
    for (uint32_t r = 1u; r < plan.R; ++r) {
        const int p_r = static_cast<int>(plan.parent[r]);
        CHECK(p_r >= 0 && static_cast<uint32_t>(p_r) < r, "tree parent topological order");
        CHECK(plan.depth[r] == plan.depth[p_r] + 1u, "tree depth invariant");
        CHECK(plan.pos_lane[r] == N_ctx + plan.depth[r], "tree pos_lane invariant");
        CHECK(plan.ancestor_mask[r] == (plan.ancestor_mask[p_r] | (1u << r)), "tree ancestor_mask closure");
        CHECK(sl_set.count(plan.token_ids[r]) == 1u, "tree node token in shortlist");
    }

    // 1e. Hazard-free `compact_taps` across all 4 tap buffers
    const uint32_t win_lanes[16] = {0u, 2u, 5u, 7u};
    const DeviceView tap_views[4] = {d_taps[0].view(), d_taps[1].view(), d_taps[2].view(), d_taps[3].view()};
    drafter.compact_taps(stream, tap_views, win_lanes, 4u);
    for (int t = 0; t < 4; ++t) {
        std::vector<uint16_t> got_comp(4u * H);
        CHECK_STATUS(stream.download_sync(d_taps[t].view(0u, 4u * H * 2u), got_comp.data(), got_comp.size() * 2u),
                     "dn compacted tap");
        for (uint32_t i = 0u; i < 4u; ++i) {
            const uint32_t src_r = win_lanes[i];
            for (uint32_t c = 0u; c < H; ++c) {
                CHECK(got_comp[i * H + c] == h_taps[t][src_r * H + c], "compact_taps 0-bit-diff");
            }
        }
    }

    ++g_stats.passed;
    std::printf("[PASS] test_synthetic_nvfp4_exact_fp64_parity\n");
    return true;
}

// ============================================================================
// Test 2: BF16 Checkpoint + BF16 & Target NVFP4 LM Heads
// ============================================================================
bool test_bf16_and_multi_head_kinds(HipDevice& dev) {
    std::printf("[TEST] test_bf16_and_multi_head_kinds...\n");
    TempDirGuard tmp(std::filesystem::temp_directory_path() /
                     ("magneto_test_dflash_bf16_" + std::to_string(static_cast<long>(::getpid()))));

    RefModel ref{};
    CHECK(build_synthetic_checkpoint(tmp.dir, /*nvfp4_weights=*/false, /*write_shortlist=*/false, 0xD1F20010ULL, &ref),
          "build synthetic BF16 checkpoint");

    DFlash2Drafter drafter;
    CHECK_STATUS(drafter.load_and_init(tmp.dir.string(), dev, 2u), "load_and_init BF16");
    CHECK(!drafter.loaded_nvfp4_qat(), "loaded_nvfp4_qat == false for BF16 checkpoint");
    CHECK(drafter.shortlist_vocab() == 0u, "shortlist_vocab == 0 when absent");

    const DFlashConfig& cfg = drafter.config();
    const uint32_t H        = cfg.hidden_size;
    const uint32_t V        = cfg.vocab_size_real;
    const uint32_t K_draft  = 4u;
    HipStream&     stream   = dev.compute_stream();
    Rng            rng(0xD1F20011ULL);

    DeviceBuffer d_taps[4], d_anchor, d_mask, d_out_ids, d_out_probs, d_out_k;
    for (int i = 0; i < 4; ++i) {
        std::vector<uint16_t> buf(4u * H);
        for (auto& x : buf) x = f32_to_bf16(rng.uniform_f(-0.3f, 0.3f));
        CHECK_STATUS(dev.alloc_device(buf.size() * 2u, &d_taps[i]), "alloc tap");
        CHECK_STATUS(stream.upload_sync(buf.data(), d_taps[i].view(), buf.size() * 2u), "up tap");
    }
    std::vector<uint16_t> h_anc(H), h_msk(H);
    for (uint32_t c = 0u; c < H; ++c) {
        h_anc[c] = f32_to_bf16(rng.uniform_f(-0.3f, 0.3f));
        h_msk[c] = f32_to_bf16(rng.uniform_f(-0.3f, 0.3f));
    }
    CHECK_STATUS(dev.alloc_device(H * 2u, &d_anchor), "alloc anc");
    CHECK_STATUS(dev.alloc_device(H * 2u, &d_mask), "alloc msk");
    CHECK_STATUS(stream.upload_sync(h_anc.data(), d_anchor.view(), H * 2u), "up anc");
    CHECK_STATUS(stream.upload_sync(h_msk.data(), d_mask.view(), H * 2u), "up msk");
    CHECK_STATUS(dev.alloc_device(K_draft * 4u, &d_out_ids), "alloc ids");
    CHECK_STATUS(dev.alloc_device(K_draft * 4u, &d_out_probs), "alloc probs");
    CHECK_STATUS(dev.alloc_device(4u, &d_out_k), "alloc k");

    // Ingest using internal slot KV (empty `dflash_kv_rings`)
    DFlashIngestDispatch ing{};
    for (int i = 0; i < 4; ++i) ing.tap_bufs[i] = d_taps[i].view();
    ing.slot_idx   = 0u;
    ing.pos0       = 0u;
    ing.num_commit = 4u;
    CHECK_STATUS(drafter.ingest(stream, ing), "ingest BF16 internal KV");

    // Target head A: BF16 (`QuantKind::None`)
    std::vector<uint16_t> h_bf_head(static_cast<size_t>(V) * H);
    for (auto& x : h_bf_head) x = f32_to_bf16(rng.uniform_f(-0.2f, 0.2f));
    DeviceBuffer d_bf_head;
    CHECK_STATUS(dev.alloc_device(h_bf_head.size() * 2u, &d_bf_head), "alloc bf head");
    CHECK_STATUS(stream.upload_sync(h_bf_head.data(), d_bf_head.view(), h_bf_head.size() * 2u), "up bf head");

    QuantWeightView w_bf{};
    w_bf.data       = d_bf_head.view();
    w_bf.quant_kind = QuantKind::None;
    w_bf.rows       = V;
    w_bf.cols       = H;

    drafter.set_mask_embed(d_mask.view());
    drafter.set_stopping_thresholds(0.0f, 0.0f, K_draft);
    DFlashDraftDispatch dr{};
    dr.anchor_embed    = d_anchor.view();
    dr.draft_unembed   = w_bf;
    dr.out_draft_ids   = d_out_ids.view();
    dr.out_draft_probs = d_out_probs.view();
    dr.out_draft_k     = d_out_k.view();
    dr.slot_idx        = 0u;
    dr.anchor_pos      = 4u;
    dr.anchor_tok      = 12;
    dr.max_k           = K_draft;
    dr.ignore_eos      = true;
    CHECK_STATUS(drafter.draft_linear(stream, dr), "draft_linear BF16 head");
    CHECK(drafter.last_head_vocab() == V, "full vocab when no shortlist");

    std::vector<float> logits_bf(static_cast<size_t>(K_draft) * V);
    CHECK_STATUS(stream.download_sync(drafter.base_logits_view().slice(0, logits_bf.size() * 4u),
                                      logits_bf.data(), logits_bf.size() * 4u), "dn bf logits");
    for (float v : logits_bf) CHECK(std::isfinite(v), "BF16 head logits finite");

    // Target head B: NVFP4_G16 with `nv_global_scale`
    const uint32_t K_bytes  = H / 2u;
    const uint32_t K_blocks = H / 16u;
    std::vector<uint8_t> h_nv_w(static_cast<size_t>(V) * K_bytes);
    std::vector<uint8_t> h_nv_sc(static_cast<size_t>(V) * K_blocks);
    const float h_amax = 1.75f;
    for (auto& b : h_nv_w) b = static_cast<uint8_t>(rng.next_u32() & 0xFFu);
    for (auto& b : h_nv_sc) b = encode_fp8_e4m3(rng.uniform_f(0.25f, 1.5f));
    DeviceBuffer d_nv_w, d_nv_sc, d_nv_amax;
    CHECK_STATUS(dev.alloc_device(h_nv_w.size(), &d_nv_w), "alloc nv head w");
    CHECK_STATUS(dev.alloc_device(h_nv_sc.size(), &d_nv_sc), "alloc nv head sc");
    CHECK_STATUS(dev.alloc_device(sizeof(float), &d_nv_amax), "alloc nv head amax");
    CHECK_STATUS(stream.upload_sync(h_nv_w.data(), d_nv_w.view(), h_nv_w.size()), "up nv w");
    CHECK_STATUS(stream.upload_sync(h_nv_sc.data(), d_nv_sc.view(), h_nv_sc.size()), "up nv sc");
    CHECK_STATUS(stream.upload_sync(&h_amax, d_nv_amax.view(), sizeof(float)), "up nv amax");

    QuantWeightView w_nv{};
    w_nv.data        = d_nv_w.view();
    w_nv.scales      = d_nv_sc.view();
    w_nv.amax        = d_nv_amax.view();
    w_nv.quant_kind  = QuantKind::NVFP4_G16;
    w_nv.rows        = V;
    w_nv.cols        = H;
    w_nv.outer_denom = kNvfp4OuterDenom;
    dr.draft_unembed = w_nv;
    CHECK_STATUS(drafter.draft_linear(stream, dr), "draft_linear NVFP4 head");

    std::vector<float> logits_nv(static_cast<size_t>(K_draft) * V);
    CHECK_STATUS(stream.download_sync(drafter.base_logits_view().slice(0, logits_nv.size() * 4u),
                                      logits_nv.data(), logits_nv.size() * 4u), "dn nv logits");
    for (float v : logits_nv) CHECK(std::isfinite(v), "NVFP4 head logits finite");
    CHECK(std::isfinite(nv_global_scale_ref(h_amax, kNvfp4OuterDenom)), "nv_global_scale sanity");

    ++g_stats.passed;
    std::printf("[PASS] test_bf16_and_multi_head_kinds\n");
    return true;
}

// ============================================================================
// Test 3: Zero-Rollback `commit_open` Cursor Invariants & Ring Isolation
// ============================================================================
bool test_commit_open_zero_rollback_cursor(HipDevice& dev) {
    std::printf("[TEST] test_commit_open_zero_rollback_cursor...\n");
    TempDirGuard tmp(std::filesystem::temp_directory_path() /
                     ("magneto_test_dflash_cur_" + std::to_string(static_cast<long>(::getpid()))));

    RefModel ref{};
    CHECK(build_synthetic_checkpoint(tmp.dir, /*nvfp4_weights=*/true, /*write_shortlist=*/true, 0xD1F20020ULL, &ref),
          "build checkpoint for cursor test");

    DFlash2Drafter drafter;
    CHECK_STATUS(drafter.load_and_init(tmp.dir.string(), dev, 2u), "load_and_init");

    const DFlashConfig& cfg = drafter.config();
    const uint32_t H        = cfg.hidden_size;
    const uint32_t kv_dim   = cfg.num_kv_heads * cfg.head_dim;
    const uint32_t ring_cap = DFlash2Drafter::kKvRingCap; // 2112 exact KVCacheManager stride!
    const uint64_t kv_bytes = static_cast<uint64_t>(cfg.num_layers) * 2ULL * ring_cap * kv_dim * 2ULL;

    HipStream& stream = dev.compute_stream();
    Rng        rng(0xD1F20021ULL);

    DeviceBuffer d_kv, d_taps[4], d_anc, d_msk, d_hw, d_ids, d_probs, d_k;
    CHECK_STATUS(dev.alloc_device(kv_bytes, &d_kv), "alloc kv");
    CHECK_STATUS(stream.memset_async(d_kv.view(), 0u, kv_bytes), "zero kv");
    for (int i = 0; i < 4; ++i) {
        std::vector<uint16_t> b(16u * H);
        for (auto& x : b) x = f32_to_bf16(rng.uniform_f(-0.4f, 0.4f));
        CHECK_STATUS(dev.alloc_device(b.size() * 2u, &d_taps[i]), "alloc tap");
        CHECK_STATUS(stream.upload_sync(b.data(), d_taps[i].view(), b.size() * 2u), "up tap");
    }
    std::vector<uint16_t> ha(H), hm(H), hw(static_cast<size_t>(cfg.vocab_size_real) * H);
    for (auto& x : ha) x = f32_to_bf16(rng.uniform_f(-0.4f, 0.4f));
    for (auto& x : hm) x = f32_to_bf16(rng.uniform_f(-0.4f, 0.4f));
    for (auto& x : hw) x = f32_to_bf16(rng.uniform_f(-0.2f, 0.2f));
    CHECK_STATUS(dev.alloc_device(H * 2u, &d_anc), "alloc anc");
    CHECK_STATUS(dev.alloc_device(H * 2u, &d_msk), "alloc msk");
    CHECK_STATUS(dev.alloc_device(hw.size() * 2u, &d_hw), "alloc hw");
    CHECK_STATUS(dev.alloc_device(7u * 4u, &d_ids), "alloc ids");
    CHECK_STATUS(dev.alloc_device(7u * 4u, &d_probs), "alloc probs");
    CHECK_STATUS(dev.alloc_device(4u, &d_k), "alloc k");
    CHECK_STATUS(stream.upload_sync(ha.data(), d_anc.view(), H * 2u), "up anc");
    CHECK_STATUS(stream.upload_sync(hm.data(), d_msk.view(), H * 2u), "up msk");
    CHECK_STATUS(stream.upload_sync(hw.data(), d_hw.view(), hw.size() * 2u), "up hw");

    QuantWeightView w_head{};
    w_head.data       = d_hw.view();
    w_head.quant_kind = QuantKind::None;
    w_head.rows       = cfg.vocab_size_real;
    w_head.cols       = H;
    drafter.bind_target_head(w_head);
    drafter.set_mask_embed(d_msk.view());
    drafter.set_stopping_thresholds(0.0f, 0.0f, 7u);

    // 1. Commit 10 prompt positions -> committed_len == 10
    DFlashIngestDispatch ing{};
    for (int i = 0; i < 4; ++i) ing.tap_bufs[i] = d_taps[i].view();
    ing.dflash_kv_rings = d_kv.view();
    ing.slot_idx        = 0u;
    ing.pos0            = 0u;
    ing.num_commit      = 10u;
    CHECK_STATUS(drafter.ingest(stream, ing), "ingest 10");
    {
        const DFlashSlotCursor c = drafter.cursor(0u);
        CHECK(c.committed_len == 10u && c.valid_pos_lo == 0u && !c.has_open, "cursor after ingest 10");
    }

    // 2. Draft at anchor_pos=10, open_verify(8), then re-draft at anchor_pos=10 without any KV rollback:
    //    must be 100% bit-identical!
    DFlashDraftDispatch dr{};
    dr.anchor_embed    = d_anc.view();
    dr.dflash_kv_rings = d_kv.view();
    dr.out_draft_ids   = d_ids.view();
    dr.out_draft_probs = d_probs.view();
    dr.out_draft_k     = d_k.view();
    dr.slot_idx        = 0u;
    dr.anchor_pos      = 10u;
    dr.anchor_tok      = static_cast<int32_t>(ref.shortlist[3]);
    dr.max_k           = 7u;
    dr.ignore_eos      = true;

    CHECK_STATUS(drafter.draft_linear(stream, dr), "draft_a");
    std::vector<int32_t> draft_a(7u), draft_b(7u);
    CHECK_STATUS(stream.download_sync(d_ids.view(), draft_a.data(), 7u * 4u), "dn draft_a");

    CHECK_STATUS(drafter.open_verify(0u, 8u), "open_verify(8)");
    CHECK(drafter.cursor(0u).has_open && drafter.cursor(0u).open_pos0 == 10u && drafter.cursor(0u).open_rows == 8u,
          "cursor open_verify state");

    CHECK_STATUS(drafter.draft_linear(stream, dr), "draft_b");
    CHECK_STATUS(stream.download_sync(d_ids.view(), draft_b.data(), 7u * 4u), "dn draft_b");
    CHECK(draft_a == draft_b, "zero-rollback re-draft bit-identical");

    // 3. Partial accept: ingest 3 winning taps at pos0=10 & commit_open(3) -> committed_len == 13
    ing.pos0       = 10u;
    ing.num_commit = 3u;
    CHECK_STATUS(drafter.ingest(stream, ing), "ingest 3 accepted");
    CHECK(drafter.cursor(0u).committed_len == 10u && drafter.cursor(0u).has_open,
          "ingest during open_verify leaves commit to commit_open");
    drafter.commit_open(0u, 3u);
    CHECK(drafter.cursor(0u).committed_len == 13u && !drafter.cursor(0u).has_open,
          "commit_open(3) advances committed_len to 13");

    // 4. Over-commit clamps to open_rows; truncate & reset_slot invariants
    CHECK_STATUS(drafter.open_verify(0u, 8u), "open_verify 2");
    drafter.commit_open(0u, 99u);
    CHECK(drafter.cursor(0u).committed_len == 21u && !drafter.cursor(0u).has_open,
          "commit_open clamps to open_rows");

    drafter.truncate(0u, 12u);
    CHECK(drafter.cursor(0u).committed_len == 12u && !drafter.cursor(0u).has_open, "truncate to 12");

    drafter.reset_slot(0u, 6u);
    CHECK(drafter.cursor(0u).valid_pos_lo == 6u && drafter.cursor(0u).committed_len == 6u && !drafter.cursor(0u).has_open,
          "reset_slot(6)");

    ++g_stats.passed;
    std::printf("[PASS] test_commit_open_zero_rollback_cursor\n");
    return true;
}

// ============================================================================
// Test 4: Real `/models/magneto/weights/dflash2-nvfp4-qat/` VRAM Load & 5-Layer Determinism
// ============================================================================
bool test_real_dflash2_nvfp4_qat_checkpoint(HipDevice& dev) {
    std::printf("[TEST] test_real_dflash2_nvfp4_qat_checkpoint...\n");

    std::vector<std::string> candidates;
    if (const char* env_dir = std::getenv("MAGNETO_DFLASH_DIR"); env_dir && env_dir[0] != '\0') {
        candidates.emplace_back(env_dir);
    }
    candidates.emplace_back("./weights/dflash2-nvfp4-qat");
    candidates.emplace_back("/models/magneto/weights/dflash2-nvfp4-qat");

    std::string real_dir;
    for (const auto& c : candidates) {
        std::error_code ec;
        if (std::filesystem::exists(std::filesystem::path(c) / "model.safetensors", ec) &&
            std::filesystem::exists(std::filesystem::path(c) / "config.json", ec)) {
            real_dir = c;
            break;
        }
    }
    if (real_dir.empty()) {
        std::printf("[SKIP] real dflash2-nvfp4-qat weights not present on this host\n");
        ++g_stats.passed;
        return true;
    }

    const uint64_t pinned_before = dev.pinned_pool().used_bytes();
    DFlash2Drafter drafter;
    CHECK_STATUS(drafter.load_and_init(real_dir, dev, 4u), "load_and_init real dflash2-nvfp4-qat");
    CHECK(drafter.is_ready(), "real drafter ready");
    CHECK(drafter.loaded_nvfp4_qat(), "real checkpoint detected as NVFP4 QAT");
    CHECK(drafter.shortlist_vocab() == kDFlashShortlistSize, "real shortlist_vocab == 32768");

    const DFlashConfig& cfg = drafter.config();
    CHECK(cfg.num_layers == 5u && cfg.hidden_size == 2304u && cfg.num_q_heads == 32u &&
          cfg.num_kv_heads == 8u && cfg.head_dim == 128u && cfg.intermediate_size == 6912u &&
          cfg.selector_rank == 256u && cfg.after_correction,
          "real DFlash2 config matches Inkling-2-Mini-DFlash2");
    CHECK(dev.pinned_pool().used_bytes() - pinned_before <= (64ULL << 10),
          "bounded PinnedPool staging released after real 445 MB streaming load");
    CHECK(dev.pinned_pool().peak_bytes() <= kDefaultPinnedCapBytes,
          "PinnedPool peak within 512 MiB cap");

    std::printf("  [INFO] Loaded real dflash2-nvfp4-qat from %s (weights=%.1f MiB, scratch=%.1f MiB, pinned_peak=%.1f MiB)\n",
                real_dir.c_str(),
                static_cast<double>(drafter.weight_vram_bytes()) / (1024.0 * 1024.0),
                static_cast<double>(drafter.scratch_vram_bytes()) / (1024.0 * 1024.0),
                static_cast<double>(dev.pinned_pool().peak_bytes()) / (1024.0 * 1024.0));

    HipStream&     stream = dev.compute_stream();
    Rng            rng(0x5245414C444632ULL);
    const uint32_t H      = cfg.hidden_size;
    const uint32_t N_ctx  = 16u;
    const uint32_t K_dr   = kDFlashMaxDraft; // 7

    // Real KVCacheManager-sized `dflash_kv_rings` (`5 * 2 * 2112 * 8 * 128 * 2 = 43,253,760 B`)
    const uint64_t kv_bytes = static_cast<uint64_t>(kDFlashNumLayers) * 2ULL *
                              DFlash2Drafter::kKvRingCap * kDFlashNumKVHeads * kDFlashHeadDim * 2ULL;
    DeviceBuffer d_kv_rings;
    CHECK_STATUS(dev.alloc_device(kv_bytes, &d_kv_rings), "alloc real dflash_kv_rings");
    CHECK_STATUS(stream.memset_async(d_kv_rings.view(), 0u, kv_bytes), "zero real dflash_kv_rings");

    // Synthetic FP8_PerRow [200058, 2304] target LM head (~461 MB VRAM) exercising real 32K shortlist gather
    const uint32_t V_real = kVocabSizeReal;
    std::vector<uint8_t> h_fp8_chunk(static_cast<size_t>(4096u) * H);
    for (size_t i = 0u; i < h_fp8_chunk.size(); ++i) {
        h_fp8_chunk[i] = encode_fp8_e4m3(rng.uniform_f(-1.5f, 1.5f));
    }
    DeviceBuffer d_head_w, d_head_sc;
    CHECK_STATUS(dev.alloc_device(static_cast<uint64_t>(V_real) * H, &d_head_w), "alloc real-shape FP8 head");
    CHECK_STATUS(dev.alloc_device(static_cast<uint64_t>(V_real) * sizeof(float), &d_head_sc), "alloc real-shape FP8 scales");
    for (uint32_t row0 = 0u; row0 < V_real; row0 += 4096u) {
        const uint32_t rows = std::min<uint32_t>(4096u, V_real - row0);
        CHECK_STATUS(stream.upload_sync(h_fp8_chunk.data(),
                                        d_head_w.view(static_cast<uint64_t>(row0) * H, static_cast<uint64_t>(rows) * H),
                                        static_cast<uint64_t>(rows) * H), "up FP8 head chunk");
    }
    std::vector<float> h_sc(V_real, 0.05f);
    CHECK_STATUS(stream.upload_sync(h_sc.data(), d_head_sc.view(), h_sc.size() * sizeof(float)), "up FP8 scales");

    QuantWeightView w_head{};
    w_head.data       = d_head_w.view();
    w_head.scales     = d_head_sc.view();
    w_head.quant_kind = QuantKind::FP8_PerRow;
    w_head.rows       = V_real;
    w_head.cols       = H;
    drafter.bind_target_head(w_head);

    DeviceBuffer d_taps[4], d_anc, d_msk, d_ids, d_probs, d_k;
    for (int i = 0; i < 4; ++i) {
        std::vector<uint16_t> t(static_cast<size_t>(N_ctx) * H);
        for (auto& x : t) x = f32_to_bf16(rng.uniform_f(-0.3f, 0.3f));
        CHECK_STATUS(dev.alloc_device(t.size() * 2u, &d_taps[i]), "alloc real tap");
        CHECK_STATUS(stream.upload_sync(t.data(), d_taps[i].view(), t.size() * 2u), "up real tap");
    }
    std::vector<uint16_t> ha(H), hm(H);
    for (auto& x : ha) x = f32_to_bf16(rng.uniform_f(-0.3f, 0.3f));
    for (auto& x : hm) x = f32_to_bf16(rng.uniform_f(-0.3f, 0.3f));
    CHECK_STATUS(dev.alloc_device(H * 2u, &d_anc), "alloc real anc");
    CHECK_STATUS(dev.alloc_device(H * 2u, &d_msk), "alloc real msk");
    CHECK_STATUS(dev.alloc_device(K_dr * 4u, &d_ids), "alloc real ids");
    CHECK_STATUS(dev.alloc_device(K_dr * 4u, &d_probs), "alloc real probs");
    CHECK_STATUS(dev.alloc_device(4u, &d_k), "alloc real k");
    CHECK_STATUS(stream.upload_sync(ha.data(), d_anc.view(), H * 2u), "up real anc");
    CHECK_STATUS(stream.upload_sync(hm.data(), d_msk.view(), H * 2u), "up real msk");
    drafter.set_mask_embed(d_msk.view());
    drafter.set_stopping_thresholds(0.0f, 0.0f, K_dr);

    // 5-layer ingest
    DFlashIngestDispatch ing{};
    for (int i = 0; i < 4; ++i) ing.tap_bufs[i] = d_taps[i].view();
    ing.dflash_kv_rings = d_kv_rings.view();
    ing.slot_idx        = 0u;
    ing.pos0            = 0u;
    ing.num_commit      = N_ctx;
    CHECK_STATUS(drafter.ingest(stream, ing), "real 5-layer ingest");

    // 5-layer draft_linear repeated TWICE at T=0 -> 100% bit-identical!
    DFlashDraftDispatch dr{};
    dr.anchor_embed    = d_anc.view();
    dr.dflash_kv_rings = d_kv_rings.view();
    dr.out_draft_ids   = d_ids.view();
    dr.out_draft_probs = d_probs.view();
    dr.out_draft_k     = d_k.view();
    dr.slot_idx        = 0u;
    dr.anchor_pos      = N_ctx;
    dr.anchor_tok      = static_cast<int32_t>(drafter.shortlist_host()[42]);
    dr.max_k           = K_dr;
    dr.temperature     = 0.0f;
    dr.ignore_eos      = true;

    CHECK_STATUS(drafter.draft_linear(stream, dr), "real draft_linear run 1");
    uint32_t k1 = 0u, k2 = 0u;
    std::vector<int32_t> ids1(K_dr), ids2(K_dr);
    std::vector<int32_t> cids1(K_dr * 16u), cids2(K_dr * 16u);
    std::vector<float>   cbase1(K_dr * 16u), cbase2(K_dr * 16u);
    std::vector<float>   logits1(static_cast<size_t>(K_dr) * kDFlashShortlistSize);
    CHECK_STATUS(stream.download_sync(d_k.view(), &k1, sizeof(k1)), "dn k1");
    CHECK_STATUS(stream.download_sync(d_ids.view(), ids1.data(), ids1.size() * 4u), "dn ids1");
    CHECK_STATUS(stream.download_sync(drafter.cand_ids_view().slice(0, cids1.size() * 4u), cids1.data(), cids1.size() * 4u), "dn cids1");
    CHECK_STATUS(stream.download_sync(drafter.cand_base_view().slice(0, cbase1.size() * 4u), cbase1.data(), cbase1.size() * 4u), "dn cbase1");
    CHECK_STATUS(stream.download_sync(drafter.base_logits_view().slice(0, logits1.size() * 4u), logits1.data(), logits1.size() * 4u), "dn logits1");

    CHECK_STATUS(drafter.draft_linear(stream, dr), "real draft_linear run 2");
    CHECK_STATUS(stream.download_sync(d_k.view(), &k2, sizeof(k2)), "dn k2");
    CHECK_STATUS(stream.download_sync(d_ids.view(), ids2.data(), ids2.size() * 4u), "dn ids2");
    CHECK_STATUS(stream.download_sync(drafter.cand_ids_view().slice(0, cids2.size() * 4u), cids2.data(), cids2.size() * 4u), "dn cids2");
    CHECK_STATUS(stream.download_sync(drafter.cand_base_view().slice(0, cbase2.size() * 4u), cbase2.data(), cbase2.size() * 4u), "dn cbase2");

    CHECK(k1 == K_dr && k1 == k2, "real 5-layer draft_k deterministic");
    CHECK(ids1 == ids2, "real 5-layer T=0 draft_ids 100% bit-identical across repeats");
    CHECK(cids1 == cids2, "real 5-layer T=0 cand_ids 100% bit-identical across repeats");
    CHECK(std::memcmp(cbase1.data(), cbase2.data(), cbase1.size() * sizeof(float)) == 0,
          "real 5-layer T=0 cand_base 0-bit-diff across repeats");

    for (float v : logits1) CHECK(std::isfinite(v), "real 5-layer 32K base_logits finite");
    for (float v : cbase1)  CHECK(std::isfinite(v), "real 5-layer cand_base finite");

    std::unordered_set<uint32_t> sl_set(drafter.shortlist_host().begin(), drafter.shortlist_host().end());
    for (int32_t tid : ids1) {
        CHECK(tid >= 0 && static_cast<uint32_t>(tid) < kVocabSizeReal && sl_set.count(static_cast<uint32_t>(tid)) == 1u,
              "real draft token ID valid in 32K->200058 shortlist");
    }
    for (int32_t cid : cids1) {
        CHECK(cid >= 0 && static_cast<uint32_t>(cid) < kVocabSizeReal && sl_set.count(static_cast<uint32_t>(cid)) == 1u,
              "real cand token ID valid in 32K->200058 shortlist");
    }

    // Real 5-layer draft_tree verification
    DFlashTreeConfig tcfg{};
    tcfg.max_tree_rows = 8u;
    CHECK_STATUS(drafter.draft_tree(stream, dr, tcfg), "real 5-layer draft_tree");
    uint32_t tk = 0u;
    CHECK_STATUS(stream.download_sync(d_k.view(), &tk, sizeof(tk)), "dn real trunk_k");
    DFlashTreePlan plan{};
    CHECK_STATUS(drafter.download_tree_plan(stream, N_ctx, tk, &plan), "dn real tree plan");
    CHECK(plan.R >= 2u && plan.R <= 8u && plan.parent[0] == -1 && plan.ancestor_mask[0] == 1u,
          "real tree root & size invariants");
    for (uint32_t r = 1u; r < plan.R; ++r) {
        const int pr = static_cast<int>(plan.parent[r]);
        CHECK(pr >= 0 && static_cast<uint32_t>(pr) < r, "real tree parent order");
        CHECK(plan.ancestor_mask[r] == (plan.ancestor_mask[pr] | (1u << r)), "real tree ancestor_mask");
        CHECK(plan.token_ids[r] >= 0 && static_cast<uint32_t>(plan.token_ids[r]) < kVocabSizeReal &&
              sl_set.count(static_cast<uint32_t>(plan.token_ids[r])) == 1u,
              "real tree node token in 32K shortlist");
    }

    ++g_stats.passed;
    std::printf("[PASS] test_real_dflash2_nvfp4_qat_checkpoint\n");
    return true;
}

// ============================================================================
// Test 5: Phase 4 DFlash2 HipGraph Capture/Replay 0-Bit-Diff vs Eager +
//         Parallel 4-Wave Register-Bitonic Top-16 Exact Parity (32K & 200K)
// ============================================================================
bool test_hip_graph_parity_and_parallel_top16(HipDevice& dev) {
    std::printf("[TEST] test_hip_graph_parity_and_parallel_top16...\n");
    HipStream& stream = dev.compute_stream();

    // --- Part A: `draft_linear` HipGraph vs Eager 0-bit-diff across anchor_pos / split buckets / T>0 ---
    {
        TempDirGuard tmp(std::filesystem::temp_directory_path() /
                         ("magneto_test_dflash_graph_" + std::to_string(static_cast<long>(::getpid()))));

        RefModel ref{};
        CHECK(build_synthetic_checkpoint(tmp.dir, /*nvfp4_weights=*/true, /*write_shortlist=*/true, 0xD1F40001ULL, &ref, /*sliding_window=*/512u),
              "build synthetic NVFP4 checkpoint for HipGraph test");

        DFlash2Drafter drafter;
        CHECK_STATUS(drafter.load_and_init(tmp.dir.string(), dev, /*max_seqs=*/2u), "load_and_init graph test");
        CHECK(drafter.use_hip_graphs(), "use_hip_graphs defaults to true");

        const DFlashConfig& cfg = drafter.config();
        const uint32_t H       = cfg.hidden_size;
        const uint32_t kv_dim  = cfg.num_kv_heads * cfg.head_dim;
        const uint32_t V_real  = cfg.vocab_size_real;
        const uint32_t N_ctx   = 280u; // Crosses tot_k split bucket boundary 256 -> 257..1024!
        const uint32_t K_draft = 7u;
        const uint32_t ring_cap = 512u;
        Rng rng(0xD1F40002ULL);

        DeviceBuffer d_taps[4];
        for (int i = 0; i < 4; ++i) {
            std::vector<uint16_t> t(static_cast<size_t>(N_ctx) * H);
            for (auto& v : t) v = f32_to_bf16(rng.uniform_f(-0.4f, 0.4f));
            CHECK_STATUS(dev.alloc_device(t.size() * 2u, &d_taps[i]), "alloc graph tap");
            CHECK_STATUS(stream.upload_sync(t.data(), d_taps[i].view(), t.size() * 2u), "up graph tap");
        }

        std::vector<uint16_t> h_anchor(H), h_mask(H);
        for (uint32_t c = 0u; c < H; ++c) {
            h_anchor[c] = f32_to_bf16(rng.uniform_f(-0.5f, 0.5f));
            h_mask[c]   = f32_to_bf16(rng.uniform_f(-0.5f, 0.5f));
        }
        DeviceBuffer d_anchor, d_mask;
        CHECK_STATUS(dev.alloc_device(H * 2u, &d_anchor), "alloc graph anchor");
        CHECK_STATUS(dev.alloc_device(H * 2u, &d_mask), "alloc graph mask");
        CHECK_STATUS(stream.upload_sync(h_anchor.data(), d_anchor.view(), H * 2u), "up graph anchor");
        CHECK_STATUS(stream.upload_sync(h_mask.data(), d_mask.view(), H * 2u), "up graph mask");

        std::vector<uint8_t> h_head_fp8(static_cast<size_t>(V_real) * H);
        std::vector<float>   h_head_sc(V_real);
        for (uint32_t v = 0u; v < V_real; ++v) {
            h_head_sc[v] = rng.uniform_f(0.05f, 0.20f);
            for (uint32_t c = 0u; c < H; ++c) {
                h_head_fp8[static_cast<size_t>(v) * H + c] = encode_fp8_e4m3(rng.uniform_f(-2.0f, 2.0f));
            }
        }
        DeviceBuffer d_head_w, d_head_sc;
        CHECK_STATUS(dev.alloc_device(h_head_fp8.size(), &d_head_w), "alloc graph head_w");
        CHECK_STATUS(dev.alloc_device(h_head_sc.size() * sizeof(float), &d_head_sc), "alloc graph head_sc");
        CHECK_STATUS(stream.upload_sync(h_head_fp8.data(), d_head_w.view(), h_head_fp8.size()), "up graph head_w");
        CHECK_STATUS(stream.upload_sync(h_head_sc.data(), d_head_sc.view(), h_head_sc.size() * sizeof(float)), "up graph head_sc");

        QuantWeightView w_head{};
        w_head.data       = d_head_w.view();
        w_head.scales     = d_head_sc.view();
        w_head.quant_kind = QuantKind::FP8_PerRow;
        w_head.rows       = V_real;
        w_head.cols       = H;
        drafter.bind_target_head(w_head);
        drafter.set_mask_embed(d_mask.view());
        drafter.set_stopping_thresholds(0.0f, 0.0f, K_draft);

        const uint64_t kv_bytes = static_cast<uint64_t>(cfg.num_layers) * 2ULL * ring_cap * kv_dim * 2ULL;
        DeviceBuffer d_kv_eager, d_kv_graph;
        CHECK_STATUS(dev.alloc_device(kv_bytes, &d_kv_eager), "alloc kv_eager");
        CHECK_STATUS(dev.alloc_device(kv_bytes, &d_kv_graph), "alloc kv_graph");
        CHECK_STATUS(stream.memset_async(d_kv_eager.view(), 0u, kv_bytes), "zero kv_eager");
        CHECK_STATUS(stream.memset_async(d_kv_graph.view(), 0u, kv_bytes), "zero kv_graph");

        // Ingest identical context into BOTH rings
        DFlashIngestDispatch ing{};
        for (int i = 0; i < 4; ++i) ing.tap_bufs[i] = d_taps[i].view();
        ing.slot_idx        = 0u;
        ing.pos0            = 0u;
        ing.num_commit      = N_ctx;
        ing.dflash_kv_rings = d_kv_eager.view();
        CHECK_STATUS(drafter.ingest(stream, ing), "ingest eager kv");
        ing.dflash_kv_rings = d_kv_graph.view();
        CHECK_STATUS(drafter.ingest(stream, ing), "ingest graph kv");

        DeviceBuffer d_out_ids, d_out_probs, d_out_k, d_out_cids, d_out_cprobs;
        CHECK_STATUS(dev.alloc_device(K_draft * sizeof(int32_t), &d_out_ids), "alloc graph out_ids");
        CHECK_STATUS(dev.alloc_device(K_draft * sizeof(float), &d_out_probs), "alloc graph out_probs");
        CHECK_STATUS(dev.alloc_device(sizeof(uint32_t), &d_out_k), "alloc graph out_k");
        CHECK_STATUS(dev.alloc_device(16u * 16u * sizeof(int32_t), &d_out_cids), "alloc graph out_cids");
        CHECK_STATUS(dev.alloc_device(16u * 16u * sizeof(float), &d_out_cprobs), "alloc graph out_cprobs");

        struct StepCfg {
            uint32_t anchor_pos;
            int32_t  anchor_tok;
            float    temperature;
            uint64_t seed;
        };
        const StepCfg steps[5] = {
            {12u,  static_cast<int32_t>(ref.shortlist[1]), 0.0f, 0ULL},                 // bucket 0 (tot_k=20  <=256) -> miss 1
            {16u,  static_cast<int32_t>(ref.shortlist[2]), 0.0f, 0ULL},                 // bucket 0 (tot_k=24  <=256) -> HIT 1
            {20u,  static_cast<int32_t>(ref.shortlist[3]), 0.8f, 0xCAFEBABE12345678ULL}, // bucket 0 (T>0!)            -> HIT 2
            {260u, static_cast<int32_t>(ref.shortlist[4]), 0.0f, 0ULL},                 // bucket 1 (tot_k=268 > 256) -> miss 2
            {264u, static_cast<int32_t>(ref.shortlist[5]), 0.0f, 0ULL},                 // bucket 1 (tot_k=272 > 256) -> HIT 3
        };

        struct StepSnapshot {
            uint32_t             k = 0u;
            std::vector<int32_t> ids;
            std::vector<float>   probs;
            std::vector<int32_t> cids;
            std::vector<float>   cprobs;
            std::vector<float>   logits;
            std::vector<float>   sel_proj;
        };

        auto run_seq = [&](bool use_graphs, const DeviceView& kv_view, std::vector<StepSnapshot>* out) -> bool {
            drafter.set_use_hip_graphs(use_graphs);
            out->resize(5u);
            const uint32_t V_sl = static_cast<uint32_t>(ref.shortlist.size());
            for (uint32_t si = 0u; si < 5u; ++si) {
                DFlashDraftDispatch dr{};
                dr.anchor_embed    = d_anchor.view();
                dr.dflash_kv_rings = kv_view;
                dr.out_draft_ids   = d_out_ids.view();
                dr.out_draft_probs = d_out_probs.view();
                dr.out_draft_k     = d_out_k.view();
                dr.out_cand_ids    = d_out_cids.view();
                dr.out_cand_probs  = d_out_cprobs.view();
                dr.slot_idx        = 0u;
                dr.anchor_pos      = steps[si].anchor_pos;
                dr.anchor_tok      = steps[si].anchor_tok;
                dr.max_k           = K_draft;
                dr.temperature     = steps[si].temperature;
                dr.rng_seed        = steps[si].seed;
                dr.ignore_eos      = true;
                CHECK_STATUS(drafter.draft_linear(stream, dr), "draft_linear graph/eager step");

                StepSnapshot& snap = (*out)[si];
                snap.ids.resize(K_draft);
                snap.probs.resize(K_draft);
                snap.cids.resize(static_cast<size_t>(K_draft) * 16u);
                snap.cprobs.resize(static_cast<size_t>(K_draft) * 16u);
                snap.logits.resize(static_cast<size_t>(K_draft) * V_sl);
                snap.sel_proj.resize(static_cast<size_t>(K_draft) * cfg.selector_rank);
                CHECK_STATUS(stream.download_sync(d_out_k.view(), &snap.k, sizeof(snap.k)), "dn snap k");
                CHECK_STATUS(stream.download_sync(d_out_ids.view(), snap.ids.data(), snap.ids.size() * 4u), "dn snap ids");
                CHECK_STATUS(stream.download_sync(d_out_probs.view(), snap.probs.data(), snap.probs.size() * 4u), "dn snap probs");
                CHECK_STATUS(stream.download_sync(d_out_cids.view().slice(0, snap.cids.size() * 4u), snap.cids.data(), snap.cids.size() * 4u), "dn snap cids");
                CHECK_STATUS(stream.download_sync(d_out_cprobs.view().slice(0, snap.cprobs.size() * 4u), snap.cprobs.data(), snap.cprobs.size() * 4u), "dn snap cprobs");
                CHECK_STATUS(stream.download_sync(drafter.base_logits_view().slice(0, snap.logits.size() * 4u), snap.logits.data(), snap.logits.size() * 4u), "dn snap logits");
                CHECK_STATUS(stream.download_sync(drafter.sel_proj_view().slice(0, snap.sel_proj.size() * 4u), snap.sel_proj.data(), snap.sel_proj.size() * 4u), "dn snap sel_proj");
            }
            return true;
        };

        std::vector<StepSnapshot> eager_snaps, graph_snaps;
        CHECK(run_seq(false, d_kv_eager.view(), &eager_snaps), "run eager sequence");
        drafter.clear_hip_graphs();
        CHECK(run_seq(true, d_kv_graph.view(), &graph_snaps), "run graph sequence");

        CHECK(drafter.hip_graph_hits() >= 3u, "HipGraph replay hits >= 3 across bucket 0 and bucket 1");
        CHECK(drafter.hip_graph_misses() == 2u, "HipGraph captured exactly 2 split-bucket graphs");
        CHECK(drafter.hip_graph_cache_size() == 2u, "HipGraph cache size == 2");

        for (uint32_t si = 0u; si < 5u; ++si) {
            CHECK(graph_snaps[si].k == eager_snaps[si].k, "HipGraph vs eager draft_k 0-bit-diff");
            CHECK(graph_snaps[si].ids == eager_snaps[si].ids, "HipGraph vs eager draft_ids 0-bit-diff");
            CHECK(std::memcmp(graph_snaps[si].probs.data(), eager_snaps[si].probs.data(),
                              eager_snaps[si].probs.size() * sizeof(float)) == 0,
                  "HipGraph vs eager draft_probs 0-bit-diff");
            CHECK(graph_snaps[si].cids == eager_snaps[si].cids, "HipGraph vs eager cand_ids 0-bit-diff");
            CHECK(std::memcmp(graph_snaps[si].cprobs.data(), eager_snaps[si].cprobs.data(),
                              eager_snaps[si].cprobs.size() * sizeof(float)) == 0,
                  "HipGraph vs eager cand_probs 0-bit-diff");
            CHECK(std::memcmp(graph_snaps[si].logits.data(), eager_snaps[si].logits.data(),
                              eager_snaps[si].logits.size() * sizeof(float)) == 0,
                  "HipGraph vs eager base_logits 0-bit-diff");
            CHECK(std::memcmp(graph_snaps[si].sel_proj.data(), eager_snaps[si].sel_proj.data(),
                              eager_snaps[si].sel_proj.size() * sizeof(float)) == 0,
                  "HipGraph vs eager sel_proj 0-bit-diff");
        }
        drafter.clear_hip_graphs();
        CHECK(drafter.hip_graph_cache_size() == 0u, "clear_hip_graphs empties cache");
    }

    // --- Part B: Parallel 4-Wave Register-Bitonic `hip_launch_dflash_top16` Exact Parity (32K + 200K) ---
    {
        Rng rng(0xD1F40099ULL);
        auto check_top16_case = [&](uint32_t M, uint32_t V, uint32_t num_chunks, bool use_shortlist) -> bool {
            std::vector<float> h_logits(static_cast<size_t>(M) * V);
            for (size_t i = 0u; i < h_logits.size(); ++i) {
                h_logits[i] = rng.uniform_f(-15.0f, 15.0f);
            }
            // Inject adversarial ties across chunk boundaries, -INF, +/-0.0f, and NaNs!
            for (uint32_t m = 0u; m < M; ++m) {
                float* row = h_logits.data() + static_cast<size_t>(m) * V;
                row[17u]            = std::numeric_limits<float>::quiet_NaN();
                row[V / 2u + 3u]    = std::numeric_limits<float>::quiet_NaN();
                row[V - 1u]         = -std::numeric_limits<float>::infinity();
                // Exact 5-way tie for top value across distant chunks -> lowest IDs MUST win in order!
                row[5u]             = 42.25f;
                row[V / 4u + 11u]   = 42.25f;
                row[V / 2u + 7u]    = 42.25f;
                row[3u * V / 4u]    = 42.25f;
                row[V - 3u]         = 42.25f;
                // Second tier tie
                row[100u]           = 31.5f;
                row[V - 100u]       = 31.5f;
            }
            std::vector<uint32_t> h_sl;
            DeviceBuffer d_sl;
            if (use_shortlist) {
                h_sl.resize(V);
                for (uint32_t i = 0u; i < V; ++i) h_sl[i] = i * 5u + 3u;
                CHECK_STATUS(dev.alloc_device(h_sl.size() * sizeof(uint32_t), &d_sl), "alloc top16 sl");
                CHECK_STATUS(stream.upload_sync(h_sl.data(), d_sl.view(), h_sl.size() * sizeof(uint32_t)), "up top16 sl");
            }

            DeviceBuffer d_log, d_s1_ids, d_s1_vals, d_cids, d_cvals;
            CHECK_STATUS(dev.alloc_device(h_logits.size() * sizeof(float), &d_log), "alloc top16 log");
            CHECK_STATUS(dev.alloc_device(static_cast<uint64_t>(M) * num_chunks * 16ULL * sizeof(int32_t), &d_s1_ids), "alloc s1 ids");
            CHECK_STATUS(dev.alloc_device(static_cast<uint64_t>(M) * num_chunks * 16ULL * sizeof(float), &d_s1_vals), "alloc s1 vals");
            CHECK_STATUS(dev.alloc_device(static_cast<uint64_t>(M) * 16ULL * sizeof(int32_t), &d_cids), "alloc cids");
            CHECK_STATUS(dev.alloc_device(static_cast<uint64_t>(M) * 16ULL * sizeof(float), &d_cvals), "alloc cvals");
            CHECK_STATUS(stream.upload_sync(h_logits.data(), d_log.view(), h_logits.size() * sizeof(float)), "up top16 log");

            k_dflash::hip_launch_dflash_top16(
                stream.native_handle(),
                d_log.view().dev_ptr,
                use_shortlist ? d_sl.view().dev_ptr : nullptr,
                d_s1_ids.view().dev_ptr, d_s1_vals.view().dev_ptr,
                d_cids.view().dev_ptr, d_cvals.view().dev_ptr,
                M, V, num_chunks, use_shortlist ? V : 0u);

            std::vector<int32_t> got_ids(static_cast<size_t>(M) * 16u);
            std::vector<float>   got_vals(static_cast<size_t>(M) * 16u);
            CHECK_STATUS(stream.download_sync(d_cids.view(), got_ids.data(), got_ids.size() * sizeof(int32_t)), "dn top16 ids");
            CHECK_STATUS(stream.download_sync(d_cvals.view(), got_vals.data(), got_vals.size() * sizeof(float)), "dn top16 vals");

            for (uint32_t m = 0u; m < M; ++m) {
                const float* row = h_logits.data() + static_cast<size_t>(m) * V;
                std::vector<uint32_t> idx(V);
                std::iota(idx.begin(), idx.end(), 0u);
                auto cmp = [row](uint32_t a, uint32_t b) {
                    const float va = row[a];
                    const float vb = row[b];
                    const bool na  = std::isnan(va);
                    const bool nb  = std::isnan(vb);
                    if (na != nb) return !na;
                    if (!na && va != vb) return va > vb;
                    return a < b;
                };
                std::partial_sort(idx.begin(), idx.begin() + 16, idx.end(), cmp);
                for (uint32_t k = 0u; k < 16u; ++k) {
                    const int32_t exp_id  = use_shortlist ? static_cast<int32_t>(h_sl[idx[k]]) : static_cast<int32_t>(idx[k]);
                    const float   exp_val = row[idx[k]];
                    CHECK(got_ids[static_cast<size_t>(m) * 16u + k] == exp_id,
                          "parallel top16 ID bit-exact match vs CPU reference");
                    uint32_t gb = 0u, eb = 0u;
                    std::memcpy(&gb, &got_vals[static_cast<size_t>(m) * 16u + k], 4u);
                    std::memcpy(&eb, &exp_val, 4u);
                    CHECK(gb == eb, "parallel top16 float value 0-bit-diff vs CPU reference");
                }
            }
            return true;
        };

        CHECK(check_top16_case(/*M=*/7u, /*V=*/32768u, /*num_chunks=*/64u, /*use_shortlist=*/true),
              "parallel top16 32K shortlist exact parity");
        CHECK(check_top16_case(/*M=*/3u, /*V=*/kVocabSizeReal, /*num_chunks=*/64u, /*use_shortlist=*/false),
              "parallel top16 200K full-vocab exact parity");
    }

    ++g_stats.passed;
    std::printf("[PASS] test_hip_graph_parity_and_parallel_top16\n");
    return true;
}

// ============================================================================
// Test 6: Phase 5 — Coalesced WMMA `ingest` (M=128), True Single-Pass Batched
//         `ingest_batch` + `draft_batch` (B=4, T=0 & mixed T>0 Mode B), and
//         `draft_tree` HipGraph Capture/Replay 0-Bit-Diff vs Eager!
// ============================================================================
bool test_phase5_wmma_ingest_batched_draft_and_tree_graph(HipDevice& dev) {
    std::printf("[TEST] test_phase5_wmma_ingest_batched_draft_and_tree_graph...\n");
    TempDirGuard tmp(std::filesystem::temp_directory_path() /
                     ("magneto_test_dflash_p5_" + std::to_string(static_cast<long>(::getpid()))));

    RefModel ref{};
    CHECK(build_synthetic_checkpoint(tmp.dir, /*nvfp4_weights=*/true, /*write_shortlist=*/true, 0xD1F50001ULL, &ref),
          "build synthetic NVFP4 checkpoint for Phase 5 test");

    DFlash2Drafter drafter;
    CHECK_STATUS(drafter.load_and_init(tmp.dir.string(), dev, /*max_seqs=*/4u), "load_and_init Phase 5 test");

    const DFlashConfig& cfg = drafter.config();
    const uint32_t H        = cfg.hidden_size;
    const uint32_t kv_dim   = cfg.num_kv_heads * cfg.head_dim;
    const uint32_t V_real   = cfg.vocab_size_real;
    const uint32_t ring_cap = 256u;
    HipStream&     stream   = dev.compute_stream();
    Rng            rng(0xD1F50002ULL);

    // FP8_PerRow target LM head
    std::vector<uint8_t> h_head_fp8(static_cast<size_t>(V_real) * H);
    std::vector<float>   h_head_sc(V_real);
    for (uint32_t v = 0u; v < V_real; ++v) {
        h_head_sc[v] = rng.uniform_f(0.05f, 0.25f);
        for (uint32_t c = 0u; c < H; ++c) {
            h_head_fp8[static_cast<size_t>(v) * H + c] = encode_fp8_e4m3(rng.uniform_f(-2.0f, 2.0f));
        }
    }
    DeviceBuffer d_head_w, d_head_sc, d_mask;
    CHECK_STATUS(dev.alloc_device(h_head_fp8.size(), &d_head_w), "alloc p5 head_w");
    CHECK_STATUS(dev.alloc_device(h_head_sc.size() * sizeof(float), &d_head_sc), "alloc p5 head_sc");
    CHECK_STATUS(dev.alloc_device(H * 2u, &d_mask), "alloc p5 mask");
    CHECK_STATUS(stream.upload_sync(h_head_fp8.data(), d_head_w.view(), h_head_fp8.size()), "up p5 head_w");
    CHECK_STATUS(stream.upload_sync(h_head_sc.data(), d_head_sc.view(), h_head_sc.size() * sizeof(float)), "up p5 head_sc");
    std::vector<uint16_t> h_mask(H);
    for (auto& x : h_mask) x = f32_to_bf16(rng.uniform_f(-0.4f, 0.4f));
    CHECK_STATUS(stream.upload_sync(h_mask.data(), d_mask.view(), H * 2u), "up p5 mask");

    QuantWeightView w_head{};
    w_head.data       = d_head_w.view();
    w_head.scales     = d_head_sc.view();
    w_head.quant_kind = QuantKind::FP8_PerRow;
    w_head.rows       = V_real;
    w_head.cols       = H;
    drafter.bind_target_head(w_head);
    drafter.set_mask_embed(d_mask.view());
    drafter.set_stopping_thresholds(0.0f, 0.0f, 7u);

    const uint64_t kv_bytes = static_cast<uint64_t>(cfg.num_layers) * 2ULL * ring_cap * kv_dim * 2ULL;

    // --- 6a. Fast Coalesced BF16 WMMA `ingest` (`M = 128` tokens) determinism & finiteness ---
    {
        const uint32_t M_ing = 128u;
        DeviceBuffer d_taps[4], d_kv1, d_kv2;
        for (int i = 0; i < 4; ++i) {
            std::vector<uint16_t> t(static_cast<size_t>(M_ing) * H);
            for (auto& x : t) x = f32_to_bf16(rng.uniform_f(-0.4f, 0.4f));
            CHECK_STATUS(dev.alloc_device(t.size() * 2u, &d_taps[i]), "alloc p5 ing tap");
            CHECK_STATUS(stream.upload_sync(t.data(), d_taps[i].view(), t.size() * 2u), "up p5 ing tap");
        }
        CHECK_STATUS(dev.alloc_device(kv_bytes, &d_kv1), "alloc p5 kv1");
        CHECK_STATUS(dev.alloc_device(kv_bytes, &d_kv2), "alloc p5 kv2");
        CHECK_STATUS(stream.memset_async(d_kv1.view(), 0u, kv_bytes), "zero p5 kv1");
        CHECK_STATUS(stream.memset_async(d_kv2.view(), 0u, kv_bytes), "zero p5 kv2");

        DFlashIngestDispatch ing{};
        for (int i = 0; i < 4; ++i) ing.tap_bufs[i] = d_taps[i].view();
        ing.slot_idx   = 0u;
        ing.pos0       = 0u;
        ing.num_commit = M_ing;

        ing.dflash_kv_rings = d_kv1.view();
        CHECK_STATUS(drafter.ingest(stream, ing), "WMMA ingest M=128 run 1");
        ing.dflash_kv_rings = d_kv2.view();
        CHECK_STATUS(drafter.ingest(stream, ing), "WMMA ingest M=128 run 2");

        std::vector<uint16_t> kv1(kv_bytes / 2u), kv2(kv_bytes / 2u);
        CHECK_STATUS(stream.download_sync(d_kv1.view(), kv1.data(), kv_bytes), "dn p5 kv1");
        CHECK_STATUS(stream.download_sync(d_kv2.view(), kv2.data(), kv_bytes), "dn p5 kv2");
        CHECK(kv1 == kv2, "WMMA ingest M=128 deterministic 0-bit-diff");
        uint32_t nonzero = 0u;
        for (uint16_t v : kv1) {
            const float f = bf16_to_f32(v);
            CHECK(std::isfinite(f), "WMMA ingest M=128 KV ring finite");
            if (f != 0.0f) ++nonzero;
        }
        CHECK(nonzero > 0u, "WMMA ingest M=128 produced non-zero KV entries");
    }

        // --- 6b. True Single-Pass Batched `ingest_batch` + `draft_batch` (B=4, heterogeneous pos/T) ---
    {
        constexpr uint32_t B = 4u;
        const uint32_t n_commit[B] = {12u, 20u, 8u, 16u};
        const uint32_t total_rows  = n_commit[0] + n_commit[1] + n_commit[2] + n_commit[3];
        const uint32_t K_dr        = 5u;
        const float    temps[B]    = {0.0f, 0.7f, 0.0f, 1.1f};
        const uint64_t seeds[B]    = {0ULL, 0x1111222233334444ULL, 0ULL, 0x5555666677778888ULL};

        DeviceBuffer d_kv_seq[B], d_kv_bat[B];
        DeviceBuffer d_taps_packed[4];
        DeviceBuffer d_anc_stacked;
        DeviceBuffer d_ids_seq[B], d_prb_seq[B], d_k_seq[B], d_cid_seq[B], d_cp_seq[B];
        DeviceBuffer d_ids_bat, d_prb_bat, d_k_bat, d_cid_bat, d_cp_bat;

        for (int t = 0; t < 4; ++t) {
            std::vector<uint16_t> tb(static_cast<size_t>(total_rows) * H);
            for (auto& x : tb) x = f32_to_bf16(rng.uniform_f(-0.4f, 0.4f));
            CHECK_STATUS(dev.alloc_device(tb.size() * 2u, &d_taps_packed[t]), "alloc p5 packed tap");
            CHECK_STATUS(stream.upload_sync(tb.data(), d_taps_packed[t].view(), tb.size() * 2u), "up p5 packed tap");
        }
        {
            std::vector<uint16_t> ha(static_cast<size_t>(B) * H);
            for (auto& x : ha) x = f32_to_bf16(rng.uniform_f(-0.5f, 0.5f));
            CHECK_STATUS(dev.alloc_device(ha.size() * 2u, &d_anc_stacked), "alloc p5 stacked anc");
            CHECK_STATUS(stream.upload_sync(ha.data(), d_anc_stacked.view(), ha.size() * 2u), "up p5 stacked anc");
        }
        CHECK_STATUS(dev.alloc_device(static_cast<uint64_t>(B) * K_dr * 4u, &d_ids_bat), "alloc bat ids");
        CHECK_STATUS(dev.alloc_device(static_cast<uint64_t>(B) * K_dr * 4u, &d_prb_bat), "alloc bat prb");
        CHECK_STATUS(dev.alloc_device(static_cast<uint64_t>(B) * 4u, &d_k_bat), "alloc bat k");
        CHECK_STATUS(dev.alloc_device(static_cast<uint64_t>(B) * K_dr * 16u * 4u, &d_cid_bat), "alloc bat cid");
        CHECK_STATUS(dev.alloc_device(static_cast<uint64_t>(B) * K_dr * 16u * 4u, &d_cp_bat), "alloc bat cp");

        uint32_t row_offs[B]{};
        uint32_t cur_off = 0u;
        for (uint32_t b = 0u; b < B; ++b) {
            row_offs[b] = cur_off;
            cur_off    += n_commit[b];
            drafter.reset_slot(b, 0u);
            CHECK_STATUS(dev.alloc_device(kv_bytes, &d_kv_seq[b]), "alloc p5 kv_seq");
            CHECK_STATUS(dev.alloc_device(kv_bytes, &d_kv_bat[b]), "alloc p5 kv_bat");
            CHECK_STATUS(stream.memset_async(d_kv_seq[b].view(), 0u, kv_bytes), "zero p5 kv_seq");
            CHECK_STATUS(stream.memset_async(d_kv_bat[b].view(), 0u, kv_bytes), "zero p5 kv_bat");

            CHECK_STATUS(dev.alloc_device(K_dr * 4u, &d_ids_seq[b]), "alloc seq ids");
            CHECK_STATUS(dev.alloc_device(K_dr * 4u, &d_prb_seq[b]), "alloc seq prb");
            CHECK_STATUS(dev.alloc_device(4u, &d_k_seq[b]), "alloc seq k");
            CHECK_STATUS(dev.alloc_device(K_dr * 16u * 4u, &d_cid_seq[b]), "alloc seq cid");
            CHECK_STATUS(dev.alloc_device(K_dr * 16u * 4u, &d_cp_seq[b]), "alloc seq cp");
        }

        // 1. Sequential reference across B=4 slots
        drafter.set_use_hip_graphs(false);
        for (uint32_t b = 0u; b < B; ++b) {
            DFlashIngestDispatch ing{};
            for (int t = 0; t < 4; ++t) {
                ing.tap_bufs[t] = d_taps_packed[t].view().slice(
                    static_cast<uint64_t>(row_offs[b]) * H * 2ULL,
                    static_cast<uint64_t>(n_commit[b]) * H * 2ULL);
            }
            ing.dflash_kv_rings = d_kv_seq[b].view();
            ing.slot_idx        = b;
            ing.pos0            = 0u;
            ing.num_commit      = n_commit[b];
            CHECK_STATUS(drafter.ingest(stream, ing), "seq ingest slot");

            DFlashDraftDispatch dr{};
            dr.anchor_embed    = d_anc_stacked.view().slice(static_cast<uint64_t>(b) * H * 2ULL, H * 2ULL);
            dr.dflash_kv_rings = d_kv_seq[b].view();
            dr.out_draft_ids   = d_ids_seq[b].view();
            dr.out_draft_probs = d_prb_seq[b].view();
            dr.out_draft_k     = d_k_seq[b].view();
            dr.out_cand_ids    = d_cid_seq[b].view();
            dr.out_cand_probs  = d_cp_seq[b].view();
            dr.slot_idx        = b;
            dr.anchor_pos      = n_commit[b];
            dr.anchor_tok      = static_cast<int32_t>(ref.shortlist[b + 1u]);
            dr.max_k           = K_dr;
            dr.temperature     = temps[b];
            dr.rng_seed        = seeds[b];
            dr.ignore_eos      = true;
            CHECK_STATUS(drafter.draft_linear(stream, dr), "seq draft slot");
        }

        // 2. True single-pass batched `ingest_batch` + `draft_batch`!
        DFlashIngestBatchDispatch ing_b{};
        for (int t = 0; t < 4; ++t) ing_b.tap_bufs[t] = d_taps_packed[t].view();
        ing_b.batch_size = B;
        ing_b.total_rows = total_rows;

        DFlashDraftBatchDispatch dr_b{};
        dr_b.anchor_embeds   = d_anc_stacked.view();
        dr_b.mask_embed      = d_mask.view();
        dr_b.draft_unembed   = w_head;
        dr_b.out_draft_ids   = d_ids_bat.view();
        dr_b.out_draft_probs = d_prb_bat.view();
        dr_b.out_draft_k     = d_k_bat.view();
        dr_b.out_cand_ids    = d_cid_bat.view();
        dr_b.out_cand_probs  = d_cp_bat.view();
        dr_b.batch_size      = B;
        dr_b.max_k           = K_dr;

        for (uint32_t b = 0u; b < B; ++b) {
            drafter.reset_slot(b, 0u);
            ing_b.slots[b].dflash_kv_rings = d_kv_bat[b].view();
            ing_b.slots[b].slot_idx        = b;
            ing_b.slots[b].pos0            = 0u;
            ing_b.slots[b].row_offset      = row_offs[b];
            ing_b.slots[b].num_commit      = n_commit[b];

            dr_b.slots[b].dflash_kv_rings = d_kv_bat[b].view();
            dr_b.slots[b].slot_idx        = b;
            dr_b.slots[b].anchor_pos      = n_commit[b];
            dr_b.slots[b].anchor_tok      = static_cast<int32_t>(ref.shortlist[b + 1u]);
            dr_b.slots[b].temperature     = temps[b];
            dr_b.slots[b].rng_seed        = seeds[b];
            dr_b.slots[b].ignore_eos      = true;
        }

        CHECK_STATUS(drafter.ingest_batch(stream, ing_b), "batched ingest_batch B=4");

        for (uint32_t b = 0u; b < B; ++b) {
            CHECK(drafter.cursor(b).committed_len == n_commit[b], "ingest_batch cursor advanced");
        }

        CHECK_STATUS(drafter.draft_batch(stream, dr_b), "batched draft_batch B=4");

        std::vector<uint32_t> kb_all(B);
        std::vector<int32_t>  id_b_all(static_cast<size_t>(B) * K_dr);
        std::vector<float>    pr_b_all(static_cast<size_t>(B) * K_dr);
        CHECK_STATUS(stream.download_sync(d_k_bat.view(), kb_all.data(), B * 4u), "dn kb_all");
        CHECK_STATUS(stream.download_sync(d_ids_bat.view(), id_b_all.data(), id_b_all.size() * 4u), "dn id_b_all");
        CHECK_STATUS(stream.download_sync(d_prb_bat.view(), pr_b_all.data(), pr_b_all.size() * 4u), "dn pr_b_all");

        // Compare KV rings & drafted outputs per slot!
        for (uint32_t b = 0u; b < B; ++b) {
            std::vector<uint16_t> kvs(kv_bytes / 2u), kvb(kv_bytes / 2u);
            CHECK_STATUS(stream.download_sync(d_kv_seq[b].view(), kvs.data(), kv_bytes), "dn seq kv");
            CHECK_STATUS(stream.download_sync(d_kv_bat[b].view(), kvb.data(), kv_bytes), "dn bat kv");
            double max_kv_diff = 0.0;
            for (size_t i = 0u; i < kvs.size(); ++i) {
                const float fb = bf16_to_f32(kvb[i]);
                CHECK(std::isfinite(fb), "batched KV ring finite");
                max_kv_diff = std::max(max_kv_diff, std::fabs(static_cast<double>(fb) - static_cast<double>(bf16_to_f32(kvs[i]))));
            }
            CHECK(max_kv_diff <= 2e-2, "ingest_batch KV ring matches sequential ingest!");

            uint32_t ks = 0u;
            std::vector<int32_t> id_s(K_dr);
            std::vector<float>   pr_s(K_dr);
            CHECK_STATUS(stream.download_sync(d_k_seq[b].view(), &ks, 4u), "dn ks");
            CHECK_STATUS(stream.download_sync(d_ids_seq[b].view(), id_s.data(), K_dr * 4u), "dn ids_s");
            CHECK_STATUS(stream.download_sync(d_prb_seq[b].view(), pr_s.data(), K_dr * 4u), "dn prb_s");

            CHECK(kb_all[b] == ks && kb_all[b] == K_dr, "draft_batch draft_k matches sequential");
            for (uint32_t k = 0u; k < K_dr; ++k) {
                const int32_t id_b = id_b_all[static_cast<size_t>(b) * K_dr + k];
                const float   pr_b = pr_b_all[static_cast<size_t>(b) * K_dr + k];
                CHECK(id_b >= 0 && static_cast<uint32_t>(id_b) < V_real, "draft_batch valid token ID");
                CHECK(std::isfinite(pr_b) && pr_b > 0.0f && pr_b <= 1.0001f, "draft_batch valid prob");
                if (temps[b] == 0.0f) {
                    CHECK(id_b == id_s[k], "draft_batch T=0 greedy IDs match sequential draft_linear!");
                }
            }
        }
    }

    // --- 6c. `draft_tree` HipGraph Capture & Replay 0-Bit-Diff vs Eager! ---
    {
        DeviceBuffer d_kv, d_taps[4], d_anc, d_ids, d_prb, d_k;
        CHECK_STATUS(dev.alloc_device(kv_bytes, &d_kv), "alloc tree kv");
        CHECK_STATUS(stream.memset_async(d_kv.view(), 0u, kv_bytes), "zero tree kv");
        const uint32_t N_ctx = 20u;
        for (int t = 0; t < 4; ++t) {
            std::vector<uint16_t> tb(static_cast<size_t>(N_ctx) * H);
            for (auto& x : tb) x = f32_to_bf16(rng.uniform_f(-0.4f, 0.4f));
            CHECK_STATUS(dev.alloc_device(tb.size() * 2u, &d_taps[t]), "alloc tree tap");
            CHECK_STATUS(stream.upload_sync(tb.data(), d_taps[t].view(), tb.size() * 2u), "up tree tap");
        }
        std::vector<uint16_t> ha(H);
        for (auto& x : ha) x = f32_to_bf16(rng.uniform_f(-0.5f, 0.5f));
        CHECK_STATUS(dev.alloc_device(H * 2u, &d_anc), "alloc tree anc");
        CHECK_STATUS(stream.upload_sync(ha.data(), d_anc.view(), H * 2u), "up tree anc");
        CHECK_STATUS(dev.alloc_device(7u * 4u, &d_ids), "alloc tree ids");
        CHECK_STATUS(dev.alloc_device(7u * 4u, &d_prb), "alloc tree prb");
        CHECK_STATUS(dev.alloc_device(4u, &d_k), "alloc tree k");

        drafter.reset_slot(0u, 0u);
        DFlashIngestDispatch ing{};
        for (int t = 0; t < 4; ++t) ing.tap_bufs[t] = d_taps[t].view();
        ing.dflash_kv_rings = d_kv.view();
        ing.slot_idx        = 0u;
        ing.pos0            = 0u;
        ing.num_commit      = N_ctx;
        CHECK_STATUS(drafter.ingest(stream, ing), "tree ingest");

        DFlashTreeConfig tcfg{};
        tcfg.max_tree_rows = 8u;
        const uint32_t apos_list[3] = {12u, 16u, 20u};

        auto run_tree_steps = [&](bool use_graphs, std::vector<DFlashTreePlan>* plans, std::vector<uint32_t>* tks) -> bool {
            drafter.set_use_hip_graphs(use_graphs);
            plans->resize(3u);
            tks->resize(3u);
            for (uint32_t i = 0u; i < 3u; ++i) {
                DFlashDraftDispatch dr{};
                dr.anchor_embed    = d_anc.view();
                dr.dflash_kv_rings = d_kv.view();
                dr.out_draft_ids   = d_ids.view();
                dr.out_draft_probs = d_prb.view();
                dr.out_draft_k     = d_k.view();
                dr.slot_idx        = 0u;
                dr.anchor_pos      = apos_list[i];
                dr.anchor_tok      = static_cast<int32_t>(ref.shortlist[i + 1u]);
                dr.max_k           = 7u;
                dr.ignore_eos      = true;
                CHECK_STATUS(drafter.draft_tree(stream, dr, tcfg), "draft_tree step");
                CHECK_STATUS(stream.download_sync(d_k.view(), &(*tks)[i], sizeof(uint32_t)), "dn tree k");
                CHECK_STATUS(drafter.download_tree_plan(stream, apos_list[i], (*tks)[i], &(*plans)[i]), "dn tree plan");
            }
            return true;
        };

        std::vector<DFlashTreePlan> eager_plans, graph_plans;
        std::vector<uint32_t>       eager_tks, graph_tks;
        CHECK(run_tree_steps(false, &eager_plans, &eager_tks), "run eager draft_tree");
        drafter.clear_hip_graphs();
        CHECK(run_tree_steps(true, &graph_plans, &graph_tks), "run graph draft_tree");

        CHECK(drafter.hip_graph_misses() == 1u && drafter.hip_graph_hits() >= 2u,
              "draft_tree HipGraph captured 1 graph and replayed >= 2 hits!");
        for (uint32_t i = 0u; i < 3u; ++i) {
            CHECK(graph_tks[i] == eager_tks[i], "draft_tree HipGraph vs eager trunk_k 0-bit-diff");
            CHECK(graph_plans[i].R == eager_plans[i].R && graph_plans[i].is_tree == eager_plans[i].is_tree,
                  "draft_tree HipGraph vs eager tree R 0-bit-diff");
            for (uint32_t r = 0u; r < graph_plans[i].R; ++r) {
                CHECK(graph_plans[i].token_ids[r] == eager_plans[i].token_ids[r] &&
                      graph_plans[i].parent[r] == eager_plans[i].parent[r] &&
                      graph_plans[i].ancestor_mask[r] == eager_plans[i].ancestor_mask[r] &&
                      graph_plans[i].pos_lane[r] == eager_plans[i].pos_lane[r],
                      "draft_tree HipGraph vs eager tree topology 0-bit-diff!");
            }
        }
        drafter.clear_hip_graphs();
    }

    ++g_stats.passed;
    std::printf("[PASS] test_phase5_wmma_ingest_batched_draft_and_tree_graph\n");
    return true;
}

} // namespace

} // namespace magneto::test

int main() {
    std::unique_ptr<magneto::HipDevice> dev;
    const magneto::Status st = magneto::HipDevice::create(0, magneto::kDefaultPinnedCapBytes, &dev);
    if (!st.ok() || !dev) {
        std::fprintf(stderr, "[FAIL] HipDevice::create(0) failed: %s\n", st.message.c_str());
        return 1;
    }

    std::printf("Running QAT DFlash2 GPU tests on %s (%s, %u CUs, wave%u)\n",
                dev->caps().name.c_str(),
                dev->caps().gcn_arch_name.c_str(),
                dev->caps().multi_processor_count,
                dev->caps().warp_size);

    bool ok = true;
    ok &= magneto::test::test_synthetic_nvfp4_exact_fp64_parity(*dev);
    ok &= magneto::test::test_bf16_and_multi_head_kinds(*dev);
    ok &= magneto::test::test_commit_open_zero_rollback_cursor(*dev);
    ok &= magneto::test::test_real_dflash2_nvfp4_qat_checkpoint(*dev);
    ok &= magneto::test::test_hip_graph_parity_and_parallel_top16(*dev);
    ok &= magneto::test::test_phase5_wmma_ingest_batched_draft_and_tree_graph(*dev);

    std::printf("\n=== test_dflash_drafter summary: %d passed, %d failed ===\n",
                magneto::test::g_stats.passed, magneto::test::g_stats.failed);
    return (ok && magneto::test::g_stats.failed == 0) ? 0 : 1;
}
