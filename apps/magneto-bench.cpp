// apps/magneto-bench.cpp — `magneto-bench` CLI for AMD Radeon AI PRO R9700 (gfx1201, ROCm/HIP)
//
// Subcommands (positional `magneto-bench <cmd> ...` or `--mode <cmd>`):
//   - `info`          Pure-CPU `.dynamo` v1 header, flag, dim & 128 B alignment inspector
//   - `tiny-check`    Gate G1 exact 16-visit `inkling2-tiny` FP32/BF16/chunked/decode verifier
//   - `golden-dump`   Teacher-forced `prompt_logprobs` JSON dump matching `tools/verify_golden.py`
//   - `decode-bench`  Decode throughput sweep (`128,1024,4096,16384` x `--batch 1,4,16`, `--hip-graphs` toggle)
//   - `prefill-bench` Prefill throughput & TTFT sweep (`1024,4096,16384`)
//   - `parity-check`  100% bitwise `T=0` `spec=off == spec=dflash` token-ID parity verifier across contexts
//   - `speed`         Combined speed sweep (and `--abba` paired A/B mode)
//   - `g0`            Quick live GPU smoke check

#include "../core/runtime/scheduler.hpp"
#include "magneto/engine.hpp"
#include "magneto/fitq.hpp"
#include "magneto/format.hpp"
#include "magneto/model.hpp"
#include "magneto/tokenizer.hpp"
#include "magneto/types.hpp"
#include "inkling2/constants.hpp"
#include "inkling2/register_model.hpp"
#include "magneto/safetensors.hpp"
#include "muse_glimmer/register_model.hpp"
#include "nemochonk/config.hpp"
#include "nemochonk/constants.hpp"
#include "nemochonk/nemochonk_tokenizer.hpp"
#include "nemochonk/register_model.hpp"
#include "qwen4/qwen4_tokenizer.hpp"
#include "qwen4/register_model.hpp"
#include "../models/inkling2/src/inkling_graph.hpp"
#include "magneto_cli_parse.hpp"

// `qwen4-check` drives `Qwen4Graph` directly. Its headers include `p2p_allreduce.hpp` / `qwen4_kernels.hpp`, which
// live in `core/kernels` / `models/qwen4/kernels` and are only on the include path of the model library and its tests.
// Until the build adds them to `magneto-bench` (see `run_qwen4_check_unavailable`) the check compiles to a stub.
#if __has_include("p2p_allreduce.hpp") && __has_include("qwen4_kernels.hpp")
#include "../models/qwen4/src/qwen4_graph.hpp"
// Pure host helpers only (`--prompt-style` parsing + the fixed lru / rpw prompt texts, shared with the CPU tests).
#include "../models/qwen4/src/qwen4_dflash.hpp"
#define MAGNETO_BENCH_HAS_QWEN4_GRAPH 1
#endif

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <future>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <mutex>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;

std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (unsigned char c : s) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", c);
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(c));
                }
        }
    }
    return out;
}

const char* weight_tier_str(uint8_t t) noexcept {
    switch (static_cast<magneto::WeightTier>(t)) {
        case magneto::WeightTier::Native:  return "native";
        case magneto::WeightTier::P12:     return "p12";
        case magneto::WeightTier::FP8Attn: return "fp8_attn";
        case magneto::WeightTier::Turbo:   return "turbo";
        case magneto::WeightTier::EXL3:    return "exl3";
        case magneto::WeightTier::FITQ:    return "fitq";
    }
    return "unknown";
}

const char* draft_tier_str(uint8_t t) noexcept {
    switch (static_cast<magneto::DraftWeightTier>(t)) {
        case magneto::DraftWeightTier::BF16:          return "bf16";
        case magneto::DraftWeightTier::FP8:           return "fp8";
        case magneto::DraftWeightTier::NVFP4_Sidecar: return "nvfp4_sidecar";
    }
    return "unknown";
}

magneto::KVDtype parse_kv_dtype(const std::string& s) {
    if (s == "bf16") return magneto::KVDtype::BF16;
    if (s == "q8" || s == "q8_b32") return magneto::KVDtype::Q8_B32;
    if (s == "wht_q8" || s == "wht-q8" || s == "wht_kq8b16_vq8b32") {
        return magneto::KVDtype::WHT_KQ8B16_VQ8B32;
    }
    if (s == "wht_q4" || s == "wht-q4" || s == "wht_q8_q4" || s == "wht-q8-q4" ||
        s == "wht128" || s == "wht-128" || s == "wht_kq8b16_vq4b32") {
        return magneto::KVDtype::WHT_KQ8B16_VQ4B32;
    }
    throw std::invalid_argument("Unknown --kv-dtype: " + s);
}

magneto::SpecMode parse_spec_mode(const std::string& s) {
    if (s == "off" || s == "none") return magneto::SpecMode::Off;
    if (s == "suffix" || s == "suffix-only") return magneto::SpecMode::SuffixOnly;
    if (s == "dspark") return magneto::SpecMode::DSpark;
    if (s == "cascade") return magneto::SpecMode::Cascade;
    if (s == "dflash" || s == "dflash2" || s == "dflash-chain") return magneto::SpecMode::DFlash2;
    if (s == "dflash-tree" || s == "dflash2-tree" || s == "tree") return magneto::SpecMode::DFlash2Tree;
    if (s == "mtp") return magneto::SpecMode::Mtp;
    throw std::invalid_argument("Unknown --spec: " + s);
}

magneto::DraftWeightTier parse_draft_tier(const std::string& s) {
    if (s == "bf16") return magneto::DraftWeightTier::BF16;
    if (s == "fp8") return magneto::DraftWeightTier::FP8;
    if (s == "nvfp4_sidecar") return magneto::DraftWeightTier::NVFP4_Sidecar;
    throw std::invalid_argument("Unknown --draft-tier: " + s);
}

bool parse_bool_arg(const std::string& v) {
    return v == "1" || v == "true" || v == "on" || v == "yes";
}

bool looks_like_bool(const std::string& v) {
    return v == "0" || v == "1" || v == "true" || v == "false" ||
           v == "on" || v == "off" || v == "yes" || v == "no";
}

// Strict CLI value parsing (`magneto_cli_parse.hpp`). Each helper throws `std::invalid_argument` naming the flag, the
// expected form and the rejected value; `main` prints it to stderr and exits with status 2.
[[noreturn]] void throw_bad_value(const std::string& flag, const std::string& expected, const std::string& value) {
    throw std::invalid_argument("invalid " + flag + " (expected " + expected + "): '" + value + "'");
}

uint32_t cli_u32(const std::string& flag, const std::string& value,
                 uint32_t lo = 0u, uint32_t hi = std::numeric_limits<uint32_t>::max()) {
    uint32_t v = 0u;
    if (!magneto::cli::parse_u32(value, &v) || v < lo || v > hi) {
        throw_bad_value(flag, "an integer in " + std::to_string(lo) + ".." + std::to_string(hi), value);
    }
    return v;
}

uint64_t cli_u64(const std::string& flag, const std::string& value) {
    uint64_t v = 0u;
    if (!magneto::cli::parse_u64(value, &v)) throw_bad_value(flag, "an unsigned 64-bit integer", value);
    return v;
}

int32_t cli_device_id(const std::string& flag, const std::string& value) {
    int32_t v = -1;
    if (!magneto::cli::parse_i32(value, &v) || v < 0) throw_bad_value(flag, "a device index >= 0", value);
    return v;
}

float cli_f32(const std::string& flag, const std::string& value) {
    float v = 0.0f;
    if (!magneto::cli::parse_f32(value, &v)) throw_bad_value(flag, "a finite number", value);
    return v;
}

bool cli_bool(const std::string& flag, const std::string& value) {
    if (!looks_like_bool(value)) throw_bad_value(flag, "0|1|true|false|on|off|yes|no", value);
    return parse_bool_arg(value);
}

std::vector<uint32_t> cli_u32_list(const std::string& flag, const std::string& value) {
    std::vector<uint32_t> v;
    std::string           err;
    if (!magneto::cli::parse_u32_list(value, &v, &err)) {
        throw_bad_value(flag, "comma-separated unsigned integers without spaces; " + err, value);
    }
    return v;
}

// True when `model_path` probes as a qwen4 checkpoint (a failed probe is never fatal here).
bool probe_is_qwen4(const std::string& model_path) {
    if (model_path.empty()) return false;
    magneto::ModelProbe probe{};
    return magneto::probe_model(model_path, &probe).ok() && probe.arch == magneto::ModelArch::Qwen4;
}

// True when `model_path` probes as a nemochonk checkpoint (Mistral `params.json` + `tekken.json`).
bool probe_is_nemochonk(const std::string& model_path) {
    if (model_path.empty()) return false;
    magneto::ModelProbe probe{};
    return magneto::probe_model(model_path, &probe).ok() && probe.arch == magneto::ModelArch::NemoChonk;
}

bool probe_is_muse_glimmer(const std::string& model_path) {
    if (model_path.empty()) return false;
    magneto::ModelProbe probe{};
    return magneto::probe_model(model_path, &probe).ok() && probe.arch == magneto::ModelArch::MuseGlimmer;
}

// Arch-specific prompt framing. Nothing arch-specific is hardcoded in `PromptBuilder` itself: inkling2's / nemochonk's
// synthetic ids are only ever installed by `inkling2_specials()` / `nemochonk_specials()`, the tokenizer-backed
// framing comes from the loaded tokenizer.
struct PromptSpecials {
    std::vector<int32_t> synthetic_prefix;  // leading ids of a synthetic prompt (may be empty)
    int32_t              first_id = -1;     // sole token of a 1-token prompt (-1: none -> synthetic filler)
    std::vector<int32_t> suffix;            // trailing ids closing the user turn
    uint32_t             synthetic_base  = 100u;    // synthetic ids are drawn from [synthetic_base, synthetic_vocab)
    uint32_t             synthetic_vocab = 50100u;
};

PromptSpecials inkling2_specials() {
    PromptSpecials sp;
    sp.synthetic_prefix = {magneto::inkling2::kTokMsgUser, magneto::inkling2::kTokContentText};
    sp.first_id         = magneto::inkling2::kTokMsgUser;
    sp.suffix           = {magneto::inkling2::kTokEndMessage};
    return sp;
}

// Mistral instruct framing `<s>[INST] ... [/INST]`; synthetic filler stays above the tekken control-id range.
PromptSpecials nemochonk_specials() {
    PromptSpecials sp;
    sp.synthetic_prefix = {magneto::nemochonk::kTokBos, magneto::nemochonk::kTokInst};
    sp.first_id         = magneto::nemochonk::kTokBos;
    sp.suffix           = {magneto::nemochonk::kTokInstEnd};
    sp.synthetic_base   = magneto::nemochonk::kNumSpecialTokens;
    sp.synthetic_vocab  = magneto::nemochonk::kNumSpecialTokens + 50000u;
    return sp;
}

std::vector<int32_t> make_synthetic_prompt(uint32_t n_tokens, uint64_t seed, const PromptSpecials& sp) {
    std::vector<int32_t> ids;
    ids.reserve(n_tokens);
    for (const int32_t t : sp.synthetic_prefix) {
        if (ids.size() < n_tokens) ids.push_back(t);
    }
    const uint64_t span_ids = sp.synthetic_vocab > sp.synthetic_base ? (sp.synthetic_vocab - sp.synthetic_base) : 1u;
    uint64_t x = seed * 6364136223846793005ULL + 1442695040888963407ULL;
    for (size_t i = ids.size(); i < n_tokens; ++i) {
        x = x * 6364136223846793005ULL + 1442695040888963407ULL;
        const int32_t tok = static_cast<int32_t>(sp.synthetic_base + ((x >> 32) % span_ids));
        ids.push_back(tok);
    }
    return ids;
}

// `--prompt-style` values. `lru` / `rpw` are FIXED single-turn prompts; their exact text and the parser live in
// `qwen4_dflash.hpp` (pure host helpers) so the CPU unit tests cover what the bench really sends. Without the qwen4
// headers on the include path only the generated styles exist.
bool bench_prompt_style_valid(const std::string& s) {
#ifdef MAGNETO_BENCH_HAS_QWEN4_GRAPH
    return magneto::qwen4::qwen4_bench_parse_prompt_style(s) != magneto::qwen4::Qwen4BenchPromptStyle::Invalid;
#else
    return s == "realistic" || s == "synthetic" || s == "code" || s == "edit";
#endif
}

// User-turn text of a fixed-prompt style (`lru` / `rpw`); empty for the generated styles.
std::string bench_fixed_prompt_text(const std::string& s) {
#ifdef MAGNETO_BENCH_HAS_QWEN4_GRAPH
    return std::string(magneto::qwen4::qwen4_bench_fixed_prompt(magneto::qwen4::qwen4_bench_parse_prompt_style(s)));
#else
    (void)s;
    return {};
#endif
}

std::string resolve_tokenizer_dir(const std::string& explicit_dir, const std::string& model_path) {
    // nemochonk accepts only `tekken.json` (never another arch's tokenizer files, e.g. via MAGNETO_TOKENIZER_DIR).
    const bool is_nemochonk = probe_is_nemochonk(model_path);
    auto looks_valid = [is_nemochonk](const std::filesystem::path& p) -> bool {
        if (p.empty() || !std::filesystem::exists(p)) return false;
        if (is_nemochonk) return std::filesystem::exists(p / "tekken.json");
        return std::filesystem::exists(p / "tokenizer.json") ||
               std::filesystem::exists(p / "tiktoken" / "tokenizer.model") ||
               std::filesystem::exists(p / "tiktoken.model") ||
               std::filesystem::exists(p / "tekken.json");
    };
    if (!explicit_dir.empty() && looks_valid(explicit_dir)) return explicit_dir;
    if (const char* env = std::getenv("MAGNETO_TOKENIZER_DIR"); env && env[0] != '\0') {
        if (looks_valid(env)) return std::string(env);
    }
    if (is_nemochonk || probe_is_qwen4(model_path)) {
        // A qwen4 / nemochonk checkpoint directory carries its own tokenizer; never fall back to the Inkling
        // directories.
        const std::filesystem::path mp(model_path);
        if (std::filesystem::is_directory(mp) && looks_valid(mp)) return mp.string();
        // FITQ passed as a regular `.fitq` file: tokenizer files sit next to it.
        if (std::filesystem::is_regular_file(mp) && looks_valid(mp.parent_path())) return mp.parent_path().string();
        return "";
    }
    static constexpr const char* kCandidates[] = {
        "./Inkling-2-Mini",
        "/models/Inkling-2-Mini",
    };
    for (const char* c : kCandidates) {
        if (looks_valid(c)) return std::string(c);
    }
    if (!model_path.empty()) {
        const auto parent = std::filesystem::path(model_path).parent_path();
        if (looks_valid(parent)) return parent.string();
    }
    return "";
}

// Loads the tokenizer for a bench run. nemochonk (probe says NemoChonk, or `tekken.json` sits in the directory)
// -> `TekkenTokenizer`; qwen4 (probe says Qwen4, or `tiktoken.model` sits at the directory root without a
// `tiktoken/` subdirectory) -> `Qwen4Tokenizer`; everything else -> the inkling2 `Tokenizer`.
magneto::Status load_bench_tokenizer(const std::string& dir, const std::string& model_path,
                                     std::unique_ptr<magneto::ITokenizer>* out, magneto::ModelArch* tok_arch) {
    const std::filesystem::path d(dir);
    if (probe_is_nemochonk(model_path) || std::filesystem::exists(d / "tekken.json")) {
        if (tok_arch != nullptr) *tok_arch = magneto::ModelArch::NemoChonk;
        std::unique_ptr<magneto::nemochonk::TekkenTokenizer> tok;
        magneto::Status st = magneto::nemochonk::TekkenTokenizer::load(dir, &tok);
        if (st.ok()) *out = std::move(tok);
        return st;
    }
    const bool root_tiktoken = std::filesystem::exists(d / "tiktoken.model") &&
                               !std::filesystem::exists(d / "tiktoken" / "tokenizer.model");
    const bool q4 = probe_is_qwen4(model_path) || root_tiktoken;
    if (tok_arch != nullptr) *tok_arch = q4 ? magneto::ModelArch::Qwen4 : magneto::ModelArch::Inkling2;
    if (q4) {
        std::unique_ptr<magneto::qwen4::Qwen4Tokenizer> tok;
        magneto::Status st = magneto::qwen4::Qwen4Tokenizer::load(dir, &tok);
        if (st.ok()) *out = std::move(tok);
        return st;
    }
    std::unique_ptr<magneto::Tokenizer> tok;
    magneto::Status st = magneto::Tokenizer::load(dir, &tok);
    if (st.ok()) *out = std::move(tok);
    return st;
}

// Constructs realistic English prose + C++20/Python systems prompts of exact token length
// using the checkpoint's own tokenizer (falls back to synthetic tokens if unavailable).
class PromptBuilder {
public:
    void init(const std::string& explicit_tok_dir,
              const std::string& model_path,
              const std::string& requested_style) {
        // Synthetic fallback framing follows the probed architecture.
        const bool model_is_qwen4     = probe_is_qwen4(model_path);
        const bool model_is_nemochonk = !model_is_qwen4 && probe_is_nemochonk(model_path);
        specials_ = model_is_qwen4 ? PromptSpecials{} : model_is_nemochonk ? nemochonk_specials() : inkling2_specials();
        if (requested_style == "synthetic") {
            style_ = "synthetic";
            return;
        }
        const std::string dir = resolve_tokenizer_dir(explicit_tok_dir, model_path);
        if (dir.empty()) {
            style_ = "synthetic";
            return;
        }
        std::unique_ptr<magneto::ITokenizer> tok;
        magneto::ModelArch tok_arch = magneto::ModelArch::Inkling2;
        const magneto::Status st = load_bench_tokenizer(dir, model_path, &tok, &tok_arch);
        if (!st.ok() || !tok) {
            style_ = "synthetic";
            return;
        }
        tok_       = std::move(tok);
        tok_dir_   = dir;
        style_     = (requested_style == "code" || requested_style == "edit") ? requested_style : "realistic";
        specials_.synthetic_vocab = std::min<uint32_t>(
            std::max<uint32_t>(tok_->vocab_size(), specials_.synthetic_base + 1u), specials_.synthetic_base + 50000u);

        if (tok_arch == magneto::ModelArch::NemoChonk) {
            // Mistral instruct user turn `<s>[INST]` ... `[/INST]` (BOS 1, [INST] 3, [/INST] 4), matching
            // `NemoChonkChatEncoder`: no assistant header, generation starts right after [/INST].
            (void)tok_->encode("<s>[INST]", /*allow_special=*/true, &chat_prefix_);
            (void)tok_->encode("[/INST]", /*allow_special=*/true, &specials_.suffix);
            if (chat_prefix_ != std::vector<int32_t>{magneto::nemochonk::kTokBos, magneto::nemochonk::kTokInst} ||
                specials_.suffix != std::vector<int32_t>{magneto::nemochonk::kTokInstEnd}) {
                tok_.reset();
                specials_ = nemochonk_specials();
                style_    = "synthetic";
                return;
            }
            specials_.first_id = chat_prefix_.front();
        } else if (tok_arch == magneto::ModelArch::Qwen4) {
            // ChatML user-turn opener / assistant turn opener (non-thinking mode matching Qwen4ChatEncoder).
            (void)tok_->encode("<|im_start|>user\n", /*allow_special=*/true, &chat_prefix_);
            (void)tok_->encode("<|im_end|>\n<|im_start|>assistant\n<think></think>", /*allow_special=*/true,
                               &specials_.suffix);
            if (chat_prefix_.empty() || specials_.suffix.empty()) {
                tok_.reset();
                style_ = "synthetic";
                return;
            }
            specials_.first_id = chat_prefix_.front();
        } else {
            // Exact Inkling chat template header (`Thinking effort level: 0` + user message opener).
            const std::string hdr =
                "<|message_system|><|content_text|>Thinking effort level: 0<|end_message|>"
                "<|message_user|><|content_text|>";
            (void)tok_->encode(hdr, /*allow_special=*/true, &chat_prefix_);
            if (chat_prefix_.empty()) {
                chat_prefix_ = {magneto::inkling2::kTokMsgUser, magneto::inkling2::kTokContentText};
            }
        }

        // Fixed single-turn prompts (`lru` / `rpw`): chat opener + the exact text + turn close. `make_prompt` returns
        // these ids verbatim (no session tag, no filler, no padding), so its n_tokens / seed are ignored.
        if (const std::string fixed = bench_fixed_prompt_text(requested_style); !fixed.empty()) {
            std::vector<int32_t> body;
            if (!tok_->encode(fixed, /*allow_special=*/false, &body).ok() || body.empty()) {
                tok_.reset();
                style_ = "synthetic";  // main() refuses to run a fixed style without its tokenizer
                return;
            }
            fixed_ids_ = chat_prefix_;
            fixed_ids_.insert(fixed_ids_.end(), body.begin(), body.end());
            fixed_ids_.insert(fixed_ids_.end(), specials_.suffix.begin(), specials_.suffix.end());
            style_ = requested_style;
            return;
        }

        const std::string closing =
            (style_ == "code")
                ? "\n\nImplement the remaining C++20 helper class, header declarations, and unit test harness in "
                  "clean production code with zero extra allocations on the hot path."
                : (style_ == "edit")
                      ? "\n\nApply ONLY the targeted refactoring edits above to add zero-copy arena views, "
                        "preserve all existing comments and signatures, and output the complete updated code block."
                      : "\n\nBased on the technical context above, write a clear, detailed explanation of "
                        "the core design trade-offs, followed by a clean C++20 implementation and complexity analysis.";
        (void)tok_->encode(closing, /*allow_special=*/false, &closing_ids_);

        static constexpr const char* kPassagesRealistic[] = {
            "Modern GPU inference engines for sparse Mixture-of-Experts transformers must balance "
            "memory bandwidth during autoregressive decoding against matrix-multiply compute throughput "
            "during prompt prefill. On discrete GDDR6 accelerators with wave32 execution and 64 KB local "
            "data share per compute unit, decode latency is almost entirely bound by weight bytes moved "
            "from global memory per generated token. Packing weights into 4-bit floating-point micro-blocks "
            "with shared E4M3 group scales cuts memory traffic by nearly 4x relative to BF16 while keeping "
            "per-token KL divergence well under 0.01 nats.\n"
            "```cpp\n"
            "struct TileSchedule {\n"
            "    uint32_t expert_id;\n"
            "    uint32_t token_offset;\n"
            "    uint32_t token_count;\n"
            "};\n"
            "inline uint32_t ceil_div(uint32_t a, uint32_t b) noexcept {\n"
            "    return (a + b - 1u) / b;\n"
            "}\n"
            "```\n\n",

            "Continuous batching schedulers interleave chunked prompt prefill with active decode streams "
            "to keep time-to-first-token predictable while amortizing weight reads across concurrent users. "
            "When sixteen sequences decode simultaneously, dense projections and routed expert weights are "
            "fetched once from VRAM and applied across all active rows via a compact union table of unique "
            "experts. Maintaining bitwise-identical floating-point reduction order between single-row decode "
            "and multi-row speculative verification guarantees lossless greedy and sampled acceptance.\n"
            "```python\n"
            "def compute_adaptive_threshold(slope_r: float, floor: float = 0.20, ceil: float = 0.85) -> float:\n"
            "    if slope_r <= 0.0:\n"
            "        return floor\n"
            "    return min(ceil, max(floor, 1.34 * (slope_r ** 0.5)))\n"
            "```\n\n",

            "Looped transformer architectures reuse a shared core of twelve layers across multiple passes, "
            "blending cross-pass residual messages through low-rank gated controllers before each attention "
            "and feed-forward block. Each pass computes soft attention over previous block summaries using "
            "blockwise attention residuals, preserving gradient flow and representation diversity without "
            "expanding parameter count. Careful placement of causal short convolutions with kernel size four "
            "captures local token transitions while requiring only a tiny circular ring buffer per visit.\n"
            "```cpp\n"
            "template <typename T>\n"
            "class RingCursor {\n"
            "public:\n"
            "    explicit RingCursor(uint32_t cap) : capacity_(cap) {}\n"
            "    uint32_t slot(uint32_t pos) const noexcept { return pos % capacity_; }\n"
            "    void commit(uint32_t n) noexcept { committed_ += n; }\n"
            "private:\n"
            "    uint32_t capacity_  = 1040;\n"
            "    uint32_t committed_ = 0;\n"
            "};\n"
            "```\n\n",

            "Hybrid KV cache management combines paged global attention tables for full-context visits with "
            "fixed-capacity sliding-window rings for local visits. Prefix sharing via a radix tree keyed by "
            "BLAKE3 page hashes allows repeated system prompts and multi-turn conversation histories to skip "
            "redundant prefill computation. To avoid overwriting live history during speculative verification, "
            "an open-verify margin of sixteen slots reserves uncommitted candidate positions so rejections "
            "simply advance the committed cursor without rolling back device buffers.\n"
            "```python\n"
            "class PrefixNode:\n"
            "    def __init__(self, page_hash: bytes, physical_id: int):\n"
            "        self.page_hash = page_hash\n"
            "        self.physical_id = physical_id\n"
            "        self.ref_count = 0\n"
            "        self.children = {}\n"
            "```\n\n",

            "FlashAttention for grouped-query attention with relative positional biases computes online "
            "softmax statistics in FP32 while executing QK and PV tiles on BF16 matrix units. Splitting the "
            "key-value sequence across multiple workgroups during long-context decoding saturates all compute "
            "units even at batch size one. Avoiding grid dimensions near multiples of 2048 waves prevents "
            "hardware command-processor dispatch stalls and stabilizes tail latency under heavy load.\n"
            "```cpp\n"
            "inline float online_softmax_merge(float m_a, float l_a, float m_b, float l_b, float& out_m) {\n"
            "    out_m = (m_a > m_b) ? m_a : m_b;\n"
            "    return l_a * std::exp2(m_a - out_m) + l_b * std::exp2(m_b - out_m);\n"
            "}\n"
            "```\n\n",

            "Block-diffusion speculative drafters predict up to seven future tokens in a single parallel "
            "forward pass conditioned on four intermediate hidden-state taps extracted from the target model. "
            "During verification, the target engine evaluates the anchor token plus all draft candidates in "
            "one captured HIP graph launch by placing per-step token IDs, sequence position, and RNG seed "
            "in a fixed-address device parameter struct updated by a single asynchronous host-to-device copy.\n"
            "```cpp\n"
            "struct alignas(64) StepParamsLite {\n"
            "    uint32_t pos0;\n"
            "    uint32_t seq_len;\n"
            "    uint32_t num_rows;\n"
            "    uint32_t draft_k;\n"
            "    int32_t  token_ids[16];\n"
            "};\n"
            "```\n\n",

            "Numerical verification of quantized neural inference engines relies on comparing teacher-forced "
            "top-20 log-probabilities against a high-precision BF16 oracle after applying the final logit "
            "softcap of 30 * tanh(x / 30). Measuring forward KL divergence across short, medium, and 4K "
            "sequences catches subtle scale rounding errors, subnormal flush discrepancies, and NaN leaks "
            "long before full downstream benchmark evaluations such as GSM8K or coding suites are executed.\n"
            "```python\n"
            "import math\n"
            "def softcap(x: float, cap: float = 30.0) -> float:\n"
            "    return cap * math.tanh(x / cap)\n"
            "```\n\n",

            "High-throughput serving frontends pair a Linux epoll event loop with zero-copy HTTP parsing and "
            "streaming Server-Sent Events so token generation never blocks on host serialization. Exposing "
            "Prometheus histograms for time-to-first-token, inter-token latency, KV cache occupancy, and "
            "speculative acceptance ratios enables continuous observability in production deployments without "
            "introducing measurable overhead on the GPU worker thread.\n"
            "```cpp\n"
            "inline double tokens_per_second(uint64_t tokens, double elapsed_ms) noexcept {\n"
            "    return (elapsed_ms > 0.0) ? (1000.0 * static_cast<double>(tokens) / elapsed_ms) : 0.0;\n"
            "}\n"
            "```\n\n",
        };

        static constexpr const char* kPassagesCode[] = {
            "```cpp\n"
            "#pragma once\n"
            "#include <cstdint>\n"
            "#include <vector>\n"
            "namespace magneto::core {\n"
            "struct ArenaSlice {\n"
            "    uint64_t offset = 0;\n"
            "    uint64_t bytes  = 0;\n"
            "};\n"
            "class LinearAllocator {\n"
            "public:\n"
            "    explicit LinearAllocator(uint64_t capacity) : cap_(capacity) {}\n"
            "    bool alloc(uint64_t size, uint64_t align, ArenaSlice* out) noexcept {\n"
            "        const uint64_t mask = align - 1ULL;\n"
            "        const uint64_t off  = (cur_ + mask) & ~mask;\n"
            "        if (off + size > cap_) return false;\n"
            "        out->offset = off;\n"
            "        out->bytes  = size;\n"
            "        cur_ = off + size;\n"
            "        return true;\n"
            "    }\n"
            "private:\n"
            "    uint64_t cap_ = 0;\n"
            "    uint64_t cur_ = 0;\n"
            "};\n"
            "} // namespace magneto::core\n"
            "```\n\n",
            "```python\n"
            "from dataclasses import dataclass\n"
            "@dataclass(slots=True)\n"
            "class KernelMetrics:\n"
            "    name: str\n"
            "    calls: int\n"
            "    total_us: float\n"
            "    vgpr: int = 0\n"
            "    sgpr: int = 0\n"
            "    priv_bytes: int = 0\n"
            "    def mean_us(self) -> float:\n"
            "        return self.total_us / self.calls if self.calls > 0 else 0.0\n"
            "```\n\n",
        };

        static constexpr const char* kPassagesEdit[] = {
            "// File: core/runtime/scheduler.hpp (refactor target: replace raw vector with fixed ring)\n"
            "```cpp\n"
            "struct RequestSlot {\n"
            "    uint32_t slot_id   = 0;\n"
            "    uint32_t prompt_len = 0;\n"
            "    uint32_t generated  = 0;\n"
            "    bool     active     = false;\n"
            "};\n"
            "// TODO: replace `std::vector<int32_t> pending_tokens;` with fixed-capacity span\n"
            "class SlotTable {\n"
            "public:\n"
            "    explicit SlotTable(uint32_t cap) : slots_(cap) {}\n"
            "    RequestSlot& at(uint32_t id) { return slots_.at(id); }\n"
            "    const RequestSlot& at(uint32_t id) const { return slots_.at(id); }\n"
            "    uint32_t capacity() const noexcept { return static_cast<uint32_t>(slots_.size()); }\n"
            "private:\n"
            "    std::vector<RequestSlot> slots_;\n"
            "};\n"
            "```\n\n",
            "// File: core/cache/radix_tree.cpp (preserve public API, switch hash key to uint64_t[4])\n"
            "```cpp\n"
            "struct BlockKey {\n"
            "    uint64_t words[4]{};\n"
            "    bool operator==(const BlockKey& o) const noexcept {\n"
            "        return words[0] == o.words[0] && words[1] == o.words[1] &&\n"
            "               words[2] == o.words[2] && words[3] == o.words[3];\n"
            "    }\n"
            "};\n"
            "```\n\n",
        };

        passages_.clear();
        const auto add_passages = [&](const char* const* arr, size_t count) {
            for (size_t i = 0; i < count; ++i) {
                std::vector<int32_t> p_ids;
                if (tok_->encode(arr[i], /*allow_special=*/false, &p_ids).ok() && !p_ids.empty()) {
                    passages_.push_back(std::move(p_ids));
                }
            }
        };
        if (style_ == "code") {
            add_passages(kPassagesCode, std::size(kPassagesCode));
        } else if (style_ == "edit") {
            add_passages(kPassagesEdit, std::size(kPassagesEdit));
        } else {
            add_passages(kPassagesRealistic, std::size(kPassagesRealistic));
        }
        if (passages_.empty()) {
            tok_.reset();
            style_ = "synthetic";
        }
    }

    const std::string& style() const noexcept { return style_; }
    const std::string& tokenizer_dir() const noexcept { return tok_dir_; }
    // Token count of the fixed `lru` / `rpw` prompt (0 for the generated styles).
    size_t fixed_prompt_tokens() const noexcept { return fixed_ids_.size(); }

    std::vector<int32_t> make_prompt(uint32_t n_tokens, uint64_t seed) const {
        if (!fixed_ids_.empty()) return fixed_ids_;  // lru / rpw: the exact prompt, whatever size was asked for
        if (!tok_ || (style_ != "realistic" && style_ != "code" && style_ != "edit")) {
            return make_synthetic_prompt(n_tokens, seed, specials_);
        }
        if (n_tokens == 0u) return {};
        if (n_tokens == 1u) return {specials_.first_id};
        // Prompts shorter than the closing suffix fall back to the synthetic generator (exact length guaranteed).
        if (n_tokens <= specials_.suffix.size()) return make_synthetic_prompt(n_tokens, seed, specials_);

        std::vector<int32_t> ids;
        ids.reserve(n_tokens);

        const uint32_t target_before_end = n_tokens - static_cast<uint32_t>(specials_.suffix.size());
        const size_t copy_hdr = std::min<size_t>(chat_prefix_.size(), target_before_end);
        ids.insert(ids.end(), chat_prefix_.begin(), chat_prefix_.begin() + static_cast<std::ptrdiff_t>(copy_hdr));

        // Unique per-request prefix tag avoids unintended prefix-cache hits across reps/batch slots.
        std::vector<int32_t> tag_ids;
        const std::string tag = "Benchmark session #" + std::to_string(seed) + ":\n";
        if (tok_->encode(tag, /*allow_special=*/false, &tag_ids).ok()) {
            const size_t rem = (target_before_end > ids.size()) ? (target_before_end - ids.size()) : 0u;
            const size_t n = std::min(tag_ids.size(), rem);
            ids.insert(ids.end(), tag_ids.begin(), tag_ids.begin() + static_cast<std::ptrdiff_t>(n));
        }

        // Reserve room for closing instruction when prompt is long enough (>= 64 tokens).
        const size_t reserve_close = (target_before_end > ids.size() + closing_ids_.size() + 24u)
                                         ? closing_ids_.size()
                                         : 0u;
        const size_t body_limit = target_before_end - reserve_close;

        size_t p_idx = static_cast<size_t>(seed % passages_.size());
        uint32_t section = 1u;
        while (ids.size() < body_limit) {
            const auto& p = passages_[p_idx % passages_.size()];
            const size_t rem = body_limit - ids.size();
            const size_t n = std::min(p.size(), rem);
            ids.insert(ids.end(), p.begin(), p.begin() + static_cast<std::ptrdiff_t>(n));
            ++p_idx;
            if (ids.size() < body_limit) {
                std::vector<int32_t> sec_ids;
                const std::string sec = "Section " + std::to_string(section++) + ":\n";
                if (tok_->encode(sec, /*allow_special=*/false, &sec_ids).ok()) {
                    const size_t srem = body_limit - ids.size();
                    const size_t sn = std::min(sec_ids.size(), srem);
                    ids.insert(ids.end(), sec_ids.begin(), sec_ids.begin() + static_cast<std::ptrdiff_t>(sn));
                }
            }
        }

        if (reserve_close > 0u) {
            const size_t rem = (target_before_end > ids.size()) ? (target_before_end - ids.size()) : 0u;
            const size_t n = std::min(closing_ids_.size(), rem);
            ids.insert(ids.end(), closing_ids_.begin(), closing_ids_.begin() + static_cast<std::ptrdiff_t>(n));
        }

        while (ids.size() < target_before_end) {
            ids.push_back(passages_[0][ids.size() % passages_[0].size()]);
        }
        ids.resize(target_before_end);
        ids.insert(ids.end(), specials_.suffix.begin(), specials_.suffix.end());
        return ids;
    }

private:
    std::unique_ptr<magneto::ITokenizer> tok_;
    PromptSpecials                      specials_;
    std::string                         tok_dir_;
    std::string                         style_ = "synthetic";
    std::vector<int32_t>                chat_prefix_;
    std::vector<int32_t>                fixed_ids_;  // lru / rpw: the complete framed prompt (empty otherwise)
    std::vector<int32_t>                closing_ids_;
    std::vector<std::vector<int32_t>>   passages_;
};

// Pure-C++20 `.safetensors` reader extracting `ids_0`, `ids_1`, ... (I32 or I64) from top20 golden bundles.
std::vector<std::vector<int32_t>> read_golden_prompt_ids(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        throw std::runtime_error("Failed to open golden safetensors: " + path);
    }
    uint64_t hlen = 0;
    in.read(reinterpret_cast<char*>(&hlen), sizeof(hlen));
    if (!in || hlen == 0 || hlen > (64ULL << 20)) {
        throw std::runtime_error("Invalid safetensors header length in " + path);
    }
    std::string hdr(static_cast<size_t>(hlen), '\0');
    in.read(hdr.data(), static_cast<std::streamsize>(hlen));
    if (!in) {
        throw std::runtime_error("Truncated safetensors header in " + path);
    }
    const uint64_t base = sizeof(hlen) + hlen;

    std::vector<std::vector<int32_t>> prompts;
    for (uint32_t idx = 0;; ++idx) {
        std::string key = "\"ids_" + std::to_string(idx) + "\"";
        size_t kpos = hdr.find(key);
        // `golden_tiny.safetensors` (qwen4-tiny) stores its single prompt as `tokens`.
        const bool tiny_layout = (idx == 0 && kpos == std::string::npos);
        if (tiny_layout) {
            key  = "\"tokens\"";
            kpos = hdr.find(key);
        }
        if (kpos == std::string::npos) {
            break;
        }
        const size_t dtpos = hdr.find("\"dtype\"", kpos);
        bool is_i64 = false;
        if (dtpos != std::string::npos) {
            const size_t q1 = hdr.find('"', dtpos + 7);
            const size_t q2 = (q1 != std::string::npos) ? hdr.find('"', q1 + 1) : std::string::npos;
            if (q1 != std::string::npos && q2 != std::string::npos) {
                is_i64 = (hdr.substr(q1 + 1, q2 - q1 - 1) == "I64");
            }
        }
        const size_t opos = hdr.find("\"data_offsets\"", kpos);
        const size_t br_open = (opos != std::string::npos) ? hdr.find('[', opos) : std::string::npos;
        const size_t comma = (br_open != std::string::npos) ? hdr.find(',', br_open) : std::string::npos;
        const size_t br_close = (comma != std::string::npos) ? hdr.find(']', comma) : std::string::npos;
        if (opos == std::string::npos || br_open == std::string::npos ||
            comma == std::string::npos || br_close == std::string::npos) {
            throw std::runtime_error("Malformed data_offsets for " + key);
        }
        const uint64_t a = std::stoull(hdr.substr(br_open + 1, comma - br_open - 1));
        const uint64_t b = std::stoull(hdr.substr(comma + 1, br_close - comma - 1));
        in.seekg(static_cast<std::streamoff>(base + a));
        std::vector<int32_t> ids;
        if (is_i64) {
            const size_t count = static_cast<size_t>((b - a) / sizeof(int64_t));
            std::vector<int64_t> raw(count);
            in.read(reinterpret_cast<char*>(raw.data()), static_cast<std::streamsize>(b - a));
            if (!in) throw std::runtime_error("Truncated I64 tensor payload for " + key);
            ids.resize(count);
            for (size_t i = 0; i < count; ++i) ids[i] = static_cast<int32_t>(raw[i]);
        } else {
            const size_t count = static_cast<size_t>((b - a) / sizeof(int32_t));
            ids.resize(count);
            in.read(reinterpret_cast<char*>(ids.data()), static_cast<std::streamsize>(b - a));
            if (!in) throw std::runtime_error("Truncated I32 tensor payload for " + key);
        }
        prompts.push_back(std::move(ids));
        if (tiny_layout) break;
    }
    if (prompts.empty()) {
        throw std::runtime_error("No ids_0.. tensors found in " + path);
    }
    return prompts;
}

void write_json_file(const std::string& path, const std::string& body) {
    if (path.empty()) return;
    std::filesystem::path p(path);
    if (p.has_parent_path()) {
        std::filesystem::create_directories(p.parent_path());
    }
    std::ofstream out(p);
    if (!out) {
        throw std::runtime_error("Cannot open output JSON path: " + path);
    }
    out << body;
}

struct RunOutcome {
    magneto::RequestMetrics metrics{};
    double                  ttft_ms          = 0.0;
    double                  total_ms         = 0.0;
    double                  prefill_tok_s    = 0.0;
    double                  decode_tok_s     = 0.0;
    uint32_t                generated_tokens = 0;
    std::vector<int32_t>    token_ids;
    magneto::FinishReason   finish           = magneto::FinishReason::None;
    std::string             error;
};

struct SpecTelemetry {
    uint32_t spec_proposed          = 0;
    uint32_t spec_accepted          = 0;
    uint32_t spec_steps             = 0;
    double   avg_draft_k            = 0.0;
    double   avg_accept             = 0.0;
    double   effective_tok_per_step = 1.0;
};

SpecTelemetry compute_spec_telemetry(uint32_t proposed, uint32_t accepted, uint32_t steps) noexcept {
    SpecTelemetry st;
    st.spec_proposed = proposed;
    st.spec_accepted = accepted;
    st.spec_steps    = steps;
    if (steps > 0u) {
        st.avg_draft_k = static_cast<double>(proposed) / static_cast<double>(steps);
        st.avg_accept  = static_cast<double>(accepted) / static_cast<double>(steps);
        st.effective_tok_per_step =
            static_cast<double>(accepted + steps) / static_cast<double>(steps);
    }
    return st;
}

RunOutcome run_sync_request(magneto::Engine& engine,
                            uint64_t req_id,
                            std::vector<int32_t> prompt_tokens,
                            const magneto::SamplingParams& sampling) {
    magneto::GenerationRequest req;
    req.request_id    = req_id;
    req.prompt_tokens = std::move(prompt_tokens);
    req.sampling      = sampling;
    req.stream        = true;

    std::promise<RunOutcome> done_promise;
    auto done_future = done_promise.get_future();

    const auto t_start = Clock::now();
    std::atomic<bool> saw_first{false};
    auto ttft_ms          = std::make_shared<std::atomic<double>>(0.0);
    auto gen_cnt          = std::make_shared<std::atomic<uint32_t>>(0);
    auto completed        = std::make_shared<std::atomic<bool>>(false);
    auto tok_mu           = std::make_shared<std::mutex>();
    auto collected_tokens = std::make_shared<std::vector<int32_t>>();

    const magneto::Status st = engine.submit(
        std::move(req),
        [&, t_start, ttft_ms, gen_cnt, completed, tok_mu, collected_tokens](
            const magneto::TokenStreamEvent& ev) {
            if (!ev.token_ids.empty()) {
                bool expected = false;
                if (saw_first.compare_exchange_strong(expected, true)) {
                    const double ms = std::chrono::duration<double, std::milli>(Clock::now() - t_start).count();
                    ttft_ms->store(ms);
                }
                gen_cnt->fetch_add(static_cast<uint32_t>(ev.token_ids.size()));
                std::lock_guard<std::mutex> lk(*tok_mu);
                collected_tokens->insert(collected_tokens->end(), ev.token_ids.begin(), ev.token_ids.end());
            }
            if (ev.finish_reason != magneto::FinishReason::None) {
                const bool was_done = completed->exchange(true);
                if (!was_done) {
                    RunOutcome out;
                    out.metrics          = ev.metrics;
                    out.total_ms         = std::chrono::duration<double, std::milli>(Clock::now() - t_start).count();
                    out.ttft_ms          = saw_first.load() ? ttft_ms->load() : out.total_ms;
                    out.generated_tokens = std::max(ev.metrics.completion_tokens, gen_cnt->load());
                    {
                        std::lock_guard<std::mutex> lk(*tok_mu);
                        out.token_ids = *collected_tokens;
                    }
                    const double p_ms = (ev.metrics.prompt_ms > 0.0) ? ev.metrics.prompt_ms : out.ttft_ms;
                    const double d_ms = (ev.metrics.decode_ms > 0.0)
                                            ? ev.metrics.decode_ms
                                            : std::max(0.0, out.total_ms - out.ttft_ms);
                    const uint32_t new_prompt =
                        (ev.metrics.prompt_tokens > ev.metrics.cached_tokens)
                            ? (ev.metrics.prompt_tokens - ev.metrics.cached_tokens)
                            : 0u;
                    out.prefill_tok_s = (p_ms > 0.0 && new_prompt > 0u) ? (1000.0 * new_prompt / p_ms) : 0.0;
                    out.decode_tok_s  = (d_ms > 0.0 && out.generated_tokens > 1u)
                                            ? (1000.0 * static_cast<double>(out.generated_tokens - 1u) / d_ms)
                                            : (out.total_ms > 0.0 && out.generated_tokens > 0u
                                                   ? 1000.0 * out.generated_tokens / out.total_ms
                                                   : 0.0);
                    out.finish = ev.finish_reason;
                    out.error  = ev.error_message;
                    done_promise.set_value(std::move(out));
                }
            }
        });

    if (!st.ok()) {
        RunOutcome fail;
        fail.finish = magneto::FinishReason::Error;
        fail.error  = st.message;
        return fail;
    }
    return done_future.get();
}

struct BatchOutcome {
    double        wall_ms              = 0.0;
    double        decode_wall_ms       = 0.0;
    uint64_t      decode_window_tokens = 0;
    uint64_t      total_gen            = 0;
    double        mean_ttft_ms         = 0.0;
    double        max_ttft_ms          = 0.0;
    double        mean_stream_dec      = 0.0;
    double        agg_decode_tok_s     = 0.0;
    double        e2e_tok_s            = 0.0;
    SpecTelemetry spec{};
    std::vector<std::vector<int32_t>> slot_token_ids;
    bool          ok                   = true;
    std::string   error;
};

// Submits all `batch` requests synchronously in one tight burst (holding `global_inflight_burst_submits()`
// when `stagger_ms == 0` so all `B` slots enter continuous batching together at Step 0, or sleeping
// `stagger_ms` between submits to emulate realistic HTTP arrival jitter) and measures BOTH
// end-to-end wall time AND strictly post-prefill sustained concurrent decode throughput!
BatchOutcome run_batch_requests(magneto::Engine& engine,
                                uint64_t& next_req_id,
                                std::vector<std::vector<int32_t>> prompts,
                                const magneto::SamplingParams& sampling,
                                double stagger_ms = 0.0) {
    const uint32_t batch = static_cast<uint32_t>(prompts.size());
    BatchOutcome bout{};
    if (batch == 0u) return bout;

    struct SharedBatchSync {
        uint32_t              batch_size = 0;
        Clock::time_point     t_submit{};
        std::atomic<uint32_t> prefilled_cnt{0};
        std::atomic<bool>     decode_started{false};
        std::atomic<uint64_t> decode_window_tokens{0};
        std::mutex            timing_mu;
        Clock::time_point     t_decode_start{};
        Clock::time_point     t_last_done{};
    };
    auto sync = std::make_shared<SharedBatchSync>();
    sync->batch_size = batch;

    struct SlotFuture {
        std::shared_ptr<std::promise<RunOutcome>> prom;
        std::future<RunOutcome>                   fut;
    };
    std::vector<SlotFuture> slots;
    slots.reserve(batch);

    sync->t_submit = Clock::now();
    {
        struct BurstSubmitGuard {
            bool active = false;
            explicit BurstSubmitGuard(bool en) noexcept : active(en) {
                if (active) {
                    magneto::cache::global_inflight_burst_submits().fetch_add(1u, std::memory_order_acq_rel);
                }
            }
            ~BurstSubmitGuard() {
                if (active) {
                    magneto::cache::global_inflight_burst_submits().fetch_sub(1u, std::memory_order_acq_rel);
                }
            }
        } burst_guard(batch >= 2u && stagger_ms <= 0.0);

        for (uint32_t s = 0u; s < batch; ++s) {
            if (s > 0u && stagger_ms > 0.0) {
                std::this_thread::sleep_for(
                    std::chrono::microseconds(static_cast<int64_t>(stagger_ms * 1000.0)));
            }
            magneto::GenerationRequest req;
            req.request_id    = next_req_id++;
            req.prompt_tokens = std::move(prompts[s]);
            req.sampling      = sampling;
            req.stream        = true;

            auto prom      = std::make_shared<std::promise<RunOutcome>>();
            auto fut       = prom->get_future();
            auto saw_first = std::make_shared<std::atomic<bool>>(false);
            auto ttft_ms   = std::make_shared<std::atomic<double>>(0.0);
            auto gen_cnt   = std::make_shared<std::atomic<uint32_t>>(0);
            auto completed = std::make_shared<std::atomic<bool>>(false);
            auto tok_buf   = std::make_shared<std::vector<int32_t>>();
            tok_buf->reserve(sampling.max_tokens);

            const magneto::Status st = engine.submit(
                std::move(req),
                [sync, prom, saw_first, ttft_ms, gen_cnt, completed, tok_buf](const magneto::TokenStreamEvent& ev) {
                    const auto now = Clock::now();
                    if (!ev.token_ids.empty()) {
                        const uint32_t n_toks = static_cast<uint32_t>(ev.token_ids.size());
                        tok_buf->insert(tok_buf->end(), ev.token_ids.begin(), ev.token_ids.end());
                        bool expected = false;
                        if (saw_first->compare_exchange_strong(expected, true, std::memory_order_acq_rel)) {
                            const double ms = std::chrono::duration<double, std::milli>(now - sync->t_submit).count();
                            ttft_ms->store(ms, std::memory_order_relaxed);
                            if (sync->prefilled_cnt.fetch_add(1u, std::memory_order_acq_rel) + 1u == sync->batch_size) {
                                std::lock_guard<std::mutex> lk(sync->timing_mu);
                                sync->t_decode_start = now;
                                sync->decode_started.store(true, std::memory_order_release);
                            }
                            // Any extra tokens bundled with token 0 after all slots prefilled count in decode window
                            if (n_toks > 1u && sync->decode_started.load(std::memory_order_acquire)) {
                                sync->decode_window_tokens.fetch_add(n_toks - 1u, std::memory_order_relaxed);
                            }
                        } else if (sync->decode_started.load(std::memory_order_acquire)) {
                            sync->decode_window_tokens.fetch_add(n_toks, std::memory_order_relaxed);
                        }
                        gen_cnt->fetch_add(n_toks, std::memory_order_relaxed);
                    }

                    if (ev.finish_reason != magneto::FinishReason::None) {
                        if (!completed->exchange(true, std::memory_order_acq_rel)) {
                            {
                                std::lock_guard<std::mutex> lk(sync->timing_mu);
                                sync->t_last_done = now;
                            }
                            RunOutcome out;
                            out.metrics          = ev.metrics;
                            out.token_ids        = std::move(*tok_buf);
                            out.total_ms         = std::chrono::duration<double, std::milli>(now - sync->t_submit).count();
                            out.ttft_ms          = saw_first->load(std::memory_order_relaxed)
                                                       ? ttft_ms->load(std::memory_order_relaxed)
                                                       : out.total_ms;
                            out.generated_tokens = std::max(ev.metrics.completion_tokens,
                                                            gen_cnt->load(std::memory_order_relaxed));
                            const double d_ms    = (ev.metrics.decode_ms > 0.0)
                                                       ? ev.metrics.decode_ms
                                                       : std::max(0.0, out.total_ms - out.ttft_ms);
                            out.decode_tok_s     = (d_ms > 0.0 && out.generated_tokens > 1u)
                                                       ? (1000.0 * static_cast<double>(out.generated_tokens - 1u) / d_ms)
                                                       : 0.0;
                            out.finish           = ev.finish_reason;
                            out.error            = ev.error_message;
                            prom->set_value(std::move(out));
                        }
                    }
                });

            if (!st.ok()) {
                RunOutcome fail;
                fail.finish = magneto::FinishReason::Error;
                fail.error  = st.message;
                prom->set_value(std::move(fail));
            }
            slots.push_back(SlotFuture{std::move(prom), std::move(fut)});
        }
    }

    double sum_ttft = 0.0, max_ttft = 0.0, sum_stream_dec = 0.0;
    uint64_t total_gen = 0, total_prop = 0, total_acc = 0, total_steps = 0;
    bout.slot_token_ids.reserve(slots.size());
    for (auto& sl : slots) {
        RunOutcome r = sl.fut.get();
        if (r.finish == magneto::FinishReason::Error) {
            bout.ok    = false;
            bout.error = r.error;
            bout.slot_token_ids.emplace_back();
            continue;
        }
        sum_ttft       += r.ttft_ms;
        max_ttft        = std::max(max_ttft, r.ttft_ms);
        sum_stream_dec += r.decode_tok_s;
        total_gen      += r.generated_tokens;
        total_prop     += r.metrics.spec_proposed;
        total_acc      += r.metrics.spec_accepted;
        total_steps    += r.metrics.spec_steps;
        bout.slot_token_ids.push_back(std::move(r.token_ids));
    }

    const auto t_end = Clock::now();
    Clock::time_point t_dec_start{}, t_last{};
    bool has_dec_window = false;
    {
        std::lock_guard<std::mutex> lk(sync->timing_mu);
        has_dec_window = sync->decode_started.load(std::memory_order_acquire);
        t_dec_start    = sync->t_decode_start;
        t_last         = (sync->t_last_done > sync->t_submit) ? sync->t_last_done : t_end;
    }

    bout.wall_ms              = std::chrono::duration<double, std::milli>(t_last - sync->t_submit).count();
    bout.decode_wall_ms       = (has_dec_window && t_last > t_dec_start)
                                    ? std::chrono::duration<double, std::milli>(t_last - t_dec_start).count()
                                    : 0.0;
    bout.decode_window_tokens = sync->decode_window_tokens.load(std::memory_order_relaxed);
    bout.total_gen            = total_gen;
    bout.mean_ttft_ms         = sum_ttft / static_cast<double>(batch);
    bout.max_ttft_ms          = max_ttft;
    bout.mean_stream_dec      = sum_stream_dec / static_cast<double>(batch);
    bout.e2e_tok_s            = (bout.wall_ms > 0.0)
                                    ? (1000.0 * static_cast<double>(total_gen) / bout.wall_ms)
                                    : 0.0;
    bout.agg_decode_tok_s     = (bout.decode_wall_ms > 0.0 && bout.decode_window_tokens > 0u)
                                    ? (1000.0 * static_cast<double>(bout.decode_window_tokens) / bout.decode_wall_ms)
                                    : bout.e2e_tok_s;
    bout.spec = compute_spec_telemetry(static_cast<uint32_t>(total_prop),
                                       static_cast<uint32_t>(total_acc),
                                       static_cast<uint32_t>(total_steps));
    return bout;
}

struct BenchCli {
    std::string           mode = "decode-bench";
    magneto::EngineConfig engine_cfg{};
    std::vector<uint32_t> sizes = {128, 1024, 4096, 16384};
    bool                  sizes_explicit = false;
    std::vector<uint32_t> batches = {1};
    bool                  batches_explicit = false;
    uint32_t              gen_tokens = 128;
    bool                  gen_explicit = false;
    bool                  spec_explicit = false;
    uint32_t              reps = 3;
    bool                  abba = false;
    uint32_t              cycles = 6;
    uint32_t              abba_prompt_tokens = 512;
    bool                  arm_a_spec = false;
    bool                  arm_b_spec = true;
    bool                  arm_a_screen = true;
    bool                  arm_b_screen = true;
    float                 arm_a_cut = 0.50f;
    float                 arm_b_cut = 0.50f;
    float                 temperature = 0.0f;
    uint64_t              seed = 42;
    double                stagger_ms = 0.0;
    std::string           prompt_style = "realistic"; // realistic | synthetic | code | edit | lru | rpw (fixed prompts)
    bool                  same_prompt  = false;
    std::string           golden_path;
    std::vector<int32_t>  prompt_ids;
    uint32_t              top_k = 20;
    std::string           tiny_dir;
    std::string           json_out;
    // [P26] calib-hessian
    std::string           calib_tokens_path;
    std::string           calib_out_dir;
    uint32_t              calib_seq_len  = 2048;
    uint32_t              calib_max_seqs = 250;
};

bool is_subcommand(const std::string& s) {
    return s == "info" || s == "tiny-check" || s == "qwen4-check" || s == "golden-dump" ||
           s == "decode-bench" || s == "prefill-bench" || s == "parity-check" ||
           s == "speed" || s == "g0" || s == "fitq-check" || s == "fitq-bench" ||
           s == "calib-hessian";
}

void print_usage() {
    std::cout
        << "Usage: magneto-bench <subcommand> [options]\n"
        << "       magneto-bench --mode <subcommand> [options]\n"
        << "\nSubcommands:\n"
        << "  info            Inspect `.dynamo` v1 bundle header, flags, dims & tensor alignment (nemochonk: params.json)\n"
        << "  tiny-check      Run Gate G1 `inkling2-tiny` FP32/BF16/chunked/decode parity check\n"
        << "  qwen4-check     Gate G1-Q `qwen4-tiny` per-layer / logits / prefill==decode check (`--tiny-dir`, `--tp`)\n"
        << "  golden-dump     Dump teacher-forced `prompt_logprobs` JSON for `tools/verify_golden.py`\n"
        << "  calib-hessian   Accumulate FP32 Qwen4 MoE Hessians (`Q4HS` files) from `--calib-tokens`\n"
        << "  decode-bench    Decode tok/s sweep (`--contexts 128,1024,4096,16384,32768 --batch 1,4,16`)\n"
        << "  prefill-bench   Prefill tok/s & TTFT sweep (`--contexts 1024,4096,16384,32768`)\n"
        << "  parity-check    Assert 100% bitwise T=0 `spec=off == spec=dflash` token-ID parity\n"
        << "  speed           Combined speed sweep (supports `--abba` paired A/B)\n"
        << "  g0              Live GPU 16-token greedy smoke test\n"
        << "\nOptions:\n"
        << "  --model <path.dynamo>        Path to `.dynamo` v1 bundle\n"
        << "  --tokenizer-dir <dir>        Tokenizer directory (optional)\n"
        << "  --dflash-model <dir>         Optional QAT DFlash2 directory (alias: `--dflash-model-dir`)\n"
        << "  --tiny-dir <dir>             `inkling2-tiny` directory (default: /models/magneto/golden/inkling2-tiny);\n"
        << "                               for qwen4-check: dir with `checkpoint/` + `golden_tiny.safetensors`\n"
        << "  --golden <top20.safetensors> Golden prompts file for `golden-dump`\n"
        << "  --prompt-ids 1,2,3           Explicit CSV token IDs for `golden-dump`\n"
        << "  --top-k <N>                  Top-K logprobs per position (default: 20)\n"
        << "  --device <id>                R9700 device index (default: 0)\n"
        << "  --ep <1|2> / --ep-peer-device <id>  Expert parallel GPU pair (default: 1 / device+1)\n"
        << "  --tp <1|2> / --tp-peer-device <id>  Tensor parallel GPU pair, qwen4/nemochonk (default: 1 / device+1)\n"
        << "  --kv-dtype bf16|fp8|q8|wht_q8|wht_q4   (fp8 = nemochonk E4M3FN KV)\n"
        << "  --kv-budget-mb <N>           KV VRAM budget in MiB (0 = auto)\n"
        << "  --pinned-staging-mb <N>      Pinned pool cap in MiB (default: 512)\n"
        << "  --spec off|suffix|dspark|cascade|dflash|dflash-tree|mtp   (mtp: qwen4 / nemochonk, --spec-k 1..3)\n"
        << "  --draft-tier bf16|fp8|nvfp4_sidecar  --spec-k <N>  --max-tree-rows <N>  --cut <f>  --no-adaptive-cut\n"
        << "  --contexts <csv>             Prompt lengths (alias: `--sizes`; decode: 128,1024,4096,16384)\n"
        << "  --batch <csv>                Batch/concurrency list (alias: --concurrency, e.g. 1,4,16)\n"
        << "  --batch-dflash-max-b <N>     Set MAGNETO_BATCH_DFLASH_MAX_B (1|4|8|16) for A/B sweeps\n"
        << "  --batch-dflash-k <K>         Set MAGNETO_BATCH_DFLASH_K (1..7) for uniform K A/B sweeps\n"
        << "  --stagger-ms <f>             Optional inter-request arrival stagger in ms (default: 0.0)\n"
        << "  --gen-tokens <N>             Tokens to generate per trial (alias: `--gen`; decode: 128; parity: 32)\n"
        << "  --reps <N>                   Measured repetitions after 1 warmup (default: 3)\n"
        << "  --prefill-chunk <N>          Prefill chunk size (default: 2048)\n"
        << "  --max-model-len <N>          Max context length (default: 65536)\n"
        << "  --max-num-seqs <N>           Max concurrent slots (default: 16)\n"
        << "  --hip-graphs [0|1]           Enable/disable HIP Graphs (also `--no-hip-graphs`)\n"
        << "  --no-head-screen             Disable exact FP8 HeadScreen\n"
        << "  --no-macro-fused             Disable 4-launch macro-fused visit path\n"
        << "  --strict-rows-exact          Enforce bitwise R=1==R-row attention\n"
        << "  --fp8-wmma-moe               Enable opt-in FP8 WMMA MoE prefill\n"
        << "  --no-prefix-cache            Disable radix prefix cache\n"
        << "  --ssd-cache-dir <dir>        Enable O_DIRECT NVMe SSD KV cache\n"
        << "  --temp <f>  --seed <N>       Sampling temperature (default: 0.0) and Philox seed (default: 42)\n"
        << "  --prompt-style <mode>        Prompt source: realistic (default) | synthetic | code | edit | lru | rpw\n"
        << "                               lru / rpw: one FIXED chat prompt (LRU-cache code task / falling-ball physics\n"
        << "                               question); --sizes is then only a label, the prompt is never padded\n"
        << "  --same-prompt                Reuse the identical prompt across all concurrent slots (c > 1)\n"
        << "  --json-out <file.json>       Write structured JSON output\n";
}

std::string resolve_tiny_dir(const std::string& explicit_dir) {
    if (!explicit_dir.empty()) return explicit_dir;
    if (const char* env = std::getenv("MAGNETO_TINY_DIR"); env && env[0] != '\0') {
        return std::string(env);
    }
    static constexpr const char* kCandidates[] = {
        "/models/magneto/golden/inkling2-tiny",
        "/data/models/magneto/golden/inkling2-tiny",
        "golden/inkling2-tiny",
    };
    for (const char* c : kCandidates) {
        if (std::filesystem::exists(std::filesystem::path(c) / "ref_logits.safetensors")) {
            return std::string(c);
        }
    }
    return std::string(kCandidates[0]);
}

constexpr double kMaxStaggerMs = 3600000.0;  // 1 hour between submits

BenchCli parse_cli(int argc, char** argv) {
    BenchCli c;
    auto need = [&](int& i, const char* flag) -> std::string {
        if (i + 1 >= argc) {
            throw std::invalid_argument(std::string("Missing value for ") + flag);
        }
        return argv[++i];
    };

    uint32_t raw_spec_k      = 0;      // `--spec-k` as typed (the inkling2 clamp must not hide an invalid MTP K)
    bool     have_raw_spec_k = false;

    int start_idx = 1;
    if (argc >= 2 && is_subcommand(argv[1])) {
        c.mode = argv[1];
        start_idx = 2;
    }

    for (int i = start_idx; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "-h" || a == "--help") {
            print_usage();
            std::exit(0);
        } else if (a == "--mode") {
            c.mode = need(i, "--mode");
        } else if (a == "--model") {
            c.engine_cfg.model_path = need(i, "--model");
        } else if (a == "--tokenizer-dir") {
            c.engine_cfg.tokenizer_dir = need(i, "--tokenizer-dir");
        } else if (a == "--dflash-model-dir" || a == "--dflash-model") {
            c.engine_cfg.dflash_model_dir = need(i, a.c_str());
        } else if (a == "--tiny-dir") {
            c.tiny_dir = need(i, "--tiny-dir");
        } else if (a == "--device") {
            c.engine_cfg.device_id = cli_device_id(a, need(i, "--device"));
        } else if (a == "--ep") {
            c.engine_cfg.ep_size = cli_u32(a, need(i, "--ep"), 1u, 2u);
        } else if (a == "--ep-peer-device") {
            c.engine_cfg.ep_peer_device_id = cli_device_id(a, need(i, "--ep-peer-device"));
        } else if (a == "--tp") {
            c.engine_cfg.tp_size = cli_u32(a, need(i, "--tp"), 1u, 2u);
        } else if (a == "--tp-peer-device") {
            c.engine_cfg.tp_peer_device_id = cli_device_id(a, need(i, "--tp-peer-device"));
        } else if (a == "--kv-dtype") {
            const std::string kvd = need(i, "--kv-dtype");
            // fp8: OCP E4M3FN KV + per-row F32 scales (nemochonk DSA cache); the KVDtype enum stays BF16.
            c.engine_cfg.kv_fp8   = kvd == "fp8" || kvd == "fp8_e4m3" || kvd == "fp8-e4m3";
            c.engine_cfg.kv_dtype = c.engine_cfg.kv_fp8 ? magneto::KVDtype::BF16 : parse_kv_dtype(kvd);
        } else if (a == "--kv-budget-mb") {
            c.engine_cfg.kv_budget_mb = cli_u32(a, need(i, "--kv-budget-mb"));
        } else if (a == "--pinned-staging-mb") {
            c.engine_cfg.pinned_staging_mb = cli_u32(a, need(i, "--pinned-staging-mb"), 1u);
        } else if (a == "--ssd-cache-dir") {
            c.engine_cfg.ssd_cache_dir = need(i, "--ssd-cache-dir");
        } else if (a == "--ssd-cache-gb") {
            const std::string v = need(i, "--ssd-cache-gb");
            if (!magneto::cli::parse_gb_f64_to_bytes(v, &c.engine_cfg.ssd_cache_max_bytes)) {
                throw_bad_value(a, "a GiB count >= 0 and < 2^34", v);
            }
        } else if (a == "--spec") {
            c.engine_cfg.spec.mode = parse_spec_mode(need(i, "--spec"));
            c.spec_explicit = true;
        } else if (a == "--draft-tier") {
            c.engine_cfg.spec.draft_tier = parse_draft_tier(need(i, "--draft-tier"));
        } else if (a == "--spec-k" || a == "--dflash-k") {
            const uint32_t sk = cli_u32(a, need(i, a.c_str()));
            raw_spec_k = sk;
            have_raw_spec_k = true;
            c.engine_cfg.spec.max_draft_k = std::min<uint32_t>(sk, magneto::kMaxDraftTokens - 1u);
        } else if (a == "--max-tree-rows") {
            const uint32_t tr = cli_u32(a, need(i, "--max-tree-rows"));
            c.engine_cfg.spec.max_tree_rows = std::clamp<uint32_t>(tr, 2u, 16u);
        } else if (a == "--cut") {
            c.engine_cfg.spec.fixed_cut = cli_f32(a, need(i, "--cut"));
            if (c.engine_cfg.spec.fixed_cut < 0.0f || c.engine_cfg.spec.fixed_cut > 1.0f) {
                throw_bad_value(a, "a number in [0, 1]", argv[i]);
            }
        } else if (a == "--no-adaptive-cut") {
            c.engine_cfg.spec.adaptive_cut = false;
        } else if (a == "--per-step-tau") {
            c.engine_cfg.spec.per_step_tau = cli_f32(a, need(i, "--per-step-tau"));
        } else if (a == "--prefill-chunk") {
            c.engine_cfg.prefill_chunk = cli_u32(a, need(i, "--prefill-chunk"), 1u);
        } else if (a == "--busy-chunk") {
            c.engine_cfg.busy_chunk = cli_u32(a, need(i, "--busy-chunk"), 1u);
        } else if (a == "--max-model-len") {
            c.engine_cfg.max_model_len = cli_u32(a, need(i, "--max-model-len"), 1u);
        } else if (a == "--max-num-seqs") {
            c.engine_cfg.max_num_seqs = cli_u32(a, need(i, "--max-num-seqs"), 1u);
        } else if (a == "--hip-graphs") {
            if (i + 1 < argc && looks_like_bool(argv[i + 1])) {
                c.engine_cfg.use_hip_graphs = parse_bool_arg(argv[++i]);
            } else {
                c.engine_cfg.use_hip_graphs = true;
            }
        } else if (a == "--no-hip-graphs") {
            c.engine_cfg.use_hip_graphs = false;
        } else if (a == "--no-macro-fused") {
            c.engine_cfg.enable_macro_fused = false;
        } else if (a == "--strict-rows-exact") {
            c.engine_cfg.strict_rows_exact = true;
        } else if (a == "--fp8-wmma-moe") {
            c.engine_cfg.enable_fp8_wmma_moe = true;
        } else if (a == "--no-prefix-cache") {
            c.engine_cfg.enable_prefix_cache = false;
        } else if (a == "--no-head-screen") {
            c.engine_cfg.spec.enable_head_screen = false;
        } else if (a == "--sizes" || a == "--contexts") {
            c.sizes = cli_u32_list(a, need(i, a.c_str()));
            c.sizes_explicit = true;
        } else if (a == "--batch" || a == "--concurrency") {
            c.batches = cli_u32_list(a, need(i, a.c_str()));
            c.batches_explicit = true;
        } else if (a == "--batch-dflash-max-b") {
            const std::string v = std::to_string(cli_u32(a, need(i, "--batch-dflash-max-b")));
            ::setenv("MAGNETO_BATCH_DFLASH_MAX_B", v.c_str(), 1);
        } else if (a == "--batch-dflash-k") {
            const std::string v = std::to_string(cli_u32(a, need(i, "--batch-dflash-k")));
            ::setenv("MAGNETO_BATCH_DFLASH_K", v.c_str(), 1);
        } else if (a == "--stagger-ms") {
            // Bounded so the microsecond conversion in `run_batch_requests` cannot overflow int64.
            const std::string v = need(i, "--stagger-ms");
            if (!magneto::cli::parse_f64(v, &c.stagger_ms) || c.stagger_ms < 0.0 || c.stagger_ms > kMaxStaggerMs) {
                throw_bad_value(a, "milliseconds in [0, 3600000]", v);
            }
        } else if (a == "--gen" || a == "--gen-tokens") {
            c.gen_tokens = cli_u32(a, need(i, a.c_str()));
            c.gen_explicit = true;
        } else if (a == "--reps") {
            c.reps = cli_u32(a, need(i, "--reps"));
        } else if (a == "--temp") {
            c.temperature = cli_f32(a, need(i, "--temp"));
            if (c.temperature < 0.0f) throw_bad_value(a, "a number >= 0", argv[i]);
        } else if (a == "--seed") {
            c.seed = cli_u64(a, need(i, "--seed"));
        } else if (a == "--prompt-style") {
            c.prompt_style = need(i, "--prompt-style");
            if (!bench_prompt_style_valid(c.prompt_style)) {
                throw std::invalid_argument(
                    "--prompt-style must be 'realistic', 'synthetic', 'code', 'edit', 'lru', or 'rpw'");
            }
        } else if (a == "--same-prompt") {
            c.same_prompt = true;
        } else if (a == "--abba") {
            c.abba = true;
        } else if (a == "--cycles") {
            c.cycles = cli_u32(a, need(i, "--cycles"));
        } else if (a == "--abba-prompt") {
            c.abba_prompt_tokens = cli_u32(a, need(i, "--abba-prompt"));
        } else if (a == "--arm-a-spec") {
            c.arm_a_spec = cli_bool(a, need(i, "--arm-a-spec"));
        } else if (a == "--arm-b-spec") {
            c.arm_b_spec = cli_bool(a, need(i, "--arm-b-spec"));
        } else if (a == "--arm-a-screen") {
            c.arm_a_screen = cli_bool(a, need(i, "--arm-a-screen"));
        } else if (a == "--arm-b-screen") {
            c.arm_b_screen = cli_bool(a, need(i, "--arm-b-screen"));
        } else if (a == "--arm-a-cut") {
            c.arm_a_cut = cli_f32(a, need(i, "--arm-a-cut"));
        } else if (a == "--arm-b-cut") {
            c.arm_b_cut = cli_f32(a, need(i, "--arm-b-cut"));
        } else if (a == "--golden") {
            c.golden_path = need(i, "--golden");
        } else if (a == "--prompt-ids") {
            const std::string v = need(i, "--prompt-ids");
            std::string       err;
            if (!magneto::cli::parse_i32_list(v, &c.prompt_ids, &err) ||
                std::any_of(c.prompt_ids.begin(), c.prompt_ids.end(), [](int32_t t) { return t < 0; })) {
                throw_bad_value(a, "comma-separated token IDs >= 0 without spaces" + (err.empty() ? err : "; " + err), v);
            }
        } else if (a == "--top-k") {
            c.top_k = cli_u32(a, need(i, "--top-k"));
        } else if (a == "--json-out") {
            c.json_out = need(i, "--json-out");
        } else if (a == "--calib-tokens") {
            c.calib_tokens_path = need(i, "--calib-tokens");
        } else if (a == "--out-dir") {
            c.calib_out_dir = need(i, "--out-dir");
        } else if (a == "--seq-len") {
            c.calib_seq_len = cli_u32(a, need(i, "--seq-len"));
        } else if (a == "--max-seqs") {
            c.calib_max_seqs = cli_u32(a, need(i, "--max-seqs"));
        } else {
            throw std::invalid_argument("Unknown flag: " + a);
        }
    }

    // qwen4: MTP replaces DFlash2 as the native drafter; K is 1..7 (default 3 when `--spec-k` omitted).
    const bool model_is_qwen4 = c.mode != "qwen4-check" && probe_is_qwen4(c.engine_cfg.model_path);
    const bool model_is_nc    = !model_is_qwen4 && c.mode != "qwen4-check" && c.mode != "tiny-check" &&
                             !c.engine_cfg.model_path.empty() && probe_is_nemochonk(c.engine_cfg.model_path);
    const bool model_is_mg    = !model_is_qwen4 && !model_is_nc && c.mode != "qwen4-check" && c.mode != "tiny-check" &&
                             !c.engine_cfg.model_path.empty() && probe_is_muse_glimmer(c.engine_cfg.model_path);
    constexpr uint32_t kQwen4MtpMaxK     = 7u;
    constexpr uint32_t kQwen4MtpDefaultK = 3u;
    constexpr uint32_t kNemoChonkMtpMaxK = 3u;   // built-in depth-3 MTP
    if (c.engine_cfg.spec.mode == magneto::SpecMode::Mtp && !model_is_qwen4 && !model_is_nc) {
        throw std::invalid_argument("--spec mtp requires a qwen4 or nemochonk checkpoint (--model probe detected neither)");
    }
    if (c.engine_cfg.spec.mode == magneto::SpecMode::Mtp) {
        const uint32_t mtp_max_k = model_is_nc ? kNemoChonkMtpMaxK : kQwen4MtpMaxK;
        if (have_raw_spec_k && (raw_spec_k < 1u || raw_spec_k > mtp_max_k)) {
            throw std::invalid_argument("--spec-k must be 1.." + std::to_string(mtp_max_k) + " for --spec mtp");
        }
        c.engine_cfg.spec.max_draft_k = have_raw_spec_k
                                            ? raw_spec_k
                                            : std::min<uint32_t>(c.engine_cfg.spec.max_draft_k, kQwen4MtpDefaultK);
    } else if (c.engine_cfg.spec.mode == magneto::SpecMode::DFlash2) {
        if (model_is_qwen4) {
            c.engine_cfg.spec.max_draft_k = have_raw_spec_k ? std::clamp<uint32_t>(raw_spec_k, 1u, 15u) : 0u;
        } else if (model_is_mg) {
            c.engine_cfg.spec.max_draft_k = have_raw_spec_k ? std::clamp<uint32_t>(raw_spec_k, 1u, 15u) : 15u;
        } else {
            c.engine_cfg.spec.max_draft_k =
                std::min<uint32_t>(c.engine_cfg.spec.max_draft_k, magneto::inkling2::kDFlashMaxDraft);
        }
    }
    if (c.engine_cfg.tp_size > 1u && c.engine_cfg.ep_size > 1u) {
        throw std::invalid_argument("--tp 2 and --ep 2 are mutually exclusive");
    }
    if (c.engine_cfg.tp_size > 1u && c.engine_cfg.tp_peer_device_id == c.engine_cfg.device_id) {
        throw std::invalid_argument("--tp-peer-device must differ from --device");
    }

    if (c.mode == "prefill-bench") {
        if (!c.sizes_explicit) c.sizes = {1024, 4096, 16384};
        if (!c.gen_explicit)   c.gen_tokens = 1u;
    } else if (c.mode == "parity-check") {
        if (!c.sizes_explicit) c.sizes = {128, 1024, 4096, 16384};
        if (!c.gen_explicit)   c.gen_tokens = 32u;
        if (!c.spec_explicit || c.engine_cfg.spec.mode == magneto::SpecMode::Off) {
            // qwen4: a DFlash2 drafter `.fitq` (--dflash-model / MAGNETO_DFLASH_DIR) selects DFlash2 (K up to 7, the
            // default max_draft_k); otherwise the MTP head (K 1..3).
            const char* df_env = std::getenv("MAGNETO_DFLASH_DIR");
            const bool  qwen4_dflash = model_is_qwen4 && (!c.engine_cfg.dflash_model_dir.empty() ||
                                                          (df_env != nullptr && df_env[0] != '\0'));
            c.engine_cfg.spec.mode = model_is_qwen4 ? (qwen4_dflash ? magneto::SpecMode::DFlash2 : magneto::SpecMode::Mtp)
                                     : model_is_nc  ? magneto::SpecMode::Mtp
                                                    : magneto::SpecMode::DFlash2;
            if (model_is_nc) {
                c.engine_cfg.spec.max_draft_k = have_raw_spec_k ? std::clamp<uint32_t>(raw_spec_k, 1u, kNemoChonkMtpMaxK)
                                                                : kNemoChonkMtpMaxK;
            } else if (qwen4_dflash) {
                c.engine_cfg.spec.max_draft_k = have_raw_spec_k ? std::clamp<uint32_t>(raw_spec_k, 1u, 15u) : 0u;
            } else if (model_is_qwen4) {
                c.engine_cfg.spec.max_draft_k = have_raw_spec_k
                                                    ? std::clamp<uint32_t>(raw_spec_k, 1u, kQwen4MtpMaxK)
                                                    : std::min<uint32_t>(c.engine_cfg.spec.max_draft_k, kQwen4MtpMaxK);
            }
        }
        c.engine_cfg.enable_prefix_cache = false;
        c.temperature = 0.0f;
    }

    if (c.mode != "tiny-check" && c.mode != "qwen4-check" && c.mode != "fitq-bench" &&
        c.engine_cfg.model_path.empty()) {
        throw std::invalid_argument("--model is required for mode '" + c.mode + "'");
    }

    for (uint32_t b : c.batches) {
        if (b > c.engine_cfg.max_num_seqs) {
            c.engine_cfg.max_num_seqs = b;
        }
    }
    uint32_t max_sz = 0u;
    for (uint32_t sz : c.sizes) max_sz = std::max(max_sz, sz);
    if (max_sz > 0u) {
        // 64-bit: large `--contexts` / `--gen-tokens` values must not wrap to a small context.
        uint64_t needed_ctx = ((uint64_t{max_sz} + c.gen_tokens + 255u) / 256u) * 256u + 256u;
        // Guarantee headroom >= 36864 for 32K context sweeps (`--contexts 1024,4096,16384,32768 --kv-dtype wht_q4`).
        if (max_sz >= 32768u) {
            needed_ctx = std::max<uint64_t>(needed_ctx, 36864u);
        }
        if (needed_ctx > c.engine_cfg.max_model_len) {
            if (needed_ctx > std::numeric_limits<uint32_t>::max()) {
                throw std::invalid_argument("--contexts plus --gen-tokens exceeds the 32-bit context length limit");
            }
            c.engine_cfg.max_model_len = static_cast<uint32_t>(needed_ctx);
        }
    }
    return c;
}

// ============================================================================
// Subcommand 1: `info` (Pure-CPU `.dynamo` v1 Header & Alignment Inspector)
// ============================================================================
int run_info_mode(const std::string& model_path) {
    if (!std::filesystem::exists(model_path)) {
        std::cerr << "Model file not found: " << model_path << "\n";
        return 2;
    }
    // nemochonk: Mistral consolidated directory (`params.json` + `consolidated*.safetensors`), not FITQ / .dynamo.
    if (magneto::ModelProbe probe{}; magneto::probe_model(model_path, &probe).ok() &&
                                     probe.arch == magneto::ModelArch::NemoChonk) {
        magneto::nemochonk::NemoChonkConfig nc;
        const magneto::Status st = magneto::nemochonk::NemoChonkConfig::load_file(probe.root, &nc);
        if (!st.ok()) {
            std::cerr << "nemochonk params.json info/validation failed: " << st.message << "\n";
            return 3;
        }
        const magneto::Status tp2 = nc.validate_tp(2u);
        std::cout << "INFO PASS format=" << magneto::checkpoint_kind_name(probe.kind)
                  << " arch=nemochonk model_type=" << probe.model_type
                  << " dim=" << nc.dim
                  << " vocab=" << nc.vocab_size
                  << " sublayers=" << nc.n_layers
                  << " blocks=" << nc.num_blocks()
                  << " (gdp=" << nc.num_gdp_blocks() << " dsa=" << nc.num_dsa_blocks()
                  << " moe=" << nc.num_moe_blocks() << " dense_ffn=" << nc.num_dense_ffn() << ")"
                  << " experts=" << nc.moe.num_experts << " topk=" << nc.moe.topk
                  << " mtp_depth=" << nc.mtp_depth
                  << " tp2=" << (tp2.ok() ? "ok" : "unsupported")
                  << " path=" << probe.root << "\n";
        if (!tp2.ok()) std::cerr << "  tp=2 check: " << tp2.message << "\n";
        return 0;
    }
    bool looks_fitq = std::filesystem::is_directory(model_path) ||
                      (model_path.size() >= 5 && model_path.compare(model_path.size() - 5, 5, ".fitq") == 0);
    if (!looks_fitq) {
        std::ifstream probe(model_path, std::ios::binary);
        char m4[4]{};
        if (probe.read(m4, 4) && m4[0] == 'F' && m4[1] == 'I' && m4[2] == 'T' && m4[3] == 'Q') {
            looks_fitq = true;
        }
    }
    if (looks_fitq) {
        magneto::WeightLoadOptions wopts{};
        wopts.verify_xxh64_checksums = false;
        std::unique_ptr<magneto::DynamoWeightsVram> w;
        const magneto::Status st = magneto::DynamoWeightsVram::load(model_path, nullptr, wopts, &w);
        if (!st.ok() || !w) {
            std::cerr << "FITQ info/validation failed: " << st.message << "\n";
            return 3;
        }
        uint32_t stacked5_layers = 0u;
        for (const auto& fl : w->fitq_layers()) {
            if (fl.has_stacked5) ++stacked5_layers;
        }
        std::cout << "INFO PASS format=FITQ v1.0 tier=" << weight_tier_str(w->header().weight_tier)
                  << " layers=" << w->layers().size()
                  << " visits=" << w->config().visits.size()
                  << " stacked5_layers=" << stacked5_layers
                  << " path=" << model_path << "\n";
        return 0;
    }
    const uint64_t fsize = std::filesystem::file_size(model_path);
    std::ifstream in(model_path, std::ios::binary);
    if (!in) {
        std::cerr << "Cannot open " << model_path << "\n";
        return 2;
    }
    magneto::DynamoHeader hdr{};
    in.read(reinterpret_cast<char*>(&hdr), sizeof(hdr));
    if (!in || !magneto::validate_dynamo_header(hdr)) {
        std::cerr << "Invalid .dynamo v1 header in " << model_path << "\n";
        return 3;
    }
    if (hdr.total_file_bytes != fsize) {
        std::cerr << "Size mismatch: header=" << hdr.total_file_bytes << " actual=" << fsize << "\n";
        return 3;
    }

    std::vector<magneto::DynamoTensorDesc> descs(hdr.num_tensors);
    in.seekg(static_cast<std::streamoff>(hdr.table_offset));
    in.read(reinterpret_cast<char*>(descs.data()),
            static_cast<std::streamsize>(hdr.num_tensors * sizeof(magneto::DynamoTensorDesc)));
    if (!in) {
        std::cerr << "Failed reading tensor descriptor table\n";
        return 3;
    }

    uint64_t aligned_ok = 0;
    uint64_t mtp_bytes  = 0;
    for (const auto& d : descs) {
        if ((d.data_offset % magneto::kDynamoTensorAlign) != 0 ||
            (hdr.data_offset + d.data_offset + d.byte_length > fsize)) {
            std::cerr << "Invalid tensor offset/bounds: " << d.name << "\n";
            return 3;
        }
        if (d.aux_bytes > 0 && ((d.aux_offset % magneto::kDynamoTensorAlign) != 0 ||
                                (hdr.data_offset + d.aux_offset + d.aux_bytes > fsize))) {
            std::cerr << "Invalid aux offset/bounds: " << d.name << "\n";
            return 3;
        }
        if (std::strncmp(d.name, "mtp.", 4) == 0) {
            mtp_bytes += d.byte_length + d.aux_bytes;
        }
        ++aligned_ok;
    }

    const uint32_t h_d = hdr.dims.hidden_size;
    const uint32_t h_l = hdr.dims.num_layers;
    const uint32_t h_p = hdr.dims.num_passes;
    const uint32_t h_e = hdr.dims.num_experts;
    const uint32_t h_k = hdr.dims.top_k_experts;
    const uint32_t h_v = hdr.dims.vocab_size_real;
    std::cout << "MAGNETO INFO PASS\n"
              << "  file:         " << model_path << " (" << std::fixed << std::setprecision(2)
              << (static_cast<double>(fsize) / 1e9) << " GB)\n"
              << "  weight_tier:  " << weight_tier_str(hdr.weight_tier) << "\n"
              << "  draft_tier:   " << draft_tier_str(hdr.draft_tier) << "\n"
              << "  tensors:      " << aligned_ok << " / " << hdr.num_tensors << " aligned (128 B)\n"
              << "  mtp_bytes:    " << (static_cast<double>(mtp_bytes) / (1024.0 * 1024.0)) << " MiB\n"
              << "  flags:        0x" << std::hex << hdr.flags << std::dec
              << " [head_screen=" << ((hdr.flags & magneto::kFlagHasHeadScreen) ? 1 : 0)
              << " dspark=" << ((hdr.flags & magneto::kFlagHasDSpark) ? 1 : 0)
              << " split_attn=" << ((hdr.flags & magneto::kFlagSplitSensitiveAttn) ? 1 : 0)
              << " lag_major_sconv=" << ((hdr.flags & magneto::kFlagLagMajorSConv) ? 1 : 0) << "]\n"
              << "  dims:         D=" << h_d << " L=" << h_l
              << " passes=" << h_p << " experts=" << h_e
              << " topk=" << h_k << " vocab=" << h_v << "\n";
    return 0;
}

// ============================================================================
// Subcommand 2: `tiny-check` (Gate G1 `inkling2-tiny` Exact Parity Check)
// ============================================================================
int run_tiny_check_mode(const BenchCli& cli) {
    const std::string tiny_dir = resolve_tiny_dir(cli.tiny_dir);
    magneto::TinyCheckReport rep{};
    const magneto::Status st = magneto::run_inkling2_tiny_check(tiny_dir, &rep);
    if (!st.ok()) {
        std::cerr << "tiny-check failed (" << tiny_dir << "): " << st.message << "\n";
        return 4;
    }

    std::cout << "GATE G1 TINY-CHECK " << (rep.passed ? "PASS" : "FAIL") << "\n"
              << "  dir:              " << tiny_dir << "\n"
              << "  tokens / visits:  " << rep.num_tokens << " / " << rep.num_visits
              << " (vocab=" << rep.vocab_size << ")\n"
              << "  G1(a) FP32 vs f64:  top1=" << rep.f32_top1_matches << "/" << rep.num_tokens
              << " max_abs=" << std::scientific << std::setprecision(3) << rep.f32_max_abs
              << " rel_l2=" << rep.f32_rel_l2
              << " nonfinite=" << rep.f32_nonfinite << "\n"
              << "  G1(b) BF16 TF:      visits=" << rep.bf16_tf_visits_passed << "/" << rep.num_visits
              << " top1=" << rep.bf16_top1_matches << "/" << rep.num_tokens
              << " max_abs=" << rep.bf16_max_abs
              << " rel_l2=" << rep.bf16_rel_l2
              << " nonfinite=" << rep.bf16_nonfinite << "\n"
              << "  prefill==chunked:   max_diff=" << rep.chunked_max_diff << "\n"
              << "  prefill==decode:    max_diff=" << rep.decode_max_diff << "\n"
              << "  eval_ms:            " << std::fixed << std::setprecision(2) << rep.eval_ms << " ms\n";

    if (!cli.json_out.empty()) {
        std::ostringstream js;
        js << "{\n"
           << "  \"mode\": \"tiny-check\",\n"
           << "  \"tiny_dir\": \"" << json_escape(tiny_dir) << "\",\n"
           << "  \"passed\": " << (rep.passed ? "true" : "false") << ",\n"
           << "  \"num_tokens\": " << rep.num_tokens << ",\n"
           << "  \"num_visits\": " << rep.num_visits << ",\n"
           << "  \"vocab_size\": " << rep.vocab_size << ",\n"
           << "  \"f32_top1_matches\": " << rep.f32_top1_matches << ",\n"
           << "  \"f32_max_abs\": " << rep.f32_max_abs << ",\n"
           << "  \"f32_rel_l2\": " << rep.f32_rel_l2 << ",\n"
           << "  \"f32_nonfinite\": " << rep.f32_nonfinite << ",\n"
           << "  \"bf16_tf_visits_passed\": " << rep.bf16_tf_visits_passed << ",\n"
           << "  \"bf16_top1_matches\": " << rep.bf16_top1_matches << ",\n"
           << "  \"bf16_max_abs\": " << rep.bf16_max_abs << ",\n"
           << "  \"bf16_rel_l2\": " << rep.bf16_rel_l2 << ",\n"
           << "  \"bf16_nonfinite\": " << rep.bf16_nonfinite << ",\n"
           << "  \"chunked_max_diff\": " << rep.chunked_max_diff << ",\n"
           << "  \"decode_max_diff\": " << rep.decode_max_diff << ",\n"
           << "  \"eval_ms\": " << rep.eval_ms << "\n"
           << "}\n";
        write_json_file(cli.json_out, js.str());
    }
    return rep.passed ? 0 : 6;
}

// ============================================================================
// Subcommand 2b: `qwen4-check` (Gate G1-Q `qwen4-tiny`: per-layer / logits / prefill==decode parity)
// ============================================================================
// True when `--tiny-dir` (or `--model`) points at a qwen4 checkpoint, i.e. `tiny-check` must run the G1-Q check.
bool tiny_check_targets_qwen4(const BenchCli& cli) {
    if (cli.mode == "qwen4-check") return true;
    if (!cli.engine_cfg.model_path.empty() && probe_is_qwen4(cli.engine_cfg.model_path)) return true;
    if (cli.tiny_dir.empty()) return false;
    const std::filesystem::path ckpt = std::filesystem::path(cli.tiny_dir) / "checkpoint";
    return probe_is_qwen4(ckpt.string()) || probe_is_qwen4(cli.tiny_dir);
}

#if defined(MAGNETO_BENCH_HAS_QWEN4_GRAPH)

// Frozen G1-Q tolerances.
constexpr double kQ4LayerRelL2Tol  = 5.0e-3;  // per-layer relative L2 of the [S, hc*H] residual stream
constexpr double kQ4LogitMaxAbsTol = 5.0e-2;  // final logits (and prefill-vs-decode logits) max |diff|

// Resolves the `qwen4-tiny` directory (`checkpoint/` + `golden_tiny.safetensors`). Empty when unspecified.
std::string resolve_qwen4_tiny_dir(const std::string& explicit_dir) {
    if (!explicit_dir.empty()) return explicit_dir;
    if (const char* env = std::getenv("MAGNETO_QWEN4_TINY_DIR"); env && env[0] != '\0') return std::string(env);
    return "";
}

float q4_bf16_to_f32(uint16_t v) noexcept {
    const uint32_t bits = static_cast<uint32_t>(v) << 16;
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

template <class T>
magneto::Status q4_read_tensor(const magneto::SafetensorsIndex& idx, const char* name,
                               magneto::SafetensorsDType dtype, size_t rank, std::vector<T>* out,
                               std::vector<uint64_t>* shape) {
    const magneto::SafetensorsTensorInfo* info = idx.find(name);
    if (info == nullptr) {
        return magneto::Status::Err(magneto::ErrorCode::InvalidArgument,
                                    std::string("golden: missing tensor '") + name + "'");
    }
    if (info->dtype != dtype || info->shape.size() != rank || info->nbytes() != info->numel() * sizeof(T)) {
        return magneto::Status::Err(magneto::ErrorCode::FormatError,
                                    std::string("golden: tensor '") + name + "' has unexpected dtype/rank");
    }
    out->resize(static_cast<size_t>(info->numel()));
    if (shape != nullptr) *shape = info->shape;
    return idx.pread_tensor(*info, out->data(), info->nbytes());
}

int32_t q4_argmax(const float* row, size_t n) noexcept {
    size_t best = 0;
    for (size_t i = 1; i < n; ++i) {
        if (row[i] > row[best]) best = i;  // strict: lowest id wins ties
    }
    return static_cast<int32_t>(best);
}

struct Q4CheckReport {
    uint32_t num_tokens = 0, num_layers = 0, vocab = 0, tp = 1;
    double   max_layer_rel_l2 = 0.0;
    uint32_t worst_layer = 0;
    std::vector<double> layer_rel_l2;
    double   logit_max_abs = 0.0;
    uint32_t top1_matches = 0;
    uint64_t nonfinite = 0;
    uint32_t decode_start = 0;
    double   decode_max_abs = 0.0;
    uint32_t decode_top1_matches = 0, decode_rows = 0;
    bool     has_mtp_logits = false;
    bool     passed = false;
    double   eval_ms = 0.0;
};

// Runs prefill (all rows + per-layer hook) and a prefill->decode split on one slot; compares with the golden.
magneto::Status run_qwen4_check_impl(const BenchCli& cli, const std::string& checkpoint,
                                     const std::string& golden_path, Q4CheckReport* rep) {
    using magneto::ErrorCode;
    using magneto::Status;
    using magneto::SafetensorsDType;
    const auto t0 = std::chrono::steady_clock::now();

    magneto::SafetensorsIndex gidx;
    if (Status s = magneto::SafetensorsIndex::load_file_header(golden_path, &gidx); !s.ok()) return s;
    std::vector<int32_t> tokens;
    std::vector<float>   ref_h, ref_logits;
    std::vector<uint64_t> shp_tok, shp_h, shp_lg;
    if (Status s = q4_read_tensor(gidx, "tokens", SafetensorsDType::I32, 1, &tokens, &shp_tok); !s.ok()) return s;
    if (Status s = q4_read_tensor(gidx, "per_layer_h", SafetensorsDType::F32, 3, &ref_h, &shp_h); !s.ok()) return s;
    if (Status s = q4_read_tensor(gidx, "final_logits", SafetensorsDType::F32, 2, &ref_logits, &shp_lg); !s.ok()) {
        return s;
    }
    rep->has_mtp_logits = gidx.find("mtp_logits") != nullptr;  // optional; MTP head is checked by its own test

    const uint32_t S = static_cast<uint32_t>(shp_tok[0]);
    const uint64_t V = shp_lg[1];
    if (S < 2u || shp_h[1] != S || shp_lg[0] != S) {
        return Status::Err(ErrorCode::FormatError, "golden: inconsistent [S] across tokens / per_layer_h / final_logits");
    }

    magneto::qwen4::Qwen4GraphOptions opts;
    opts.model_dir     = checkpoint;
    opts.tp            = cli.engine_cfg.tp_size == 2u ? 2u : 1u;
    opts.device_ids[0] = cli.engine_cfg.device_id;
    opts.device_ids[1] = cli.engine_cfg.tp_peer_device_id >= 0 ? cli.engine_cfg.tp_peer_device_id
                                                               : cli.engine_cfg.device_id + 1;
    opts.max_slots         = 2;
    opts.max_seqs_per_step = 2;
    opts.max_model_len = ((S + 64u + 255u) / 256u) * 256u;
    opts.max_tokens    = std::max<uint32_t>(S, 16u);  // one sub-batch: the layer hook carries no token offset
    opts.use_hip_graphs   = false;
    opts.enable_snapshots = false;
    opts.spec_rows        = 0;
    opts.p2p_spin_limit   = opts.tp == 2u ? (1ULL << 31) : 0ULL;  // a broken P2P path must fail, not hang

    std::unique_ptr<magneto::qwen4::Qwen4Graph> graph;
    if (Status s = magneto::qwen4::Qwen4Graph::create(opts, {}, &graph); !s.ok()) return s;

    const magneto::qwen4::Qwen4Config& mc = graph->config();
    const uint32_t L  = mc.num_hidden_layers;
    const uint64_t hcH = static_cast<uint64_t>(mc.hc_count) * mc.hidden_size;
    if (shp_h[0] != static_cast<uint64_t>(L) + 1u || shp_h[2] != hcH || V != mc.vocab_size) {
        return Status::Err(ErrorCode::FormatError,
                           "golden does not match checkpoint geometry (per_layer_h [L+1,S,hc*H] / final_logits [S,V])");
    }
    rep->num_tokens = S;
    rep->num_layers = L;
    rep->vocab      = static_cast<uint32_t>(V);
    rep->tp         = opts.tp;
    rep->layer_rel_l2.assign(L, 0.0);

    uint32_t slot = 0;
    if (Status s = graph->state_pool().acquire_any_slot(&slot); !s.ok()) return s;

    // ---- (1) full prefill: per-layer residual stream + all-row logits ----
    std::vector<double>   sq_diff(L, 0.0), sq_ref(L, 0.0);
    std::vector<uint32_t> layer_seen(L, 0u);
    std::vector<float>    got_logits(static_cast<size_t>(S) * V, 0.0f);
    std::vector<uint8_t>  row_seen(S, 0u);
    std::vector<uint16_t> h_host;

    magneto::qwen4::Qwen4SeqInput seq;
    seq.slot        = slot;
    seq.tokens      = std::span<const int32_t>(tokens);
    seq.pos0        = 0;
    seq.want_logits = true;
    seq.all_logits  = true;

    magneto::qwen4::Qwen4ForwardRequest req;
    req.seqs        = std::span<const magneto::qwen4::Qwen4SeqInput>(&seq, 1);
    req.force_eager = true;
    req.host_logits = [&](const magneto::qwen4::Qwen4LogitRow& row, std::span<const float> lg) -> Status {
        if (row.seq != 0u || row.token >= S || lg.size() < V) {
            return Status::Err(ErrorCode::InvalidArgument, "qwen4-check: unexpected host_logits row");
        }
        std::memcpy(got_logits.data() + static_cast<size_t>(row.token) * V, lg.data(), V * sizeof(float));
        row_seen[row.token] = 1u;
        return Status::Ok();
    };
    req.layer_hook = [&](uint32_t layer, const magneto::DeviceView& h, uint32_t num_tokens,
                         magneto::HipStream& stream0) -> Status {
        if (layer >= L) return Status::Ok();
        if (num_tokens != S) {
            return Status::Err(ErrorCode::InvalidArgument, "qwen4-check: layer hook saw a partial sub-batch");
        }
        const uint64_t n = static_cast<uint64_t>(S) * hcH;
        h_host.resize(static_cast<size_t>(n));
        if (Status s = stream0.download_sync(h, h_host.data(), n * sizeof(uint16_t)); !s.ok()) return s;
        const float* ref = ref_h.data() + (static_cast<uint64_t>(layer) + 1u) * n;  // per_layer_h[layer + 1]
        double d2 = 0.0, r2 = 0.0;
        for (uint64_t i = 0; i < n; ++i) {
            const float g = q4_bf16_to_f32(h_host[static_cast<size_t>(i)]);
            if (!std::isfinite(g)) {
                ++rep->nonfinite;
                continue;
            }
            const double d = static_cast<double>(g) - static_cast<double>(ref[i]);
            d2 += d * d;
            r2 += static_cast<double>(ref[i]) * static_cast<double>(ref[i]);
        }
        sq_diff[layer] = d2;
        sq_ref[layer]  = r2;
        layer_seen[layer] = 1u;
        return Status::Ok();
    };

    magneto::qwen4::Qwen4ForwardResult res;
    if (Status s = graph->forward_tokens(req, &res); !s.ok()) return s;
    for (uint32_t l = 0; l < L; ++l) {
        if (layer_seen[l] == 0u) return Status::Err(ErrorCode::InvalidArgument, "qwen4-check: layer hook never fired");
        const double rel = std::sqrt(sq_diff[l]) / std::max(std::sqrt(sq_ref[l]), 1e-30);
        rep->layer_rel_l2[l] = rel;
        if (rel > rep->max_layer_rel_l2) {
            rep->max_layer_rel_l2 = rel;
            rep->worst_layer      = l;
        }
    }
    for (uint32_t t = 0; t < S; ++t) {
        if (row_seen[t] == 0u) return Status::Err(ErrorCode::InvalidArgument, "qwen4-check: missing logits row");
        const float* g = got_logits.data() + static_cast<size_t>(t) * V;
        const float* r = ref_logits.data() + static_cast<size_t>(t) * V;
        for (uint64_t v = 0; v < V; ++v) {
            if (!std::isfinite(g[v])) {
                ++rep->nonfinite;
                continue;
            }
            rep->logit_max_abs = std::max(rep->logit_max_abs, std::fabs(static_cast<double>(g[v]) - r[v]));
        }
        if (q4_argmax(g, V) == q4_argmax(r, V)) ++rep->top1_matches;
    }

    // ---- (2) prefill == decode: prefill the first P tokens, then decode the rest one token per step ----
    if (Status s = graph->state_pool().reset_slot(slot); !s.ok()) return s;
    const uint32_t P = std::max<uint32_t>(1u, S / 2u);
    rep->decode_start = P;
    {
        magneto::qwen4::Qwen4SeqInput pre;
        pre.slot        = slot;
        pre.tokens      = std::span<const int32_t>(tokens.data(), P);
        pre.pos0        = 0;
        pre.want_logits = false;
        magneto::qwen4::Qwen4ForwardRequest preq;
        preq.seqs        = std::span<const magneto::qwen4::Qwen4SeqInput>(&pre, 1);
        preq.force_eager = true;
        magneto::qwen4::Qwen4ForwardResult pres;
        if (Status s = graph->forward_tokens(preq, &pres); !s.ok()) return s;
    }
    std::vector<float> dec_row(static_cast<size_t>(V), 0.0f);
    for (uint32_t t = P; t < S; ++t) {
        bool got = false;
        magneto::qwen4::Qwen4SeqInput one;
        one.slot        = slot;
        one.tokens      = std::span<const int32_t>(tokens.data() + t, 1);
        one.pos0        = t;
        one.want_logits = true;
        magneto::qwen4::Qwen4ForwardRequest dreq;
        dreq.seqs        = std::span<const magneto::qwen4::Qwen4SeqInput>(&one, 1);
        dreq.force_eager = true;
        dreq.host_logits = [&](const magneto::qwen4::Qwen4LogitRow&, std::span<const float> lg) -> Status {
            if (lg.size() < V) return Status::Err(ErrorCode::InvalidArgument, "qwen4-check: short decode logits row");
            std::memcpy(dec_row.data(), lg.data(), V * sizeof(float));
            got = true;
            return Status::Ok();
        };
        magneto::qwen4::Qwen4ForwardResult dres;
        if (Status s = graph->forward_tokens(dreq, &dres); !s.ok()) return s;
        if (!got) return Status::Err(ErrorCode::InvalidArgument, "qwen4-check: decode step produced no logits");
        const float* pf = got_logits.data() + static_cast<size_t>(t) * V;
        for (uint64_t v = 0; v < V; ++v) {
            if (!std::isfinite(dec_row[v])) {
                ++rep->nonfinite;
                continue;
            }
            rep->decode_max_abs = std::max(rep->decode_max_abs, std::fabs(static_cast<double>(dec_row[v]) - pf[v]));
        }
        if (q4_argmax(dec_row.data(), V) == q4_argmax(pf, V)) ++rep->decode_top1_matches;
        ++rep->decode_rows;
    }
    graph->state_pool().free_slot(slot);

    rep->passed = rep->max_layer_rel_l2 <= kQ4LayerRelL2Tol && rep->logit_max_abs <= kQ4LogitMaxAbsTol &&
                  rep->top1_matches == S && rep->nonfinite == 0 &&
                  rep->decode_max_abs <= kQ4LogitMaxAbsTol && rep->decode_top1_matches == rep->decode_rows;
    rep->eval_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return Status::Ok();
}

int run_qwen4_check_mode(const BenchCli& cli) {
    const std::string tiny_dir = resolve_qwen4_tiny_dir(cli.tiny_dir);
    std::string checkpoint = cli.engine_cfg.model_path;
    if (checkpoint.empty() && !tiny_dir.empty()) checkpoint = (std::filesystem::path(tiny_dir) / "checkpoint").string();
    std::string golden = cli.golden_path;
    if (golden.empty() && !tiny_dir.empty()) golden = (std::filesystem::path(tiny_dir) / "golden_tiny.safetensors").string();
    if (checkpoint.empty() || golden.empty()) {
        std::cerr << "qwen4-check: specify --tiny-dir <dir> (checkpoint/ + golden_tiny.safetensors) "
                     "or both --model <checkpoint dir> and --golden <golden_tiny.safetensors>\n";
        return 2;
    }

    Q4CheckReport rep;
    const magneto::Status st = run_qwen4_check_impl(cli, checkpoint, golden, &rep);
    if (!st.ok()) {
        std::cerr << "qwen4-check failed (" << checkpoint << "): " << st.message << "\n";
        return 4;
    }

    std::cout << "GATE G1-Q QWEN4-CHECK " << (rep.passed ? "PASS" : "FAIL") << "\n"
              << "  checkpoint:        " << checkpoint << "\n"
              << "  golden:            " << golden << "\n"
              << "  tp / tokens / L:   " << rep.tp << " / " << rep.num_tokens << " / " << rep.num_layers
              << " (vocab=" << rep.vocab << ")\n"
              << "  per-layer rel_l2:  max=" << std::scientific << std::setprecision(3) << rep.max_layer_rel_l2
              << " (layer " << rep.worst_layer << ", tol " << kQ4LayerRelL2Tol << ")\n"
              << "  final logits:      max_abs=" << rep.logit_max_abs << " (tol " << kQ4LogitMaxAbsTol << ")"
              << " top1=" << rep.top1_matches << "/" << rep.num_tokens << " nonfinite=" << rep.nonfinite << "\n"
              << "  prefill==decode:   rows " << rep.decode_start << ".." << rep.num_tokens - 1u
              << " max_abs=" << rep.decode_max_abs << " top1=" << rep.decode_top1_matches << "/" << rep.decode_rows << "\n"
              << "  mtp_logits:        " << (rep.has_mtp_logits ? "present (not checked here)" : "absent") << "\n"
              << "  qsa:               S=" << rep.num_tokens << (rep.num_tokens <= 2051u ? " <= 2051: exact-dense path" : " > 2051: sparse path")
              << " (sparse==dense bitwise: G0-Q [5b] in test_qwen4_kernels_gpu)\n"
              << "  eval_ms:           " << std::fixed << std::setprecision(2) << rep.eval_ms << " ms\n";

    if (!cli.json_out.empty()) {
        std::ostringstream js;
        js << "{\n"
           << "  \"mode\": \"qwen4-check\",\n"
           << "  \"checkpoint\": \"" << json_escape(checkpoint) << "\",\n"
           << "  \"golden\": \"" << json_escape(golden) << "\",\n"
           << "  \"passed\": " << (rep.passed ? "true" : "false") << ",\n"
           << "  \"tp\": " << rep.tp << ",\n"
           << "  \"num_tokens\": " << rep.num_tokens << ",\n"
           << "  \"num_layers\": " << rep.num_layers << ",\n"
           << "  \"vocab_size\": " << rep.vocab << ",\n"
           << "  \"max_layer_rel_l2\": " << rep.max_layer_rel_l2 << ",\n"
           << "  \"worst_layer\": " << rep.worst_layer << ",\n"
           << "  \"layer_rel_l2\": [";
        for (size_t l = 0; l < rep.layer_rel_l2.size(); ++l) js << (l ? "," : "") << rep.layer_rel_l2[l];
        js << "],\n"
           << "  \"layer_rel_l2_tol\": " << kQ4LayerRelL2Tol << ",\n"
           << "  \"logit_max_abs\": " << rep.logit_max_abs << ",\n"
           << "  \"logit_max_abs_tol\": " << kQ4LogitMaxAbsTol << ",\n"
           << "  \"top1_matches\": " << rep.top1_matches << ",\n"
           << "  \"nonfinite\": " << rep.nonfinite << ",\n"
           << "  \"decode_start\": " << rep.decode_start << ",\n"
           << "  \"decode_rows\": " << rep.decode_rows << ",\n"
           << "  \"decode_max_abs\": " << rep.decode_max_abs << ",\n"
           << "  \"decode_top1_matches\": " << rep.decode_top1_matches << ",\n"
           << "  \"mtp_logits_present\": " << (rep.has_mtp_logits ? "true" : "false") << ",\n"
           << "  \"qsa_dense_path\": " << (rep.num_tokens <= 2051u ? "true" : "false") << ",\n"
           << "  \"eval_ms\": " << rep.eval_ms << "\n"
           << "}\n";
        write_json_file(cli.json_out, js.str());
    }
    return rep.passed ? 0 : 6;
}

#else  // !MAGNETO_BENCH_HAS_QWEN4_GRAPH

// `Qwen4Graph`'s headers are not reachable from `apps/`. Never report PASS from here.
int run_qwen4_check_mode(const BenchCli&) {
    std::cerr << "qwen4-check: this magneto-bench was built without Qwen4Graph access, so the G1-Q check cannot run.\n"
                 "  Fix (one line in CMakeLists.txt, after the magneto-bench target):\n"
                 "    target_include_directories(magneto-bench PRIVATE core/kernels models/qwen4/kernels models/qwen4/src)\n";
    return 4;
}

#endif  // MAGNETO_BENCH_HAS_QWEN4_GRAPH

#if MAGNETO_BENCH_HAS_QWEN4_GRAPH
int run_calib_hessian_mode(const BenchCli& cli) {
    using magneto::Status;
    if (cli.engine_cfg.model_path.empty() || cli.calib_tokens_path.empty() || cli.calib_out_dir.empty()) {
        std::cerr << "calib-hessian requires --model <FP8_DIR> --calib-tokens <file.bin> --out-dir <dir>\n";
        return 2;
    }
    if (cli.calib_seq_len == 0u || cli.calib_seq_len > 2048u) {
        std::cerr << "calib-hessian requires 1 <= --seq-len <= 2048\n";
        return 2;
    }

    std::ifstream ifs(cli.calib_tokens_path, std::ios::binary | std::ios::ate);
    if (!ifs) {
        std::cerr << "calib-hessian: cannot open " << cli.calib_tokens_path << "\n";
        return 2;
    }
    const std::streamsize file_bytes = ifs.tellg();
    ifs.seekg(0, std::ios::beg);
    const uint64_t seq_bytes = uint64_t(cli.calib_seq_len) * sizeof(int32_t);
    const uint32_t avail_seqs = static_cast<uint32_t>(static_cast<uint64_t>(file_bytes) / seq_bytes);
    const uint32_t num_seqs   = std::min(cli.calib_max_seqs, avail_seqs);
    if (num_seqs == 0u) {
        std::cerr << "calib-hessian: zero complete sequences in " << cli.calib_tokens_path << "\n";
        return 2;
    }
    std::vector<int32_t> all_tokens(uint64_t(num_seqs) * cli.calib_seq_len);
    if (!ifs.read(reinterpret_cast<char*>(all_tokens.data()), static_cast<std::streamsize>(all_tokens.size() * sizeof(int32_t)))) {
        std::cerr << "calib-hessian: failed reading " << cli.calib_tokens_path << "\n";
        return 2;
    }

    magneto::qwen4::Qwen4GraphOptions opts;
    opts.model_dir          = cli.engine_cfg.model_path;
    opts.tp                 = cli.engine_cfg.tp_size == 2u ? 2u : 1u;
    opts.device_ids[0]      = cli.engine_cfg.device_id;
    opts.device_ids[1]      = cli.engine_cfg.tp_peer_device_id >= 0 ? cli.engine_cfg.tp_peer_device_id
                                                                    : cli.engine_cfg.device_id + 1;
    opts.max_slots          = 1;
    opts.max_seqs_per_step  = 1;
    opts.max_model_len      = ((cli.calib_seq_len + 64u + 255u) / 256u) * 256u;
    opts.max_tokens         = cli.calib_seq_len;
    opts.num_kv_pages       = 32;  // reserve VRAM for the ~5.4 GiB/card Hessian accumulators
    opts.use_hip_graphs     = false;
    opts.enable_snapshots   = false;
    opts.spec_rows          = 0;
    opts.p2p_spin_limit     = opts.tp == 2u ? (1ULL << 31) : 0ULL;

    std::unique_ptr<magneto::qwen4::Qwen4Graph> graph;
    if (Status s = magneto::qwen4::Qwen4Graph::create(opts, {}, &graph); !s.ok()) {
        std::cerr << "calib-hessian: Qwen4Graph::create failed: " << s.message << "\n";
        return 4;
    }
    if (Status s = graph->enable_hessian_calib(); !s.ok()) {
        std::cerr << "calib-hessian: enable_hessian_calib failed: " << s.message << "\n";
        return 4;
    }
    uint32_t slot = 0;
    if (Status s = graph->state_pool().acquire_any_slot(&slot); !s.ok()) {
        std::cerr << "calib-hessian: acquire_any_slot failed: " << s.message << "\n";
        return 4;
    }

    const auto t0 = std::chrono::steady_clock::now();
    std::cout << "[calib-hessian] running " << num_seqs << " sequences x " << cli.calib_seq_len
              << " tokens (" << (uint64_t(num_seqs) * cli.calib_seq_len) << " total) on tp=" << opts.tp << "\n";

    for (uint32_t si = 0; si < num_seqs; ++si) {
        if (Status s = graph->state_pool().reset_slot(slot); !s.ok()) {
            std::cerr << "calib-hessian: reset_slot failed: " << s.message << "\n";
            return 4;
        }
        magneto::qwen4::Qwen4SeqInput seq;
        seq.slot        = slot;
        seq.tokens      = std::span<const int32_t>(all_tokens.data() + uint64_t(si) * cli.calib_seq_len, cli.calib_seq_len);
        seq.pos0        = 0;
        seq.want_logits = false;
        seq.all_logits  = false;

        magneto::qwen4::Qwen4ForwardRequest req;
        req.seqs        = std::span<const magneto::qwen4::Qwen4SeqInput>(&seq, 1);
        req.force_eager = true;

        magneto::qwen4::Qwen4ForwardResult res;
        if (Status s = graph->forward_tokens(req, &res); !s.ok()) {
            std::cerr << "calib-hessian: forward_tokens failed on seq " << si << ": " << s.message << "\n";
            return 4;
        }
        if (((si + 1u) % 25u) == 0u || si + 1u == num_seqs) {
            const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            std::cout << "  seq " << (si + 1u) << " / " << num_seqs << " (" << std::fixed << std::setprecision(1)
                      << dt << "s elapsed)\n";
        }
    }

    if (Status s = graph->dump_hessians(cli.calib_out_dir); !s.ok()) {
        std::cerr << "calib-hessian: dump_hessians failed: " << s.message << "\n";
        return 4;
    }
    const double total_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::cout << "calib-hessian DONE (" << num_seqs << " seqs in " << std::fixed << std::setprecision(1)
              << total_s << "s) -> " << cli.calib_out_dir << "\n";
    return 0;
}
#else
int run_calib_hessian_mode(const BenchCli&) {
    std::cerr << "calib-hessian requires Qwen4Graph access\n";
    return 4;
}
#endif

// ============================================================================
// Subcommand 3: `golden-dump` (Exact Schema for `tools/verify_golden.py`)
// ============================================================================
int run_golden_dump(magneto::Engine& engine, const BenchCli& cli) {
    std::vector<std::vector<int32_t>> prompts;
    if (!cli.golden_path.empty()) {
        prompts = read_golden_prompt_ids(cli.golden_path);
    } else if (!cli.prompt_ids.empty()) {
        prompts.push_back(cli.prompt_ids);
    } else {
        std::cerr << "Specify --golden <top20.safetensors> or --prompt-ids 1,2,3 for golden-dump\n";
        return 2;
    }

    std::ostringstream json;
    json << "{\n  \"golden\": \"" << json_escape(cli.golden_path) << "\",\n  \"prompts\": [\n";
    for (size_t i = 0; i < prompts.size(); ++i) {
        magneto::PromptLogprobsResult res;
        const magneto::Status st = engine.eval_prompt_logprobs(prompts[i], cli.top_k, &res);
        if (!st.ok()) {
            std::cerr << "eval_prompt_logprobs failed on prompt " << i << ": " << st.message << "\n";
            return 5;
        }
        std::cout << "prompt_" << i << " tokens=" << res.prompt_token_ids.size()
                  << " eval_ms=" << std::fixed << std::setprecision(2) << res.eval_ms << "\n";

        if (i > 0) json << ",\n";
        json << "    {\"name\":\"prompt_" << i << "\",\"row_offset\":1,\"eval_ms\":" << res.eval_ms
             << ",\"rows\":[\n";
        for (size_t r = 0; r < res.rows.size(); ++r) {
            if (r > 0) json << ",\n";
            if (res.rows[r].empty()) {
                json << "      null";
            } else {
                json << "      {";
                for (size_t k = 0; k < res.rows[r].size(); ++k) {
                    if (k > 0) json << ",";
                    const float lp = res.rows[r][k].logprob;
                    json << "\"" << res.rows[r][k].token_id << "\":";
                    if (std::isfinite(lp)) {
                        json << std::setprecision(7) << lp;
                    } else {
                        json << "\"nan\"";
                    }
                }
                json << "}";
            }
        }
        json << "\n    ]}";
    }
    json << "\n  ]\n}\n";

    if (!cli.json_out.empty()) {
        write_json_file(cli.json_out, json.str());
    } else {
        std::cout << json.str();
    }
    return 0;
}

// ============================================================================
// Subcommands 4 & 5: `decode-bench`, `prefill-bench`, `speed`, and `--abba`
// ============================================================================
int run_speed_abba(magneto::Engine& engine, const BenchCli& cli, const PromptBuilder& pb) {
    magneto::SamplingParams sp;
    sp.temperature = cli.temperature;
    sp.seed        = cli.seed;
    sp.has_seed    = true;
    sp.max_tokens  = cli.gen_tokens;
    sp.min_tokens  = cli.gen_tokens;
    sp.ignore_eos  = true;

    std::ostringstream json;
    json << "{\n  \"mode\": \"abba\",\n"
         << "  \"prompt_style\": \"" << json_escape(pb.style()) << "\",\n"
         << "  \"same_prompt\": " << (cli.same_prompt ? "true" : "false") << ",\n"
         << "  \"hip_graphs\": "
         << (cli.engine_cfg.use_hip_graphs ? "true" : "false")
         << ",\n  \"abba_records\": [\n";
    uint64_t req_id = 1;
    bool first = true;

    const char arms[4] = {'A', 'B', 'B', 'A'};
    for (uint32_t cyc = 0; cyc < cli.cycles; ++cyc) {
        for (uint32_t slot = 0; slot < 4u; ++slot) {
            const char arm        = arms[slot];
            const bool spec_on    = (arm == 'A') ? cli.arm_a_spec : cli.arm_b_spec;
            const bool screen_on  = (arm == 'A') ? cli.arm_a_screen : cli.arm_b_screen;
            const float cut_val   = (arm == 'A') ? cli.arm_a_cut : cli.arm_b_cut;

            const magneto::Status flag_st = engine.set_runtime_ab_flags(spec_on, screen_on, cut_val);
            if (!flag_st.ok()) {
                std::cerr << "set_runtime_ab_flags failed: " << flag_st.message << "\n";
                return 4;
            }
            auto prompt = pb.make_prompt(cli.abba_prompt_tokens, cli.seed + req_id * 17ULL);
            const RunOutcome r = run_sync_request(engine, req_id++, std::move(prompt), sp);
            if (r.finish == magneto::FinishReason::Error) {
                std::cerr << "ABBA request failed: " << r.error << "\n";
                return 5;
            }
            const SpecTelemetry st = compute_spec_telemetry(
                r.metrics.spec_proposed, r.metrics.spec_accepted, r.metrics.spec_steps);

            std::cout << "cycle=" << cyc << (cyc == 0 ? " (warmup)" : "")
                      << " arm=" << arm
                      << " ttft=" << std::fixed << std::setprecision(2) << r.ttft_ms << "ms"
                      << " prefill=" << std::setprecision(1) << r.prefill_tok_s << "tok/s"
                      << " decode=" << r.decode_tok_s << "tok/s"
                      << " spec_acc=" << st.spec_accepted << "/" << st.spec_proposed
                      << " eff_tok_step=" << std::setprecision(2) << st.effective_tok_per_step << "\n";

            if (!first) json << ",\n";
            first = false;
            json << "    {\"cycle\":" << cyc
                 << ",\"arm\":\"" << arm << "\""
                 << ",\"regime\":\"" << (cyc == 0 ? "warmup" : "measured") << "\""
                 << ",\"ttft_ms\":" << r.ttft_ms
                 << ",\"prefill_tok_s\":" << r.prefill_tok_s
                 << ",\"decode_tok_s\":" << r.decode_tok_s
                 << ",\"generated_tokens\":" << r.generated_tokens
                 << ",\"spec_proposed\":" << st.spec_proposed
                 << ",\"spec_accepted\":" << st.spec_accepted
                 << ",\"spec_steps\":" << st.spec_steps
                 << ",\"effective_tok_per_step\":" << st.effective_tok_per_step << "}";
        }
    }
    json << "\n  ]\n}\n";
    write_json_file(cli.json_out, json.str());
    return 0;
}

int run_speed_sweep(magneto::Engine& engine, const BenchCli& cli, const PromptBuilder& pb) {
    magneto::SamplingParams sp;
    sp.temperature = cli.temperature;
    sp.seed        = cli.seed;
    sp.has_seed    = true;
    sp.max_tokens  = cli.gen_tokens;
    sp.min_tokens  = cli.gen_tokens;
    sp.ignore_eos  = true;

    const auto info = engine.server_info();
    const uint32_t active_max_b = magneto::InklingGraph::resolve_batch_dflash_max_b();
    const uint32_t active_k_ov  = magneto::InklingGraph::resolve_batch_dflash_k_override();
    std::cout << "BENCH config mode=" << cli.mode
              << " tier=" << info.weight_tier
              << " kv=" << info.kv_dtype
              << " spec=" << info.spec_mode
              << " hip_graphs=" << (info.hip_graphs_enabled ? "on" : "off")
              << " prefill_chunk=" << info.prefill_chunk
              << " max_model_len=" << info.max_model_len
              << " batch_dflash_max_b=" << active_max_b
              << " batch_dflash_k=" << active_k_ov
              << " stagger_ms=" << std::fixed << std::setprecision(2) << cli.stagger_ms
              << " prompt_style=" << pb.style()
              << " same_prompt=" << (cli.same_prompt ? 1 : 0);
    if (!pb.tokenizer_dir().empty()) {
        std::cout << " tokenizer=" << pb.tokenizer_dir();
    }
    std::cout << "\n";

    std::ostringstream json;
    json << "{\n"
         << "  \"mode\": \"" << json_escape(cli.mode) << "\",\n"
         << "  \"device\": \"" << json_escape(info.device_name) << "\",\n"
         << "  \"gcn_arch\": \"" << json_escape(info.gcn_arch) << "\",\n"
         << "  \"weight_tier\": \"" << json_escape(info.weight_tier) << "\",\n"
         << "  \"kv_dtype\": \"" << json_escape(info.kv_dtype) << "\",\n"
         << "  \"spec_mode\": \"" << json_escape(info.spec_mode) << "\",\n"
         << "  \"prompt_style\": \"" << json_escape(pb.style()) << "\",\n"
         << "  \"same_prompt\": " << (cli.same_prompt ? "true" : "false") << ",\n"
         << "  \"prefill_chunk\": " << info.prefill_chunk << ",\n"
         << "  \"max_model_len\": " << info.max_model_len << ",\n"
         << "  \"batch_dflash_max_b\": " << active_max_b << ",\n"
         << "  \"batch_dflash_k_override\": " << active_k_ov << ",\n"
         << "  \"stagger_ms\": " << cli.stagger_ms << ",\n"
         << "  \"hip_graphs\": " << (info.hip_graphs_enabled ? "true" : "false") << ",\n"
         << "  \"runs\": [\n";

    std::ostringstream summary_json;
    summary_json << "  \"summary\": [\n";
    std::ostringstream conc_json;
    conc_json << "  \"batch_runs\": [\n";

    uint64_t req_id = 1;
    bool first = true, first_sum = true, first_conc = true;

    const bool run_single =
        std::find(cli.batches.begin(), cli.batches.end(), 1u) != cli.batches.end();

    if (run_single) {
        for (const uint32_t sz : cli.sizes) {
            if (sz >= cli.engine_cfg.max_model_len) continue;
            double burst_ttft_ms = 0.0, burst_prefill = 0.0, burst_decode = 0.0;
            double sust_ttft_sum = 0.0, sust_prefill_sum = 0.0, sust_decode_sum = 0.0;
            uint32_t sust_cnt = 0u;
            uint64_t tot_prop = 0, tot_acc = 0, tot_steps = 0;

            for (uint32_t rep = 0; rep <= cli.reps; ++rep) {
                auto prompt = pb.make_prompt(sz, cli.seed + req_id * 101ULL);
                const auto pre_snap = engine.metrics_snapshot();
                const RunOutcome r = run_sync_request(engine, req_id++, std::move(prompt), sp);
                if (r.finish == magneto::FinishReason::Error) {
                    std::cerr << "Benchmark request failed (size=" << sz << "): " << r.error << "\n";
                    return 5;
                }
                const bool is_warmup = (rep == 0u);
                const char* regime = (rep <= 1u) ? "burst" : "sustained";
                const SpecTelemetry st = compute_spec_telemetry(
                    r.metrics.spec_proposed, r.metrics.spec_accepted, r.metrics.spec_steps);
                const auto snap = engine.metrics_snapshot();
                const uint64_t dh = (snap.hip_graph_hits_total >= pre_snap.hip_graph_hits_total)
                                        ? (snap.hip_graph_hits_total - pre_snap.hip_graph_hits_total) : 0ULL;
                const uint64_t dm = (snap.hip_graph_misses_total >= pre_snap.hip_graph_misses_total)
                                        ? (snap.hip_graph_misses_total - pre_snap.hip_graph_misses_total) : 0ULL;
                const double hit_pct = (dh + dm > 0ULL)
                                           ? (100.0 * static_cast<double>(dh) / static_cast<double>(dh + dm))
                                           : 100.0;

                std::cout << "size=" << sz << " batch=1 rep=" << rep << (is_warmup ? " (warmup)" : "")
                          << " [" << regime << "]"
                          << " ttft=" << std::fixed << std::setprecision(2) << r.ttft_ms << "ms"
                          << " prefill=" << std::setprecision(1) << r.prefill_tok_s << "tok/s"
                          << " decode=" << r.decode_tok_s << "tok/s"
                          << " accept_len=" << std::setprecision(2) << st.effective_tok_per_step
                          << " hip_graph=" << dh << "/" << (dh + dm)
                          << " (" << std::setprecision(1) << hit_pct << "%)"
                          << " spec_acc=" << st.spec_accepted << "/" << st.spec_proposed << "\n";

                if (!is_warmup) {
                    if (rep == 1u) {
                        burst_ttft_ms = r.ttft_ms;
                        burst_prefill = r.prefill_tok_s;
                        burst_decode  = r.decode_tok_s;
                    } else {
                        sust_ttft_sum    += r.ttft_ms;
                        sust_prefill_sum += r.prefill_tok_s;
                        sust_decode_sum  += r.decode_tok_s;
                        ++sust_cnt;
                    }
                    tot_prop  += st.spec_proposed;
                    tot_acc   += st.spec_accepted;
                    tot_steps += st.spec_steps;

                    if (!first) json << ",\n";
                    first = false;
                    json << "    {\"prompt_tokens\":" << sz
                         << ",\"batch\":1,\"rep\":" << rep
                         << ",\"regime\":\"" << regime << "\""
                         << ",\"ttft_ms\":" << r.ttft_ms
                         << ",\"prefill_tok_s\":" << r.prefill_tok_s
                         << ",\"decode_tok_s\":" << r.decode_tok_s
                         << ",\"generated_tokens\":" << r.generated_tokens
                         << ",\"hip_graph_hits\":" << snap.hip_graph_hits_total
                         << ",\"hip_graph_misses\":" << snap.hip_graph_misses_total
                         << ",\"hip_graph_delta_hits\":" << dh
                         << ",\"hip_graph_delta_misses\":" << dm
                         << ",\"hip_graph_hit_pct\":" << hit_pct
                         << ",\"spec_proposed\":" << st.spec_proposed
                         << ",\"spec_accepted\":" << st.spec_accepted
                         << ",\"effective_tok_per_step\":" << st.effective_tok_per_step << "}";
                }
            }

            const double sust_ttft    = (sust_cnt > 0u) ? (sust_ttft_sum / sust_cnt) : burst_ttft_ms;
            const double sust_prefill = (sust_cnt > 0u) ? (sust_prefill_sum / sust_cnt) : burst_prefill;
            const double sust_decode  = (sust_cnt > 0u) ? (sust_decode_sum / sust_cnt) : burst_decode;
            const SpecTelemetry agg_st = compute_spec_telemetry(
                static_cast<uint32_t>(tot_prop),
                static_cast<uint32_t>(tot_acc),
                static_cast<uint32_t>(tot_steps));

            std::cout << "SUMMARY size=" << sz
                      << " burst_ttft=" << std::fixed << std::setprecision(2) << burst_ttft_ms << "ms"
                      << " sust_ttft=" << sust_ttft << "ms"
                      << " burst_prefill=" << std::setprecision(1) << burst_prefill << "tok/s"
                      << " sust_prefill=" << sust_prefill << "tok/s"
                      << " burst_decode=" << burst_decode << "tok/s"
                      << " sust_decode=" << sust_decode << "tok/s"
                      << " accept_len=" << std::setprecision(2) << agg_st.effective_tok_per_step << "\n";

            if (!first_sum) summary_json << ",\n";
            first_sum = false;
            summary_json << "    {\"prompt_tokens\":" << sz
                         << ",\"burst_ttft_ms\":" << burst_ttft_ms
                         << ",\"sustained_ttft_ms\":" << sust_ttft
                         << ",\"burst_prefill_tok_s\":" << burst_prefill
                         << ",\"sustained_prefill_tok_s\":" << sust_prefill
                         << ",\"burst_decode_tok_s\":" << burst_decode
                         << ",\"sustained_decode_tok_s\":" << sust_decode
                         << ",\"effective_tok_per_step\":" << agg_st.effective_tok_per_step << "}";
        }
    }

    // Batched / concurrent sweeps (`--batch 4,16`) — all B requests submitted together in one tight burst
    // (or staggered via `--stagger-ms`); reports both `e2e_tok_s` and post-prefill `pure_decode_tok_s`!
    for (const uint32_t batch : cli.batches) {
        if (batch <= 1u) continue;
        for (const uint32_t sz : cli.sizes) {
            if (sz >= cli.engine_cfg.max_model_len) continue;
            double sum_mean_ttft = 0.0, sum_max_ttft = 0.0, sum_pure_dec = 0.0, sum_e2e = 0.0;
            uint64_t sum_dh = 0ULL, sum_dm = 0ULL;
            uint64_t b_prop = 0ULL, b_acc = 0ULL, b_steps = 0ULL;
            uint32_t meas_reps = 0u;

            for (uint32_t rep = 0; rep <= cli.reps; ++rep) {
                std::vector<std::vector<int32_t>> prompts;
                prompts.reserve(batch);
                for (uint32_t s = 0; s < batch; ++s) {
                    const uint64_t seed_s = cli.same_prompt ? (cli.seed + rep * 9973ULL) : (cli.seed + (req_id + s) * 131ULL);
                    prompts.push_back(pb.make_prompt(sz, seed_s));
                }

                const auto pre_bsnap = engine.metrics_snapshot();
                const BatchOutcome bo = run_batch_requests(engine, req_id, std::move(prompts), sp, cli.stagger_ms);
                if (!bo.ok) {
                    std::cerr << "Batch request failed (batch=" << batch << " size=" << sz
                              << "): " << bo.error << "\n";
                    return 5;
                }
                const bool is_warmup = (rep == 0u);
                const auto bsnap = engine.metrics_snapshot();
                const uint64_t dh = (bsnap.hip_graph_hits_total >= pre_bsnap.hip_graph_hits_total)
                                        ? (bsnap.hip_graph_hits_total - pre_bsnap.hip_graph_hits_total) : 0ULL;
                const uint64_t dm = (bsnap.hip_graph_misses_total >= pre_bsnap.hip_graph_misses_total)
                                        ? (bsnap.hip_graph_misses_total - pre_bsnap.hip_graph_misses_total) : 0ULL;
                const double hit_pct = (dh + dm > 0ULL)
                                           ? (100.0 * static_cast<double>(dh) / static_cast<double>(dh + dm))
                                           : 100.0;

                std::cout << "batch=" << batch << " size=" << sz << " rep=" << rep
                          << (is_warmup ? " (warmup)" : "")
                          << " mean_ttft=" << std::fixed << std::setprecision(2) << bo.mean_ttft_ms << "ms"
                          << " max_ttft=" << bo.max_ttft_ms << "ms"
                          << " dec_ms=" << bo.decode_wall_ms << "ms"
                          << " stream_decode=" << std::setprecision(1) << bo.mean_stream_dec << "tok/s"
                          << " pure_decode=" << bo.agg_decode_tok_s << "tok/s"
                          << " e2e=" << bo.e2e_tok_s << "tok/s"
                          << " accept_len=" << std::setprecision(2) << bo.spec.effective_tok_per_step
                          << " hip_graph=" << dh << "/" << (dh + dm)
                          << " (" << std::setprecision(1) << hit_pct << "%)"
                          << " spec_acc=" << bo.spec.spec_accepted << "/" << bo.spec.spec_proposed << "\n";

                if (!is_warmup) {
                    sum_mean_ttft += bo.mean_ttft_ms;
                    sum_max_ttft  += bo.max_ttft_ms;
                    sum_pure_dec  += bo.agg_decode_tok_s;
                    sum_e2e       += bo.e2e_tok_s;
                    sum_dh        += dh;
                    sum_dm        += dm;
                    b_prop        += bo.spec.spec_proposed;
                    b_acc         += bo.spec.spec_accepted;
                    b_steps       += bo.spec.spec_steps;
                    ++meas_reps;

                    if (!first_conc) conc_json << ",\n";
                    first_conc = false;
                    conc_json << "    {\"batch\":" << batch
                              << ",\"prompt_tokens\":" << sz
                              << ",\"rep\":" << rep
                              << ",\"wall_ms\":" << bo.wall_ms
                              << ",\"decode_wall_ms\":" << bo.decode_wall_ms
                              << ",\"decode_window_tokens\":" << bo.decode_window_tokens
                              << ",\"mean_ttft_ms\":" << bo.mean_ttft_ms
                              << ",\"max_ttft_ms\":" << bo.max_ttft_ms
                              << ",\"mean_stream_decode_tok_s\":" << bo.mean_stream_dec
                              << ",\"agg_decode_tok_s\":" << bo.agg_decode_tok_s
                              << ",\"pure_decode_tok_s\":" << bo.agg_decode_tok_s
                              << ",\"e2e_tok_s\":" << bo.e2e_tok_s
                              << ",\"total_generated_tokens\":" << bo.total_gen
                              << ",\"hip_graph_hits\":" << bsnap.hip_graph_hits_total
                              << ",\"hip_graph_misses\":" << bsnap.hip_graph_misses_total
                              << ",\"hip_graph_delta_hits\":" << dh
                              << ",\"hip_graph_delta_misses\":" << dm
                              << ",\"hip_graph_hit_pct\":" << hit_pct
                              << ",\"spec_proposed\":" << bo.spec.spec_proposed
                              << ",\"spec_accepted\":" << bo.spec.spec_accepted
                              << ",\"effective_tok_per_step\":" << bo.spec.effective_tok_per_step << "}";
                }
            }

            if (meas_reps > 0u) {
                const SpecTelemetry b_agg = compute_spec_telemetry(
                    static_cast<uint32_t>(b_prop), static_cast<uint32_t>(b_acc), static_cast<uint32_t>(b_steps));
                const double agg_hit_pct = (sum_dh + sum_dm > 0ULL)
                                               ? (100.0 * static_cast<double>(sum_dh) / static_cast<double>(sum_dh + sum_dm))
                                               : 100.0;
                std::cout << "BATCH_SUMMARY batch=" << batch << " size=" << sz
                          << " max_b=" << active_max_b
                          << " k_ov=" << active_k_ov
                          << " mean_ttft=" << std::fixed << std::setprecision(2) << (sum_mean_ttft / meas_reps) << "ms"
                          << " max_ttft=" << (sum_max_ttft / meas_reps) << "ms"
                          << " pure_decode=" << std::setprecision(1) << (sum_pure_dec / meas_reps) << "tok/s"
                          << " e2e=" << (sum_e2e / meas_reps) << "tok/s"
                          << " accept_len=" << std::setprecision(2) << b_agg.effective_tok_per_step
                          << " hip_graph_hit_pct=" << std::setprecision(1) << agg_hit_pct << "%\n";
            }
        }
    }

    const auto final_snap = engine.metrics_snapshot();
    summary_json << "\n  ]";
    conc_json << "\n  ]";
    json << "\n  ],\n"
         << summary_json.str() << ",\n"
         << conc_json.str() << ",\n"
         << "  \"vram_used_bytes\": " << final_snap.vram_used_bytes << ",\n"
         << "  \"vram_total_bytes\": " << final_snap.vram_total_bytes << ",\n"
         << "  \"hip_graph_hits_total\": " << final_snap.hip_graph_hits_total << ",\n"
         << "  \"hip_graph_misses_total\": " << final_snap.hip_graph_misses_total << "\n"
         << "}\n";
    write_json_file(cli.json_out, json.str());
    return 0;
}

// ============================================================================
// Subcommand 6: `parity-check` — 100% Bitwise T=0 `spec=off == spec=dflash`
// ============================================================================
int run_parity_check(magneto::Engine& engine, const BenchCli& cli, const PromptBuilder& pb) {
    const auto info = engine.server_info();
    magneto::SamplingParams sp;
    sp.temperature = 0.0f;
    sp.seed        = cli.seed;
    sp.has_seed    = true;
    sp.max_tokens  = cli.gen_tokens;
    sp.min_tokens  = cli.gen_tokens;
    sp.ignore_eos  = true;

    const bool use_hs = cli.engine_cfg.spec.enable_head_screen;
    bool all_passed = true;
    uint64_t req_id = 1;

    std::ostringstream json;
    json << "{\n"
         << "  \"mode\": \"parity-check\",\n"
         << "  \"weight_tier\": \"" << json_escape(info.weight_tier) << "\",\n"
         << "  \"kv_dtype\": \"" << json_escape(info.kv_dtype) << "\",\n"
         << "  \"spec_mode\": \"" << json_escape(info.spec_mode) << "\",\n"
         << "  \"dflash_model\": \"" << json_escape(info.dflash_model) << "\",\n"
         << "  \"prompt_style\": \"" << json_escape(pb.style()) << "\",\n"
         << "  \"same_prompt\": " << (cli.same_prompt ? "true" : "false") << ",\n"
         << "  \"gen_tokens\": " << cli.gen_tokens << ",\n"
         << "  \"contexts\": [\n";

    bool first = true;
    for (const uint32_t batch : cli.batches) {
        for (const uint32_t sz : cli.sizes) {
            if (sz >= cli.engine_cfg.max_model_len) continue;

            if (batch <= 1u) {
                const auto prompt = pb.make_prompt(sz, cli.seed + static_cast<uint64_t>(sz) * 31ULL);

                // Pass A: T=0 plain decode (`spec=off`)
                magneto::Status fst = engine.set_runtime_ab_flags(/*spec_enabled=*/false, use_hs, -1.0f);
                if (!fst.ok()) {
                    std::cerr << "parity-check: set_runtime_ab_flags(off) failed: " << fst.message << "\n";
                    return 4;
                }
                const RunOutcome plain = run_sync_request(engine, req_id++, prompt, sp);
                if (plain.finish == magneto::FinishReason::Error) {
                    std::cerr << "parity-check plain request failed (ctx=" << sz << "): " << plain.error << "\n";
                    return 5;
                }

                // Pass B: T=0 speculative decode (`spec=dflash` / `dflash-tree` / `cascade`)
                fst = engine.set_runtime_ab_flags(/*spec_enabled=*/true, use_hs, -1.0f);
                if (!fst.ok()) {
                    std::cerr << "parity-check: set_runtime_ab_flags(on) failed: " << fst.message << "\n";
                    return 4;
                }
                const RunOutcome spec = run_sync_request(engine, req_id++, prompt, sp);
                if (spec.finish == magneto::FinishReason::Error) {
                    std::cerr << "parity-check spec request failed (ctx=" << sz << "): " << spec.error << "\n";
                    return 5;
                }

                const size_t n_cmp = std::min(plain.token_ids.size(), spec.token_ids.size());
                size_t matches = 0;
                int64_t first_mismatch = -1;
                for (size_t i = 0; i < n_cmp; ++i) {
                    if (plain.token_ids[i] == spec.token_ids[i]) {
                        ++matches;
                    } else if (first_mismatch < 0) {
                        first_mismatch = static_cast<int64_t>(i);
                    }
                }
                const bool ok = (plain.token_ids.size() == cli.gen_tokens) &&
                                (spec.token_ids.size() == plain.token_ids.size()) &&
                                (matches == plain.token_ids.size());
                if (!ok) all_passed = false;

                const SpecTelemetry st = compute_spec_telemetry(
                    spec.metrics.spec_proposed, spec.metrics.spec_accepted, spec.metrics.spec_steps);
                const double speedup = (plain.decode_tok_s > 0.0) ? (spec.decode_tok_s / plain.decode_tok_s) : 0.0;

                std::cout << "PARITY batch=1 ctx=" << sz
                          << " [" << (ok ? "PASS" : "FAIL") << "]"
                          << " match=" << matches << "/" << plain.token_ids.size()
                          << " plain=" << std::fixed << std::setprecision(1) << plain.decode_tok_s << "tok/s"
                          << " spec=" << spec.decode_tok_s << "tok/s"
                          << " speedup=" << std::setprecision(2) << speedup << "x"
                          << " accept_len=" << st.effective_tok_per_step
                          << " spec_acc=" << st.spec_accepted << "/" << st.spec_proposed;
                if (!ok) {
                    std::cout << " first_mismatch=" << first_mismatch;
                    if (first_mismatch >= 0 && static_cast<size_t>(first_mismatch) < n_cmp) {
                        std::cout << " (plain=" << plain.token_ids[static_cast<size_t>(first_mismatch)]
                                  << " vs spec=" << spec.token_ids[static_cast<size_t>(first_mismatch)] << ")";
                    }
                }
                std::cout << std::endl;

                if (!first) json << ",\n";
                first = false;
                json << "    {\"batch\":1,\"context\":" << sz
                     << ",\"passed\":" << (ok ? "true" : "false")
                     << ",\"matches\":" << matches
                     << ",\"total\":" << plain.token_ids.size()
                     << ",\"first_mismatch\":" << first_mismatch
                     << ",\"plain_decode_tok_s\":" << plain.decode_tok_s
                     << ",\"spec_decode_tok_s\":" << spec.decode_tok_s
                     << ",\"speedup\":" << speedup
                     << ",\"accept_len\":" << st.effective_tok_per_step
                     << ",\"spec_proposed\":" << st.spec_proposed
                     << ",\"spec_accepted\":" << st.spec_accepted
                     << ",\"spec_steps\":" << st.spec_steps << "}";
            } else {
                // Multi-slot batched parity check (`c = 4 / 16`: batched `spec=off` vs batched `spec=dflash` at T=0)
                std::vector<std::vector<int32_t>> prompts_a;
                prompts_a.reserve(batch);
                for (uint32_t s = 0u; s < batch; ++s) {
                    prompts_a.push_back(pb.make_prompt(sz, cli.seed + static_cast<uint64_t>(sz) * 31ULL + s * 131ULL));
                }
                auto prompts_b = prompts_a;

                magneto::Status fst = engine.set_runtime_ab_flags(/*spec_enabled=*/false, use_hs, -1.0f);
                if (!fst.ok()) {
                    std::cerr << "parity-check: set_runtime_ab_flags(off) failed: " << fst.message << "\n";
                    return 4;
                }
                const BatchOutcome plain_b = run_batch_requests(engine, req_id, std::move(prompts_a), sp);
                if (!plain_b.ok) {
                    std::cerr << "parity-check plain batch failed (batch=" << batch << " ctx=" << sz
                              << "): " << plain_b.error << "\n";
                    return 5;
                }

                fst = engine.set_runtime_ab_flags(/*spec_enabled=*/true, use_hs, -1.0f);
                if (!fst.ok()) {
                    std::cerr << "parity-check: set_runtime_ab_flags(on) failed: " << fst.message << "\n";
                    return 4;
                }
                const BatchOutcome spec_b = run_batch_requests(engine, req_id, std::move(prompts_b), sp);
                if (!spec_b.ok) {
                    std::cerr << "parity-check spec batch failed (batch=" << batch << " ctx=" << sz
                              << "): " << spec_b.error << "\n";
                    return 5;
                }

                size_t total_toks = 0u, total_matches = 0u, exact_slots = 0u;
                int64_t first_mismatch_slot = -1;
                int64_t first_mismatch_pos  = -1;
                for (uint32_t s = 0u; s < batch; ++s) {
                    const auto& pt = plain_b.slot_token_ids[s];
                    const auto& st_toks = spec_b.slot_token_ids[s];
                    const size_t n_cmp = std::min(pt.size(), st_toks.size());
                    size_t sm = 0u;
                    for (size_t i = 0u; i < n_cmp; ++i) {
                        if (pt[i] == st_toks[i]) {
                            ++sm;
                        } else if (first_mismatch_slot < 0) {
                            first_mismatch_slot = static_cast<int64_t>(s);
                            first_mismatch_pos  = static_cast<int64_t>(i);
                        }
                    }
                    total_toks    += pt.size();
                    total_matches += sm;
                    if (pt.size() == cli.gen_tokens && st_toks.size() == pt.size() && sm == pt.size()) {
                        ++exact_slots;
                    }
                }
                const bool ok = (exact_slots == batch);
                if (!ok) all_passed = false;

                const double speedup = (plain_b.agg_decode_tok_s > 0.0)
                                           ? (spec_b.agg_decode_tok_s / plain_b.agg_decode_tok_s)
                                           : 0.0;
                std::cout << "PARITY batch=" << batch << " ctx=" << sz
                          << " [" << (ok ? "PASS" : "FAIL") << "]"
                          << " slots=" << exact_slots << "/" << batch
                          << " match=" << total_matches << "/" << total_toks
                          << " plain_agg=" << std::fixed << std::setprecision(1) << plain_b.agg_decode_tok_s << "tok/s"
                          << " spec_agg=" << spec_b.agg_decode_tok_s << "tok/s"
                          << " speedup=" << std::setprecision(2) << speedup << "x"
                          << " accept_len=" << spec_b.spec.effective_tok_per_step
                          << " spec_acc=" << spec_b.spec.spec_accepted << "/" << spec_b.spec.spec_proposed;
                if (!ok && first_mismatch_slot >= 0) {
                    std::cout << " first_mismatch=(slot=" << first_mismatch_slot
                              << ",pos=" << first_mismatch_pos << ")";
                }
                std::cout << std::endl;

                if (!first) json << ",\n";
                first = false;
                json << "    {\"batch\":" << batch << ",\"context\":" << sz
                     << ",\"passed\":" << (ok ? "true" : "false")
                     << ",\"exact_slots\":" << exact_slots
                     << ",\"matches\":" << total_matches
                     << ",\"total\":" << total_toks
                     << ",\"first_mismatch_slot\":" << first_mismatch_slot
                     << ",\"first_mismatch\":" << first_mismatch_pos
                     << ",\"plain_agg_decode_tok_s\":" << plain_b.agg_decode_tok_s
                     << ",\"spec_agg_decode_tok_s\":" << spec_b.agg_decode_tok_s
                     << ",\"speedup\":" << speedup
                     << ",\"accept_len\":" << spec_b.spec.effective_tok_per_step
                     << ",\"spec_proposed\":" << spec_b.spec.spec_proposed
                     << ",\"spec_accepted\":" << spec_b.spec.spec_accepted
                     << ",\"spec_steps\":" << spec_b.spec.spec_steps << "}";
            }
        }
    }

    json << "\n  ],\n  \"passed\": " << (all_passed ? "true" : "false") << "\n}\n";
    write_json_file(cli.json_out, json.str());

    std::cout << "PARITY-CHECK OVERALL: " << (all_passed ? "PASS (100% bitwise exact)" : "FAIL") << "\n";
    return all_passed ? 0 : 6;
}

int run_g0_smoke(magneto::Engine& engine, const PromptBuilder& pb) {
    magneto::SamplingParams sp;
    sp.temperature = 0.0f;
    sp.max_tokens  = 16;
    sp.min_tokens  = 1;
    auto prompt = pb.make_prompt(32, 7);
    const RunOutcome r = run_sync_request(engine, 1, std::move(prompt), sp);
    if (r.finish == magneto::FinishReason::Error || r.generated_tokens == 0u) {
        std::cerr << "G0 smoke generation failed: " << r.error << "\n";
        return 5;
    }
    const auto info = engine.server_info();
    const auto snap = engine.metrics_snapshot();
    std::cout << "G0 SMOKE PASS model=" << info.model_id
              << " device=\"" << info.device_name << "\" (" << info.gcn_arch << ")"
              << " tier=" << info.weight_tier
              << " gen=" << r.generated_tokens
              << " decode_tok_s=" << std::fixed << std::setprecision(1) << r.decode_tok_s
              << " vram_gib=" << std::setprecision(2)
              << (static_cast<double>(snap.vram_used_bytes) / static_cast<double>(1ULL << 30))
              << " hip_graph=" << snap.hip_graph_hits_total << "/"
              << (snap.hip_graph_hits_total + snap.hip_graph_misses_total)
              << " gpu_steps=" << snap.gpu_step_count << "\n";
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    magneto::inkling2::register_model(magneto::ModelRegistry::global());
    magneto::qwen4::register_model(magneto::ModelRegistry::global());
    magneto::nemochonk::register_model(magneto::ModelRegistry::global());
    magneto::muse_glimmer::register_model(magneto::ModelRegistry::global());
    try {
        BenchCli cli = parse_cli(argc, argv);
        if (cli.mode == "info") {
            return run_info_mode(cli.engine_cfg.model_path);
        }
        if (cli.mode == "fitq-check") {
            magneto::FitqOpenOptions fopts;
            fopts.allow_partial = true;
            fopts.verify_payload_sha256 = true;
            magneto::FitqFile f = magneto::FitqFile::open(cli.engine_cfg.model_path, fopts);
            std::cout << "FITQ-CHECK PASS file=" << f.file_path()
                      << " bytes=" << f.file_bytes()
                      << " snapshot=" << f.snapshot()
                      << " route=" << f.activation_route()
                      << " tensors=" << f.tensors().size()
                      << " skipped=" << f.skipped_records().size()
                      << " weights_sha256=" << f.weights_sha256().substr(0, 16) << "...\n";
            return 0;
        }
        if (cli.mode == "fitq-bench") {
            return magneto::run_fitq_gpu_benchmark(cli.engine_cfg.device_id);
        }
        if (cli.mode == "qwen4-check" || (cli.mode == "tiny-check" && tiny_check_targets_qwen4(cli))) {
            return run_qwen4_check_mode(cli);
        }
        if (cli.mode == "calib-hessian") {
            return run_calib_hessian_mode(cli);
        }
        if (cli.mode == "tiny-check") {
            return run_tiny_check_mode(cli);
        }

        PromptBuilder pb;
        pb.init(cli.engine_cfg.tokenizer_dir, cli.engine_cfg.model_path, cli.prompt_style);
        if (!bench_fixed_prompt_text(cli.prompt_style).empty()) {
            // A fixed prompt silently replaced by synthetic filler would benchmark something else entirely.
            if (pb.fixed_prompt_tokens() == 0u) {
                std::cerr << "--prompt-style " << cli.prompt_style
                          << " needs the model's tokenizer (pass --tokenizer-dir); none could be loaded\n";
                return 2;
            }
            std::cerr << "[magneto-bench] prompt_style=" << cli.prompt_style << ": fixed " << pb.fixed_prompt_tokens()
                      << "-token prompt (--sizes values are labels only)\n";
        }

        std::unique_ptr<magneto::Engine> engine;
        const magneto::Status c_st = magneto::Engine::create(cli.engine_cfg, &engine);
        if (!c_st.ok() || !engine) {
            std::cerr << "Engine::create failed: " << c_st.message << "\n";
            return 4;
        }
        const magneto::Status s_st = engine->start();
        if (!s_st.ok()) {
            std::cerr << "Engine::start failed: " << s_st.message << "\n";
            return 4;
        }

        int rc = 0;
        if (cli.mode == "golden-dump") {
            rc = run_golden_dump(*engine, cli);
        } else if (cli.mode == "parity-check") {
            rc = run_parity_check(*engine, cli, pb);
        } else if (cli.mode == "decode-bench" || cli.mode == "prefill-bench" || cli.mode == "speed") {
            rc = cli.abba ? run_speed_abba(*engine, cli, pb) : run_speed_sweep(*engine, cli, pb);
        } else if (cli.mode == "g0") {
            rc = run_g0_smoke(*engine, pb);
        } else {
            std::cerr << "Unknown subcommand/mode: " << cli.mode << "\n";
            rc = 2;
        }

        engine->stop();
        return rc;
    } catch (const std::exception& ex) {
        std::cerr << "magneto-bench error: " << ex.what() << "\n";
        return 2;
    }
}
