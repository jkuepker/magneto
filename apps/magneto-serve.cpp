// apps/magneto-serve.cpp — Native C++20 `magneto-serve` OpenAI/SSE HTTP Server CLI
//
// Zero-Python, zero-GC serving entrypoint targeting AMD Radeon AI PRO R9700 (`gfx1201`, ROCm/HIP).
// Wires `Tokenizer`, `Engine`, `OpenAiApiHandler`, and Linux `epoll`+`eventfd` `HttpServer`
// with async-signal-safe `sigaction` + self-pipe SIGINT/SIGTERM shutdown.

#include "magneto/engine.hpp"
#include "magneto/model.hpp"
#include "magneto/tokenizer.hpp"
#include "inkling2/constants.hpp"
#include "inkling2/register_model.hpp"
#include "muse_glimmer/muse_glimmer_tokenizer.hpp"
#include "muse_glimmer/register_model.hpp"
#include "nemochonk/nemochonk_tokenizer.hpp"
#include "nemochonk/register_model.hpp"
#include "qwen4/qwen4_tokenizer.hpp"
#include "qwen4/register_model.hpp"
#include "../core/runtime/dp_router_engine.hpp"
#include "../core/server/server_internal.hpp"

#include <fmt/format.h>

#include <cerrno>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <poll.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <filesystem>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <unordered_set>
#include <vector>

namespace {

constexpr const char* kMagnetoServeVersion = "0.1.0";

std::atomic<bool> g_shutdown_requested{false};
std::atomic<int>  g_shutdown_signal{0};
int               g_sig_pipe[2] = {-1, -1};

void handle_signal(int sig) {
    const int saved_errno = errno;
    g_shutdown_signal.store(sig, std::memory_order_relaxed);
    g_shutdown_requested.store(true, std::memory_order_release);
    if (g_sig_pipe[1] >= 0) {
        const uint8_t wake = 1u;
        const ssize_t ignored = ::write(g_sig_pipe[1], &wake, sizeof(wake));
        (void)ignored;
    }
    errno = saved_errno;
}

const char* signal_name(int sig) noexcept {
    switch (sig) {
        case SIGINT:  return "SIGINT";
        case SIGTERM: return "SIGTERM";
        default:      return "SIGNAL";
    }
}

const char* spec_mode_str(magneto::SpecMode m) noexcept {
    switch (m) {
        case magneto::SpecMode::Off:         return "off";
        case magneto::SpecMode::SuffixOnly:  return "suffix";
        case magneto::SpecMode::DSpark:      return "dspark";
        case magneto::SpecMode::Cascade:     return "cascade";
        case magneto::SpecMode::DFlash2:     return "dflash2";
        case magneto::SpecMode::DFlash2Tree: return "dflash2-tree";
        case magneto::SpecMode::Mtp:         return "mtp";
    }
    return "off";
}

const char* kv_dtype_str(magneto::KVDtype dt) noexcept {
    switch (dt) {
        case magneto::KVDtype::BF16:              return "bf16";
        case magneto::KVDtype::Q8_B32:            return "q8";
        case magneto::KVDtype::WHT_KQ8B16_VQ8B32: return "wht-q8";
        case magneto::KVDtype::WHT_KQ8B16_VQ4B32: return "wht-q4";
    }
    return "bf16";
}

void print_version() {
    fmt::print("magneto-serve {} (magneto multi-arch C++20/ROCm HIP: inkling2, qwen4, nemochonk, muse_glimmer; gfx1201)\n",
               kMagnetoServeVersion);
}

void print_usage(const char* argv0) {
    fmt::print(stderr,
        "Usage: {} --model <path> [options]\n"
        "\n"
        "Model & Runtime:\n"
        "  --model <path>              Path to packed .dynamo v1 bundle (required)\n"
        "  --tokenizer-dir <path>      Tokenizer directory (default: model dir, MAGNETO_TOKENIZER_DIR, or HF cache)\n"
        "  --served-model-name <name>  Model ID reported on /v1/models (default: inkling-2-mini; qwen4: Qwen/Qwen4-35B-A3B;\n"
        "                              nemochonk: mistralai/NemoChonk-Nano-95B-A7B-Preview)\n"
        "  --device <id>               ROCm/HIP GPU device index honoring HIP_VISIBLE_DEVICES (default: 0)\n"
        "  --devices <id0,id1,...>     Comma-separated GPU device IDs for multi-card data parallelism (DP=N)\n"
        "  --dp <N>                    Data-parallel replica count shorthand for --devices 0,1,...,N-1\n"
        "  --ep <1|2>                  Expert parallelism over a PCIe P2P GPU pair (default: 1)\n"
        "  --ep-peer-device <id>       EP rank-1 GPU (default: --device + 1)\n"
        "  --tp <1|2>                  Tensor parallelism over a PCIe P2P GPU pair (qwen4, nemochonk; default: 1)\n"
        "  --tp-peer-device <id>       TP rank-1 GPU (default: --device + 1)\n"
        "  --quant <tier>              Weight tier label: auto|native|p12|fp8attn|turbo|exl3 (default: auto)\n"
        "  --max-model-len <N>         Maximum context length in tokens (default: 65536)\n"
        "  --max-num-seqs <N>          Maximum concurrent sequences / --max-batch (default: 16)\n"
        "  --prefill-chunk <N>         Prefill chunk size (default: 2048)\n"
        "  --busy-chunk <N>            Prefill chunk size while decode active (default: 2048)\n"
        "  --kv-dtype <dtype>          KV cache dtype: bf16|fp8|q8|wht-q8|wht-q4 (default: bf16; fp8 = nemochonk)\n"
        "  --kv-budget-mb <MiB>        VRAM budget for KV pool in MiB; 0 = auto-size from free VRAM (default: 0)\n"
        "  --kv-page-tokens <N>        Tokens per paged full-attention KV block (default: 256)\n"
        "  --pinned-staging-mb <MiB>   Hard cap on hipHostMalloc pinned staging pool in MiB (default: 512)\n"
        "\n"
        "Speculative Decoding:\n"
        "  --spec <mode>               off|suffix|dflash|dflash-tree|dspark|cascade|mtp (mtp: qwen4 / nemochonk; default: off)\n"
        "  --dflash-model <dir>        Path to QAT DFlash2 directory (e.g. dflash2-nvfp4-qat/)\n"
        "  --dflash-k <N>              Max DFlash2 block-diffusion draft tokens (1..16)\n"
        "  --dflash-prec <prec>        DFlash2 precision label: nvfp4|bf16|int8|int4_g32 (default: nvfp4)\n"
        "  --dflash-tree [0|1]         Enable/disable DFlash2 tree verification\n"
        "  --no-dflash-tree            Disable DFlash2 tree verification (linear chain)\n"
        "  --draft-tier <tier>         bf16|fp8|nvfp4 (default: nvfp4)\n"
        "  --spec-k <N>                Max draft tokens (0..16, default: 7; --spec mtp: 1..3, default: 3)\n"
        "  --spec-cut <adaptive|float> Adaptive cutoff or fixed threshold in [0, 1] (default: adaptive)\n"
        "  --head-screen               Enable greedy exact FP8 unembed screen (default: on)\n"
        "  --no-head-screen            Disable greedy exact FP8 unembed screen\n"
        "\n"
        "Prefix Cache (RAM + O_DIRECT NVMe SSD):\n"
        "  --ssd-cache-dir <dir>       NVMe SSD radix/ring cache directory (empty = RAM-only)\n"
        "  --ssd-cache-gb <GiB>        Max SSD cache size in GiB (default: 64)\n"
        "  --ram-cache-gb <GiB>        Max unpinned L1 RAM radix cache in GiB (default: 8)\n"
        "  --ssd-io-threads <N>        O_DIRECT pread/pwrite worker threads (default: 4)\n"
        "  --no-prefix-cache           Disable radix prefix cache\n"
        "  --no-ring-snapshots         Disable prompt-boundary GPU SWA/conv ring snapshots\n"
        "\n"
        "HIP Kernels & Server Options:\n"
        "  --host <addr>               Listen address (default: 127.0.0.1)\n"
        "  --port <port>               Listen TCP port (default: 8080)\n"
        "  --hip-graphs                Enable HIP Graph capture/replay (default: on)\n"
        "  --no-hip-graphs             Disable HIP Graph capture/replay\n"
        "  --macro-fused               Enable macro-fused visit kernels (default: on)\n"
        "  --no-macro-fused            Use modular Phase 2 visit path\n"
        "  --strict-rows-exact         Enforce bitwise 1-row==R-row decode/verify exactness\n"
        "  --keep-unused-mtp           Load legacy mtp.* tensors even when DSpark is inactive\n"
        "  --fp8-wmma-moe              Opt-in FP8 WMMA MoE prefill (default: BF16 WMMA)\n"
        "  --no-unpack-ctrl-bf16       Keep loop controllers packed instead of unpacking to BF16\n"
        "  -V, --version               Print version and exit\n"
        "  -h, --help                  Show this help message and exit\n",
        argv0);
}

bool parse_i32(std::string_view sv, int32_t* out) {
    if (sv.empty()) return false;
    try {
        size_t pos = 0;
        std::string s(sv);
        long v = std::stol(s, &pos, 10);
        if (pos != s.size() || v < INT32_MIN || v > INT32_MAX) return false;
        *out = static_cast<int32_t>(v);
        return true;
    } catch (...) {
        return false;
    }
}

bool parse_u32(std::string_view sv, uint32_t* out) {
    if (sv.empty() || sv.front() == '-') return false;
    try {
        size_t pos = 0;
        std::string s(sv);
        unsigned long v = std::stoul(s, &pos, 10);
        if (pos != s.size() || v > UINT32_MAX) return false;
        *out = static_cast<uint32_t>(v);
        return true;
    } catch (...) {
        return false;
    }
}

bool parse_u64(std::string_view sv, uint64_t* out) {
    if (sv.empty() || sv.front() == '-') return false;
    try {
        size_t pos = 0;
        std::string s(sv);
        unsigned long long v = std::stoull(s, &pos, 10);
        if (pos != s.size()) return false;
        *out = static_cast<uint64_t>(v);
        return true;
    } catch (...) {
        return false;
    }
}

bool parse_f32(std::string_view sv, float* out) {
    if (sv.empty()) return false;
    try {
        size_t pos = 0;
        std::string s(sv);
        float v = std::stof(s, &pos);
        if (pos != s.size()) return false;
        *out = v;
        return true;
    } catch (...) {
        return false;
    }
}

std::filesystem::path resolve_hf_hub_dir() {
    if (const char* hub = std::getenv("HF_HUB_CACHE"); hub && hub[0] != '\0') {
        return std::filesystem::path(hub);
    }
    if (const char* hf_home = std::getenv("HF_HOME"); hf_home && hf_home[0] != '\0') {
        return std::filesystem::path(hf_home) / "hub";
    }
    if (const char* home = std::getenv("HOME"); home && home[0] != '\0') {
        return std::filesystem::path(home) / ".cache" / "huggingface" / "hub";
    }
    return {};
}

bool has_tokenizer_files(const std::filesystem::path& dir) {
    return std::filesystem::exists(dir / "tiktoken" / "tokenizer.model") ||
           std::filesystem::exists(dir / "tokenizer.json") ||
           std::filesystem::exists(dir / "tiktoken.model") ||
           std::filesystem::exists(dir / "tekken.json");
}

// nemochonk needs Mistral's `tekken.json` specifically (`TekkenTokenizer::load` takes its directory or the file).
bool has_tekken_file(const std::filesystem::path& p) {
    return std::filesystem::exists(p / "tekken.json") ||
           (p.filename() == "tekken.json" && std::filesystem::is_regular_file(p));
}

bool has_dflash_files(const std::filesystem::path& dir) {
    return (std::filesystem::exists(dir / "model.safetensors") ||
            std::filesystem::exists(dir / "model.safetensors.index.json")) &&
           std::filesystem::exists(dir / "config.json");
}

bool parse_device_list(std::string_view sv,
                       std::vector<int32_t>* out,
                       std::string* err) {
    out->clear();
    if (sv.empty()) {
        *err = "device list must not be empty";
        return false;
    }
    std::unordered_set<int32_t> seen;
    size_t pos = 0;
    while (true) {
        const size_t comma = sv.find(',', pos);
        std::string_view tok = (comma == std::string_view::npos)
                                   ? sv.substr(pos)
                                   : sv.substr(pos, comma - pos);
        while (!tok.empty() && (tok.front() == ' ' || tok.front() == '\t')) {
            tok.remove_prefix(1);
        }
        while (!tok.empty() && (tok.back() == ' ' || tok.back() == '\t')) {
            tok.remove_suffix(1);
        }
        int32_t dev = -1;
        if (tok.empty() || !parse_i32(tok, &dev) || dev < 0) {
            *err = fmt::format("invalid device ID '{}'", tok);
            return false;
        }
        if (!seen.insert(dev).second) {
            *err = fmt::format("duplicate device ID {}", dev);
            return false;
        }
        out->push_back(dev);
        if (comma == std::string_view::npos) break;
        pos = comma + 1;
    }
    return !out->empty();
}

std::string format_eos_list(std::span<const int32_t> ids) {
    std::string out = "[";
    for (size_t i = 0; i < ids.size(); ++i) {
        if (i > 0) out.append(", ");
        out.append(std::to_string(ids[i]));
    }
    out.push_back(']');
    return out;
}

std::string format_device_list(const std::vector<int32_t>& devices) {
    std::string out;
    for (size_t i = 0; i < devices.size(); ++i) {
        if (i > 0) out.push_back(',');
        out.append(std::to_string(devices[i]));
    }
    return out;
}

} // namespace

int main(int argc, char** argv) {
    magneto::inkling2::register_model(magneto::ModelRegistry::global());
    magneto::qwen4::register_model(magneto::ModelRegistry::global());
    magneto::nemochonk::register_model(magneto::ModelRegistry::global());
    magneto::muse_glimmer::register_model(magneto::ModelRegistry::global());
    magneto::EngineConfig engine_cfg;
    magneto::server::HttpServerConfig http_cfg;
    magneto::server::ServerLaunchMeta launch_meta;
    launch_meta.quant = "auto";

    bool dflash_requested = false;
    uint32_t pending_spec_k = 0;
    bool has_pending_spec_k = false;
    std::vector<int32_t> explicit_devices;
    bool has_devices_flag = false;
    bool served_model_name_explicit = false;
    uint32_t dp_shorthand = 0;
    bool has_dp_flag = false;

    auto next_val = [&](int& i, std::string_view flag, std::string_view eq_val,
                        std::string* out) -> bool {
        if (!eq_val.empty()) {
            *out = std::string(eq_val);
            return true;
        }
        if (i + 1 >= argc) {
            fmt::print(stderr, "Error: {} requires a value\n", flag);
            return false;
        }
        *out = argv[++i];
        return true;
    };

    for (int i = 1; i < argc; ++i) {
        std::string_view arg(argv[i]);
        std::string_view flag = arg;
        std::string_view eq_val;
        const size_t eq = arg.find('=');
        if (eq != std::string_view::npos) {
            flag = arg.substr(0, eq);
            eq_val = arg.substr(eq + 1);
        }

        std::string val;
        if (flag == "-h" || flag == "--help") {
            print_usage(argv[0]);
            return 0;
        } else if (flag == "-V" || flag == "--version") {
            print_version();
            return 0;
        } else if (flag == "--model") {
            if (!next_val(i, flag, eq_val, &engine_cfg.model_path)) return 2;
        } else if (flag == "--tokenizer-dir") {
            if (!next_val(i, flag, eq_val, &engine_cfg.tokenizer_dir)) return 2;
        } else if (flag == "--served-model-name") {
            if (!next_val(i, flag, eq_val, &engine_cfg.served_model_name)) return 2;
            served_model_name_explicit = true;
        } else if (flag == "--host") {
            if (!next_val(i, flag, eq_val, &http_cfg.host)) return 2;
        } else if (flag == "--port") {
            uint32_t p = 0;
            if (!next_val(i, flag, eq_val, &val) || !parse_u32(val, &p) || p > 65535u) {
                fmt::print(stderr, "Error: invalid --port: {}\n", val);
                return 2;
            }
            http_cfg.port = static_cast<uint16_t>(p);
        } else if (flag == "--device") {
            int32_t dev = 0;
            if (!next_val(i, flag, eq_val, &val) || !parse_i32(val, &dev) || dev < 0) {
                fmt::print(stderr, "Error: invalid --device (must be >= 0): {}\n", val);
                return 2;
            }
            engine_cfg.device_id = dev;
        } else if (flag == "--ep") {
            uint32_t ep = 1u;
            if (!next_val(i, flag, eq_val, &val) || !parse_u32(val, &ep) || (ep != 1u && ep != 2u)) {
                fmt::print(stderr, "Error: invalid --ep (must be 1 or 2): {}\n", val);
                return 2;
            }
            engine_cfg.ep_size = ep;
        } else if (flag == "--ep-peer-device") {
            int32_t pdev = -1;
            if (!next_val(i, flag, eq_val, &val) || !parse_i32(val, &pdev) || pdev < 0) {
                fmt::print(stderr, "Error: invalid --ep-peer-device (must be >= 0): {}\n", val);
                return 2;
            }
            engine_cfg.ep_peer_device_id = pdev;
        } else if (flag == "--tp") {
            uint32_t tp = 1u;
            if (!next_val(i, flag, eq_val, &val) || !parse_u32(val, &tp) || (tp != 1u && tp != 2u)) {
                fmt::print(stderr, "Error: invalid --tp (must be 1 or 2): {}\n", val);
                return 2;
            }
            engine_cfg.tp_size = tp;
        } else if (flag == "--tp-peer-device") {
            int32_t pdev = -1;
            if (!next_val(i, flag, eq_val, &val) || !parse_i32(val, &pdev) || pdev < 0) {
                fmt::print(stderr, "Error: invalid --tp-peer-device (must be >= 0): {}\n", val);
                return 2;
            }
            engine_cfg.tp_peer_device_id = pdev;
        } else if (flag == "--devices") {
            std::string parse_err;
            if (!next_val(i, flag, eq_val, &val) ||
                !parse_device_list(val, &explicit_devices, &parse_err)) {
                fmt::print(stderr, "Error: invalid --devices ({}): {}\n",
                           parse_err.empty() ? "expected comma-separated GPU IDs like 0,1" : parse_err,
                           val);
                return 2;
            }
            has_devices_flag = true;
        } else if (flag == "--dp") {
            uint32_t dp_n = 0;
            if (!next_val(i, flag, eq_val, &val) || !parse_u32(val, &dp_n) ||
                dp_n == 0u || dp_n > 64u) {
                fmt::print(stderr, "Error: invalid --dp (must be 1..64): {}\n", val);
                return 2;
            }
            dp_shorthand = dp_n;
            has_dp_flag = true;
        } else if (flag == "--quant") {
            if (!next_val(i, flag, eq_val, &val)) return 2;
            if (val == "auto" || val == "native" || val == "p12" ||
                val == "fp8attn" || val == "fp8-attn" ||
                val == "turbo" || val == "turbo-v5" || val == "exl3") {
                launch_meta.quant = (val == "fp8-attn") ? "fp8attn" : val;
            } else {
                fmt::print(stderr,
                           "Error: invalid --quant (expected auto|native|p12|fp8attn|turbo|exl3): {}\n",
                           val);
                return 2;
            }
        } else if (flag == "--spec") {
            if (!next_val(i, flag, eq_val, &val)) return 2;
            if (val == "off" || val == "none") {
                engine_cfg.spec.mode = magneto::SpecMode::Off;
                dflash_requested = false;
            } else if (val == "suffix" || val == "suffix-only") {
                engine_cfg.spec.mode = magneto::SpecMode::SuffixOnly;
                dflash_requested = false;
            } else if (val == "dspark") {
                engine_cfg.spec.mode = magneto::SpecMode::DSpark;
                engine_cfg.skip_unused_mtp = false;
                dflash_requested = false;
            } else if (val == "cascade") {
                engine_cfg.spec.mode = magneto::SpecMode::Cascade;
            } else if (val == "dflash" || val == "dflash2" ||
                       val == "dflash-chain" || val == "dflash2-chain") {
                engine_cfg.spec.mode = magneto::SpecMode::DFlash2;
                dflash_requested = true;
                launch_meta.dflash_tree = 0;
            } else if (val == "dflash-tree" || val == "dflash2-tree" || val == "tree") {
                engine_cfg.spec.mode = magneto::SpecMode::DFlash2Tree;
                dflash_requested = true;
                launch_meta.dflash_tree = 1;
            } else if (val == "mtp") {
                engine_cfg.spec.mode = magneto::SpecMode::Mtp;
                dflash_requested = false;
            } else if (val == "dflash-cascade") {
                engine_cfg.spec.mode = magneto::SpecMode::Cascade;
                dflash_requested = true;
            } else {
                fmt::print(stderr,
                           "Error: unknown --spec mode (expected off|suffix|dflash|dflash-tree|dspark|cascade|mtp): {}\n",
                           val);
                return 2;
            }
        } else if (flag == "--dflash-model") {
            if (!next_val(i, flag, eq_val, &engine_cfg.dflash_model_dir)) return 2;
            launch_meta.dflash_model = engine_cfg.dflash_model_dir;
            dflash_requested = true;
            if (engine_cfg.spec.mode == magneto::SpecMode::Off) {
                engine_cfg.spec.mode = magneto::SpecMode::DFlash2;
            }
        } else if (flag == "--dflash-k") {
            uint32_t dk = 0;
            if (!next_val(i, flag, eq_val, &val) || !parse_u32(val, &dk) || dk == 0 || dk > 16u) {
                fmt::print(stderr, "Error: invalid --dflash-k (must be 1..16): {}\n", val);
                return 2;
            }
            launch_meta.dflash_k = dk;
            engine_cfg.spec.max_draft_k = std::min<uint32_t>(dk, magneto::kMaxDraftTokens - 1u);
        } else if (flag == "--dflash-prec") {
            if (!next_val(i, flag, eq_val, &val) ||
                (val != "nvfp4" && val != "nvfp4_g16" && val != "bf16" &&
                 val != "fp8" && val != "int8" && val != "int4" && val != "int4_g32")) {
                fmt::print(stderr,
                           "Error: invalid --dflash-prec (expected nvfp4|bf16|fp8|int8|int4|int4_g32): {}\n",
                           val);
                return 2;
            }
            launch_meta.dflash_prec = val;
        } else if (flag == "--dflash-tree") {
            std::string tval = std::string(eq_val);
            if (tval.empty() && (i + 1 < argc)) {
                std::string_view peek(argv[i + 1]);
                if (peek == "0" || peek == "1" || peek == "true" || peek == "false" ||
                    peek == "on" || peek == "off" || peek == "yes" || peek == "no") {
                    tval = argv[++i];
                }
            }
            if (tval.empty() || tval == "1" || tval == "true" || tval == "on" || tval == "yes") {
                launch_meta.dflash_tree = 1;
                dflash_requested = true;
                engine_cfg.spec.mode = magneto::SpecMode::DFlash2Tree;
            } else if (tval == "0" || tval == "false" || tval == "off" || tval == "no") {
                launch_meta.dflash_tree = 0;
                if (engine_cfg.spec.mode == magneto::SpecMode::DFlash2Tree) {
                    engine_cfg.spec.mode = magneto::SpecMode::DFlash2;
                }
            } else {
                fmt::print(stderr, "Error: invalid --dflash-tree value (expected 0|1): {}\n", tval);
                return 2;
            }
        } else if (flag == "--no-dflash-tree") {
            launch_meta.dflash_tree = 0;
            if (engine_cfg.spec.mode == magneto::SpecMode::DFlash2Tree) {
                engine_cfg.spec.mode = magneto::SpecMode::DFlash2;
            }
        } else if (flag == "--draft-tier") {
            if (!next_val(i, flag, eq_val, &val)) return 2;
            if (val == "bf16") {
                engine_cfg.spec.draft_tier = magneto::DraftWeightTier::BF16;
            } else if (val == "fp8") {
                engine_cfg.spec.draft_tier = magneto::DraftWeightTier::FP8;
            } else if (val == "nvfp4" || val == "nvfp4-sidecar") {
                engine_cfg.spec.draft_tier = magneto::DraftWeightTier::NVFP4_Sidecar;
            } else {
                fmt::print(stderr, "Error: unknown --draft-tier: {}\n", val);
                return 2;
            }
        } else if (flag == "--spec-k") {
            if (!next_val(i, flag, eq_val, &val) || !parse_u32(val, &pending_spec_k) ||
                pending_spec_k > 16u) {
                fmt::print(stderr, "Error: invalid --spec-k (must be 0..16): {}\n", val);
                return 2;
            }
            has_pending_spec_k = true;
        } else if (flag == "--spec-cut") {
            if (!next_val(i, flag, eq_val, &val)) return 2;
            launch_meta.spec_cut = val;
            if (val == "adaptive") {
                engine_cfg.spec.adaptive_cut = true;
            } else {
                float c = 0.5f;
                if (!parse_f32(val, &c) || c < 0.0f || c > 1.0f) {
                    fmt::print(stderr, "Error: invalid --spec-cut (expected adaptive or float in [0,1]): {}\n", val);
                    return 2;
                }
                engine_cfg.spec.adaptive_cut = false;
                engine_cfg.spec.fixed_cut = c;
            }
        } else if (flag == "--kv-dtype") {
            if (!next_val(i, flag, eq_val, &val)) return 2;
            engine_cfg.kv_fp8 = false;
            if (val == "bf16") {
                engine_cfg.kv_dtype = magneto::KVDtype::BF16;
            } else if (val == "fp8" || val == "fp8-e4m3" || val == "fp8_e4m3") {
                // OCP E4M3FN KV + per-row F32 scales (nemochonk DSA cache); other archs keep their BF16 KV.
                engine_cfg.kv_dtype = magneto::KVDtype::BF16;
                engine_cfg.kv_fp8   = true;
            } else if (val == "q8" || val == "q8-b32") {
                engine_cfg.kv_dtype = magneto::KVDtype::Q8_B32;
            } else if (val == "wht-q8" || val == "wht_kq8b16_vq8b32") {
                engine_cfg.kv_dtype = magneto::KVDtype::WHT_KQ8B16_VQ8B32;
            } else if (val == "wht-q4" || val == "wht_kq8b16_vq4b32") {
                engine_cfg.kv_dtype = magneto::KVDtype::WHT_KQ8B16_VQ4B32;
            } else {
                fmt::print(stderr, "Error: unknown --kv-dtype (expected bf16|fp8|q8|wht-q8|wht-q4): {}\n", val);
                return 2;
            }
        } else if (flag == "--kv-budget-mb") {
            if (!next_val(i, flag, eq_val, &val) || !parse_u32(val, &engine_cfg.kv_budget_mb)) {
                fmt::print(stderr, "Error: invalid --kv-budget-mb: {}\n", val);
                return 2;
            }
        } else if (flag == "--pinned-staging-mb") {
            uint32_t mb = 0;
            if (!next_val(i, flag, eq_val, &val) || !parse_u32(val, &mb) || mb == 0) {
                fmt::print(stderr, "Error: invalid --pinned-staging-mb (must be > 0): {}\n", val);
                return 2;
            }
            engine_cfg.pinned_staging_mb = mb;
        } else if (flag == "--max-model-len") {
            uint32_t mlen = 0;
            if (!next_val(i, flag, eq_val, &val) || !parse_u32(val, &mlen) || mlen == 0) {
                fmt::print(stderr, "Error: invalid --max-model-len (must be > 0): {}\n", val);
                return 2;
            }
            engine_cfg.max_model_len = mlen;
        } else if (flag == "--max-num-seqs" || flag == "--max-batch") {
            uint32_t mseqs = 0;
            if (!next_val(i, flag, eq_val, &val) || !parse_u32(val, &mseqs) || mseqs == 0) {
                fmt::print(stderr, "Error: invalid {} (must be > 0): {}\n", flag, val);
                return 2;
            }
            engine_cfg.max_num_seqs = mseqs;
        } else if (flag == "--prefill-chunk") {
            uint32_t pc = 0;
            if (!next_val(i, flag, eq_val, &val) || !parse_u32(val, &pc) || pc == 0) {
                fmt::print(stderr, "Error: invalid --prefill-chunk (must be > 0): {}\n", val);
                return 2;
            }
            engine_cfg.prefill_chunk = pc;
        } else if (flag == "--busy-chunk") {
            uint32_t bc = 0;
            if (!next_val(i, flag, eq_val, &val) || !parse_u32(val, &bc) || bc == 0) {
                fmt::print(stderr, "Error: invalid --busy-chunk (must be > 0): {}\n", val);
                return 2;
            }
            engine_cfg.busy_chunk = bc;
        } else if (flag == "--kv-page-tokens") {
            uint32_t pt = 0;
            if (!next_val(i, flag, eq_val, &val) || !parse_u32(val, &pt) || pt == 0) {
                fmt::print(stderr, "Error: invalid --kv-page-tokens (must be > 0): {}\n", val);
                return 2;
            }
            engine_cfg.kv_page_tokens = pt;
        } else if (flag == "--ssd-cache-dir") {
            if (!next_val(i, flag, eq_val, &engine_cfg.ssd_cache_dir)) return 2;
            launch_meta.ssd_cache_dir = engine_cfg.ssd_cache_dir;
        } else if (flag == "--ssd-cache-gb") {
            uint64_t gb = 0;
            if (!next_val(i, flag, eq_val, &val) || !parse_u64(val, &gb)) {
                fmt::print(stderr, "Error: invalid --ssd-cache-gb: {}\n", val);
                return 2;
            }
            engine_cfg.ssd_cache_max_bytes = gb * 1024ULL * 1024ULL * 1024ULL;
        } else if (flag == "--ram-cache-gb") {
            uint64_t gb = 0;
            if (!next_val(i, flag, eq_val, &val) || !parse_u64(val, &gb)) {
                fmt::print(stderr, "Error: invalid --ram-cache-gb: {}\n", val);
                return 2;
            }
            engine_cfg.ram_cache_max_bytes = gb * 1024ULL * 1024ULL * 1024ULL;
        } else if (flag == "--ssd-io-threads") {
            uint32_t nt = 0;
            if (!next_val(i, flag, eq_val, &val) || !parse_u32(val, &nt) || nt == 0) {
                fmt::print(stderr, "Error: invalid --ssd-io-threads (must be > 0): {}\n", val);
                return 2;
            }
            engine_cfg.ssd_io_threads = nt;
        } else if (flag == "--hip-graphs") {
            engine_cfg.use_hip_graphs = true;
        } else if (flag == "--no-hip-graphs") {
            engine_cfg.use_hip_graphs = false;
        } else if (flag == "--head-screen") {
            engine_cfg.spec.enable_head_screen = true;
        } else if (flag == "--no-head-screen") {
            engine_cfg.spec.enable_head_screen = false;
        } else if (flag == "--macro-fused") {
            engine_cfg.enable_macro_fused = true;
        } else if (flag == "--no-macro-fused") {
            engine_cfg.enable_macro_fused = false;
        } else if (flag == "--strict-rows-exact") {
            engine_cfg.strict_rows_exact = true;
        } else if (flag == "--keep-unused-mtp") {
            engine_cfg.skip_unused_mtp = false;
        } else if (flag == "--fp8-wmma-moe") {
            engine_cfg.enable_fp8_wmma_moe = true;
        } else if (flag == "--no-unpack-ctrl-bf16") {
            engine_cfg.unpack_ctrl_bf16 = false;
        } else if (flag == "--no-prefix-cache") {
            engine_cfg.enable_prefix_cache = false;
        } else if (flag == "--no-ring-snapshots") {
            engine_cfg.enable_ring_snapshots = false;
        } else {
            fmt::print(stderr, "Error: unknown argument: {}\n", arg);
            print_usage(argv[0]);
            return 2;
        }
    }

    if (engine_cfg.model_path.empty()) {
        fmt::print(stderr, "Error: --model is required\n");
        print_usage(argv[0]);
        return 2;
    }

    // Architecture probe (inkling2 / qwen4 / nemochonk). A failed probe is not fatal here: `Engine::create`
    // reports it (the arch then defaults to inkling2 for tokenizer selection).
    magneto::ModelArch arch = magneto::ModelArch::Inkling2;
    {
        magneto::ModelProbe probe{};
        if (magneto::probe_model(engine_cfg.model_path, &probe).ok()) {
            arch = probe.arch;
        }
    }
    const bool is_qwen4        = arch == magneto::ModelArch::Qwen4;
    const bool is_nemochonk    = arch == magneto::ModelArch::NemoChonk;
    const bool is_muse_glimmer = arch == magneto::ModelArch::MuseGlimmer;
    if (!served_model_name_explicit) {
        if (is_qwen4) {
            engine_cfg.served_model_name = "Qwen/Qwen4-35B-A3B";
        } else if (is_nemochonk) {
            engine_cfg.served_model_name = "mistralai/NemoChonk-Nano-95B-A7B-Preview";
        } else if (is_muse_glimmer) {
            engine_cfg.served_model_name = "meta-models/Muse-Glimmer-1.5-30B-NVFP4";
        }
    }
    const bool is_mtp_mode = engine_cfg.spec.mode == magneto::SpecMode::Mtp;
    if (is_mtp_mode && !is_qwen4 && !is_nemochonk) {
        fmt::print(stderr, "Error: --spec mtp requires a qwen4 or nemochonk checkpoint (probe of {} detected neither)\n",
                   engine_cfg.model_path);
        return 2;
    }

    // Resolve target GPU device list: `--devices` > `--dp` > single `--device`.
    std::vector<int32_t> devices;
    if (has_devices_flag) {
        if (has_dp_flag && static_cast<size_t>(dp_shorthand) != explicit_devices.size()) {
            fmt::print(stderr,
                       "Error: --dp {} does not match device count ({}) in --devices {}\n",
                       dp_shorthand, explicit_devices.size(), format_device_list(explicit_devices));
            return 2;
        }
        devices = explicit_devices;
    } else if (has_dp_flag) {
        if (dp_shorthand == 1u) {
            devices.push_back(engine_cfg.device_id);
        } else {
            devices.reserve(dp_shorthand);
            for (uint32_t d = 0; d < dp_shorthand; ++d) {
                devices.push_back(static_cast<int32_t>(d));
            }
        }
    } else {
        devices.push_back(engine_cfg.device_id);
    }
    engine_cfg.device_id = devices[0];
    const bool use_dp = (devices.size() > 1u);

    if (engine_cfg.tp_size > 1u && engine_cfg.ep_size > 1u) {
        fmt::print(stderr, "Error: --tp 2 and --ep 2 are mutually exclusive (both use the GPU pair)\n");
        return 2;
    }
    if (engine_cfg.tp_size > 1u && use_dp) {
        fmt::print(stderr, "Error: --tp 2 cannot be combined with --dp/--devices (each TP=2 replica owns a GPU pair)\n");
        return 2;
    }
    if (engine_cfg.tp_size > 1u && engine_cfg.tp_peer_device_id == engine_cfg.device_id) {
        fmt::print(stderr, "Error: --tp-peer-device must differ from --device ({})\n", engine_cfg.device_id);
        return 2;
    }

    constexpr uint32_t kMaxTreeVerifyRows = 16u;
    const bool is_dflash_mode = dflash_requested ||
                                engine_cfg.spec.mode == magneto::SpecMode::DFlash2 ||
                                engine_cfg.spec.mode == magneto::SpecMode::DFlash2Tree;
    constexpr uint32_t kQwen4MtpMaxK     = 7u;
    constexpr uint32_t kQwen4MtpDefaultK = 3u;
    if (is_mtp_mode) {
        // MTP: K chained drafts, qwen4 1..7, nemochonk 1..3 (built-in depth-3 MTP); default 3 when `--spec-k` omitted.
        const uint32_t mtp_max_k = is_nemochonk ? 3u : kQwen4MtpMaxK;
        if (has_pending_spec_k && (pending_spec_k < 1u || pending_spec_k > mtp_max_k)) {
            fmt::print(stderr, "Error: invalid --spec-k for --spec mtp (must be 1..{}): {}\n", mtp_max_k,
                       pending_spec_k);
            return 2;
        }
        engine_cfg.spec.max_draft_k =
            has_pending_spec_k ? pending_spec_k : std::min<uint32_t>(engine_cfg.spec.max_draft_k, kQwen4MtpDefaultK);
    } else if (has_pending_spec_k) {
        if (!is_dflash_mode && pending_spec_k > magneto::inkling2::kDFlashMaxDraft) {
            fmt::print(stderr, "Error: invalid --spec-k (must be 0..{}): {}\n",
                       magneto::inkling2::kDFlashMaxDraft, pending_spec_k);
            return 2;
        }
        const uint32_t max_df_k =
            (is_dflash_mode && (is_qwen4 || is_muse_glimmer)) ? 15u : magneto::inkling2::kDFlashMaxDraft;
        engine_cfg.spec.max_draft_k = std::min<uint32_t>(pending_spec_k, max_df_k);
        if (is_dflash_mode && launch_meta.dflash_k == 0) {
            launch_meta.dflash_k = engine_cfg.spec.max_draft_k;
        }
    } else if (is_dflash_mode && !is_qwen4 && !is_muse_glimmer && launch_meta.dflash_k > 0) {
        engine_cfg.spec.max_draft_k = std::min<uint32_t>(launch_meta.dflash_k, magneto::inkling2::kDFlashMaxDraft);
    } else if (is_dflash_mode && is_muse_glimmer && launch_meta.dflash_k > 0) {
        engine_cfg.spec.max_draft_k = std::min<uint32_t>(launch_meta.dflash_k, 15u);
    } else if (is_dflash_mode && is_qwen4 && launch_meta.dflash_k == 0) {
        engine_cfg.spec.max_draft_k = 0u;
    }

    // Keep spec.max_tree_rows consistent with max_draft_k / dflash_k (R <= 16).
    if (engine_cfg.spec.mode == magneto::SpecMode::DFlash2Tree) {
        if (launch_meta.dflash_k > 0) {
            engine_cfg.spec.max_tree_rows =
                std::clamp<uint32_t>(launch_meta.dflash_k + 1u, 2u, kMaxTreeVerifyRows);
        } else {
            engine_cfg.spec.max_tree_rows =
                std::clamp<uint32_t>(engine_cfg.spec.max_tree_rows, 1u,
                                     std::min<uint32_t>(engine_cfg.spec.max_draft_k + 1u, kMaxTreeVerifyRows));
        }
    } else if (has_pending_spec_k || launch_meta.dflash_k > 0) {
        engine_cfg.spec.max_tree_rows =
            std::min<uint32_t>(engine_cfg.spec.max_tree_rows, engine_cfg.spec.max_draft_k + 1u);
    }

    // Resolve optional QAT DFlash2 directory & launch metadata when DFlash2 is requested.
    const bool wants_dflash = is_dflash_mode;
    if (wants_dflash) {
        if (engine_cfg.dflash_model_dir.empty()) {
            if (const char* env_dir = std::getenv("MAGNETO_DFLASH_DIR"); env_dir && env_dir[0] != '\0') {
                engine_cfg.dflash_model_dir = env_dir;
            } else {
                const std::filesystem::path model_parent =
                    std::filesystem::path(engine_cfg.model_path).parent_path();
                const std::filesystem::path hf_hub = resolve_hf_hub_dir();
                const std::filesystem::path candidates[] = {
                    model_parent.empty() ? std::filesystem::path{} : (model_parent / "dflash2-nvfp4-qat"),
                    std::filesystem::path("./weights/dflash2-nvfp4-qat"),
                    std::filesystem::path("/models/magneto/weights/dflash2-nvfp4-qat"),
                    hf_hub.empty() ? std::filesystem::path{} : (hf_hub / "models--incoai--Inkling-2-Mini-DFlash2"),
                };
                for (const auto& c : candidates) {
                    if (!c.empty() && has_dflash_files(c)) {
                        engine_cfg.dflash_model_dir = c.string();
                        break;
                    }
                }
            }
        }
        if (launch_meta.dflash_model.empty()) {
            launch_meta.dflash_model = engine_cfg.dflash_model_dir;
        }
        ::setenv("MAGNETO_DFLASH_MODE", "dflash", 1);
        if (!launch_meta.dflash_model.empty()) {
            ::setenv("MAGNETO_DFLASH_DIR", launch_meta.dflash_model.c_str(), 1);
        }
        if (launch_meta.dflash_k > 0) {
            std::string ks = std::to_string(launch_meta.dflash_k);
            ::setenv("MAGNETO_DFLASH_K", ks.c_str(), 1);
        }
        if (!launch_meta.dflash_prec.empty()) {
            ::setenv("MAGNETO_DFLASH_PREC", launch_meta.dflash_prec.c_str(), 1);
        }
        if (launch_meta.dflash_tree == 1) {
            ::setenv("MAGNETO_DFLASH_TREE", "1", 1);
        } else if (launch_meta.dflash_tree == 0) {
            ::setenv("MAGNETO_DFLASH_TREE", "0", 1);
        }
    } else if (engine_cfg.spec.mode == magneto::SpecMode::Off) {
        ::unsetenv("MAGNETO_DFLASH_MODE");
    }

    // Auto-discover tokenizer directory if not explicitly passed (env, model dir, or HF cache).
    if (engine_cfg.tokenizer_dir.empty()) {
        std::filesystem::path mp(engine_cfg.model_path);
        std::filesystem::path cand =
            std::filesystem::is_directory(mp) ? mp : mp.parent_path();
        // nemochonk accepts only a directory holding `tekken.json` (never another arch's tokenizer files).
        const auto usable = [is_nemochonk](const std::filesystem::path& p) {
            return is_nemochonk ? has_tekken_file(p) : has_tokenizer_files(p);
        };
        if (!usable(cand)) {
            std::vector<std::filesystem::path> default_toks;
            if (const char* env_tok = std::getenv("MAGNETO_TOKENIZER_DIR"); env_tok && env_tok[0] != '\0') {
                default_toks.emplace_back(env_tok);
            }
            // Never fall back to the Inkling tokenizer for a qwen4 / nemochonk checkpoint (a wrong vocab would
            // load silently).
            const bool inkling_fallback_ok = !is_qwen4 && !is_nemochonk;
            if (inkling_fallback_ok) {
                default_toks.emplace_back("./Inkling-2-Mini");
                default_toks.emplace_back("/models/Inkling-2-Mini");
            }
            bool found_tok = false;
            for (const auto& dt : default_toks) {
                if (usable(dt)) {
                    cand = dt;
                    found_tok = true;
                    break;
                }
            }
            if (!found_tok && inkling_fallback_ok) {
                const std::filesystem::path hf_hub = resolve_hf_hub_dir();
                const std::filesystem::path snaps_dir =
                    hf_hub / "models--thinkingmachines--Inkling-2-Mini" / "snapshots";
                if (!hf_hub.empty() && std::filesystem::is_directory(snaps_dir)) {
                    for (const auto& entry : std::filesystem::directory_iterator(snaps_dir)) {
                        if (entry.is_directory() && has_tokenizer_files(entry.path())) {
                            cand = entry.path();
                            break;
                        }
                    }
                }
            }
        }
        engine_cfg.tokenizer_dir = cand.string();
    }
    if (is_nemochonk && !has_tekken_file(engine_cfg.tokenizer_dir)) {
        fmt::print(stderr,
                   "Error: nemochonk checkpoint requires Mistral's tekken.json, not found in '{}' "
                   "(pass --tokenizer-dir <dir containing tekken.json> or set MAGNETO_TOKENIZER_DIR)\n",
                   engine_cfg.tokenizer_dir);
        return 2;
    }

    // Create async-signal-safe self-pipe and install SIGINT/SIGTERM handlers via sigaction.
    if (::pipe2(g_sig_pipe, O_NONBLOCK | O_CLOEXEC) != 0) {
        fmt::print(stderr, "[magneto-serve] pipe2() failed: {}\n", std::strerror(errno));
        return 1;
    }

    struct sigaction sa_ign{};
    sa_ign.sa_handler = SIG_IGN;
    sigemptyset(&sa_ign.sa_mask);
    ::sigaction(SIGPIPE, &sa_ign, nullptr);

    struct sigaction sa_stop{};
    sa_stop.sa_handler = handle_signal;
    sigemptyset(&sa_stop.sa_mask);
    sa_stop.sa_flags = 0;
    ::sigaction(SIGINT, &sa_stop, nullptr);
    ::sigaction(SIGTERM, &sa_stop, nullptr);

    auto cleanup_sig_pipe = []() noexcept {
        if (g_sig_pipe[0] >= 0) { ::close(g_sig_pipe[0]); g_sig_pipe[0] = -1; }
        if (g_sig_pipe[1] >= 0) { ::close(g_sig_pipe[1]); g_sig_pipe[1] = -1; }
    };

    if (use_dp) {
        fmt::print(stderr,
                   "[magneto-serve] v{} starting (DP={}, devices={}, pinned_staging={} MiB)\n",
                   kMagnetoServeVersion, devices.size(), format_device_list(devices),
                   engine_cfg.pinned_staging_mb);
    } else {
        fmt::print(stderr, "[magneto-serve] v{} starting (device={}, pinned_staging={} MiB)\n",
                   kMagnetoServeVersion, engine_cfg.device_id, engine_cfg.pinned_staging_mb);
    }

    fmt::print(stderr, "[magneto-serve] Loading tokenizer from {}\n", engine_cfg.tokenizer_dir);
    std::unique_ptr<magneto::ITokenizer> tok_base;
    magneto::Status st;
    if (is_nemochonk) {
        std::unique_ptr<magneto::nemochonk::TekkenTokenizer> tekken_tok;
        st = magneto::nemochonk::TekkenTokenizer::load(engine_cfg.tokenizer_dir, &tekken_tok);
        if (st.ok()) tok_base = std::move(tekken_tok);
    } else if (is_muse_glimmer) {
        std::unique_ptr<magneto::muse_glimmer::MuseGlimmerTokenizer> mg_tok;
        st = magneto::muse_glimmer::MuseGlimmerTokenizer::load(engine_cfg.tokenizer_dir, &mg_tok);
        if (st.ok()) tok_base = std::move(mg_tok);
    } else if (is_qwen4) {
        std::unique_ptr<magneto::qwen4::Qwen4Tokenizer> q4_tok;
        st = magneto::qwen4::Qwen4Tokenizer::load(engine_cfg.tokenizer_dir, &q4_tok);
        if (st.ok()) tok_base = std::move(q4_tok);
    } else {
        std::unique_ptr<magneto::Tokenizer> tokenizer;
        st = magneto::Tokenizer::load(engine_cfg.tokenizer_dir, &tokenizer);
        if (st.ok()) tok_base = std::move(tokenizer);
    }
    if (!st.ok() || !tok_base) {
        fmt::print(stderr, "[magneto-serve] Tokenizer load failed: {}\n", st.message);
        cleanup_sig_pipe();
        return 1;
    }
    fmt::print(stderr, "[magneto-serve] Tokenizer ready (arch={}, vocab={}, eos={}, pad={})\n",
               magneto::model_arch_name(arch), tok_base->vocab_size(),
               format_eos_list(tok_base->eos_token_ids()), tok_base->pad_token_id());

    std::unique_ptr<magneto::Engine> engine;
    const magneto::DpRouterEngine* dp_view = nullptr;
    if (use_dp) {
        fmt::print(stderr,
                   "[magneto-serve] Initializing DP={} discrete-VRAM HIP engines in parallel "
                   "(devices={}) from {}\n",
                   devices.size(), format_device_list(devices), engine_cfg.model_path);
        const auto t_init0 = std::chrono::steady_clock::now();
        std::unique_ptr<magneto::DpRouterEngine> dp_engine;
        st = magneto::DpRouterEngine::create(engine_cfg, devices, &dp_engine);
        if (!st.ok()) {
            fmt::print(stderr, "[magneto-serve] DP engine creation failed: {}\n", st.message);
            cleanup_sig_pipe();
            return 1;
        }
        const double init_sec = std::chrono::duration<double>(
                                    std::chrono::steady_clock::now() - t_init0)
                                    .count();
        fmt::print(stderr, "[magneto-serve] DP={} engines initialized in {:.2f} s\n",
                   devices.size(), init_sec);
        dp_view = dp_engine.get();
        engine = std::move(dp_engine);
    } else {
        fmt::print(stderr, "[magneto-serve] Initializing discrete-VRAM HIP engine from {}\n",
                   engine_cfg.model_path);
        magneto::server::set_prometheus_dp_size(1u);
        st = magneto::Engine::create(engine_cfg, &engine);
        if (!st.ok()) {
            fmt::print(stderr, "[magneto-serve] Engine creation failed: {}\n", st.message);
            cleanup_sig_pipe();
            return 1;
        }
    }

    st = engine->start();
    if (!st.ok()) {
        fmt::print(stderr, "[magneto-serve] Engine start failed: {}\n", st.message);
        cleanup_sig_pipe();
        return 1;
    }

    magneto::server::OpenAiApiHandler api(*engine, *tok_base, launch_meta);
    magneto::server::HttpServer server(
        http_cfg,
        [&api](const magneto::server::HttpRequest& req,
               magneto::server::SseWriter* writer,
               magneto::server::HttpResponse* resp,
               bool* handled_via_writer) {
            api.handle(req, writer, resp, handled_via_writer);
        });
    api.set_active_connections_source([&server]() { return server.active_connections(); });

    st = server.start();
    if (!st.ok()) {
        fmt::print(stderr, "[magneto-serve] HTTP server start failed: {}\n", st.message);
        engine->stop();
        cleanup_sig_pipe();
        return 1;
    }

    // Print comprehensive startup banner with device, arch, VRAM budget, model tier, spec mode, URL.
    const magneto::ServerInfo info = engine->server_info();
    const magneto::PrometheusSnapshot snap = engine->metrics_snapshot();
    constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;
    const std::string dev_name = info.device_name.empty() ? "unknown" : info.device_name;
    const std::string gcn_arch = info.gcn_arch.empty() ? "gfx1201" : info.gcn_arch;
    const std::string tier_str = info.weight_tier.empty() ? launch_meta.quant : info.weight_tier;
    const std::string spec_str = info.spec_mode.empty()
                                     ? std::string(spec_mode_str(engine_cfg.spec.mode))
                                     : info.spec_mode;
    const std::string kv_str = info.kv_dtype.empty()
                                   ? std::string(kv_dtype_str(engine_cfg.kv_dtype))
                                   : info.kv_dtype;
    const std::string kv_budget_str = engine_cfg.kv_budget_mb == 0
                                          ? "auto"
                                          : fmt::format("{} MiB", engine_cfg.kv_budget_mb);

    if (dp_view != nullptr) {
        fmt::print(stderr, "[magneto-serve] DP={} (devices={}):\n",
                   dp_view->dp_size(), format_device_list(dp_view->device_ids()));
        for (size_t r = 0; r < dp_view->dp_size(); ++r) {
            const magneto::ServerInfo rinfo = dp_view->replica_server_info(r);
            const magneto::PrometheusSnapshot rsnap = dp_view->replica_metrics_snapshot(r);
            const std::string rname = rinfo.device_name.empty() ? "unknown" : rinfo.device_name;
            const std::string rarch = rinfo.gcn_arch.empty() ? "gfx1201" : rinfo.gcn_arch;
            fmt::print(stderr,
                       "[magneto-serve]   Replica {} [GPU {}]: {} ({}) | VRAM: {:.2f}/{:.2f} GiB | "
                       "KV pages: {}\n",
                       r, rinfo.device_id, rname, rarch,
                       static_cast<double>(rsnap.vram_used_bytes) / kGiB,
                       static_cast<double>(rsnap.vram_total_bytes) / kGiB,
                       rsnap.kv_pages_total);
        }
        fmt::print(stderr,
                   "[magneto-serve] Aggregate VRAM: {:.2f}/{:.2f} GiB | "
                   "KV budget: {} ({} pages total, dtype={}) | Pinned cap: {} MiB\n",
                   static_cast<double>(snap.vram_used_bytes) / kGiB,
                   static_cast<double>(snap.vram_total_bytes) / kGiB,
                   kv_budget_str, snap.kv_pages_total, kv_str, engine_cfg.pinned_staging_mb);
    } else {
        fmt::print(stderr,
                   "[magneto-serve] Device: {} ({}, id={}) | VRAM: {:.2f}/{:.2f} GiB | "
                   "KV budget: {} ({} pages, dtype={}) | Pinned cap: {} MiB\n",
                   dev_name, gcn_arch, info.device_id,
                   static_cast<double>(snap.vram_used_bytes) / kGiB,
                   static_cast<double>(snap.vram_total_bytes) / kGiB,
                   kv_budget_str, snap.kv_pages_total, kv_str, engine_cfg.pinned_staging_mb);
    }
    fmt::print(stderr,
               "[magneto-serve] Model tier: {} | Spec mode: {} (k={}, cut={}{}) | "
               "HIP graphs: {} | Macro-fused: {} | Strict rows: {}\n",
               tier_str, spec_str, info.spec_max_k, launch_meta.spec_cut,
               engine_cfg.dflash_model_dir.empty()
                   ? std::string()
                   : fmt::format(", dflash={}", engine_cfg.dflash_model_dir),
               info.hip_graphs_enabled ? "on" : "off",
               engine_cfg.enable_macro_fused ? "on" : "off",
               engine_cfg.strict_rows_exact ? "on" : "off");
    fmt::print(stderr,
               "[magneto-serve] Listening on http://{}:{} "
               "(model={}, DP={}, max_model_len={}, max_num_seqs={})\n",
               http_cfg.host, server.bound_port(), info.model_id,
               devices.size(), info.max_model_len, info.max_num_seqs);

    // Block on signal self-pipe with zero CPU burn until SIGINT/SIGTERM arrives.
    struct pollfd pfd{};
    pfd.fd = g_sig_pipe[0];
    pfd.events = POLLIN;
    while (!g_shutdown_requested.load(std::memory_order_acquire)) {
        const int pr = ::poll(&pfd, 1, -1);
        if (pr < 0) {
            if (errno == EINTR) continue;
            break;
        }
        if (pr > 0) {
            char drain[64];
            while (::read(g_sig_pipe[0], drain, sizeof(drain)) > 0) {}
        }
    }

    const int sig = g_shutdown_signal.load(std::memory_order_relaxed);
    fmt::print(stderr, "[magneto-serve] Received {} — shutting down HTTP server and engine...\n",
               signal_name(sig));
    server.stop();
    engine->stop();
    cleanup_sig_pipe();
    fmt::print(stderr, "[magneto-serve] Shutdown complete.\n");
    return 0;
}
