#pragma once

// include/magneto/types.hpp — Frozen arch-neutral fundamental enums & config structs
// shared by every `magneto` architecture (`inkling2`, `qwen4`) on AMD Radeon AI PRO R9700 (gfx1201).
//
// Pure C++20 header: zero HIP runtime / hipBLASLt headers; compiles cleanly in all host .cpp and .hip TUs.
//
// Architecture-specific constants (hidden sizes, layer counts, visit schedules, special token ids,
// drafter shapes, ...) do NOT live here. Each arch module owns them in its own include directory
// (e.g. `inkling2/constants.hpp` in the inkling2 model module, namespace `magneto::inkling2`).
// `core/` code must never depend on them; it reads dimensions from `IModelGraph::dims()` /
// `StateLayout` (see `model.hpp`, `state_pool.hpp`).

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace magneto {

// ============================================================================
// Arch-neutral engine-wide limits
// ============================================================================

// Upper bound on tokens emitted by one speculative verify step (accepted drafts + 1 bonus token).
// Sizes `TokenFeedbackSlot::token_ids` (64 B POD). inkling2 DFlash2 (K <= 7) and qwen4 MTP (K <= 7)
// both fit; drafters with larger proposals (Suffix Automaton, K <= 16) are clipped per step.
inline constexpr uint32_t kMaxSpecEmitTokens = 8;

// ============================================================================
// Core Enums (numeric values frozen to match `.dynamo` v1 binary headers!)
// ============================================================================
// `DType` 0..13 is the `.dynamo` v1 wire enum consumed by `format.hpp`. NEVER renumber or insert.
// It has no I64: HF safetensors use their own `SafetensorsDType` (see `safetensors.hpp`).
enum class DType : uint16_t {
    F32             = 0,
    BF16            = 1,
    F16             = 2,
    U8              = 3,
    I8              = 4,
    I32             = 5,
    U32             = 6,
    U64             = 7,
    FP8_E4M3        = 8,   // float8_e4m3fn
    FP8_E5M2        = 9,
    UE8M0           = 10,  // unsigned 8-bit exponent (bias 127) for MXFP8 1x32
    FP4_E2M1_PACKED = 11,  // 2x E2M1 nibbles packed per U8 (low=even col, high=odd col)
    P12_CODES       = 12,  // Lossless 12-bit BF16 plane A/B stream (3*K/2 bytes per row)
    P12_AUX         = 13,  // U32 row descriptors ((start_n<<8)|b_n) + escape coords ((col<<16)|bf16)
};

// `.dynamo` v1 `DynamoHeader::weight_tier` (inkling2 checkpoints). Values frozen.
enum class WeightTier : uint8_t {
    Native  = 0,  // Official verbatim NVFP4 L0-19 + MXFP8 L20-23 + BF16 dense/unembed
    P12     = 1,  // Lossless: P12 (12.016 bpw) on in_proj/wo/unembed/ctrl + FP8 HeadScreen
    FP8Attn = 2,  // Tier 2a: Per-row FP8 on main attn/unembed, P12 ctrl, BF16/P12 sensitive
    Turbo   = 3,  // Tier 2b: AWQ+GPTQ NVFP4 main attn (+ opt NVFP4 L20-23) + Per-row FP8 sensitive/head/ctrl
    EXL3    = 4,  // EXL3 2.5 bpw mcg trellis MoE experts + Per-row FP8 dense/unembed
    FITQ    = 5,  // Native FITQ v1.0 trellis MoE experts (t2..t6) + Plain8 dense/unembed
};

// `.dynamo` v1 `DynamoHeader::draft_tier`. Values frozen.
enum class DraftWeightTier : uint8_t {
    BF16          = 0,  // Lossless BF16 drafter body + shared target lm_head
    FP8           = 1,  // FP8 drafter body + FP8 lm_head
    NVFP4_Sidecar = 2,  // Q4/NVFP4 drafter body + NVFP4 draft lm_head
};

// Paged-KV storage dtype (`IStatePool` KV slabs; also persisted in SSD page headers). Values frozen.
enum class KVDtype : uint8_t {
    BF16              = 0,  // Exact BF16 K & V (default)
    Q8_B32            = 1,  // Symmetric int8 block-32
    WHT_KQ8B16_VQ8B32 = 2,  // Near-lossless: WHT-128 K-Q8_b16 + V-Q8_b32 (+ [0..4) & hot-64 BF16)
    WHT_KQ8B16_VQ4B32 = 3,  // Long-ctx / high-conc: WHT-128 K-Q8_b16 + V-Q4_b32 (+ [0..4) & hot-64 BF16)
};

// Values 0..5 frozen (inkling-2-mini-magneto v0.5.0); new modes are appended only.
enum class SpecMode : uint8_t {
    Off         = 0,
    SuffixOnly  = 1,  // Stage 0: <5 us CPU Suffix-Automaton prompt lookup
    DSpark      = 2,  // Legacy Stage 1: DSpark MTP7 (inkling2, if mtp.* loaded)
    Cascade     = 3,  // Stage 0 Suffix-Automaton -> Stage 1 native drafter (DFlash2 / DSpark / MTP)
    DFlash2     = 4,  // Stage 1: inkling2 QAT DFlash2 5-layer NVFP4 block-diffusion chain
    DFlash2Tree = 5,  // Stage 1: inkling2 QAT DFlash2 speculative tree verification
    Mtp         = 6,  // Stage 1: qwen4 native MTP head (`mtp.*`), K chained drafts
};

enum class FinishReason : uint8_t {
    None      = 0,
    Stop      = 1,
    Length    = 2,
    ToolCalls = 3,
    Cancelled = 4,
    Error     = 5,
};

enum class ErrorCode : int32_t {
    Ok                  = 0,
    InvalidArgument     = 1,
    IoError             = 2,
    FormatError         = 3,
    OutOfMemory         = 4,
    HipError            = 5,
    ContextOverflow     = 6,
    Cancelled           = 7,
    Unsupported         = 8,
    Busy                = 9,
};

struct Status {
    ErrorCode   code = ErrorCode::Ok;
    std::string message;

    bool ok() const noexcept { return code == ErrorCode::Ok; }
    static Status Ok() { return {}; }
    static Status Err(ErrorCode c, std::string msg) { return {c, std::move(msg)}; }
};

// ============================================================================
// Runtime Configuration & Sampling Structs
// ============================================================================
struct SamplingParams {
    float    temperature = 0.0f;       // 0.0 = strictly deterministic greedy (lowest-id tie break)
    float    top_p       = 1.0f;
    int32_t  top_k       = 0;          // 0 = disabled
    float    min_p       = 0.0f;
    uint64_t seed        = 0;          // Philox4x32-10 PRNG seed (exact T>0 reproducibility)
    bool     has_seed    = false;
    uint32_t max_tokens  = 8192;
    uint32_t min_tokens  = 0;
    bool     ignore_eos  = false;
    std::vector<int32_t> stop_token_ids;
    std::vector<std::pair<int32_t, float>> logit_bias; // token_id -> additive bias before softmax
};

struct SpecConfig {
    SpecMode        mode                   = SpecMode::Off;
    DraftWeightTier draft_tier             = DraftWeightTier::NVFP4_Sidecar;
    uint32_t        max_draft_k            = 7;      // DFlash2 / DSpark K <= 7 (chain); MTP K (default 1..3)
    uint32_t        max_tree_rows          = 8;      // DFlash2Tree total verify rows R <= 16
    bool            adaptive_cut           = true;   // cut(r) = clamp(1.34 * sqrt(r), 0.30, 0.80)
    float           fixed_cut              = 0.50f;  // used if adaptive_cut == false
    float           per_step_tau           = 0.0f;   // 0.0 = disabled (use cumulative cut)
    bool            sampled_spec           = true;   // exact T>0 Mode B rejection sampling (arch softcap applied first)
    bool            use_open_verify        = true;   // commitOpen zero-rollback cursor
    uint32_t        suffix_min_ngram       = 6;      // Stage-0 Suffix Automaton min match
    uint32_t        suffix_confident_match = 24;
    uint32_t        suffix_max_k           = 16;
    uint32_t        suffix_cooldown_steps  = 16;     // Cooldown after consecutive full reject
    bool            enable_head_screen     = true;   // greedy 1-row exact FP8 screen (C_cap=64; inkling2 only)
};

struct EngineConfig {
    // `model_path` is auto-probed (`probe_model()` in `model.hpp`): a `.dynamo` v1 bundle, a `.fitq` file
    // (or a directory holding exactly one), or an HF directory with `config.json` + `*.safetensors`.
    std::string model_path;
    std::string tokenizer_dir;         // Directory containing tokenizer.json / tiktoken files / chat template (empty = model dir)
    std::string dflash_model_dir;      // Optional path to inkling2 QAT DFlash2 directory (e.g. dflash2-nvfp4-qat/)
    std::string served_model_name      = "inkling-2-mini";
    std::string ssd_cache_dir;         // Empty = RAM-only prefix cache
    uint64_t    ssd_cache_max_bytes    = 64ULL * 1024 * 1024 * 1024; // 64 GiB default NVMe SSD cache cap
    uint64_t    ram_cache_max_bytes    = 8ULL * 1024 * 1024 * 1024;  // 8 GiB unpinned L1 RAM radix tier
    int32_t     device_id              = 0;      // Pinned R9700 card index (honors HIP_VISIBLE_DEVICES)
    uint32_t    ep_size                = 1;      // 1 = single-card; 2 = dual-card PCIe P2P EP=2 MoE + Vocab-Parallel lm_head
    int32_t     ep_peer_device_id      = -1;     // Peer GPU index for ep_size==2 (<0 => device_id + 1)
    uint32_t    tp_size                = 1;      // 1 = single-card; 2 = dual-card PCIe P2P tensor parallel (qwen4; mutually exclusive with ep_size==2)
    int32_t     tp_peer_device_id      = -1;     // Peer GPU index (TP rank 1) for tp_size==2 (<0 => device_id + 1)
    uint32_t    pinned_staging_mb      = 512;    // Hard cap on hipHostMalloc pinned staging pool (MiB)
    uint32_t    kv_budget_mb           = 0;      // 0 = auto-size from free VRAM after weights + arena
    uint32_t    max_model_len          = 65536;
    uint32_t    max_num_seqs           = 16;
    uint32_t    prefill_chunk          = 2048;
    uint32_t    busy_chunk             = 2048;
    uint32_t    kv_page_tokens         = 256;    // 1:1 with SSD Global Pages (.ips)
    uint32_t    ssd_io_threads         = 4;      // O_DIRECT pread/pwrite workers
    KVDtype     kv_dtype               = KVDtype::BF16;
    bool        kv_fp8                 = false;  // `--kv-dtype fp8`: OCP E4M3FN KV + per-row F32 scales (nemochonk DSA cache)
    SpecConfig  spec                   = {};
    bool        use_hip_graphs         = true;   // Capture/replay decode, verify & draft HIP Graphs
    bool        skip_unused_mtp        = true;   // inkling2: skip uploading mtp.* tensors when DSpark is inactive (~620 MB VRAM saved)
    bool        unpack_ctrl_bf16       = true;   // inkling2: unpack 144 tiny loop controllers (~54 MiB) to BF16 on-device at load
    bool        enable_fp8_wmma_moe    = false;  // Opt-in FP8 WMMA MoE prefill (inkling2 v_perm e2m1->e4m3; qwen4 native FP8)
    bool        enable_prefix_cache    = true;
    bool        enable_ring_snapshots  = true;   // Prompt-boundary GPU ring / recurrent snapshots for exact multi-turn reuse
    bool        enable_macro_fused     = true;   // inkling2: macro-fused visit path (fallback: modular Phase 2 path)
    bool        strict_rows_exact      = false;  // True enforces bitwise 1-row==R-row; False unlocks KV-sharing GQA Split-K
};

struct RequestMetrics {
    uint32_t prompt_tokens      = 0;
    uint32_t cached_tokens      = 0;
    uint32_t completion_tokens  = 0;
    uint32_t reasoning_tokens   = 0;
    double   prompt_ms          = 0.0;
    double   decode_ms          = 0.0;
    double   ssd_load_ms        = 0.0;
    uint64_t ssd_read_bytes     = 0;
    uint32_t spec_proposed      = 0;
    uint32_t spec_accepted      = 0;
    uint32_t spec_steps         = 0;
};

} // namespace magneto
