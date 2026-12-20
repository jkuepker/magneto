#pragma once

// models/nemochonk/include/nemochonk/constants.hpp — NemoChonk-Nano-95B-A7B-Preview facts (namespace
// magneto::nemochonk). Pure C++20. Architecture-specific constants live here, never in `include/magneto/` or
// `core/`. Values are the verified `params.json` / `tekken.json` numbers from
// docs/plans/2026-12-18-nemochonk-architecture.md §2. Runtime code reads dimensions from `NemoChonkConfig`
// (so `nemochonk-tiny` parses); these constants are reference values for tests, sizing and sanity checks.

#include <cstdint>
#include <string_view>

namespace magneto::nemochonk {

// ---- hybrid layer pattern (72 sublayers -> 40 blocks) ------------------------------------------------------
inline constexpr char kSubGdp   = 'M'; // GDP mixer: starts a block
inline constexpr char kSubDsa   = '*'; // DSA sparse MQA mixer: starts a block
inline constexpr char kSubDense = '-'; // dense FFN: attaches to the preceding mixer's block (own safetensors index)
inline constexpr char kSubMoe   = 'E'; // shortcut latent MoE: attaches to the preceding mixer's block (mixer's index)

inline constexpr std::string_view kNemoChonkHybridPattern =
    "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-";

inline constexpr uint32_t kNumSublayers = 72;
inline constexpr uint32_t kNumBlocks    = 40;
inline constexpr uint32_t kNumGdpBlocks = 32;
inline constexpr uint32_t kNumDsaBlocks = 8;
inline constexpr uint32_t kNumMoeBlocks = 28;
inline constexpr uint32_t kNumDenseFfn  = 4;

// ---- trunk -------------------------------------------------------------------------------------------------
inline constexpr uint32_t kDim             = 3072;
inline constexpr uint32_t kVocabSize       = 262144;
inline constexpr uint32_t kNumSpecialTokens = 1000;   // tekken `default_num_special_tokens`
inline constexpr uint32_t kNumResiduals    = 3;       // 3-stream wide residual
inline constexpr float    kWideResidualMaxForget = 0.1f;
inline constexpr double   kRmsNormEps      = 1e-5;
inline constexpr uint32_t kDenseHiddenDim  = 12288;

// ---- GDP (Gated DeltaProduct, rank-3 Householder) ----------------------------------------------------------
inline constexpr uint32_t kGdpQkHeads      = 24;
inline constexpr uint32_t kGdpVHeads       = 24;
inline constexpr uint32_t kGdpQkHeadDim    = 128;
inline constexpr uint32_t kGdpVHeadDim     = 64;
inline constexpr uint32_t kGdpConvKernel   = 4;
inline constexpr uint32_t kGdpHouseholder  = 3;

// ---- DSA (sparse MQA, NoPE) + indexer ----------------------------------------------------------------------
inline constexpr uint32_t kDsaHeads        = 16;
inline constexpr uint32_t kDsaKvHeads      = 1;
inline constexpr uint32_t kDsaHeadDim      = 256;
inline constexpr uint32_t kDsaIndexHeads   = 4;
inline constexpr uint32_t kDsaIndexHeadDim = 128;
inline constexpr uint32_t kDsaIndexTopk    = 2048;

// ---- shortcut latent MoE -----------------------------------------------------------------------------------
inline constexpr uint32_t kNumExperts      = 512;
inline constexpr uint32_t kExpertTopk      = 10;
inline constexpr float    kRoutedScale     = 3.16f;
inline constexpr uint32_t kExpertHiddenDim = 4096;
inline constexpr uint32_t kExpertLatentDim = 768;
inline constexpr float    kActTanhClampScale = 16.0f; // clamped_relu2(x) = max(0, 16 * tanh(x / 16))^2
inline constexpr uint32_t kMtpDepth        = 3;

// OCP MXFP4: E2M1 nibbles (2 per U8, low = even column) + one UE8M0 scale byte per 32 elements of the K dim.
inline constexpr uint32_t kMxfp4BlockSize  = 32;

// ---- tekken (v15) vocabulary layout -------------------------------------------------------------------------
// ids [0, 1000): `special_tokens` (rank == id); ids [1000, 262144): base BPE rank r -> id r + 1000.
inline constexpr uint32_t kNumBaseVocab = kVocabSize - kNumSpecialTokens; // 261144

// Fixed control ids (verified tekken v15 layout). Any other control id ([THINK], [ARGS], ...) is resolved by
// name from `tekken.json` at load (`TekkenTokenizer::special_id`).
inline constexpr int32_t kTokUnk               = 0;  // <unk>
inline constexpr int32_t kTokBos               = 1;  // <s>
inline constexpr int32_t kTokEos               = 2;  // </s>
inline constexpr int32_t kTokInst              = 3;  // [INST]
inline constexpr int32_t kTokInstEnd           = 4;  // [/INST]
inline constexpr int32_t kTokAvailableTools    = 5;  // [AVAILABLE_TOOLS]
inline constexpr int32_t kTokAvailableToolsEnd = 6;  // [/AVAILABLE_TOOLS]
inline constexpr int32_t kTokToolResults       = 7;  // [TOOL_RESULTS]
inline constexpr int32_t kTokToolResultsEnd    = 8;  // [/TOOL_RESULTS]
inline constexpr int32_t kTokToolCalls         = 9;  // [TOOL_CALLS]
inline constexpr int32_t kTokImg               = 10; // [IMG]
inline constexpr int32_t kTokPad               = 11; // <pad>
inline constexpr int32_t kTokSystemPrompt      = 17; // [SYSTEM_PROMPT]
inline constexpr int32_t kTokSystemPromptEnd   = 18; // [/SYSTEM_PROMPT]

// Tekken v15 pre-tokenizer (`config.pattern`, JSON-unescaped). The hand-written matcher in
// nemochonk_tokenizer.cpp implements exactly this regex; `TekkenTokenizer` refuses any tekken.json whose
// pattern differs. Digit runs split into 1..3-digit groups aligned from the right ("1234567" -> 1|234|567).
inline constexpr std::string_view kTekkenPattern =
    "[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]*[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]+|"
    "[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]+[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]*|"
    "\\p{N}{1,3}(?=(?:\\p{N}{3})*(?!\\p{N}))|\\p{N}{1,2}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n/]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";

} // namespace magneto::nemochonk
