#pragma once

// models/qwen4/include/qwen4/constants.hpp — Qwen4 tokenizer / protocol constants (namespace magneto::qwen4).
// Pure C++20. Architecture-specific facts live here, never in `include/magneto/` or `core/`.

#include <array>
#include <cstdint>

namespace magneto::qwen4 {

inline constexpr int32_t kTokEndOfText       = 248044; // <|endoftext|>  (PAD, PLE segment reset, EOS #2)
inline constexpr int32_t kTokImStart         = 248045; // <|im_start|>
inline constexpr int32_t kTokImEnd           = 248046; // <|im_end|>     (EOS #1)
inline constexpr int32_t kTokToolCall        = 248058; // <tool_call>
inline constexpr int32_t kTokToolCallEnd     = 248059; // </tool_call>
inline constexpr int32_t kTokToolResponse    = 248066; // <tool_response>
inline constexpr int32_t kTokToolResponseEnd = 248067; // </tool_response>
inline constexpr int32_t kTokThink           = 248068; // <think>
inline constexpr int32_t kTokThinkEnd        = 248069; // </think>

inline constexpr int32_t kPadTokenId = kTokEndOfText;
inline constexpr std::array<int32_t, 2> kEosTokenIds = {kTokImEnd, kTokEndOfText};

inline constexpr uint32_t kVocabBase   = 248044; // tiktoken base ranks 0..248043
inline constexpr uint32_t kNumSpecials = 276;    // 248044..248319
inline constexpr uint32_t kVocabReal   = kVocabBase + kNumSpecials; // 248320

} // namespace magneto::qwen4
