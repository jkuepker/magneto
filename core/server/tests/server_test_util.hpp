#pragma once

// core/server/tests/server_test_util.hpp — check macro and synthetic tokenizer shared by the server-bridge tests.

#include "magneto/tokenizer.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>

namespace {

int g_fail = 0;
#define CHECK(c)                                                              \
    do {                                                                      \
        if (!(c)) {                                                           \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); \
            ++g_fail;                                                         \
        }                                                                     \
    } while (0)

// Synthetic inkling2 tiktoken vocabulary: 256 byte tokens plus the specials.
inline std::unique_ptr<magneto::Tokenizer> make_tokenizer(const std::filesystem::path& dir) {
    auto b64 = [](const std::string& raw) {
        static constexpr char tab[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        std::string           out;
        for (size_t i = 0; i < raw.size(); i += 3) {
            const size_t n = std::min<size_t>(3, raw.size() - i);
            uint32_t     v = 0;
            for (size_t j = 0; j < 3; ++j) v = (v << 8) | (j < n ? uint8_t(raw[i + j]) : 0u);
            for (size_t j = 0; j < 4; ++j) out.push_back(j <= n ? tab[(v >> (18 - 6 * j)) & 63u] : '=');
        }
        return out;
    };
    auto special = [](int id) -> std::string {
        switch (id) {
            case 199999: return "<|endoftext|>";
            case 200000: return "<|message_user|>";
            case 200001: return "<|message_model|>";
            case 200002: return "<|message_system|>";
            case 200003: return "<|message_tool|>";
            case 200004: return "<|content_text|>";
            case 200005: return "<|content_image|>";
            case 200006: return "<|content_model_end_sampling|>";
            case 200008: return "<|content_thinking|>";
            case 200010: return "<|end_message|>";
            case 200022: return "<|content_tool_error|>";
            case 200024: return "<|content_xml|>";
            case 200028: return "<|begin_of_text|>";
            case 200049: return "<|content_invoke_tool_json|>";
            case 200057: return "<|content_invoke_tool_text|>";
            default: return "<|unused_" + std::to_string(id) + "|>";
        }
    };
    std::filesystem::create_directories(dir / "tiktoken");
    {
        std::ofstream model(dir / "tiktoken" / "tokenizer.model");
        for (int b = 0; b < 256; ++b) model << b64(std::string(1, char(b))) << ' ' << b << '\n';
        std::ofstream cfg(dir / "tokenizer_config.json");
        cfg << "{\"eos_token\":\"<|content_model_end_sampling|>\",\"pad_token\":\"<|endoftext|>\","
               "\"added_tokens_decoder\":{";
        for (int id = 199998; id < 200058; ++id) {
            model << b64(special(id)) << ' ' << id << '\n';
            cfg << (id > 199998 ? "," : "") << '"' << id << "\":{\"content\":\"" << special(id)
                << "\",\"special\":true}";
        }
        cfg << "}}\n";
    }
    std::unique_ptr<magneto::Tokenizer> tok;
    CHECK(magneto::Tokenizer::load(dir.string(), &tok).ok());
    return tok;
}

} // namespace
