// src/tokenizer/tiktoken.cpp — Native C++20 Inkling-2-Mini Tiktoken / Byte-Level BPE Tokenizer
//
// Zero-Python, zero-regex-lib implementation matching HuggingFace AutoTokenizer 100% token-for-token:
//   - Loads `tiktoken/tokenizer.model` + `tokenizer_config.json` (fast path), with fallback to `tokenizer.json`.
//   - Splits 0..199997 ordinary BPE ranks from 199998..200057 special tokens (60 Inkling control tokens).
//   - Hand-written UTF-8 Unicode o200k pretokenizer using exact Rust tokenizers category tables.
//   - Open-addressing flat hash table + linked-list/min-heap BPE encoder (O(N log N) worst-case).

#include "magneto/tokenizer.hpp"
#include "tokenizer_internal.hpp"
#include "unicode_tables.hpp"

#include <simdjson.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <climits>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <span>
#include <memory>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace magneto {
namespace {

namespace fs = std::filesystem;

inline uint64_t mix64(uint64_t h) noexcept {
    h ^= h >> 30;
    h *= 0xbf58476d1ce4e5b9ULL;
    h ^= h >> 27;
    h *= 0x94d049bb133111ebULL;
    h ^= h >> 31;
    return h;
}

// Pack 3..8 bytes into a single little-endian uint64_t (zero-padded in high bytes).
inline uint64_t pack_inline_bytes(const char* data, size_t len) noexcept {
    if (len == 8) {
        uint64_t v = 0;
        std::memcpy(&v, data, 8);
        return v;
    }
    if (len >= 4) {
        uint32_t lo = 0, hi = 0;
        std::memcpy(&lo, data, 4);
        std::memcpy(&hi, data + len - 4, 4);
        return static_cast<uint64_t>(lo) | (static_cast<uint64_t>(hi) << ((len - 4) * 8));
    }
    // len == 3
    return static_cast<uint64_t>(static_cast<uint8_t>(data[0])) |
           (static_cast<uint64_t>(static_cast<uint8_t>(data[1])) << 8) |
           (static_cast<uint64_t>(static_cast<uint8_t>(data[2])) << 16);
}

inline uint64_t hash_inline_bytes(uint64_t packed, size_t len) noexcept {
    return mix64(packed ^ (static_cast<uint64_t>(len) * 0x9e3779b97f4a7c15ULL));
}

// Fast 8-byte chunked hash for pieces > 8 bytes (and general piece cache keys).
inline uint64_t hash_bytes_long(const char* data, size_t len) noexcept {
    uint64_t h = 0x243f6a8885a308d3ULL ^ (static_cast<uint64_t>(len) * 0x9e3779b97f4a7c15ULL);
    size_t i = 0;
    while (i + 8 <= len) {
        uint64_t w = 0;
        std::memcpy(&w, data + i, 8);
        h ^= w * 0xbf58476d1ce4e5b9ULL;
        h = (h << 27) | (h >> 37);
        h = h * 0x94d049bb133111ebULL + 0x52dce729ULL;
        i += 8;
    }
    if (i < len) {
        uint64_t tail = 0;
        const size_t rem = len - i;
        if (rem >= 4) {
            uint32_t lo = 0, hi = 0;
            std::memcpy(&lo, data + i, 4);
            std::memcpy(&hi, data + len - 4, 4);
            tail = static_cast<uint64_t>(lo) | (static_cast<uint64_t>(hi) << ((rem - 4) * 8));
        } else {
            for (size_t k = 0; k < rem; ++k) {
                tail |= static_cast<uint64_t>(static_cast<uint8_t>(data[i + k])) << (k * 8);
            }
        }
        h ^= tail * 0xbf58476d1ce4e5b9ULL;
    }
    return mix64(h);
}

// Per-thread lock-free direct-mapped L2-resident piece -> token IDs cache.
// Each entry is exactly 1 cache line (64 B): 2048 entries = 128 KiB/thread.
// Covers pieces up to 32 bytes that encode to 1..5 tokens (100% bit-exact via full byte compare).
struct alignas(64) PieceCacheEntry {
    uint64_t tok_uid   = 0;
    uint8_t  piece_len = 0;
    uint8_t  num_toks  = 0;
    uint16_t hash_tag  = 0;
    char     bytes[32] = {};
    int32_t  tokens[5] = {};
};
static_assert(sizeof(PieceCacheEntry) == 64, "PieceCacheEntry must fit in one 64B cache line");

constexpr size_t kPieceCacheSize = 4096u;
constexpr size_t kPieceCacheMask = kPieceCacheSize - 1u;

struct ThreadLocalBpeScratch {
    struct Node {
        uint32_t start    = 0;
        uint32_t end      = 0;
        int32_t  prev     = -1;
        int32_t  next     = -1;
        int32_t  token_id = -1;
        uint8_t  alive    = 1;
    };
    struct Cand {
        int32_t  rank;
        uint32_t left_start;
        int32_t  left_idx;
        int32_t  right_idx;
        uint32_t merged_end;
    };

    std::array<PieceCacheEntry, kPieceCacheSize> piece_cache{};
    std::vector<Node> nodes;
    std::vector<Cand> heap;
};

inline ThreadLocalBpeScratch& tls_bpe_scratch() noexcept {
    thread_local ThreadLocalBpeScratch scratch;
    return scratch;
}

inline std::atomic<uint64_t> g_next_tokenizer_uid{1};

// Fallbacks used only when the checkpoint's tokenizer_config.json does not name EOS / PAD. The real
// ids are read from the checkpoint; these mirror the Inkling-2-Mini vocabulary the baseline shipped with.
inline constexpr uint32_t kFallbackVocabSize = 200058;
inline constexpr int32_t  kFallbackEosId     = 200006;
inline constexpr int32_t  kFallbackPadId     = 199999;

// Decode one UTF-8 scalar value at `pos`, returning byte length (1..4).
// Invalid UTF-8 sequences consume 1 byte and return replacement sentinel `0xFFFFFFFFu`.
inline uint32_t decode_utf8(std::string_view s, size_t pos, size_t* out_len) noexcept {
    const size_t n = s.size();
    const uint8_t b0 = static_cast<uint8_t>(s[pos]);
    if (b0 < 0x80u) {
        *out_len = 1;
        return b0;
    }
    if ((b0 & 0xE0u) == 0xC0u && pos + 1 < n) {
        const uint8_t b1 = static_cast<uint8_t>(s[pos + 1]);
        if ((b1 & 0xC0u) == 0x80u) {
            uint32_t cp = ((b0 & 0x1Fu) << 6) | (b1 & 0x3Fu);
            if (cp >= 0x80u) {
                *out_len = 2;
                return cp;
            }
        }
    } else if ((b0 & 0xF0u) == 0xE0u && pos + 2 < n) {
        const uint8_t b1 = static_cast<uint8_t>(s[pos + 1]);
        const uint8_t b2 = static_cast<uint8_t>(s[pos + 2]);
        if ((b1 & 0xC0u) == 0x80u && (b2 & 0xC0u) == 0x80u) {
            uint32_t cp = ((b0 & 0x0Fu) << 12) | ((b1 & 0x3Fu) << 6) | (b2 & 0x3Fu);
            if (cp >= 0x800u && !(cp >= 0xD800u && cp <= 0xDFFFu)) {
                *out_len = 3;
                return cp;
            }
        }
    } else if ((b0 & 0xF8u) == 0xF0u && pos + 3 < n) {
        const uint8_t b1 = static_cast<uint8_t>(s[pos + 1]);
        const uint8_t b2 = static_cast<uint8_t>(s[pos + 2]);
        const uint8_t b3 = static_cast<uint8_t>(s[pos + 3]);
        if ((b1 & 0xC0u) == 0x80u && (b2 & 0xC0u) == 0x80u && (b3 & 0xC0u) == 0x80u) {
            uint32_t cp = ((b0 & 0x07u) << 18) | ((b1 & 0x3Fu) << 12) |
                          ((b2 & 0x3Fu) << 6) | (b3 & 0x3Fu);
            if (cp >= 0x10000u && cp <= 0x10FFFFu) {
                *out_len = 4;
                return cp;
            }
        }
    }
    *out_len = 1;
    return 0xFFFFFFFFu;
}

// Match case-insensitive contraction `(?i:'s|'t|'re|'ve|'m|'ll|'d)` at byte offset `pos`.
// Includes Unicode simple case folding for 's' -> U+017F (LATIN SMALL LETTER LONG S).
inline size_t match_contraction(std::string_view s, size_t pos) noexcept {
    const size_t n = s.size();
    if (pos >= n || s[pos] != '\'') return 0;
    const size_t p1 = pos + 1;
    if (p1 >= n) return 0;
    const uint8_t b1 = static_cast<uint8_t>(s[p1]);
    if (b1 < 0x80u) {
        const uint8_t lo1 = b1 | 0x20u;
        if (lo1 == 's' || lo1 == 't' || lo1 == 'm' || lo1 == 'd') {
            return 2;
        }
        if (p1 + 1 < n) {
            const uint8_t b2 = static_cast<uint8_t>(s[p1 + 1]);
            if (b2 < 0x80u) {
                const uint8_t lo2 = b2 | 0x20u;
                if (((lo1 == 'r' || lo1 == 'v') && lo2 == 'e') || (lo1 == 'l' && lo2 == 'l')) {
                    return 3;
                }
            }
        }
        return 0;
    }
    size_t l1 = 0;
    uint32_t c1 = decode_utf8(s, p1, &l1);
    if (c1 == 0x017Fu) {
        return 1 + l1;
    }
    return 0;
}

// Exact o200k-style pretokenizer regex scanner (matches tokenizer.json Split regex 100%).
// Returns end byte offset of next piece starting at `pos` (always > pos when pos < s.size()).
size_t next_pretoken_end(std::string_view s, size_t pos) noexcept {
    using namespace detail;
    const size_t n = s.size();
    if (pos >= n) return pos;

    const char* const ptr = s.data();
    const uint8_t b0 = static_cast<uint8_t>(ptr[pos]);
    // Complete pure-ASCII fast path covering Branches 1..7 (words, numbers, punctuation, whitespace):
    // handles ~99% of English, code, math, and JSON prompts with zero UTF-8 decoding or lambda overhead,
    // falling through to the exact Unicode scanner whenever a multi-byte UTF-8 byte (>= 0x80) is encountered.
    if (b0 < 0x80u) {
        const uint8_t c0 = kAsciiCat[b0];
        const bool pfx = (b0 != '\r' && b0 != '\n' && ((c0 & (kCatLetter | kCatNumber)) == 0));
        const size_t p = (pfx && pos + 1 < n) ? (pos + 1) : pos;
        const uint8_t bp = static_cast<uint8_t>(ptr[p]);
        if (bp < 0x80u) {
            if (bp >= 'a' && bp <= 'z') {
                size_t cur = p + 1;
                while (cur < n && static_cast<uint8_t>(ptr[cur]) >= 'a' && static_cast<uint8_t>(ptr[cur]) <= 'z') {
                    ++cur;
                }
                if (cur == n || static_cast<uint8_t>(ptr[cur]) < 0x80u) {
                    if (cur < n && ptr[cur] == '\'') {
                        cur += match_contraction(s, cur);
                    }
                    return cur;
                }
            } else if (bp >= 'A' && bp <= 'Z') {
                size_t cur = p + 1;
                while (cur < n && static_cast<uint8_t>(ptr[cur]) >= 'A' && static_cast<uint8_t>(ptr[cur]) <= 'Z') {
                    ++cur;
                }
                if (cur == n || static_cast<uint8_t>(ptr[cur]) < 0x80u) {
                    while (cur < n && static_cast<uint8_t>(ptr[cur]) >= 'a' && static_cast<uint8_t>(ptr[cur]) <= 'z') {
                        ++cur;
                    }
                    if (cur == n || static_cast<uint8_t>(ptr[cur]) < 0x80u) {
                        if (cur < n && ptr[cur] == '\'') {
                            cur += match_contraction(s, cur);
                        }
                        return cur;
                    }
                }
            } else if ((c0 & kCatNumber) != 0) {
                // Branch 3 ASCII digit fast path: \p{N}{1,3}
                size_t cur = pos + 1;
                if (cur < n && static_cast<uint8_t>(ptr[cur]) >= '0' && static_cast<uint8_t>(ptr[cur]) <= '9') {
                    ++cur;
                    if (cur < n && static_cast<uint8_t>(ptr[cur]) >= '0' && static_cast<uint8_t>(ptr[cur]) <= '9') {
                        return cur + 1;
                    }
                }
                if (cur == n || static_cast<uint8_t>(ptr[cur]) < 0x80u) {
                    return cur;
                }
            } else {
                // Branch 4 ASCII punctuation/operator fast path: ` ?[^\s\p{L}\p{N}]+[\r\n/]*`
                const size_t q = (b0 == ' ') ? (pos + 1) : pos;
                if (q < n) {
                    const uint8_t bq = static_cast<uint8_t>(ptr[q]);
                    if (bq < 0x80u && (kAsciiCat[bq] & (kCatSpace | kCatLetter | kCatNumber)) == 0) {
                        size_t cur = q + 1;
                        while (cur < n) {
                            const uint8_t ch = static_cast<uint8_t>(ptr[cur]);
                            if (ch >= 0x80u || (kAsciiCat[ch] & (kCatSpace | kCatLetter | kCatNumber)) != 0) {
                                break;
                            }
                            ++cur;
                        }
                        if (cur == n || static_cast<uint8_t>(ptr[cur]) < 0x80u) {
                            while (cur < n && (ptr[cur] == '\r' || ptr[cur] == '\n' || ptr[cur] == '/')) {
                                ++cur;
                            }
                            return cur;
                        }
                    }
                }
                // Branches 5, 6, 7 ASCII whitespace fast path: \s*[\r\n]+ | \s+(?!\S) | \s+
                if ((c0 & kCatSpace) != 0) {
                    size_t cur = pos;
                    size_t prev_cur = pos;
                    size_t last_nl_end = 0;
                    while (cur < n) {
                        const uint8_t ch = static_cast<uint8_t>(ptr[cur]);
                        if (ch >= 0x80u || (kAsciiCat[ch] & kCatSpace) == 0) {
                            break;
                        }
                        prev_cur = cur;
                        ++cur;
                        if (ch == '\r' || ch == '\n') {
                            last_nl_end = cur;
                        }
                    }
                    if (cur == n || static_cast<uint8_t>(ptr[cur]) < 0x80u) {
                        if (last_nl_end > 0) return last_nl_end;
                        if (cur == n) return cur;
                        if (prev_cur > pos) return prev_cur;
                        return cur;
                    }
                }
            }
        }
    }

    auto is_prefix_a = [](uint32_t cp, uint8_t cat) noexcept -> bool {
        return cp != '\r' && cp != '\n' && ((cat & (kCatLetter | kCatNumber)) == 0);
    };

    size_t l0 = 0;
    uint32_t cp0 = decode_utf8(s, pos, &l0);
    uint8_t cat0 = unicode_category(cp0);

    // Helper for Branch 1 body: U* L+ contraction? starting at `p`.
    // Returns end offset > p on match, or 0 on failure.
    auto try_branch1_body = [&](size_t p) noexcept -> size_t {
        if (p >= n) return 0;
        size_t cur = p;
        size_t last_l_end = 0;
        // Greedily consume U* while tracking rightmost char inside U* that is also in L.
        while (cur < n) {
            size_t cl = 0;
            uint32_t cp = decode_utf8(s, cur, &cl);
            uint8_t cat = unicode_category(cp);
            if ((cat & kCatUpperMark) == 0) break;
            cur += cl;
            if ((cat & kCatLowerMark) != 0) {
                last_l_end = cur;
            }
        }
        const size_t u_end = cur;
        // Greedily consume L* after u_end.
        while (cur < n) {
            size_t cl = 0;
            uint32_t cp = decode_utf8(s, cur, &cl);
            uint8_t cat = unicode_category(cp);
            if ((cat & kCatLowerMark) == 0) break;
            cur += cl;
        }
        size_t end = 0;
        if (cur > u_end) {
            end = cur;
        } else if (last_l_end > 0) {
            // Backtrack U* to the rightmost character that belongs to L (Lm|Lo|M).
            end = last_l_end;
        } else {
            return 0;
        }
        end += match_contraction(s, end);
        return end;
    };

    // Branch 1: [^\r\n\p{L}\p{N}]? U* L+ contraction?
    if (is_prefix_a(cp0, cat0)) {
        if (size_t e = try_branch1_body(pos + l0); e > 0) return e;
    }
    if (size_t e = try_branch1_body(pos); e > 0) return e;

    // Helper for Branch 2 body: U+ L* contraction? starting at `p`.
    auto try_branch2_body = [&](size_t p) noexcept -> size_t {
        if (p >= n) return 0;
        size_t cur = p;
        while (cur < n) {
            size_t cl = 0;
            uint32_t cp = decode_utf8(s, cur, &cl);
            uint8_t cat = unicode_category(cp);
            if ((cat & kCatUpperMark) == 0) break;
            cur += cl;
        }
        if (cur == p) return 0;
        while (cur < n) {
            size_t cl = 0;
            uint32_t cp = decode_utf8(s, cur, &cl);
            uint8_t cat = unicode_category(cp);
            if ((cat & kCatLowerMark) == 0) break;
            cur += cl;
        }
        cur += match_contraction(s, cur);
        return cur;
    };

    // Branch 2: [^\r\n\p{L}\p{N}]? U+ L* contraction?
    if (is_prefix_a(cp0, cat0)) {
        if (size_t e = try_branch2_body(pos + l0); e > 0) return e;
    }
    if (size_t e = try_branch2_body(pos); e > 0) return e;

    // Branch 3: \p{N}{1,3}
    if ((cat0 & kCatNumber) != 0) {
        size_t cur = pos + l0;
        for (int k = 1; k < 3 && cur < n; ++k) {
            size_t cl = 0;
            uint32_t cp = decode_utf8(s, cur, &cl);
            if ((unicode_category(cp) & kCatNumber) == 0) break;
            cur += cl;
        }
        return cur;
    }

    // Branch 4: ` ?[^\s\p{L}\p{N}]+[\r\n/]*`
    {
        size_t p = pos;
        if (cp0 == ' ') {
            p = pos + 1;
        }
        size_t cur = p;
        while (cur < n) {
            size_t cl = 0;
            uint32_t cp = decode_utf8(s, cur, &cl);
            uint8_t cat = unicode_category(cp);
            if ((cat & (kCatSpace | kCatLetter | kCatNumber)) != 0) break;
            cur += cl;
        }
        if (cur > p) {
            while (cur < n && (s[cur] == '\r' || s[cur] == '\n' || s[cur] == '/')) {
                ++cur;
            }
            return cur;
        }
    }

    // Branches 5, 6, 7 all start with \s (or [\r\n], which is a subset of \s).
    if ((cat0 & kCatSpace) != 0) {
        size_t cur = pos;
        size_t prev_cur = pos;
        size_t last_nl_end = 0;
        while (cur < n) {
            size_t cl = 0;
            uint32_t cp = decode_utf8(s, cur, &cl);
            uint8_t cat = unicode_category(cp);
            if ((cat & kCatSpace) == 0) break;
            prev_cur = cur;
            cur += cl;
            if (cp == '\r' || cp == '\n') {
                last_nl_end = cur;
            }
        }
        // Branch 5: \s*[\r\n]+
        if (last_nl_end > 0) {
            return last_nl_end;
        }
        // Branch 6: \s+(?!\S)
        if (cur == n) {
            return cur;
        }
        if (prev_cur > pos) {
            return prev_cur;
        }
        // Branch 7: \s+
        return cur;
    }

    // Fallback (unreachable for valid categories, guarantees progress).
    return pos + l0;
}

// Fast base64 decoder for tiktoken/tokenizer.model lines.
bool decode_base64(std::string_view in, std::string* out) {
    static constexpr std::array<int8_t, 256> kTable = []() {
        std::array<int8_t, 256> t{};
        t.fill(-1);
        for (int c = 'A'; c <= 'Z'; ++c) t[static_cast<size_t>(c)] = static_cast<int8_t>(c - 'A');
        for (int c = 'a'; c <= 'z'; ++c) t[static_cast<size_t>(c)] = static_cast<int8_t>(c - 'a' + 26);
        for (int c = '0'; c <= '9'; ++c) t[static_cast<size_t>(c)] = static_cast<int8_t>(c - '0' + 52);
        t[static_cast<size_t>('+')] = 62;
        t[static_cast<size_t>('/')] = 63;
        return t;
    }();

    out->clear();
    out->reserve((in.size() * 3) / 4);
    uint32_t accum = 0;
    int bits = 0;
    for (char ch : in) {
        if (ch == '=') break;
        int8_t v = kTable[static_cast<uint8_t>(ch)];
        if (v < 0) return false;
        accum = (accum << 6) | static_cast<uint32_t>(v);
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            out->push_back(static_cast<char>((accum >> bits) & 0xFFu));
        }
    }
    return true;
}

// GPT-2 ByteLevel unicode-to-byte inverse table (used when loading fallback `tokenizer.json`).
const std::array<int16_t, 512>& gpt2_unicode_to_byte() {
    static const std::array<int16_t, 512> kMap = []() {
        std::array<int16_t, 512> m{};
        m.fill(-1);
        std::array<bool, 256> direct{};
        for (int b = '!'; b <= '~'; ++b) direct[static_cast<size_t>(b)] = true;
        for (int b = 0xA1; b <= 0xAC; ++b) direct[static_cast<size_t>(b)] = true;
        for (int b = 0xAE; b <= 0xFF; ++b) direct[static_cast<size_t>(b)] = true;
        int extra = 256;
        for (int b = 0; b < 256; ++b) {
            if (direct[static_cast<size_t>(b)]) {
                m[static_cast<size_t>(b)] = static_cast<int16_t>(b);
            } else {
                m[static_cast<size_t>(extra++)] = static_cast<int16_t>(b);
            }
        }
        return m;
    }();
    return kMap;
}

bool unmap_gpt2_byte_level(std::string_view utf8_sym, std::string* out) {
    const auto& u2b = gpt2_unicode_to_byte();
    out->clear();
    out->reserve(utf8_sym.size());
    size_t pos = 0;
    while (pos < utf8_sym.size()) {
        size_t len = 0;
        uint32_t cp = decode_utf8(utf8_sym, pos, &len);
        if (cp >= u2b.size() || u2b[cp] < 0) return false;
        out->push_back(static_cast<char>(u2b[cp]));
        pos += len;
    }
    return true;
}

struct TokenSlice {
    uint32_t offset = 0;
    uint32_t len    = 0;
};

// 16-byte open-addressing BPE slot:
//   - For 3..8 byte tokens (~88% of vocab): stores the EXACT bytes inline in `key_or_hash`
//     with `meta == len` (bit 31 == 0) -> zero `byte_arena_` dereference, zero `memcmp`!
//   - For >8 byte tokens: stores 64-bit hash in `key_or_hash` and `0x80000000u | (offset<<8) | len` in `meta`.
struct HashSlot {
    uint64_t key_or_hash = 0;
    int32_t  id          = -1; // -1 = empty
    uint32_t meta        = 0;
};

class TiktokenTokenizer final : public Tokenizer, public detail::VocabFastView {
public:
    TiktokenTokenizer()
        : instance_uid_(g_next_tokenizer_uid.fetch_add(1u, std::memory_order_relaxed)),
          chat_(detail::make_inkling_chat_encoder(*this)) {}

    std::span<const int32_t> eos_token_ids() const noexcept override {
        return std::span<const int32_t>(&eos_id_, 1);
    }
    const IChatEncoder& chat() const noexcept override { return *chat_; }

    uint32_t vocab_size_real() const noexcept override { return vocab_size_real_; }
    int32_t  eos_token_id() const noexcept override { return eos_id_; }
    int32_t  pad_token_id() const noexcept override { return pad_id_; }

    uint32_t num_bpe_tokens() const noexcept override { return num_bpe_tokens_; }

    std::string_view raw_token_bytes(int32_t id) const noexcept override {
        if (id < 0 || static_cast<size_t>(id) >= slices_.size()) return {};
        const TokenSlice& sl = slices_[static_cast<size_t>(id)];
        return std::string_view(byte_arena_.data() + sl.offset, sl.len);
    }

    Status load_from_dir(const std::string& tokenizer_dir) {
        fs::path root(tokenizer_dir);
        fs::path model_path;
        fs::path tok_json_path;
        fs::path cfg_path;

        if (fs::is_regular_file(root)) {
            if (root.filename() == "tokenizer.model") {
                model_path = root;
                cfg_path = root.parent_path().parent_path() / "tokenizer_config.json";
                if (!fs::exists(cfg_path)) {
                    cfg_path = root.parent_path() / "tokenizer_config.json";
                }
            } else if (root.filename() == "tokenizer.json") {
                tok_json_path = root;
                cfg_path = root.parent_path() / "tokenizer_config.json";
            } else {
                return Status::Err(ErrorCode::InvalidArgument,
                                   "Unsupported tokenizer file path: " + tokenizer_dir);
            }
        } else {
            fs::path cand_model = root / "tiktoken" / "tokenizer.model";
            if (fs::exists(cand_model)) {
                model_path = cand_model;
            } else if (fs::exists(root / "tokenizer.model")) {
                model_path = root / "tokenizer.model";
            }
            if (fs::exists(root / "tokenizer.json")) {
                tok_json_path = root / "tokenizer.json";
            }
            if (fs::exists(root / "tokenizer_config.json")) {
                cfg_path = root / "tokenizer_config.json";
            }
        }

        // First read tokenizer_config.json if present to collect exact special token map + eos/pad.
        std::unordered_map<int32_t, std::string> cfg_specials;
        std::string eos_str;
        std::string pad_str;
        if (!cfg_path.empty() && fs::exists(cfg_path)) {
            Status st = parse_tokenizer_config(cfg_path.string(), &cfg_specials, &eos_str, &pad_str);
            if (!st.ok()) return st;
        }

        Status st = Status::Ok();
        if (!model_path.empty()) {
            st = load_tiktoken_model(model_path.string(), cfg_specials);
        } else if (!tok_json_path.empty()) {
            st = load_tokenizer_json(tok_json_path.string(), cfg_specials);
        } else {
            return Status::Err(ErrorCode::IoError,
                               "Neither tiktoken/tokenizer.model nor tokenizer.json found in: " +
                                   tokenizer_dir);
        }
        if (!st.ok()) return st;

        // Resolve EOS / PAD IDs from tokenizer_config.json strings if present, else Inkling defaults.
        if (!eos_str.empty()) {
            if (auto it = special_str_to_id_.find(eos_str); it != special_str_to_id_.end()) {
                eos_id_ = it->second;
            }
        }
        if (!pad_str.empty()) {
            if (auto it = special_str_to_id_.find(pad_str); it != special_str_to_id_.end()) {
                pad_id_ = it->second;
            }
        }

        build_special_matcher();
        return Status::Ok();
    }

    Status encode(std::string_view text,
                  bool allow_special,
                  std::vector<int32_t>* out_ids) const override {
        if (!out_ids) {
            return Status::Err(ErrorCode::InvalidArgument, "out_ids is null");
        }
        out_ids->clear();
        if (text.empty()) return Status::Ok();

        out_ids->reserve(text.size() / 3 + 8);
        if (!allow_special || specials_sorted_.empty()) {
            encode_ordinary(text, out_ids);
            return Status::Ok();
        }

        size_t seg_start = 0;
        size_t i = 0;
        const size_t n = text.size();
        const char* const ptr = text.data();

        // SIMD memchr fast path when all special tokens share a single leading byte (e.g. '<' for Inkling's `<|...|>`).
        if (single_special_first_ >= 0) {
            const int first_ch = single_special_first_;
            const int second_ch = single_special_second_;
            const auto& bucket = specials_by_first_[static_cast<uint8_t>(first_ch)];
            while (i < n) {
                const void* found = std::memchr(ptr + i, first_ch, n - i);
                if (!found) break;
                const size_t pos = static_cast<size_t>(static_cast<const char*>(found) - ptr);
                if (second_ch >= 0 &&
                    (pos + 1 >= n || static_cast<uint8_t>(ptr[pos + 1]) != static_cast<uint8_t>(second_ch))) {
                    i = pos + 1;
                    continue;
                }
                int32_t matched_id = -1;
                size_t matched_len = 0;
                const size_t rem = n - pos;
                for (const auto& sp : bucket) {
                    if (sp.text.size() <= rem &&
                        std::memcmp(ptr + pos, sp.text.data(), sp.text.size()) == 0) {
                        matched_id = sp.id;
                        matched_len = sp.text.size();
                        break; // sorted longest-first
                    }
                }
                if (matched_id >= 0) {
                    if (pos > seg_start) {
                        encode_ordinary(text.substr(seg_start, pos - seg_start), out_ids);
                    }
                    out_ids->push_back(matched_id);
                    i = pos + matched_len;
                    seg_start = i;
                } else {
                    i = pos + 1;
                }
            }
            if (seg_start < n) {
                encode_ordinary(text.substr(seg_start, n - seg_start), out_ids);
            }
            return Status::Ok();
        }

        while (i < n) {
            const uint8_t b = static_cast<uint8_t>(ptr[i]);
            if (special_first_byte_[b]) {
                int32_t matched_id = -1;
                size_t matched_len = 0;
                const auto& bucket = specials_by_first_[b];
                for (const auto& sp : bucket) {
                    if (sp.text.size() <= n - i &&
                        std::memcmp(ptr + i, sp.text.data(), sp.text.size()) == 0) {
                        matched_id = sp.id;
                        matched_len = sp.text.size();
                        break; // sorted longest-first
                    }
                }
                if (matched_id >= 0) {
                    if (i > seg_start) {
                        encode_ordinary(text.substr(seg_start, i - seg_start), out_ids);
                    }
                    out_ids->push_back(matched_id);
                    i += matched_len;
                    seg_start = i;
                    continue;
                }
            }
            ++i;
        }
        if (seg_start < n) {
            encode_ordinary(text.substr(seg_start, n - seg_start), out_ids);
        }
        return Status::Ok();
    }

    std::string decode(std::span<const int32_t> id_span, bool skip_special) const override {
        const int32_t* const ids = id_span.data();
        const size_t count = id_span.size();
        if (!ids || count == 0) return {};
        const size_t num_slices = slices_.size();
        const TokenSlice* const sl_data = slices_.data();
        const uint8_t* const sp_data = is_special_.data();
        const char* const arena = byte_arena_.data();

        // Exact two-pass decode for count >= 16: one allocation, direct memcpy with zero reallocation checks.
        if (count >= 16) {
            size_t total_len = 0;
            if (skip_special) {
                for (size_t i = 0; i < count; ++i) {
                    const int32_t id = ids[i];
                    if (static_cast<uint32_t>(id) < num_slices && !sp_data[id]) {
                        total_len += sl_data[id].len;
                    }
                }
            } else {
                for (size_t i = 0; i < count; ++i) {
                    const int32_t id = ids[i];
                    if (static_cast<uint32_t>(id) < num_slices) {
                        total_len += sl_data[id].len;
                    }
                }
            }
            std::string out(total_len, '\0');
            char* dst = out.data();
            if (skip_special) {
                for (size_t i = 0; i < count; ++i) {
                    const int32_t id = ids[i];
                    if (static_cast<uint32_t>(id) < num_slices && !sp_data[id]) {
                        const TokenSlice& sl = sl_data[id];
                        std::memcpy(dst, arena + sl.offset, sl.len);
                        dst += sl.len;
                    }
                }
            } else {
                for (size_t i = 0; i < count; ++i) {
                    const int32_t id = ids[i];
                    if (static_cast<uint32_t>(id) < num_slices) {
                        const TokenSlice& sl = sl_data[id];
                        std::memcpy(dst, arena + sl.offset, sl.len);
                        dst += sl.len;
                    }
                }
            }
            return out;
        }

        std::string out;
        out.reserve(count * 6);
        for (size_t i = 0; i < count; ++i) {
            const int32_t id = ids[i];
            if (static_cast<uint32_t>(id) >= num_slices) continue;
            if (skip_special && sp_data[id]) continue;
            const TokenSlice& sl = sl_data[id];
            out.append(arena + sl.offset, sl.len);
        }
        return out;
    }

    std::string token_piece(int32_t token_id) const override {
        std::string_view sv = raw_token_bytes(token_id);
        return std::string(sv);
    }

    Status render_chat_template(const std::vector<ChatMessage>& messages,
                                const ChatRenderOptions& opts,
                                std::string* out_rendered) const override {
        return detail::render_chat_template_impl(messages, opts, out_rendered);
    }

private:
    struct SpecialEntry {
        std::string text;
        int32_t     id = -1;
    };

    Status parse_tokenizer_config(const std::string& path,
                                  std::unordered_map<int32_t, std::string>* specials,
                                  std::string* eos_str,
                                  std::string* pad_str) {
        simdjson::dom::parser parser;
        simdjson::dom::element root;
        auto err = parser.load(path).get(root);
        if (err) {
            return Status::Err(ErrorCode::FormatError,
                               "Failed to parse tokenizer_config.json: " +
                                   std::string(simdjson::error_message(err)));
        }
        std::string_view sv;
        if (root["eos_token"].get_string().get(sv) == simdjson::SUCCESS) {
            *eos_str = std::string(sv);
        }
        if (root["pad_token"].get_string().get(sv) == simdjson::SUCCESS) {
            *pad_str = std::string(sv);
        }
        simdjson::dom::object added;
        if (root["added_tokens_decoder"].get_object().get(added) == simdjson::SUCCESS) {
            for (auto field : added) {
                int32_t id = 0;
                try {
                    id = std::stoi(std::string(field.key));
                } catch (...) {
                    continue;
                }
                simdjson::dom::object obj;
                if (field.value.get_object().get(obj) != simdjson::SUCCESS) continue;
                std::string_view content;
                if (obj["content"].get_string().get(content) == simdjson::SUCCESS) {
                    (*specials)[id] = std::string(content);
                }
            }
        }
        return Status::Ok();
    }

    Status load_tiktoken_model(const std::string& path,
                               const std::unordered_map<int32_t, std::string>& cfg_specials) {
        std::ifstream ifs(path, std::ios::binary);
        if (!ifs) {
            return Status::Err(ErrorCode::IoError, "Failed to open " + path);
        }

        // Reserve conservatively for Inkling-2-Mini (200,058 tokens, ~1.8 MB byte arena).
        byte_arena_.clear();
        byte_arena_.reserve(2u * 1024u * 1024u);
        slices_.clear();
        is_special_.clear();
        special_str_to_id_.clear();

        struct RawTok {
            int32_t  id;
            uint32_t off;
            uint32_t len;
        };
        std::vector<RawTok> raw_tokens;
        raw_tokens.reserve(kFallbackVocabSize + 64);

        std::string line;
        std::string decoded;
        int32_t max_id = -1;
        while (std::getline(ifs, line)) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            if (line.empty()) continue;
            size_t sp = line.find(' ');
            if (sp == std::string::npos) {
                return Status::Err(ErrorCode::FormatError, "Malformed tiktoken line in " + path);
            }
            std::string_view b64(line.data(), sp);
            int32_t rank = 0;
            try {
                rank = std::stoi(line.substr(sp + 1));
            } catch (...) {
                return Status::Err(ErrorCode::FormatError, "Invalid rank in " + path);
            }
            if (rank < 0) {
                return Status::Err(ErrorCode::FormatError, "Negative rank in " + path);
            }
            if (!decode_base64(b64, &decoded)) {
                return Status::Err(ErrorCode::FormatError, "Invalid base64 in " + path);
            }
            uint32_t off = static_cast<uint32_t>(byte_arena_.size());
            byte_arena_.append(decoded);
            raw_tokens.push_back({rank, off, static_cast<uint32_t>(decoded.size())});
            if (rank > max_id) max_id = rank;
        }
        if (max_id < 0) {
            return Status::Err(ErrorCode::FormatError, "Empty tiktoken model: " + path);
        }

        for (const auto& [sid, _] : cfg_specials) {
            if (sid > max_id) max_id = sid;
        }

        vocab_size_real_ = static_cast<uint32_t>(max_id + 1);
        slices_.assign(vocab_size_real_, TokenSlice{0, 0});
        is_special_.assign(vocab_size_real_, 0);

        for (const auto& rt : raw_tokens) {
            slices_[static_cast<size_t>(rt.id)] = {rt.off, rt.len};
        }

        // Split out special tokens!
        // If tokenizer_config.json provided added_tokens_decoder, use it verbatim;
        // otherwise split Inkling's standard 199998..200057 range.
        if (!cfg_specials.empty()) {
            for (const auto& [sid, content] : cfg_specials) {
                if (sid < 0 || static_cast<uint32_t>(sid) >= vocab_size_real_) continue;
                is_special_[static_cast<size_t>(sid)] = 1;
                // Ensure slice holds the exact special string even if absent from tokenizer.model.
                if (slices_[static_cast<size_t>(sid)].len == 0 && !content.empty()) {
                    uint32_t off = static_cast<uint32_t>(byte_arena_.size());
                    byte_arena_.append(content);
                    slices_[static_cast<size_t>(sid)] = {off, static_cast<uint32_t>(content.size())};
                }
                special_str_to_id_[content] = sid;
            }
        } else {
            // Default Inkling-2-Mini boundary: 199998..vocab_size_real_-1 are specials.
            for (uint32_t id = 199998u; id < vocab_size_real_; ++id) {
                is_special_[id] = 1;
                std::string_view sv = raw_token_bytes(static_cast<int32_t>(id));
                if (!sv.empty()) {
                    special_str_to_id_[std::string(sv)] = static_cast<int32_t>(id);
                }
            }
        }

        build_bpe_hash_table();
        return Status::Ok();
    }

    Status load_tokenizer_json(const std::string& path,
                               const std::unordered_map<int32_t, std::string>& cfg_specials) {
        simdjson::dom::parser parser;
        simdjson::dom::element root;
        auto err = parser.load(path).get(root);
        if (err) {
            return Status::Err(ErrorCode::FormatError,
                               "Failed to parse tokenizer.json: " +
                                   std::string(simdjson::error_message(err)));
        }

        byte_arena_.clear();
        byte_arena_.reserve(2u * 1024u * 1024u);
        slices_.clear();
        is_special_.clear();
        special_str_to_id_.clear();

        struct RawTok {
            int32_t  id;
            uint32_t off;
            uint32_t len;
            bool     special;
        };
        std::vector<RawTok> raw_tokens;
        raw_tokens.reserve(kFallbackVocabSize + 64);
        int32_t max_id = -1;

        simdjson::dom::object vocab;
        if (root["model"]["vocab"].get_object().get(vocab) != simdjson::SUCCESS) {
            return Status::Err(ErrorCode::FormatError, "Missing model.vocab in " + path);
        }
        std::string raw_bytes;
        for (auto field : vocab) {
            int64_t tid = 0;
            if (field.value.get_int64().get(tid) != simdjson::SUCCESS || tid < 0) continue;
            if (!unmap_gpt2_byte_level(field.key, &raw_bytes)) {
                return Status::Err(ErrorCode::FormatError, "Invalid byte-level vocab symbol in " + path);
            }
            uint32_t off = static_cast<uint32_t>(byte_arena_.size());
            byte_arena_.append(raw_bytes);
            raw_tokens.push_back({static_cast<int32_t>(tid), off, static_cast<uint32_t>(raw_bytes.size()), false});
            if (static_cast<int32_t>(tid) > max_id) max_id = static_cast<int32_t>(tid);
        }

        simdjson::dom::array added;
        if (root["added_tokens"].get_array().get(added) == simdjson::SUCCESS) {
            for (simdjson::dom::element el : added) {
                int64_t tid = 0;
                std::string_view content;
                if (el["id"].get_int64().get(tid) != simdjson::SUCCESS || tid < 0) continue;
                if (el["content"].get_string().get(content) != simdjson::SUCCESS) continue;
                uint32_t off = static_cast<uint32_t>(byte_arena_.size());
                byte_arena_.append(content);
                raw_tokens.push_back({static_cast<int32_t>(tid), off, static_cast<uint32_t>(content.size()), true});
                special_str_to_id_[std::string(content)] = static_cast<int32_t>(tid);
                if (static_cast<int32_t>(tid) > max_id) max_id = static_cast<int32_t>(tid);
            }
        }

        for (const auto& [sid, content] : cfg_specials) {
            if (sid > max_id) max_id = sid;
            if (special_str_to_id_.find(content) == special_str_to_id_.end()) {
                uint32_t off = static_cast<uint32_t>(byte_arena_.size());
                byte_arena_.append(content);
                raw_tokens.push_back({sid, off, static_cast<uint32_t>(content.size()), true});
                special_str_to_id_[content] = sid;
            }
        }

        if (max_id < 0) {
            return Status::Err(ErrorCode::FormatError, "Empty tokenizer.json: " + path);
        }

        vocab_size_real_ = static_cast<uint32_t>(max_id + 1);
        slices_.assign(vocab_size_real_, TokenSlice{0, 0});
        is_special_.assign(vocab_size_real_, 0);
        for (const auto& rt : raw_tokens) {
            slices_[static_cast<size_t>(rt.id)] = {rt.off, rt.len};
            if (rt.special) is_special_[static_cast<size_t>(rt.id)] = 1;
        }

        build_bpe_hash_table();
        return Status::Ok();
    }

    void build_bpe_hash_table() {
        uint32_t hash_entries = 0;
        uint32_t max_bpe_end = 0;
        uint32_t max_len = 0;
        for (uint32_t id = 0; id < vocab_size_real_; ++id) {
            if (!is_special_[id] && slices_[id].len > 0) {
                if (slices_[id].len >= 3) ++hash_entries;
                if (slices_[id].len > max_len) max_len = slices_[id].len;
                max_bpe_end = id + 1u;
            }
        }
        num_bpe_tokens_ = max_bpe_end;
        max_bpe_token_len_ = max_len;

        // Power-of-two capacity with load factor <= 0.40 for near-1.0 average probe length.
        size_t cap = 1024;
        while (cap < static_cast<size_t>(hash_entries) * 5 / 2) {
            cap <<= 1;
        }
        hash_mask_ = cap - 1;
        bpe_table_.assign(cap, HashSlot{0, -1, 0});
        single_byte_id_.fill(-1);
        pair_byte_id_.fill(-1);

        for (uint32_t id = 0; id < vocab_size_real_; ++id) {
            if (is_special_[id]) continue;
            const TokenSlice& sl = slices_[id];
            if (sl.len == 0) continue;
            const char* ptr = byte_arena_.data() + sl.offset;
            if (sl.len == 1) {
                single_byte_id_[static_cast<uint8_t>(ptr[0])] = static_cast<int32_t>(id);
                continue;
            }
            if (sl.len == 2) {
                const uint32_t pair_idx =
                    (static_cast<uint32_t>(static_cast<uint8_t>(ptr[0])) << 8) |
                    static_cast<uint32_t>(static_cast<uint8_t>(ptr[1]));
                pair_byte_id_[pair_idx] = static_cast<int32_t>(id);
                continue;
            }
            if (sl.len <= 8) {
                const uint64_t packed = pack_inline_bytes(ptr, sl.len);
                const uint64_t h = hash_inline_bytes(packed, sl.len);
                size_t slot = static_cast<size_t>(h) & hash_mask_;
                while (bpe_table_[slot].id >= 0) {
                    slot = (slot + 1) & hash_mask_;
                }
                bpe_table_[slot] = {packed, static_cast<int32_t>(id), sl.len};
            } else {
                const uint64_t h = hash_bytes_long(ptr, sl.len);
                size_t slot = static_cast<size_t>(h) & hash_mask_;
                while (bpe_table_[slot].id >= 0) {
                    slot = (slot + 1) & hash_mask_;
                }
                const uint32_t packed_ol = (sl.offset < (1u << 23) && sl.len < 255u)
                                               ? (0x80000000u | (sl.offset << 8) | sl.len)
                                               : (0x80000000u | 255u);
                bpe_table_[slot] = {h, static_cast<int32_t>(id), packed_ol};
            }
        }
    }

    void build_special_matcher() {
        special_first_byte_.fill(false);
        for (auto& b : specials_by_first_) b.clear();
        specials_sorted_.clear();
        for (const auto& [str, id] : special_str_to_id_) {
            if (str.empty()) continue;
            specials_sorted_.push_back({str, id});
        }
        std::sort(specials_sorted_.begin(), specials_sorted_.end(),
                  [](const SpecialEntry& a, const SpecialEntry& b) {
                      if (a.text.size() != b.text.size()) return a.text.size() > b.text.size();
                      return a.id < b.id;
                  });
        int common_first = -2;
        int common_second = -2;
        for (const auto& sp : specials_sorted_) {
            uint8_t first = static_cast<uint8_t>(sp.text[0]);
            special_first_byte_[first] = true;
            specials_by_first_[first].push_back(sp);
            if (common_first == -2) {
                common_first = static_cast<int>(first);
            } else if (common_first != static_cast<int>(first)) {
                common_first = -1;
            }
            if (sp.text.size() >= 2) {
                uint8_t sec = static_cast<uint8_t>(sp.text[1]);
                if (common_second == -2) {
                    common_second = static_cast<int>(sec);
                } else if (common_second != static_cast<int>(sec)) {
                    common_second = -1;
                }
            } else {
                common_second = -1;
            }
        }
        single_special_first_  = (common_first >= 0) ? common_first : -1;
        single_special_second_ = (common_first >= 0 && common_second >= 0) ? common_second : -1;
    }

    inline int32_t lookup_bpe_inline_prehashed(uint64_t packed, uint64_t h, size_t len) const noexcept {
        const HashSlot* const tbl = bpe_table_.data();
        const size_t mask = hash_mask_;
        size_t slot = static_cast<size_t>(h) & mask;
        const uint32_t expected_meta = static_cast<uint32_t>(len);
        while (true) {
            const HashSlot& hs = tbl[slot];
            if (hs.id < 0) return -1;
            if (hs.key_or_hash == packed && hs.meta == expected_meta) {
                return hs.id;
            }
            slot = (slot + 1) & mask;
        }
    }

    inline int32_t lookup_bpe_long_prehashed(const char* data, size_t len, uint64_t h) const noexcept {
        if (len > max_bpe_token_len_) return -1;
        const HashSlot* const tbl = bpe_table_.data();
        const size_t mask = hash_mask_;
        size_t slot = static_cast<size_t>(h) & mask;
        const char* const arena_base = byte_arena_.data();
        while (true) {
            const HashSlot& hs = tbl[slot];
            if (hs.id < 0) return -1;
            if (hs.key_or_hash == h && (hs.meta & 0x80000000u) != 0u) {
                const uint32_t raw_meta = hs.meta & 0x7FFFFFFFu;
                const uint32_t sl_len = raw_meta & 0xFFu;
                if (sl_len < 255u) {
                    if (sl_len == len && std::memcmp(arena_base + (raw_meta >> 8), data, len) == 0) {
                        return hs.id;
                    }
                } else {
                    const TokenSlice& sl = slices_[static_cast<size_t>(hs.id)];
                    if (sl.len == len && std::memcmp(arena_base + sl.offset, data, len) == 0) {
                        return hs.id;
                    }
                }
            }
            slot = (slot + 1) & mask;
        }
    }

    inline int32_t lookup_bpe(const char* data, size_t len) const noexcept {
        if (len == 1) {
            return single_byte_id_[static_cast<uint8_t>(data[0])];
        }
        if (len == 2) {
            const uint32_t pair_idx =
                (static_cast<uint32_t>(static_cast<uint8_t>(data[0])) << 8) |
                static_cast<uint32_t>(static_cast<uint8_t>(data[1]));
            return pair_byte_id_[pair_idx];
        }
        if (len <= 8) {
            const uint64_t packed = pack_inline_bytes(data, len);
            const uint64_t h = hash_inline_bytes(packed, len);
            return lookup_bpe_inline_prehashed(packed, h, len);
        }
        if (len > max_bpe_token_len_) return -1;
        return lookup_bpe_long_prehashed(data, len, hash_bytes_long(data, len));
    }

    void encode_ordinary(std::string_view text, std::vector<int32_t>* out_ids) const {
        size_t pos = 0;
        const size_t n = text.size();
        ThreadLocalBpeScratch& tls = tls_bpe_scratch();
        while (pos < n) {
            const size_t end = next_pretoken_end(text, pos);
            encode_piece(text.substr(pos, end - pos), out_ids, tls);
            pos = end;
        }
    }

    void encode_piece(std::string_view piece,
                      std::vector<int32_t>* out_ids,
                      ThreadLocalBpeScratch& tls) const {
        const size_t len = piece.size();
        if (len == 0) return;
        const char* const ptr = piece.data();

        // Ultra-fast direct table path for 1- and 2-byte pieces (no hash or cache lookup needed).
        if (len == 1) {
            const int32_t id = single_byte_id_[static_cast<uint8_t>(ptr[0])];
            if (id >= 0) out_ids->push_back(id);
            return;
        }
        if (len == 2) {
            const uint32_t pair_idx =
                (static_cast<uint32_t>(static_cast<uint8_t>(ptr[0])) << 8) |
                static_cast<uint32_t>(static_cast<uint8_t>(ptr[1]));
            const int32_t id = pair_byte_id_[pair_idx];
            if (id >= 0) {
                out_ids->push_back(id);
                return;
            }
            const int32_t b0 = single_byte_id_[static_cast<uint8_t>(ptr[0])];
            const int32_t b1 = single_byte_id_[static_cast<uint8_t>(ptr[1])];
            if (b0 >= 0) out_ids->push_back(b0);
            if (b1 >= 0) out_ids->push_back(b1);
            return;
        }

        // Compute hash ONCE and share it across L2 piece cache + direct BPE hash table!
        uint64_t packed = 0;
        uint64_t h = 0;
        PieceCacheEntry* cache_slot = nullptr;
        uint16_t htag = 0;
        if (len <= 8) {
            packed = pack_inline_bytes(ptr, len);
            h = hash_inline_bytes(packed, len);
        } else if (len <= 32 || len <= max_bpe_token_len_) {
            h = hash_bytes_long(ptr, len);
        }

        if (len <= 32) {
            htag = static_cast<uint16_t>(h >> 48);
            cache_slot = &tls.piece_cache[static_cast<size_t>(h) & kPieceCacheMask];
            if (cache_slot->tok_uid == instance_uid_ &&
                cache_slot->piece_len == static_cast<uint8_t>(len) &&
                cache_slot->hash_tag == htag &&
                std::memcmp(cache_slot->bytes, ptr, len) == 0) {
                const uint8_t nt = cache_slot->num_toks;
                for (uint8_t k = 0; k < nt; ++k) {
                    out_ids->push_back(cache_slot->tokens[k]);
                }
                return;
            }
        }

        const size_t before_sz = out_ids->size();

        // Fast path: whole piece is already a single token (reuses `packed` and `h` with zero re-hashing!).
        const int32_t direct = (len <= 8)
                                   ? lookup_bpe_inline_prehashed(packed, h, len)
                                   : ((len <= max_bpe_token_len_) ? lookup_bpe_long_prehashed(ptr, len, h) : -1);
        if (direct >= 0) {
            out_ids->push_back(direct);
        } else if (len == 3) {
            // Specialized 3-byte fallback (direct 3-byte missed -> at most one 2-byte merge possible).
            const uint32_t p01 =
                (static_cast<uint32_t>(static_cast<uint8_t>(ptr[0])) << 8) |
                static_cast<uint32_t>(static_cast<uint8_t>(ptr[1]));
            const uint32_t p12 =
                (static_cast<uint32_t>(static_cast<uint8_t>(ptr[1])) << 8) |
                static_cast<uint32_t>(static_cast<uint8_t>(ptr[2]));
            const int32_t r0 = pair_byte_id_[p01];
            const int32_t r1 = pair_byte_id_[p12];
            if (r0 >= 0 && (r1 < 0 || r0 <= r1)) {
                out_ids->push_back(r0);
                const int32_t b2 = single_byte_id_[static_cast<uint8_t>(ptr[2])];
                if (b2 >= 0) out_ids->push_back(b2);
            } else if (r1 >= 0) {
                const int32_t b0 = single_byte_id_[static_cast<uint8_t>(ptr[0])];
                if (b0 >= 0) out_ids->push_back(b0);
                out_ids->push_back(r1);
            } else {
                for (size_t k = 0; k < 3; ++k) {
                    const int32_t bk = single_byte_id_[static_cast<uint8_t>(ptr[k])];
                    if (bk >= 0) out_ids->push_back(bk);
                }
            }
        } else if (len <= 32) {
            encode_piece_small(piece, out_ids);
        } else {
            encode_piece_large(piece, out_ids, tls);
        }

        if (cache_slot != nullptr) {
            const size_t emitted = out_ids->size() - before_sz;
            if (emitted >= 1 && emitted <= 5) {
                cache_slot->tok_uid   = instance_uid_;
                cache_slot->piece_len = static_cast<uint8_t>(len);
                cache_slot->num_toks  = static_cast<uint8_t>(emitted);
                cache_slot->hash_tag  = htag;
                std::memcpy(cache_slot->bytes, ptr, len);
                for (size_t k = 0; k < emitted; ++k) {
                    cache_slot->tokens[k] = (*out_ids)[before_sz + k];
                }
            }
        }
    }

    // Tight stack-allocated tiktoken byte-pair merge for pieces <= 32 bytes.
    // Tracks `token_id` directly on each part so final emission needs ZERO hash lookups!
    void encode_piece_small(std::string_view piece, std::vector<int32_t>* out_ids) const {
        const size_t n = piece.size();
        const char* const ptr = piece.data();
        struct Part {
            uint16_t start;
            int32_t  rank;
            int32_t  token_id;
        };
        Part parts[34];
        size_t len = n + 1;
        for (size_t i = 0; i < n - 1; ++i) {
            const uint32_t pair_idx =
                (static_cast<uint32_t>(static_cast<uint8_t>(ptr[i])) << 8) |
                static_cast<uint32_t>(static_cast<uint8_t>(ptr[i + 1]));
            const int32_t r = pair_byte_id_[pair_idx];
            parts[i] = {static_cast<uint16_t>(i),
                        r >= 0 ? r : INT32_MAX,
                        single_byte_id_[static_cast<uint8_t>(ptr[i])]};
        }
        parts[n - 1] = {static_cast<uint16_t>(n - 1), INT32_MAX,
                        single_byte_id_[static_cast<uint8_t>(ptr[n - 1])]};
        parts[n]     = {static_cast<uint16_t>(n), INT32_MAX, -1};

        while (len > 2) {
            int32_t min_rank = INT32_MAX;
            size_t min_idx = 0;
            const size_t pair_end = len - 2;
            for (size_t i = 0; i < pair_end; ++i) {
                if (parts[i].rank < min_rank) {
                    min_rank = parts[i].rank;
                    min_idx = i;
                }
            }
            if (min_rank == INT32_MAX) break;

            // Merge parts[min_idx] and parts[min_idx + 1]: merged token ID IS min_rank!
            parts[min_idx].token_id = min_rank;
            for (size_t i = min_idx + 1; i + 1 < len; ++i) {
                parts[i] = parts[i + 1];
            }
            --len;

            // Recompute merge rank at min_idx (with new neighbor min_idx + 1).
            if (min_idx + 2 < len) {
                const size_t span_start = parts[min_idx].start;
                const size_t span_end   = parts[min_idx + 2].start;
                const int32_t r = lookup_bpe(ptr + span_start, span_end - span_start);
                parts[min_idx].rank = r >= 0 ? r : INT32_MAX;
            } else {
                parts[min_idx].rank = INT32_MAX;
            }
            // Recompute merge rank at min_idx - 1 (with newly merged min_idx).
            if (min_idx > 0) {
                const size_t span_start = parts[min_idx - 1].start;
                const size_t span_end   = parts[min_idx + 1].start;
                const int32_t r = lookup_bpe(ptr + span_start, span_end - span_start);
                parts[min_idx - 1].rank = r >= 0 ? r : INT32_MAX;
            }
        }

        for (size_t i = 0; i + 1 < len; ++i) {
            if (parts[i].token_id >= 0) out_ids->push_back(parts[i].token_id);
        }
    }

    // Zero-allocation O(N log N) doubly-linked list + thread_local min-heap tiktoken BPE for pieces > 32 bytes.
    void encode_piece_large(std::string_view piece,
                            std::vector<int32_t>* out_ids,
                            ThreadLocalBpeScratch& tls) const {
        const size_t n = piece.size();
        const char* const ptr = piece.data();
        auto& nodes = tls.nodes;
        auto& heap  = tls.heap;

        nodes.resize(n);
        for (size_t i = 0; i < n; ++i) {
            nodes[i] = {
                static_cast<uint32_t>(i),
                static_cast<uint32_t>(i + 1),
                i > 0 ? static_cast<int32_t>(i - 1) : -1,
                i + 1 < n ? static_cast<int32_t>(i + 1) : -1,
                single_byte_id_[static_cast<uint8_t>(ptr[i])],
                1u,
            };
        }

        heap.clear();
        if (heap.capacity() < n * 2) {
            heap.reserve(n * 2);
        }

        auto cand_greater = [](const ThreadLocalBpeScratch::Cand& a,
                               const ThreadLocalBpeScratch::Cand& b) noexcept {
            if (a.rank != b.rank) return a.rank > b.rank;
            return a.left_start > b.left_start; // leftmost tie-break
        };

        // Initial 2-byte candidates via O(1) pair_byte_id_ table + O(N) make_heap!
        for (size_t i = 0; i + 1 < n; ++i) {
            const uint32_t pair_idx =
                (static_cast<uint32_t>(static_cast<uint8_t>(ptr[i])) << 8) |
                static_cast<uint32_t>(static_cast<uint8_t>(ptr[i + 1]));
            const int32_t r = pair_byte_id_[pair_idx];
            if (r >= 0) {
                heap.push_back({r,
                                static_cast<uint32_t>(i),
                                static_cast<int32_t>(i),
                                static_cast<int32_t>(i + 1),
                                static_cast<uint32_t>(i + 2)});
            }
        }
        std::make_heap(heap.begin(), heap.end(), cand_greater);

        auto push_pair = [&](int32_t li, int32_t ri) {
            if (li < 0 || ri < 0) return;
            const uint32_t st = nodes[static_cast<size_t>(li)].start;
            const uint32_t en = nodes[static_cast<size_t>(ri)].end;
            const int32_t r = lookup_bpe(ptr + st, en - st);
            if (r >= 0) {
                heap.push_back({r, st, li, ri, en});
                std::push_heap(heap.begin(), heap.end(), cand_greater);
            }
        };

        while (!heap.empty()) {
            std::pop_heap(heap.begin(), heap.end(), cand_greater);
            const auto c = heap.back();
            heap.pop_back();
            auto& left  = nodes[static_cast<size_t>(c.left_idx)];
            auto& right = nodes[static_cast<size_t>(c.right_idx)];
            if (!left.alive || !right.alive || left.next != c.right_idx || right.end != c.merged_end) {
                continue;
            }
            // Merge right into left; merged token ID IS c.rank!
            left.end      = right.end;
            left.next     = right.next;
            left.token_id = c.rank;
            right.alive   = 0u;
            if (right.next >= 0) {
                nodes[static_cast<size_t>(right.next)].prev = c.left_idx;
            }
            push_pair(left.prev, c.left_idx);
            push_pair(c.left_idx, left.next);
        }

        for (int32_t cur = 0; cur >= 0; cur = nodes[static_cast<size_t>(cur)].next) {
            const int32_t tid = nodes[static_cast<size_t>(cur)].token_id;
            if (tid >= 0) out_ids->push_back(tid);
        }
    }

    uint64_t instance_uid_      = 0;
    std::unique_ptr<IChatEncoder> chat_;
    uint32_t vocab_size_real_   = kFallbackVocabSize;
    uint32_t num_bpe_tokens_    = 199998u;
    uint32_t max_bpe_token_len_ = 0u;
    int32_t  eos_id_            = kFallbackEosId;
    int32_t  pad_id_          = kFallbackPadId;
    int      single_special_first_  = -1;
    int      single_special_second_ = -1;

    std::string                  byte_arena_;
    std::vector<TokenSlice>      slices_;
    std::vector<uint8_t>         is_special_;
    std::vector<HashSlot>        bpe_table_;
    size_t                       hash_mask_ = 0;
    std::array<int32_t, 256>     single_byte_id_{};
    std::array<int32_t, 65536>   pair_byte_id_{};

    std::unordered_map<std::string, int32_t>   special_str_to_id_;
    std::vector<SpecialEntry>                  specials_sorted_;
    std::array<bool, 256>                      special_first_byte_{};
    std::array<std::vector<SpecialEntry>, 256> specials_by_first_{};
};

} // namespace

Status Tokenizer::load(const std::string& tokenizer_dir, std::unique_ptr<Tokenizer>* out) {
    if (!out) {
        return Status::Err(ErrorCode::InvalidArgument, "Tokenizer::load out pointer is null");
    }
    auto tok = std::make_unique<TiktokenTokenizer>();
    Status st = tok->load_from_dir(tokenizer_dir);
    if (!st.ok()) return st;
    *out = std::move(tok);
    return Status::Ok();
}

} // namespace magneto
