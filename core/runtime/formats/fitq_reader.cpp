// core/runtime/formats/fitq_reader.cpp — FITQ v1.0 Conforming Reader, Reference Decoders, SHA-256 & VRAM Streamer
//
// Pure C++20 host implementation (zero `<hip/hip_runtime.h>` leakage).
// Implements every normative rule in FITQ `FORMAT.md` v1.0:
//   - Strict JSON parser preserving exact raw value byte spans (for `weights_sha256` & `signature`),
//     integer-vs-real distinction (`30` != `30.0`), and duplicate-key rejection (§3.2, §11.1).
//   - Pure C++20 SHA-256 verifying `tensor_sha256`, `weights_sha256`, `signature`, and `source_files`.
//   - All 7 code types (`t2`..`t6`) and all 6 storage kinds (`packed`, `plain8`, `int8row`, `packedrow`,
//     `exact`, `signs`) with all-zero invariant, tail pad-bit checks, and Sylvester Hadamard rotations.
//   - Streaming discrete-VRAM uploader via `pread -> PinnedPool -> hipMemcpyAsync` (zero `mmap` residency).
//
// `run_fitq_gpu_benchmark` (declared in fitq.hpp) is a GPU microbenchmark and is NOT defined here.

#include "magneto/fitq.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <initializer_list>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>
#include <string_view>
#include <sys/stat.h>
#include <unistd.h>
#include <utility>
#include <vector>

namespace magneto {

namespace {

// ============================================================================
// 1. Pure C++20 SHA-256 (FIPS 180-4)
// ============================================================================

class Sha256 {
public:
    Sha256() { reset(); }

    void reset() noexcept {
        state_[0] = 0x6a09e667u;
        state_[1] = 0xbb67ae85u;
        state_[2] = 0x3c6ef372u;
        state_[3] = 0xa54ff53au;
        state_[4] = 0x510e527fu;
        state_[5] = 0x9b05688cu;
        state_[6] = 0x1f83d9abu;
        state_[7] = 0x5be0cd19u;
        total_bytes_ = 0;
        buf_len_     = 0;
    }

    void update(const void* data, size_t len) noexcept {
        const auto* p = static_cast<const uint8_t*>(data);
        total_bytes_ += len;
        if (buf_len_ > 0) {
            const size_t take = std::min(len, size_t(64) - buf_len_);
            std::memcpy(buf_ + buf_len_, p, take);
            buf_len_ += take;
            p += take;
            len -= take;
            if (buf_len_ == 64) {
                compress(buf_);
                buf_len_ = 0;
            }
        }
        while (len >= 64) {
            compress(p);
            p += 64;
            len -= 64;
        }
        if (len > 0) {
            std::memcpy(buf_, p, len);
            buf_len_ = len;
        }
    }

    std::string final_hex() noexcept {
        const uint64_t bit_len = total_bytes_ * 8ULL;
        buf_[buf_len_++] = 0x80u;
        if (buf_len_ > 56) {
            std::memset(buf_ + buf_len_, 0, 64 - buf_len_);
            compress(buf_);
            buf_len_ = 0;
        }
        std::memset(buf_ + buf_len_, 0, 56 - buf_len_);
        for (int i = 0; i < 8; ++i) {
            buf_[56 + i] = static_cast<uint8_t>((bit_len >> (56 - 8 * i)) & 0xFFu);
        }
        compress(buf_);

        static constexpr char kHex[] = "0123456789abcdef";
        std::string out(64, '0');
        for (int i = 0; i < 8; ++i) {
            const uint32_t v = state_[i];
            for (int j = 0; j < 8; ++j) {
                out[static_cast<size_t>(i * 8 + j)] = kHex[(v >> (28 - 4 * j)) & 0xFu];
            }
        }
        return out;
    }

private:
    static constexpr uint32_t rotr(uint32_t x, uint32_t n) noexcept {
        return (x >> n) | (x << (32u - n));
    }

    void compress(const uint8_t blk[64]) noexcept {
        static constexpr uint32_t kK[64] = {
            0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
            0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
            0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
            0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
            0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
            0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
            0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
            0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u,
        };
        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            w[i] = (static_cast<uint32_t>(blk[4 * i + 0]) << 24) |
                   (static_cast<uint32_t>(blk[4 * i + 1]) << 16) |
                   (static_cast<uint32_t>(blk[4 * i + 2]) << 8) |
                   static_cast<uint32_t>(blk[4 * i + 3]);
        }
        for (int i = 16; i < 64; ++i) {
            const uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            const uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = state_[0], b = state_[1], c = state_[2], d = state_[3];
        uint32_t e = state_[4], f = state_[5], g = state_[6], h = state_[7];
        for (int i = 0; i < 64; ++i) {
            const uint32_t S1    = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            const uint32_t ch    = (e & f) ^ ((~e) & g);
            const uint32_t temp1 = h + S1 + ch + kK[i] + w[i];
            const uint32_t S0    = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            const uint32_t maj   = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t temp2 = S0 + maj;
            h = g; g = f; f = e; e = d + temp1;
            d = c; c = b; b = a; a = temp1 + temp2;
        }
        state_[0] += a; state_[1] += b; state_[2] += c; state_[3] += d;
        state_[4] += e; state_[5] += f; state_[6] += g; state_[7] += h;
    }

    uint32_t state_[8]{};
    uint8_t  buf_[64]{};
    uint64_t total_bytes_ = 0;
    size_t   buf_len_     = 0;
};

// ============================================================================
// 2. Low-level helpers & normative FITQ math (§6)
// (The container header parser itself lives in `armature::format::parse_fitq`.)
// ============================================================================

void pread_exact(int fd, void* dst, size_t nbytes, uint64_t offset) {
    auto* p = static_cast<uint8_t*>(dst);
    size_t done = 0;
    while (done < nbytes) {
        const ssize_t n = ::pread(fd, p + done, nbytes - done, static_cast<off_t>(offset + done));
        if (n < 0) {
            if (errno == EINTR) continue;
            throw std::runtime_error("FITQ pread failed: " + std::string(std::strerror(errno)));
        }
        if (n == 0) {
            throw std::runtime_error("FITQ pread hit unexpected EOF");
        }
        done += static_cast<size_t>(n);
    }
}

// Normative bit extraction matching FORMAT.md §6.6 (`stream_bit` / `window`).
inline uint32_t fitq_stream_bit(const uint32_t* w, int64_t B, int64_t x) noexcept {
    x %= B;
    if (x < 0) x += B;
    return (w[x >> 5] >> (31 - (x & 31))) & 1u;
}

inline uint32_t fitq_window(const uint32_t* w, int64_t B, int64_t e, uint32_t L) noexcept {
    uint32_t s = 0u;
    for (uint32_t i = 0; i < L; ++i) {
        s = (s << 1) | fitq_stream_bit(w, B, e - static_cast<int64_t>(L) + static_cast<int64_t>(i));
    }
    return s;
}

inline uint32_t fitq_word_syav(uint32_t x, uint32_t t) noexcept {
    static constexpr uint32_t kK[4] = {0x229C08B7u, 0x1721C301u, 0x1CBE79B1u, 0xEF93FDEDu};
    const uint32_t r1 = x * kK[t & 3u];
    return (r1 & 0x87878787u) * 0x11u + r1;
}

inline uint32_t fitq_coarse_q2(uint32_t x, uint32_t t) noexcept {
    static constexpr uint32_t kK0[4] = {0xA4B0A0D3u, 0x56A38BFBu, 0x67BC822Du, 0xED744423u};
    const uint32_t A = x * kK0[t & 3u];
    return (A & 0x0F0F0F0Fu) + ((A >> 4) & 0x0F0F0F0Fu);
}

inline uint32_t fitq_coarse_q3(uint32_t x, uint32_t t) noexcept {
    static constexpr uint32_t kK0[4] = {0xA4B0A0D3u, 0x56A38BFBu, 0x67BC822Du, 0xED744423u};
    static constexpr uint32_t kK1[4] = {0xCA260199u, 0xE0A3BAE7u, 0x30541CA5u, 0x6764AA37u};
    const uint32_t A = x * kK0[t & 3u];
    const uint32_t B = x * kK1[t & 3u];
    return (A & 0x0F0F0F0Fu) + ((A >> 4) & 0x0F0F0F0Fu) + (B & 0x0F0F0F0Fu);
}

inline uint32_t fitq_fine_word(const uint32_t* wf, uint32_t t, uint32_t f_bits) noexcept {
    if (f_bits == 2u) {
        return (wf[t >> 2] >> (2u * (t & 3u))) & 0x03030303u;
    }
    if (f_bits == 3u) {
        const uint32_t g = t >> 3;
        const uint32_t s = t & 7u;
        switch (s) {
            case 0: return wf[3 * g + 0] & 0x07070707u;
            case 1: return (wf[3 * g + 0] >> 3) & 0x07070707u;
            case 2: return wf[3 * g + 1] & 0x07070707u;
            case 3: return (wf[3 * g + 1] >> 3) & 0x07070707u;
            case 4: return wf[3 * g + 2] & 0x07070707u;
            case 5: return (wf[3 * g + 2] >> 3) & 0x07070707u;
            case 6: return ((wf[3 * g + 0] >> 6) & 0x03030303u) | ((wf[3 * g + 1] >> 4) & 0x04040404u);
            default: return ((wf[3 * g + 1] >> 7) & 0x01010101u) | ((wf[3 * g + 2] >> 5) & 0x06060606u);
        }
    }
    if (f_bits == 4u) {
        const uint32_t u = wf[t >> 1];
        return (t & 1u) ? ((u >> 4) & 0x0F0F0F0Fu) : (u & 0x0F0F0F0Fu);
    }
    return 0u;
}

std::string sha256_file_hex(const std::filesystem::path& p, uint64_t* out_size) {
    int fd = ::open(p.c_str(), O_RDONLY);
    if (fd < 0) throw std::runtime_error("FITQ source_files: cannot open " + p.string());
    struct stat st{};
    if (::fstat(fd, &st) != 0) {
        ::close(fd);
        throw std::runtime_error("FITQ source_files: fstat failed on " + p.string());
    }
    const uint64_t sz = static_cast<uint64_t>(st.st_size);
    if (out_size) *out_size = sz;
    Sha256 hasher;
    std::vector<uint8_t> buf(65536);
    uint64_t off = 0;
    try {
        while (off < sz) {
            const size_t chunk = static_cast<size_t>(std::min<uint64_t>(buf.size(), sz - off));
            pread_exact(fd, buf.data(), chunk, off);
            hasher.update(buf.data(), chunk);
            off += chunk;
        }
    } catch (...) {
        ::close(fd);
        throw;
    }
    ::close(fd);
    return hasher.final_hex();
}

void check_all_finite_nonzero_f16(const uint16_t* s, size_t n, const std::string& rec_name) {
    for (size_t i = 0; i < n; ++i) {
        const float v = fitq_f16_to_f32(s[i]);
        if (!std::isfinite(v) || v == 0.0f) {
            throw std::runtime_error("FITQ record '" + rec_name + "': scale[" + std::to_string(i) +
                                     "] is zero or non-finite");
        }
    }
}

void check_unused_sign_bits(const uint32_t* bits, uint64_t n, const std::string& rec_name) {
    const uint64_t rem = n & 31ULL;
    if (rem != 0ULL) {
        const uint32_t last = bits[n >> 5];
        const uint32_t mask = ~((1u << rem) - 1u);
        if ((last & mask) != 0u) {
            throw std::runtime_error("FITQ record '" + rec_name + "': non-zero unused sign bits");
        }
    }
}

} // namespace

// ============================================================================
// Public Enum & Code Helpers
// ============================================================================

FitqCodeType fitq_parse_code_type(std::string_view name) noexcept {
    for (const auto& s : kFitqCodeSpecs) {
        if (name == s.name) return s.type;
    }
    return FitqCodeType::Unknown;
}

FitqStorageKind fitq_parse_storage_kind(std::string_view kind) noexcept {
    if (kind == "packed")    return FitqStorageKind::Packed;
    if (kind == "plain8")    return FitqStorageKind::Plain8;
    if (kind == "int8row")   return FitqStorageKind::Int8Row;
    if (kind == "packedrow") return FitqStorageKind::PackedRow;
    if (kind == "exact")     return FitqStorageKind::Exact;
    if (kind == "signs")     return FitqStorageKind::Signs;
    return FitqStorageKind::Unknown;
}

FitqExactDType fitq_parse_exact_dtype(std::string_view dt) noexcept {
    if (dt == "BOOL")    return FitqExactDType::BOOL;
    if (dt == "U8")      return FitqExactDType::U8;
    if (dt == "I8")      return FitqExactDType::I8;
    if (dt == "U16")     return FitqExactDType::U16;
    if (dt == "I16")     return FitqExactDType::I16;
    if (dt == "U32")     return FitqExactDType::U32;
    if (dt == "I32")     return FitqExactDType::I32;
    if (dt == "U64")     return FitqExactDType::U64;
    if (dt == "I64")     return FitqExactDType::I64;
    if (dt == "F16")     return FitqExactDType::F16;
    if (dt == "BF16")    return FitqExactDType::BF16;
    if (dt == "F32")     return FitqExactDType::F32;
    if (dt == "F64")     return FitqExactDType::F64;
    if (dt == "F8_E4M3") return FitqExactDType::F8_E4M3;
    if (dt == "F8_E5M2") return FitqExactDType::F8_E5M2;
    return FitqExactDType::Unknown;
}

size_t fitq_exact_dtype_size(FitqExactDType dt) noexcept {
    switch (dt) {
        case FitqExactDType::BOOL:
        case FitqExactDType::U8:
        case FitqExactDType::I8:
        case FitqExactDType::F8_E4M3:
        case FitqExactDType::F8_E5M2: return 1;
        case FitqExactDType::U16:
        case FitqExactDType::I16:
        case FitqExactDType::F16:
        case FitqExactDType::BF16:    return 2;
        case FitqExactDType::U32:
        case FitqExactDType::I32:
        case FitqExactDType::F32:     return 4;
        case FitqExactDType::U64:
        case FitqExactDType::I64:
        case FitqExactDType::F64:     return 8;
        case FitqExactDType::Unknown: return 0;
    }
    return 0;
}

uint32_t fitq_ring_words(FitqCodeType code, uint32_t nvals) noexcept {
    const FitqCodeSpec* sp = fitq_code_spec(code);
    if (!sp || nvals == 0u || (nvals & 31u) != 0u) return 0u;
    const uint64_t n_steps = nvals / sp->V;
    return static_cast<uint32_t>((n_steps * sp->kS + 31ULL) / 32ULL);
}

uint32_t fitq_packedrow_stride_words(FitqCodeType code, uint32_t d) noexcept {
    const FitqCodeSpec* sp = fitq_code_spec(code);
    if (!sp || d == 0u || (d & 31u) != 0u) return 0u;
    const uint32_t full = d / 256u;
    const uint32_t tail = d % 256u;
    return full * sp->W + (tail > 0u ? fitq_ring_words(code, tail) : 0u);
}

// ============================================================================
// Normative Reference CPU Decoders & Rotations
// ============================================================================

bool fitq_check_pad_bits(FitqCodeType code, const uint32_t* words, uint32_t nvals) noexcept {
    const FitqCodeSpec* sp = fitq_code_spec(code);
    if (!sp || nvals == 0u || (nvals & 31u) != 0u) return false;
    const uint64_t n_steps = nvals / sp->V;
    if (sp->is_split()) {
        const uint64_t B_c = n_steps * sp->kS_c;
        const uint32_t W_c = static_cast<uint32_t>((B_c + 31ULL) / 32ULL);
        const uint32_t cpad = static_cast<uint32_t>(32ULL * W_c - B_c);
        return !(cpad != 0u && (words[W_c - 1u] & ((1u << cpad) - 1u)) != 0u);
    }
    const uint64_t B  = n_steps * sp->kS;
    const uint32_t nw = static_cast<uint32_t>((B + 31ULL) / 32ULL);
    const uint32_t pad = static_cast<uint32_t>(32ULL * nw - B);
    return !(pad != 0u && (words[nw - 1u] & ((1u << pad) - 1u)) != 0u);
}

void fitq_decode_ring(FitqCodeType code, const uint32_t* words, uint32_t nvals, uint8_t* q_out) noexcept {
    const FitqCodeSpec* sp = fitq_code_spec(code);
    if (!sp || nvals == 0u || (nvals & 31u) != 0u) return;
    const uint32_t n_steps = nvals / sp->V;
    if (sp->is_split()) {
        const int64_t  B_c = static_cast<int64_t>(n_steps) * static_cast<int64_t>(sp->kS_c);
        const uint32_t W_c = static_cast<uint32_t>((B_c + 31LL) / 32LL);
        const uint32_t* wf = words + W_c;
        for (uint32_t t = 0; t < n_steps; ++t) {
            const uint32_t x  = fitq_window(words, B_c, static_cast<int64_t>(t + 1u) * sp->kS_c, sp->L);
            const uint32_t cv = sp->is_q2 ? fitq_coarse_q2(x, t) : fitq_coarse_q3(x, t);
            const uint32_t fv = fitq_fine_word(wf, t, sp->f_bits);
            const uint32_t r  = sp->sc * cv + sp->delta * fv;
            q_out[4 * t + 0] = static_cast<uint8_t>((r >> 0) & 0xFFu);
            q_out[4 * t + 1] = static_cast<uint8_t>((r >> 8) & 0xFFu);
            q_out[4 * t + 2] = static_cast<uint8_t>((r >> 16) & 0xFFu);
            q_out[4 * t + 3] = static_cast<uint8_t>((r >> 24) & 0xFFu);
        }
        return;
    }
    const int64_t B = static_cast<int64_t>(n_steps) * static_cast<int64_t>(sp->kS);
    for (uint32_t t = 0; t < n_steps; ++t) {
        const uint32_t x = fitq_window(words, B, static_cast<int64_t>(t + 1u) * sp->kS, sp->L);
        const uint32_t r = fitq_word_syav(x, t);
        q_out[4 * t + 0] = static_cast<uint8_t>((r >> 0) & 0xFFu);
        q_out[4 * t + 1] = static_cast<uint8_t>((r >> 8) & 0xFFu);
        q_out[4 * t + 2] = static_cast<uint8_t>((r >> 16) & 0xFFu);
        q_out[4 * t + 3] = static_cast<uint8_t>((r >> 24) & 0xFFu);
    }
}

float fitq_f16_to_f32(uint16_t h) noexcept {
    const uint32_t s = static_cast<uint32_t>(h >> 15) << 31;
    uint32_t       e = (h >> 10) & 31u;
    uint32_t       m = h & 1023u;
    uint32_t       f = 0u;
    if (e == 31u) {
        f = s | 0x7F800000u | (m << 13);
    } else if (e != 0u) {
        f = s | ((e + 112u) << 23) | (m << 13);
    } else if (m == 0u) {
        f = s;
    } else {
        e = 113u;
        while ((m & 1024u) == 0u) {
            m <<= 1;
            --e;
        }
        f = s | (e << 23) | ((m & 1023u) << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &f, 4);
    return out;
}

float fitq_packed_weight(FitqCodeType code, uint8_t q, float unit, uint16_t s_row) noexcept {
    const FitqCodeSpec* sp = fitq_code_spec(code);
    const float c = static_cast<float>(sp->centre());
    const float v = (static_cast<float>(q) - c) * unit;
    return v * fitq_f16_to_f32(s_row);
}

void fitq_hadamard_f64(double* data, size_t n, uint32_t block) noexcept {
    if (block <= 1u) return;
    const double inv_sqrt_b = 1.0 / std::sqrt(static_cast<double>(block));
    for (size_t base = 0; base < n; base += block) {
        double* x = data + base;
        for (uint32_t step = 1u; step < block; step <<= 1) {
            for (uint32_t i = 0; i < block; i += (step << 1)) {
                for (uint32_t j = 0; j < step; ++j) {
                    const double a = x[i + j];
                    const double b = x[i + j + step];
                    x[i + j]        = a + b;
                    x[i + j + step] = a - b;
                }
            }
        }
        for (uint32_t i = 0; i < block; ++i) x[i] *= inv_sqrt_b;
    }
}

void fitq_hadamard_f32(float* data, size_t n, uint32_t block) noexcept {
    if (block <= 1u) return;
    const float inv_sqrt_b = 1.0f / std::sqrt(static_cast<float>(block));
    for (size_t base = 0; base < n; base += block) {
        float* x = data + base;
        for (uint32_t step = 1u; step < block; step <<= 1) {
            for (uint32_t i = 0; i < block; i += (step << 1)) {
                for (uint32_t j = 0; j < step; ++j) {
                    const float a = x[i + j];
                    const float b = x[i + j + step];
                    x[i + j]        = a + b;
                    x[i + j + step] = a - b;
                }
            }
        }
        for (uint32_t i = 0; i < block; ++i) x[i] *= inv_sqrt_b;
    }
}

void fitq_apply_rot_in_f32(const float* in, float* out, size_t n, uint32_t block, const uint32_t* sign_bits) noexcept {
    if (block <= 1u) {
        if (in != out) std::memcpy(out, in, n * sizeof(float));
        return;
    }
    for (size_t i = 0; i < n; ++i) {
        const bool neg = ((sign_bits[i >> 5] >> (i & 31u)) & 1u) != 0u;
        out[i] = neg ? -in[i] : in[i];
    }
    fitq_hadamard_f32(out, n, block);
}

void fitq_apply_rot_out_inv_f32(const float* in, float* out, size_t n, uint32_t block, const uint32_t* sign_bits) noexcept {
    if (block <= 1u) {
        if (in != out) std::memcpy(out, in, n * sizeof(float));
        return;
    }
    if (in != out) std::memcpy(out, in, n * sizeof(float));
    fitq_hadamard_f32(out, n, block);
    for (size_t i = 0; i < n; ++i) {
        const bool neg = ((sign_bits[i >> 5] >> (i & 31u)) & 1u) != 0u;
        if (neg) out[i] = -out[i];
    }
}

void fitq_quantize_a8_ref(const float* x_f32,
                          size_t K,
                          uint32_t rot_in,
                          const uint32_t* sign_in_bits,
                          int8_t* a_i8_out,
                          float* amax_out,
                          int32_t* sum_a_out) noexcept {
    std::vector<float> x_rot(K);
    fitq_apply_rot_in_f32(x_f32, x_rot.data(), K, rot_in, sign_in_bits);
    float amax = 1e-8f;
    for (size_t j = 0; j < K; ++j) {
        const float a = std::fabs(x_rot[j]);
        if (a > amax) amax = a;
    }
    const float inv_scale = 127.0f / amax;
    int32_t sum_a = 0;
    for (size_t j = 0; j < K; ++j) {
        const float qf = std::nearbyint(x_rot[j] * inv_scale);
        const int32_t qi = std::clamp(static_cast<int32_t>(qf), -127, 127);
        a_i8_out[j] = static_cast<int8_t>(qi);
        sum_a += qi;
    }
    if (amax_out)  *amax_out  = amax;
    if (sum_a_out) *sum_a_out = sum_a;
}

void fitq_matmul_a8_ref(const float* x_f32,
                        uint32_t M,
                        uint32_t N,
                        uint32_t K,
                        FitqStorageKind kind,
                        FitqCodeType code,
                        float unit,
                        const void* payload,
                        const uint16_t* s_row_f16,
                        uint32_t rot_in,
                        const uint32_t* sign_in_bits,
                        uint32_t rot_out,
                        const uint32_t* out_signs_bits,
                        float* y_f32_out) {
    // Decode full [N, K] u8 matrix for exact §9.3 integer sum reference.
    std::vector<uint8_t> q_mat(static_cast<size_t>(N) * K);
    int32_t c256 = 128 * 256;
    float eff_unit = 1.0f;
    if (kind == FitqStorageKind::Plain8) {
        std::memcpy(q_mat.data(), payload, q_mat.size());
    } else if (kind == FitqStorageKind::Packed) {
        const FitqCodeSpec* sp = fitq_code_spec(code);
        if (!sp) throw std::invalid_argument("fitq_matmul_a8_ref: unknown code type");
        c256 = sp->centre256;
        eff_unit = unit;
        const auto* streams = static_cast<const uint32_t*>(payload);
        const uint32_t nt_n = N / 16u;
        const uint32_t nt_k = K / 16u;
        uint8_t tile_q[256];
        for (uint32_t ti = 0; ti < nt_n; ++ti) {
            for (uint32_t tj = 0; tj < nt_k; ++tj) {
                const uint32_t* tw = streams + (static_cast<size_t>(ti) * nt_k + tj) * sp->W;
                fitq_decode_tile(code, tw, tile_q);
                for (uint32_t r = 0; r < 16u; ++r) {
                    std::memcpy(q_mat.data() + static_cast<size_t>(ti * 16u + r) * K + tj * 16u,
                                tile_q + r * 16u, 16u);
                }
            }
        }
    } else {
        throw std::invalid_argument("fitq_matmul_a8_ref: kind must be Packed or Plain8");
    }

    std::vector<int8_t> a_i8(K);
    std::vector<float>  y_rot(N);
    for (uint32_t m = 0; m < M; ++m) {
        float   amax  = 0.0f;
        int32_t sum_a = 0;
        fitq_quantize_a8_ref(x_f32 + static_cast<size_t>(m) * K, K, rot_in, sign_in_bits,
                             a_i8.data(), &amax, &sum_a);
        const float tok_s = (amax / 127.0f) * eff_unit * (1.0f / 256.0f);
        for (uint32_t r = 0; r < N; ++r) {
            int64_t acc = 0;
            const uint8_t* qr = q_mat.data() + static_cast<size_t>(r) * K;
            for (uint32_t j = 0; j < K; ++j) {
                acc += static_cast<int64_t>(a_i8[j]) * static_cast<int64_t>(qr[j]);
            }
            const double centered = 256.0 * static_cast<double>(acc) -
                                    static_cast<double>(c256) * static_cast<double>(sum_a);
            y_rot[r] = static_cast<float>(centered) * tok_s * fitq_f16_to_f32(s_row_f16[r]);
        }
        fitq_apply_rot_out_inv_f32(y_rot.data(), y_f32_out + static_cast<size_t>(m) * N,
                                   N, rot_out, out_signs_bits);
    }
}

std::string fitq_sha256_hex(const void* data, size_t nbytes) {
    Sha256 h;
    h.update(data, nbytes);
    return h.final_hex();
}

// ============================================================================
// 4. FitqFile Container Open, Integrity & Validation (§3, §4, §5, §11)
// ============================================================================

FitqFile::~FitqFile() {
    if (fd_ >= 0) ::close(fd_);
}

FitqFile::FitqFile(FitqFile&& other) noexcept
    : fd_(other.fd_),
      file_path_(std::move(other.file_path_)),
      file_bytes_(other.file_bytes_),
      header_bytes_(other.header_bytes_),
      snapshot_(std::move(other.snapshot_)),
      activation_route_(std::move(other.activation_route_)),
      signature_sha256_(std::move(other.signature_sha256_)),
      weights_sha256_(std::move(other.weights_sha256_)),
      model_type_(std::move(other.model_type_)),
      model_config_sha256_(std::move(other.model_config_sha256_)),
      is_partial_(other.is_partial_),
      names_(std::move(other.names_)),
      drafter_(std::move(other.drafter_)),
      tensors_(std::move(other.tensors_)),
      skipped_(std::move(other.skipped_)) {
    other.fd_ = -1;
}

FitqFile& FitqFile::operator=(FitqFile&& other) noexcept {
    if (this != &other) {
        if (fd_ >= 0) ::close(fd_);
        fd_                  = other.fd_;
        file_path_           = std::move(other.file_path_);
        file_bytes_          = other.file_bytes_;
        header_bytes_        = other.header_bytes_;
        snapshot_            = std::move(other.snapshot_);
        activation_route_    = std::move(other.activation_route_);
        signature_sha256_    = std::move(other.signature_sha256_);
        weights_sha256_      = std::move(other.weights_sha256_);
        model_type_          = std::move(other.model_type_);
        model_config_sha256_ = std::move(other.model_config_sha256_);
        is_partial_          = other.is_partial_;
        names_               = std::move(other.names_);
        drafter_             = std::move(other.drafter_);
        tensors_             = std::move(other.tensors_);
        skipped_             = std::move(other.skipped_);
        other.fd_            = -1;
    }
    return *this;
}

FitqFile FitqFile::open(const std::string& path_in, const FitqOpenOptions& opts) {
    namespace fs = std::filesystem;
    fs::path p(path_in);
    fs::path folder;
    if (fs::is_directory(p)) {
        folder = p;
        std::vector<fs::path> found;
        for (const auto& entry : fs::directory_iterator(p)) {
            if (entry.is_regular_file() && entry.path().extension() == ".fitq") {
                found.push_back(entry.path());
            }
        }
        if (found.size() != 1) {
            throw std::runtime_error("FITQ folder '" + path_in + "' must contain exactly one *.fitq file (found " +
                                     std::to_string(found.size()) + ")");
        }
        p = found[0];
    } else {
        folder = p.parent_path();
    }

    FitqFile out;
    out.file_path_ = p.string();
    out.fd_ = ::open(out.file_path_.c_str(), O_RDONLY);
    if (out.fd_ < 0) {
        throw std::runtime_error("FITQ: cannot open '" + out.file_path_ + "': " + std::strerror(errno));
    }

    struct stat st{};
    if (::fstat(out.fd_, &st) != 0 || !S_ISREG(st.st_mode)) {
        throw std::runtime_error("FITQ: not a regular file: " + out.file_path_);
    }
    out.file_bytes_ = static_cast<uint64_t>(st.st_size);
    if (out.file_bytes_ < 64ULL) {
        throw std::runtime_error("FITQ: file too short (< 64 bytes)");
    }

    // 1. 16-byte prefix (§3.1), validated against the true file size BEFORE any allocation
    //    (`armature::format::parse_fitq_prefix`: magic, version == 1, 0 < H <= 128 MiB, 64 B alignment).
    uint8_t prefix[armature::format::kFitqPrefixBytes];
    pread_exact(out.fd_, prefix, sizeof(prefix), 0);
    uint64_t H = 0;
    {
        const Status pst = armature::format::parse_fitq_prefix(
            std::span<const uint8_t>(prefix, sizeof(prefix)), out.file_bytes_, &H);
        if (!pst.ok()) {
            throw std::runtime_error("FITQ: " + pst.message);
        }
    }
    out.header_bytes_ = H;

    // 2. Read prefix + header, then parse the whole container header strictly with armature (§3.2, §3.3,
    //    §4, §5, §11.1): padding, canonical ASCII JSON, duplicate-key refusal, int-vs-real, meta shape,
    //    exact canonical part layout (`strict_layout`), per-kind record validation (`accept_packedrow`),
    //    engine block limits, sign_in cross-references and the exact file-size check.
    std::vector<uint8_t> header(static_cast<size_t>(armature::format::kFitqPrefixBytes + H));
    std::memcpy(header.data(), prefix, sizeof(prefix));
    pread_exact(out.fd_, header.data() + sizeof(prefix), static_cast<size_t>(H), armature::format::kFitqPrefixBytes);

    armature::format::FitqParseOptions popts;
    popts.allow_partial         = opts.allow_partial;
    popts.strict_layout         = true;
    popts.accept_packedrow      = true;
    popts.enforce_engine_blocks = opts.enforce_engine_blocks;
    armature::format::FitqInfo info;
    {
        const Status hst = armature::format::parse_fitq(
            std::span<const uint8_t>(header.data(), header.size()), out.file_bytes_, popts, &info);
        if (!hst.ok()) {
            throw std::runtime_error("FITQ: " + hst.message);
        }
    }
    const armature::format::FitqMetaSummary& meta = info.meta;
    const armature::format::FitqRawSpans&    raw  = info.raw;

    // 3. Integrity keys in `meta` (§4.2.1)
    out.snapshot_         = meta.snapshot;
    out.activation_route_ = meta.activation_route;
    out.is_partial_       = meta.partial;
    out.weights_sha256_   = meta.weights_sha256;
    out.signature_sha256_ = meta.signature;

    // 3a. Recompute `meta.signature` = sha256(header JSON with the 64 signature hex digits zeroed).
    if (raw.signature_hex.size() != 64ULL || raw.signature_hex.begin < raw.json_text.begin ||
        raw.signature_hex.end > raw.json_text.end) {
        throw std::runtime_error("FITQ: malformed signature field in header text");
    }
    {
        std::string zeroed(reinterpret_cast<const char*>(header.data()) + raw.json_text.begin,
                           static_cast<size_t>(raw.json_text.size()));
        std::memset(zeroed.data() + (raw.signature_hex.begin - raw.json_text.begin), '0', 64);
        const std::string computed_sig = fitq_sha256_hex(zeroed.data(), zeroed.size());
        if (computed_sig != out.signature_sha256_) {
            throw std::runtime_error("FITQ: meta.signature mismatch (expected " + out.signature_sha256_ +
                                     ", got " + computed_sig + ")");
        }
    }

    // 3b. Recompute `meta.weights_sha256` = sha256(`{"tensor_sha256":T,"tensors":R}`).
    {
        const auto* base = reinterpret_cast<const char*>(header.data());
        Sha256 wh;
        wh.update("{\"tensor_sha256\":", 17);
        wh.update(base + raw.tensor_sha256_json.begin, static_cast<size_t>(raw.tensor_sha256_json.size()));
        wh.update(",\"tensors\":", 11);
        wh.update(base + raw.tensors_json.begin, static_cast<size_t>(raw.tensors_json.size()));
        wh.update("}", 1);
        const std::string computed_w = wh.final_hex();
        if (computed_w != out.weights_sha256_) {
            throw std::runtime_error("FITQ: meta.weights_sha256 mismatch (expected " + out.weights_sha256_ +
                                     ", got " + computed_w + ")");
        }
    }

    // 3c. `meta.names`, optional `meta.model` provenance, optional `meta.drafter` (§4.2.3, §4.2.4)
    out.names_.layers    = meta.names_layers;
    out.names_.experts   = meta.names_experts;
    out.names_.embedding = meta.names_embedding;
    out.names_.head      = meta.names_head;
    // Only the explicit `meta.model.model_type` counts (the `meta.model.config.model_type` fallback is not used).
    if (!meta.model_type_from_config) out.model_type_ = meta.model_type;
    out.model_config_sha256_ = meta.model_config_sha256;
    if (meta.has_drafter) {
        out.drafter_.present              = true;
        out.drafter_.target_model_type    = meta.drafter_target_model_type;
        out.drafter_.target_config_sha256 = meta.drafter_target_config_sha256;
        out.drafter_.target_weights_sha256 = meta.drafter_target_weights_sha256;
        out.drafter_.linear_kind          = meta.drafter_linear;
    }

    // 3d. Optional `meta.source_files` (§4.2.1, §11.1): sibling files present next to the `.fitq` must match.
    if (opts.verify_source_files && !folder.empty()) {
        for (const auto& sf : meta.source_file_entries) {
            const fs::path fp = folder / sf.name;
            if (fs::exists(fp)) {
                uint64_t actual_sz = 0;
                const std::string actual_sha = sha256_file_hex(fp, &actual_sz);
                if (actual_sz != sf.bytes || actual_sha != sf.sha256) {
                    throw std::runtime_error("FITQ: source_files mismatch for '" + sf.name + "'");
                }
            }
        }
    }

    // 4. Tensor records (armature's `FitqRecord` -> magneto's public `FitqTensorRecord`)
    std::map<std::string, std::string> tensor_sha256;
    for (const armature::format::FitqRecord& r : info.records) {
        FitqTensorRecord rec;
        rec.name     = r.name;
        rec.kind_raw = r.kind_raw;
        rec.layer    = r.layer;
        rec.role     = r.role;
        rec.shape    = r.shape;
        for (const auto& p : r.parts) {
            rec.parts[p.name] = FitqPartSpan{p.offset, p.nbytes};
        }
        rec.is_unknown     = r.is_unknown;
        rec.unknown_reason = r.unknown_reason;
        tensor_sha256[r.name] = r.tensor_sha256;

        using RK = armature::format::FitqRecordKind;
        switch (r.kind) {
            case RK::Packed:    rec.kind = FitqStorageKind::Packed; break;
            case RK::Plain8:    rec.kind = FitqStorageKind::Plain8; break;
            case RK::Int8Row:   rec.kind = FitqStorageKind::Int8Row; break;
            case RK::PackedRow: rec.kind = FitqStorageKind::PackedRow; break;
            case RK::Exact:     rec.kind = FitqStorageKind::Exact; break;
            case RK::Signs:     rec.kind = FitqStorageKind::Signs; break;
            case RK::Unknown:   rec.kind = FitqStorageKind::Unknown; break;
        }

        if (rec.kind == FitqStorageKind::Packed || rec.kind == FitqStorageKind::PackedRow) {
            rec.code_raw = r.code_raw;
            rec.code     = fitq_parse_code_type(r.code_raw);
        } else if (rec.kind == FitqStorageKind::Exact) {
            rec.exact_dtype_raw = r.exact_dtype;
            rec.exact_dtype     = fitq_parse_exact_dtype(r.exact_dtype);
        }
        if (r.is_unknown) {
            // Forward-compat record (§11.1): only name/kind/raw strings/parts are kept; it is skipped, not decoded.
            out.skipped_.push_back(FitqSkippedRecord{rec.name, rec.unknown_reason});
            out.tensors_.emplace(r.name, std::move(rec));
            continue;
        }

        switch (rec.kind) {
            case FitqStorageKind::Packed:
                rec.effort      = r.effort;
                rec.unit        = r.unit;
                rec.centre      = r.centre;
                rec.L           = r.L;
                rec.kS          = r.kS;
                rec.V           = r.V;
                rec.rot_in      = r.rot_in;
                rec.rot_out     = r.rot_out;
                rec.has_sign_in = r.has_sign_in;
                rec.sign_in     = r.sign_in;
                break;
            case FitqStorageKind::Plain8:
                rec.rot_in      = r.rot_in;
                rec.rot_out     = r.rot_out;
                rec.has_sign_in = r.has_sign_in;
                rec.sign_in     = r.sign_in;
                break;
            case FitqStorageKind::PackedRow:
                rec.effort = r.effort;
                rec.unit   = r.unit;
                rec.centre = r.centre;
                rec.L      = r.L;
                rec.kS     = r.kS;
                rec.V      = r.V;
                break;
            case FitqStorageKind::Signs:
                rec.signs_n     = r.signs_n;
                rec.signs_block = r.signs_block;
                break;
            case FitqStorageKind::Int8Row:
            case FitqStorageKind::Exact:
            case FitqStorageKind::Unknown:
                break;
        }
        out.tensors_.emplace(r.name, std::move(rec));
    }

    // 5. Optional full payload integrity checks (zero gaps, tensor_sha256, finite scales, pad bits, BOOL)
    if (opts.verify_payload_sha256) {
        std::vector<uint8_t> buf(65536);
        // 5a. Zero gap bytes (`strict_layout` reports every skipped payload range)
        for (const armature::format::JsonSpan& gap : info.gaps) {
            const uint64_t goff = gap.begin;
            const uint64_t glen = gap.size();
            if (glen > buf.size()) buf.resize(static_cast<size_t>(glen));
            pread_exact(out.fd_, buf.data(), static_cast<size_t>(glen), out.payload_offset() + goff);
            for (uint64_t i = 0; i < glen; ++i) {
                if (buf[static_cast<size_t>(i)] != 0u) {
                    throw std::runtime_error("FITQ: non-zero gap byte at payload offset " +
                                             std::to_string(goff + i));
                }
            }
        }
        // 5b. Per-tensor SHA-256 & payload value constraints
        for (const auto& [tname, rec] : out.tensors_) {
            Sha256 th;
            for (const auto& [pname, span] : rec.parts) {
                uint64_t rem = span.nbytes;
                uint64_t off = 0;
                while (rem > 0) {
                    const size_t chunk = static_cast<size_t>(std::min<uint64_t>(buf.size(), rem));
                    pread_exact(out.fd_, buf.data(), chunk, out.payload_offset() + span.offset + off);
                    th.update(buf.data(), chunk);
                    off += chunk;
                    rem -= chunk;
                }
            }
            const std::string got_sha = th.final_hex();
            const std::string& exp_sha = tensor_sha256.at(tname);
            if (got_sha != exp_sha) {
                throw std::runtime_error("FITQ: tensor_sha256 mismatch for '" + tname + "'");
            }
            if (rec.is_unknown) continue;
            if (rec.kind == FitqStorageKind::Signs) {
                auto bits = out.read_signs_bits(tname);
                check_unused_sign_bits(bits.data(), rec.signs_n, tname);
            } else if (rec.kind == FitqStorageKind::Packed || rec.kind == FitqStorageKind::Plain8) {
                auto sr_bytes = out.read_part_bytes(rec, "s_row");
                check_all_finite_nonzero_f16(reinterpret_cast<const uint16_t*>(sr_bytes.data()),
                                             static_cast<size_t>(rec.shape[0]), tname);
                if (rec.rot_out > 1u) {
                    auto os_bytes = out.read_part_bytes(rec, "out_signs");
                    check_unused_sign_bits(reinterpret_cast<const uint32_t*>(os_bytes.data()),
                                           rec.shape[0], tname);
                }
            } else if (rec.kind == FitqStorageKind::Int8Row) {
                auto sc_bytes = out.read_part_bytes(rec, "scale");
                check_all_finite_nonzero_f16(reinterpret_cast<const uint16_t*>(sc_bytes.data()),
                                             static_cast<size_t>(rec.shape[0]), tname);
            } else if (rec.kind == FitqStorageKind::PackedRow) {
                auto sc_bytes = out.read_part_bytes(rec, "scale");
                check_all_finite_nonzero_f16(reinterpret_cast<const uint16_t*>(sc_bytes.data()),
                                             static_cast<size_t>(rec.shape[0]), tname);
                const uint32_t d = static_cast<uint32_t>(rec.shape[1]);
                const uint32_t tail = d % 256u;
                if (tail > 0u) {
                    auto st_bytes = out.read_part_bytes(rec, "streams");
                    const auto* st = reinterpret_cast<const uint32_t*>(st_bytes.data());
                    const FitqCodeSpec* sp = fitq_code_spec(rec.code);
                    const uint32_t full = d / 256u;
                    const uint32_t stride = fitq_packedrow_stride_words(rec.code, d);
                    for (uint64_t r = 0; r < rec.shape[0]; ++r) {
                        const uint32_t* tail_w = st + r * stride + full * sp->W;
                        if (!fitq_check_pad_bits(rec.code, tail_w, tail)) {
                            throw std::runtime_error("FITQ packedrow '" + tname + "' row " + std::to_string(r) +
                                                     ": non-zero tail pad bits");
                        }
                    }
                }
            } else if (rec.kind == FitqStorageKind::Exact && rec.exact_dtype == FitqExactDType::BOOL) {
                auto raw_bytes = out.read_part_bytes(rec, "data");
                for (size_t i = 0; i < raw_bytes.size(); ++i) {
                    if (raw_bytes[i] != 0u && raw_bytes[i] != 1u) {
                        throw std::runtime_error("FITQ exact BOOL '" + tname + "': byte != 0/1");
                    }
                }
            }
        }
    }

    return out;
}

const FitqTensorRecord* FitqFile::find_tensor(const std::string& name) const noexcept {
    auto it = tensors_.find(name);
    return (it == tensors_.end()) ? nullptr : &it->second;
}

const FitqTensorRecord& FitqFile::require_tensor(const std::string& name, bool require_known) const {
    const FitqTensorRecord* rec = find_tensor(name);
    if (!rec) {
        throw std::runtime_error("FITQ: required tensor '" + name + "' not found in " + file_path_);
    }
    if (require_known && rec->is_unknown) {
        throw std::runtime_error("FITQ: required tensor '" + name + "' is unknown (" + rec->unknown_reason + ")");
    }
    return *rec;
}

void FitqFile::verify_drafter_for_target(const FitqFile& target) const {
    if (!drafter_.present) {
        throw std::runtime_error("FITQ: '" + file_path_ + "' is not a drafter file");
    }
    if (drafter_.target_model_type != target.model_type_) {
        throw std::runtime_error("FITQ drafter target.model_type mismatch ('" +
                                 drafter_.target_model_type + "' vs '" + target.model_type_ + "')");
    }
    if (drafter_.target_config_sha256 != target.model_config_sha256_) {
        throw std::runtime_error("FITQ drafter target.config_sha256 mismatch");
    }
    if (!drafter_.target_weights_sha256.empty() &&
        drafter_.target_weights_sha256 != target.weights_sha256_) {
        throw std::runtime_error("FITQ drafter pinned target.weights_sha256 mismatch");
    }
}

void FitqFile::read_part(const FitqTensorRecord& rec, const std::string& part_name, void* dst) const {
    auto it = rec.parts.find(part_name);
    if (it == rec.parts.end()) {
        throw std::runtime_error("FITQ: tensor '" + rec.name + "' has no part '" + part_name + "'");
    }
    pread_exact(fd_, dst, static_cast<size_t>(it->second.nbytes), payload_offset() + it->second.offset);
}

std::vector<uint8_t> FitqFile::read_part_bytes(const FitqTensorRecord& rec, const std::string& part_name) const {
    auto it = rec.parts.find(part_name);
    if (it == rec.parts.end()) {
        throw std::runtime_error("FITQ: tensor '" + rec.name + "' has no part '" + part_name + "'");
    }
    std::vector<uint8_t> buf(static_cast<size_t>(it->second.nbytes));
    pread_exact(fd_, buf.data(), buf.size(), payload_offset() + it->second.offset);
    return buf;
}

std::vector<uint32_t> FitqFile::read_signs_bits(const std::string& name) const {
    const FitqTensorRecord& rec = require_tensor(name);
    if (rec.kind != FitqStorageKind::Signs) {
        throw std::runtime_error("FITQ: '" + name + "' is not a signs record");
    }
    auto bytes = read_part_bytes(rec, "bits");
    std::vector<uint32_t> words(bytes.size() / 4);
    std::memcpy(words.data(), bytes.data(), bytes.size());
    return words;
}

std::vector<float> FitqFile::decode_packed_rotated_f32(const std::string& name) const {
    const FitqTensorRecord& rec = require_tensor(name);
    if (rec.kind != FitqStorageKind::Packed) {
        throw std::runtime_error("FITQ: '" + name + "' is not a packed record");
    }
    const FitqCodeSpec* sp = fitq_code_spec(rec.code);
    const uint64_t N = rec.shape[0], K = rec.shape[1];
    auto st_bytes = read_part_bytes(rec, "streams");
    auto sr_bytes = read_part_bytes(rec, "s_row");
    const auto* streams = reinterpret_cast<const uint32_t*>(st_bytes.data());
    const auto* s_row   = reinterpret_cast<const uint16_t*>(sr_bytes.data());

    std::vector<float> out(static_cast<size_t>(N * K));
    const uint64_t nt_n = N / 16ULL;
    const uint64_t nt_k = K / 16ULL;
    uint8_t tile_q[256];
    for (uint64_t ti = 0; ti < nt_n; ++ti) {
        for (uint64_t tj = 0; tj < nt_k; ++tj) {
            const uint32_t* tw = streams + (ti * nt_k + tj) * sp->W;
            fitq_decode_tile(rec.code, tw, tile_q);
            for (uint64_t r = 0; r < 16ULL; ++r) {
                const uint64_t row = ti * 16ULL + r;
                const uint16_t sh  = s_row[row];
                float* dst = out.data() + static_cast<size_t>(row * K + tj * 16ULL);
                for (uint64_t c = 0; c < 16ULL; ++c) {
                    dst[c] = fitq_packed_weight(rec.code, tile_q[r * 16ULL + c], rec.unit, sh);
                }
            }
        }
    }
    return out;
}

namespace {

std::vector<float> unrotate_matrix_f64(const std::vector<float>& rot,
                                       uint64_t N,
                                       uint64_t K,
                                       uint32_t rot_in,
                                       const uint32_t* sign_in_bits,
                                       uint32_t rot_out,
                                       const uint32_t* out_signs_bits) {
    // §7.4: W = diag(sigma_out) * had_out * W_tilde * had_in * diag(sigma_in) in fp64, rounded once to fp32.
    std::vector<double> w(static_cast<size_t>(N * K));
    for (size_t i = 0; i < w.size(); ++i) w[i] = static_cast<double>(rot[i]);

    if (rot_in > 1u) {
        for (uint64_t r = 0; r < N; ++r) {
            double* row = w.data() + static_cast<size_t>(r * K);
            fitq_hadamard_f64(row, static_cast<size_t>(K), rot_in);
            for (uint64_t c = 0; c < K; ++c) {
                if (((sign_in_bits[c >> 5] >> (c & 31u)) & 1u) != 0u) row[c] = -row[c];
            }
        }
    }
    if (rot_out > 1u) {
        std::vector<double> col_buf(static_cast<size_t>(N));
        for (uint64_t c = 0; c < K; ++c) {
            for (uint64_t r = 0; r < N; ++r) col_buf[r] = w[static_cast<size_t>(r * K + c)];
            fitq_hadamard_f64(col_buf.data(), static_cast<size_t>(N), rot_out);
            for (uint64_t r = 0; r < N; ++r) {
                double v = col_buf[r];
                if (((out_signs_bits[r >> 5] >> (r & 31u)) & 1u) != 0u) v = -v;
                w[static_cast<size_t>(r * K + c)] = v;
            }
        }
    }

    std::vector<float> out(w.size());
    for (size_t i = 0; i < w.size(); ++i) out[i] = static_cast<float>(w[i]);
    return out;
}

} // namespace

std::vector<float> FitqFile::decode_packed_original_f32(const std::string& name) const {
    const FitqTensorRecord& rec = require_tensor(name);
    auto rot = decode_packed_rotated_f32(name);
    std::vector<uint32_t> sin_bits, os_bits;
    if (rec.rot_in > 1u) sin_bits = read_signs_bits(rec.sign_in);
    if (rec.rot_out > 1u) {
        auto osb = read_part_bytes(rec, "out_signs");
        os_bits.resize(osb.size() / 4);
        std::memcpy(os_bits.data(), osb.data(), osb.size());
    }
    return unrotate_matrix_f64(rot, rec.shape[0], rec.shape[1],
                               rec.rot_in, sin_bits.data(), rec.rot_out, os_bits.data());
}

std::vector<float> FitqFile::decode_plain8_rotated_f32(const std::string& name) const {
    const FitqTensorRecord& rec = require_tensor(name);
    if (rec.kind != FitqStorageKind::Plain8) {
        throw std::runtime_error("FITQ: '" + name + "' is not a plain8 record");
    }
    const uint64_t N = rec.shape[0], K = rec.shape[1];
    auto u8 = read_part_bytes(rec, "u8");
    auto sr = read_part_bytes(rec, "s_row");
    const auto* s_row = reinterpret_cast<const uint16_t*>(sr.data());
    std::vector<float> out(static_cast<size_t>(N * K));
    for (uint64_t r = 0; r < N; ++r) {
        const float sc = fitq_f16_to_f32(s_row[r]);
        for (uint64_t c = 0; c < K; ++c) {
            const float q = static_cast<float>(static_cast<int32_t>(u8[static_cast<size_t>(r * K + c)]) - 128);
            out[static_cast<size_t>(r * K + c)] = sc * q;
        }
    }
    return out;
}

std::vector<float> FitqFile::decode_plain8_original_f32(const std::string& name) const {
    const FitqTensorRecord& rec = require_tensor(name);
    auto rot = decode_plain8_rotated_f32(name);
    std::vector<uint32_t> sin_bits, os_bits;
    if (rec.rot_in > 1u) sin_bits = read_signs_bits(rec.sign_in);
    if (rec.rot_out > 1u) {
        auto osb = read_part_bytes(rec, "out_signs");
        os_bits.resize(osb.size() / 4);
        std::memcpy(os_bits.data(), osb.data(), osb.size());
    }
    return unrotate_matrix_f64(rot, rec.shape[0], rec.shape[1],
                               rec.rot_in, sin_bits.data(), rec.rot_out, os_bits.data());
}

std::vector<float> FitqFile::decode_int8row_f32(const std::string& name) const {
    const FitqTensorRecord& rec = require_tensor(name);
    if (rec.kind != FitqStorageKind::Int8Row) {
        throw std::runtime_error("FITQ: '" + name + "' is not an int8row record");
    }
    const uint64_t R = rec.shape[0], d = rec.shape[1];
    auto u8 = read_part_bytes(rec, "u8");
    auto sc = read_part_bytes(rec, "scale");
    const auto* scales = reinterpret_cast<const uint16_t*>(sc.data());
    std::vector<float> out(static_cast<size_t>(R * d));
    for (uint64_t r = 0; r < R; ++r) {
        const float s = fitq_f16_to_f32(scales[r]);
        for (uint64_t c = 0; c < d; ++c) {
            const float q = static_cast<float>(static_cast<int32_t>(u8[static_cast<size_t>(r * d + c)]) - 128);
            out[static_cast<size_t>(r * d + c)] = s * q;
        }
    }
    return out;
}

std::vector<float> FitqFile::decode_packedrow_f32(const std::string& name) const {
    const FitqTensorRecord& rec = require_tensor(name);
    if (rec.kind != FitqStorageKind::PackedRow) {
        throw std::runtime_error("FITQ: '" + name + "' is not a packedrow record");
    }
    const FitqCodeSpec* sp = fitq_code_spec(rec.code);
    const uint64_t R = rec.shape[0];
    const uint32_t d = static_cast<uint32_t>(rec.shape[1]);
    const uint32_t full   = d / 256u;
    const uint32_t tail   = d % 256u;
    const uint32_t stride = fitq_packedrow_stride_words(rec.code, d);

    auto sc_bytes = read_part_bytes(rec, "scale");
    auto st_bytes = read_part_bytes(rec, "streams");
    const auto* scales  = reinterpret_cast<const uint16_t*>(sc_bytes.data());
    const auto* streams = reinterpret_cast<const uint32_t*>(st_bytes.data());

    std::vector<float> out(static_cast<size_t>(R * d));
    uint8_t q_buf[256];
    for (uint64_t r = 0; r < R; ++r) {
        const uint16_t  sh = scales[r];
        const uint32_t* rw = streams + r * stride;
        float*          dst = out.data() + static_cast<size_t>(r * d);
        for (uint32_t p = 0; p < full; ++p) {
            fitq_decode_ring(rec.code, rw + p * sp->W, 256u, q_buf);
            for (uint32_t j = 0; j < 256u; ++j) {
                dst[p * 256u + j] = fitq_packed_weight(rec.code, q_buf[j], rec.unit, sh);
            }
        }
        if (tail > 0u) {
            const uint32_t* tw = rw + full * sp->W;
            if (!fitq_check_pad_bits(rec.code, tw, tail)) {
                throw std::runtime_error("FITQ packedrow '" + name + "': non-zero tail pad bits");
            }
            fitq_decode_ring(rec.code, tw, tail, q_buf);
            for (uint32_t j = 0; j < tail; ++j) {
                dst[full * 256u + j] = fitq_packed_weight(rec.code, q_buf[j], rec.unit, sh);
            }
        }
    }
    return out;
}

// ============================================================================
// 5. Streaming Discrete-VRAM Uploader (`pread -> PinnedPool -> hipMemcpyAsync`)
// ============================================================================

namespace {

DeviceBuffer stream_part_to_vram(const FitqFile& file,
                                 const FitqTensorRecord& rec,
                                 const std::string& part_name,
                                 HipDevice& dev,
                                 PinnedPool& pool) {
    auto it = rec.parts.find(part_name);
    if (it == rec.parts.end()) {
        throw std::runtime_error("FITQ VRAM upload: tensor '" + rec.name + "' missing part '" + part_name + "'");
    }
    const size_t total = static_cast<size_t>(it->second.nbytes);
    DeviceBuffer dst;
    if (Status st = dev.alloc_device(total, &dst); !st.ok()) {
        throw std::runtime_error("FITQ VRAM alloc failed for '" + rec.name + "." + part_name + "': " + st.message);
    }

    // Stream through a bounded pinned staging chunk (<= 64 MiB, respecting PinnedPool 512 MiB cap).
    const size_t chunk_cap = std::min<size_t>(total, 64ULL << 20);
    PinnedBuffer stage;
    if (Status st = pool.alloc(chunk_cap, &stage); !st.ok()) {
        throw std::runtime_error("FITQ pinned staging alloc failed: " + st.message);
    }

    HipStream& xfer = dev.transfer_stream();
    if (total <= chunk_cap) {
        file.read_part(rec, part_name, stage.host_ptr());
        if (Status st = xfer.upload_async(stage.view(0, total), dst.view(0, total), total); !st.ok()) {
            throw std::runtime_error("FITQ H2D upload failed: " + st.message);
        }
        if (Status st = xfer.synchronize(); !st.ok()) {
            throw std::runtime_error("FITQ transfer_stream sync failed: " + st.message);
        }
        return dst;
    }

    // Multi-chunk path for >64 MiB tensors (reads via file handle without mmap).
    auto full_bytes = file.read_part_bytes(rec, part_name);
    size_t off = 0;
    while (off < total) {
        const size_t n = std::min(chunk_cap, total - off);
        std::memcpy(stage.host_ptr(), full_bytes.data() + off, n);
        if (Status st = xfer.upload_async(stage.view(0, n), dst.view(off, n), n); !st.ok()) {
            throw std::runtime_error("FITQ chunk H2D upload failed: " + st.message);
        }
        if (Status st = xfer.synchronize(); !st.ok()) {
            throw std::runtime_error("FITQ chunk transfer_stream sync failed: " + st.message);
        }
        off += n;
    }
    return dst;
}

} // namespace

FitqTensorVram upload_fitq_tensor_to_vram(const FitqFile& file,
                                          const std::string& tensor_name,
                                          HipDevice& dev,
                                          PinnedPool& pinned_pool) {
    const FitqTensorRecord& rec = file.require_tensor(tensor_name, /*require_known=*/true);
    FitqTensorVram out;
    out.name    = rec.name;
    out.kind    = rec.kind;
    out.code    = rec.code;
    out.unit    = rec.unit;
    out.rot_in  = rec.rot_in;
    out.rot_out = rec.rot_out;
    if (rec.shape.size() >= 1) out.rows = static_cast<uint32_t>(rec.shape[0]);
    if (rec.shape.size() >= 2) out.cols = static_cast<uint32_t>(rec.shape[1]);

    switch (rec.kind) {
        case FitqStorageKind::Packed:
            out.data  = stream_part_to_vram(file, rec, "streams", dev, pinned_pool);
            out.s_row = stream_part_to_vram(file, rec, "s_row", dev, pinned_pool);
            if (rec.rot_in > 1u) {
                const FitqTensorRecord& sin_rec = file.require_tensor(rec.sign_in);
                out.sign_in = stream_part_to_vram(file, sin_rec, "bits", dev, pinned_pool);
            }
            if (rec.rot_out > 1u) {
                out.out_signs = stream_part_to_vram(file, rec, "out_signs", dev, pinned_pool);
            }
            break;
        case FitqStorageKind::Plain8:
            out.data  = stream_part_to_vram(file, rec, "u8", dev, pinned_pool);
            out.s_row = stream_part_to_vram(file, rec, "s_row", dev, pinned_pool);
            if (rec.rot_in > 1u) {
                const FitqTensorRecord& sin_rec = file.require_tensor(rec.sign_in);
                out.sign_in = stream_part_to_vram(file, sin_rec, "bits", dev, pinned_pool);
            }
            if (rec.rot_out > 1u) {
                out.out_signs = stream_part_to_vram(file, rec, "out_signs", dev, pinned_pool);
            }
            break;
        case FitqStorageKind::Int8Row:
            out.data  = stream_part_to_vram(file, rec, "u8", dev, pinned_pool);
            out.s_row = stream_part_to_vram(file, rec, "scale", dev, pinned_pool);
            break;
        case FitqStorageKind::PackedRow:
            out.data  = stream_part_to_vram(file, rec, "streams", dev, pinned_pool);
            out.s_row = stream_part_to_vram(file, rec, "scale", dev, pinned_pool);
            break;
        case FitqStorageKind::Exact:
            out.data  = stream_part_to_vram(file, rec, "data", dev, pinned_pool);
            break;
        case FitqStorageKind::Signs:
            out.sign_in = stream_part_to_vram(file, rec, "bits", dev, pinned_pool);
            break;
        case FitqStorageKind::Unknown:
            throw std::runtime_error("FITQ VRAM upload: unknown kind for '" + tensor_name + "'");
    }
    return out;
}

} // namespace magneto
