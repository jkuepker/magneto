// models/qwen4/tests/test_qwen4_prefix_corrupt.cpp — corrupt `.q4pc` files must be rejected and removed by the startup
// scan and by the read path, without 64-bit wraparound or header-sized allocations.

#include "qwen4_prefix_cache.hpp"

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <random>
#include <string>
#include <unistd.h>
#include <vector>

namespace {

using namespace magneto;
using namespace magneto::qwen4;
namespace fs = std::filesystem;

int g_fail = 0;
#define CHECK(c)                                                               \
    do {                                                                       \
        if (!(c)) {                                                            \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c);  \
            ++g_fail;                                                          \
        }                                                                      \
    } while (0)

using u128 = unsigned __int128;

uint64_t random_u64(std::mt19937_64& rng) {
    switch (rng() % 4u) {
        case 0: return UINT64_MAX - rng() % 70000u;
        case 1: return rng() % 70000u;
        case 2: return (uint64_t{1} << (rng() % 64u)) + rng() % 3u - 1u;
        default: return rng();
    }
}

void test_size_helpers() {
    std::mt19937_64 rng(0xA3F101u);
    for (int i = 0; i < 100000; ++i) {
        const uint64_t n      = random_u64(rng);
        const u128     up     = (u128{n} + 16383u) / 16384u * 16384u;
        const u128     file   = (u128{n} + 16384u + 16383u) / 16384u * 16384u;
        const auto     got_up = q4_align_up_16k(n), got_file = q4_ssd_file_bytes(n);
        CHECK(got_up.has_value() == (up <= UINT64_MAX) && (!got_up || *got_up == up));
        CHECK(got_file.has_value() == (file <= UINT64_MAX) && (!got_file || *got_file == file));

        Q4PrefixPayload p;
        p.rank_state_bytes  = random_u64(rng);
        p.mtp_rank_bytes    = random_u64(rng);
        p.dflash_bytes      = random_u64(rng);
        p.mtp_pending_valid = (rng() & 1u) != 0u;
        const uint32_t tp   = 1u + static_cast<uint32_t>(rng() & 1u);
        const u128     sum  = u128{p.rank_state_bytes} * tp + (p.mtp_pending_valid ? u128{p.mtp_rank_bytes} * tp : u128{0}) +
                         p.dflash_bytes;
        const auto got = q4_payload_section_bytes(p, tp);
        CHECK(got.has_value() == (sum <= UINT64_MAX) && (!got || *got == sum));
    }
}

void test_header_check() {
    Hash256 fp{};
    fp[0] = 9u;
    Q4PrefixSsdHeader h{};
    std::memcpy(h.magic, kQ4PrefixMagic, 4);
    h.format_version = kQ4PrefixFormatVer;
    h.tp             = 1u;
    h.token_count    = 4u;
    std::memcpy(h.build_fp, fp.data(), 32);

    std::mt19937_64 rng(0xA3F102u);
    for (int i = 0; i < 100000; ++i) {
        h.payload_bytes     = random_u64(rng);
        const u128     file = (u128{h.payload_bytes} + 16384u + 16383u) / 16384u * 16384u;
        // Half of the trials use the size a wrapping computation would expect.
        const uint64_t actual = (rng() & 1u) ? static_cast<uint64_t>(file) : random_u64(rng);
        const uint64_t cap    = random_u64(rng);
        CHECK(q4_check_ssd_header(h, fp, 1u, actual, cap).ok() == (file == actual && actual <= cap));
    }
    h.payload_bytes = 1u;
    CHECK(q4_check_ssd_header(h, fp, 1u, 32768u, 32768u).ok());
    CHECK(!q4_check_ssd_header(h, fp, 2u, 32768u, 32768u).ok());
    CHECK(!q4_check_ssd_header(h, Hash256{}, 1u, 32768u, 32768u).ok());
    h.token_count = 0u;
    CHECK(!q4_check_ssd_header(h, fp, 1u, 32768u, 32768u).ok());
}

struct Fixture {
    fs::path             dir = fs::temp_directory_path() / ("magneto_q4pc_" + std::to_string(::getpid()));
    Q4PrefixCacheConfig  cfg;
    std::vector<int32_t> tokens{1, 2, 3, 4}, prompt{1, 2, 3, 4, 5};
    Q4PrefixPayload      payload;

    Fixture() {
        cfg.ram_max_bytes = 0u; // every lookup goes to the SSD tier
        cfg.ssd_dir       = dir.string();
        cfg.ssd_max_bytes = 1u << 20;
        cfg.build_fp[0]   = 7u;
        payload.token_count      = 4u;
        payload.data.assign(20000u, uint8_t{0x5A});
        payload.rank_state_bytes = payload.data.size();
    }
    ~Fixture() { wipe(); }
    void wipe() const {
        std::error_code ec;
        fs::remove_all(dir, ec);
    }
    std::unique_ptr<Qwen4PrefixCache> open() const {
        std::unique_ptr<Qwen4PrefixCache> c;
        CHECK(Qwen4PrefixCache::create(cfg, {}, &c).ok());
        return c;
    }
    // Writes one valid entry and returns its path.
    fs::path store(Qwen4PrefixCache& c) const {
        CHECK(c.put_raw(tokens, payload).ok());
        for (const auto& e : fs::recursive_directory_iterator(dir)) {
            if (e.path().extension() == ".q4pc") return e.path();
        }
        CHECK(!"no .q4pc file written");
        return {};
    }
    uint32_t lookup(Qwen4PrefixCache& c) const {
        Q4PrefixPayload out;
        Q4PrefixMatch   m;
        CHECK(c.lookup_raw(prompt, &out, &m).ok());
        if (m.matched_tokens != 0u) CHECK(out.data == payload.data);
        return m.matched_tokens;
    }
};

void set_payload_bytes(const fs::path& p, uint64_t v) {
    std::fstream f(p, std::ios::binary | std::ios::in | std::ios::out);
    f.seekp(static_cast<std::streamoff>(offsetof(Q4PrefixSsdHeader, payload_bytes)));
    f.write(reinterpret_cast<const char*>(&v), sizeof(v));
    CHECK(f.good());
}

// Applies `corrupt` to a valid file, once before the startup scan and once between indexing and the read.
template <typename F>
void expect_rejected(const F& corrupt) {
    for (const bool before_scan : {true, false}) {
        const Fixture fx;
        fx.wipe();
        auto           c = fx.open();
        const fs::path p = fx.store(*c);
        CHECK(fx.lookup(*c) == 4u);
        if (before_scan) c.reset();
        corrupt(p);
        if (before_scan) {
            c = fx.open();
            CHECK(c->entry_count() == 0u);
        }
        CHECK(fx.lookup(*c) == 0u);
        CHECK(c->entry_count() == 0u && c->ssd_used_bytes() == 0u);
        CHECK(!fs::exists(p));
    }
}

void test_corrupt_files() {
    std::vector<uint64_t> sizes{UINT64_MAX,          UINT64_MAX - 16382u, UINT64_MAX - 16383u, UINT64_MAX - 16384u,
                                UINT64_MAX - 32766u, UINT64_MAX - 32767u, uint64_t{1} << 63,   uint64_t{1} << 40,
                                (1u << 20) + 1u,     40000u,              16384u,              0u};
    std::mt19937_64 rng(0xA3F103u);
    while (sizes.size() < 40u) {
        const uint64_t v = random_u64(rng);
        if (v <= 16384u || v > 32768u) sizes.push_back(v); // anything that is not the 2-page body of the fixture
    }
    for (const uint64_t v : sizes) expect_rejected([v](const fs::path& p) { set_payload_bytes(p, v); });

    // Wrapped size on a file of exactly the wrapped length: header only, and two pages.
    expect_rejected([](const fs::path& p) {
        set_payload_bytes(p, UINT64_MAX - 16383u + 1u);
        fs::resize_file(p, 16384u);
    });
    expect_rejected([](const fs::path& p) { fs::resize_file(p, 32768u); });
    expect_rejected([](const fs::path& p) { fs::resize_file(p, 65536u); });
    expect_rejected([](const fs::path& p) { fs::resize_file(p, 16384u); });
    // Self-consistent but larger than the SSD budget (sparse).
    expect_rejected([](const fs::path& p) {
        set_payload_bytes(p, (1u << 20) + 16384u);
        fs::resize_file(p, (1u << 20) + 32768u);
    });
}

void test_scan_keeps_valid_and_drops_misnamed() {
    const Fixture fx;
    fx.wipe();
    fs::path p;
    {
        auto c = fx.open();
        p      = fx.store(*c);
    }
    const fs::path alias = p.parent_path() / (std::string(64, '0') + ".q4pc");
    fs::copy_file(p, alias);
    auto c = fx.open();
    CHECK(c->entry_count() == 1u && fx.lookup(*c) == 4u);
    CHECK(fs::exists(p) && !fs::exists(alias));
}

} // namespace

int main() {
    test_size_helpers();
    test_header_check();
    test_corrupt_files();
    test_scan_keeps_valid_and_drops_misnamed();
    if (g_fail != 0) return 1;
    std::puts("test_qwen4_prefix_corrupt: all checks passed");
    return 0;
}
