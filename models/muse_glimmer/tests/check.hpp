#pragma once

// models/muse_glimmer/tests/check.hpp — minimal check macros shared by the muse_glimmer CPU tests.

#include "magneto/types.hpp"

#include <cstdio>
#include <string>
#include <string_view>

inline int g_fail = 0;

#define CHECK(cond)                                                                      \
    do {                                                                                 \
        if (!(cond)) {                                                                   \
            std::fprintf(stderr, "CHECK FAILED %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            ++g_fail;                                                                    \
        }                                                                                \
    } while (0)

// Expects `st` to have `code_` and its message to contain `needle` (prints the actual message otherwise).
#define CHECK_STATUS(st, code_, needle) check_status((st), (code_), (needle), __FILE__, __LINE__)
#define CHECK_OK(st) CHECK_STATUS(st, magneto::ErrorCode::Ok, "")

inline void check_status(const magneto::Status& st, magneto::ErrorCode code, std::string_view needle, const char* file,
                         int line) {
    if (st.code == code && st.message.find(needle) != std::string::npos) return;
    std::fprintf(stderr, "CHECK_STATUS FAILED %s:%d: got code %d \"%s\", expected code %d containing \"%.*s\"\n", file,
                 line, int(st.code), st.message.c_str(), int(code), int(needle.size()), needle.data());
    ++g_fail;
}

inline int finish(const char* name) {
    if (g_fail != 0) {
        std::fprintf(stderr, "%s: %d check(s) FAILED\n", name, g_fail);
        return 1;
    }
    std::printf("%s: all checks passed\n", name);
    return 0;
}
