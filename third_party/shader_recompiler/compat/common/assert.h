// WasmNX: zero-dependency C++20 stand-in for the yuzu header of the same name.
// SPDX-License-Identifier: GPL-2.0-or-later
#pragma once

#include <stdexcept>
#include <string>

#include <fmt/format.h>

// yuzu aborts on a failed assertion. A shader compiler running inside the emulator must not take
// the process down, so a failed check throws and the caller reports a failed compilation.
namespace Common::detail {
[[noreturn]] inline void AssertFailed(const char* file, int line, const std::string& msg) {
    throw std::logic_error(fmt::format("{}:{}: assertion failed{}{}", file, line,
                                       msg.empty() ? "" : ": ", msg));
}
} // namespace Common::detail

#define ASSERT(cond)                                                                               \
    do {                                                                                           \
        if (!(cond)) [[unlikely]] {                                                                \
            ::Common::detail::AssertFailed(__FILE__, __LINE__, #cond);                             \
        }                                                                                          \
    } while (0)

#define ASSERT_MSG(cond, ...)                                                                      \
    do {                                                                                           \
        if (!(cond)) [[unlikely]] {                                                                \
            ::Common::detail::AssertFailed(__FILE__, __LINE__, ::fmt::format(__VA_ARGS__));        \
        }                                                                                          \
    } while (0)

#define UNREACHABLE() ::Common::detail::AssertFailed(__FILE__, __LINE__, "unreachable")
#define UNREACHABLE_MSG(...)                                                                       \
    ::Common::detail::AssertFailed(__FILE__, __LINE__, ::fmt::format(__VA_ARGS__))
#define UNIMPLEMENTED() ::Common::detail::AssertFailed(__FILE__, __LINE__, "unimplemented")
#define UNIMPLEMENTED_MSG(...)                                                                     \
    ::Common::detail::AssertFailed(__FILE__, __LINE__, ::fmt::format(__VA_ARGS__))
#define DEBUG_ASSERT(cond) ((void)0)
#define DEBUG_ASSERT_MSG(cond, ...) ((void)0)
#define ASSERT_OR_EXECUTE(cond, body)                                                              \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            body                                                                                   \
        }                                                                                          \
    } while (0)
