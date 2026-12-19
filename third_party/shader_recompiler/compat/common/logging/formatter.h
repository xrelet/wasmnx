// WasmNX: zero-dependency C++20 stand-in for the yuzu header of the same name.
// SPDX-License-Identifier: GPL-2.0-or-later
#pragma once

#include <type_traits>

#include <fmt/format.h>

// Formats any enum through its underlying integer type, as yuzu does.
template <typename T>
struct fmt::formatter<T, std::enable_if_t<std::is_enum_v<T>, char>>
    : fmt::formatter<std::underlying_type_t<T>> {
    template <typename FormatContext>
    auto format(const T& value, FormatContext& ctx) const -> decltype(ctx.out()) {
        return fmt::formatter<std::underlying_type_t<T>>::format(
            static_cast<std::underlying_type_t<T>>(value), ctx);
    }
};
