// WasmNX: zero-dependency C++20 stand-in for the yuzu header of the same name.
// SPDX-License-Identifier: GPL-2.0-or-later
#pragma once

#include <bit>
#include <type_traits>

namespace Common {
template <typename To, typename From>
[[nodiscard]] constexpr To BitCast(const From& from) noexcept {
    return std::bit_cast<To>(from);
}
} // namespace Common
