// WasmNX: zero-dependency C++20 stand-in for the yuzu header of the same name.
// SPDX-License-Identifier: GPL-2.0-or-later
#pragma once

#include <cstddef>
#include <vector>

namespace boost::container {
template <typename T, std::size_t Capacity, typename Options = void>
using static_vector = std::vector<T>;
} // namespace boost::container
