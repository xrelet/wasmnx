// WasmNX: zero-dependency C++20 stand-in for the yuzu header of the same name.
// SPDX-License-Identifier: GPL-2.0-or-later
#pragma once

#include <cstddef>
#include <memory>
#include <vector>

// std::vector keeps every container operation the recompiler uses; the inline-storage
// optimization of boost::container::small_vector is a performance detail only.
namespace boost::container {
template <typename T, std::size_t N, typename Allocator = std::allocator<T>, typename Options = void>
using small_vector = std::vector<T, Allocator>;
} // namespace boost::container
