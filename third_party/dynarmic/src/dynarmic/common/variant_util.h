/* This file is part of the dynarmic project.
 * Copyright (c) 2016 MerryMage
 * SPDX-License-Identifier: 0BSD
 */

#pragma once

#include <type_traits>
#include <utility>
#include <variant>

namespace Dynarmic::IR::Term {
template<typename T>
class RecursiveWrapper;
}

namespace Dynarmic::Common {
namespace detail {

template<typename T>
inline decltype(auto) UnwrapRecursive(T&& v) {
    return std::forward<T>(v);
}

template<typename T>
inline T& UnwrapRecursive(IR::Term::RecursiveWrapper<T>& v) {
    return v.get();
}

template<typename T>
inline const T& UnwrapRecursive(const IR::Term::RecursiveWrapper<T>& v) {
    return v.get();
}

template<typename T>
inline T&& UnwrapRecursive(IR::Term::RecursiveWrapper<T>&& v) {
    return std::move(v.get());
}

}  // namespace detail

template<typename ReturnT, typename Variant, typename Lambda>
inline ReturnT VisitVariant(Variant&& variant, Lambda&& lambda) {
    return std::visit([&lambda](auto&& arg) -> ReturnT {
        return lambda(detail::UnwrapRecursive(std::forward<decltype(arg)>(arg)));
    }, std::forward<Variant>(variant));
}

}  // namespace Dynarmic::Common
