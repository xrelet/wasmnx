// WasmNX: zero-dependency C++20 stand-in for the yuzu header of the same name.
// SPDX-License-Identifier: GPL-2.0-or-later
#pragma once

#include <cstddef>
#include <limits>
#include <type_traits>

#include <fmt/format.h>

#include "common/common_types.h"

/*
 * BitField<Position, Bits, T> views Bits bits starting at bit Position of the storage it shares
 * with the other members of a union, mirroring yuzu's common/bit_field.h. Signed T sign-extends,
 * enums and bool convert through their underlying storage type.
 */
template <std::size_t Position, std::size_t Bits, typename T>
struct BitField {
private:
    using UnderlyingType = typename std::conditional_t<
        std::is_enum_v<T>, std::underlying_type<T>,
        std::conditional<std::is_same_v<T, bool>, u8, T>>::type;
    using StorageType = std::make_unsigned_t<UnderlyingType>;
    using StorageTypeWithEndian = StorageType;

public:
    using Type = T;

    static_assert(Bits > 0, "Bits must be nonzero");
    static_assert(Position < 8 * sizeof(StorageType), "Position out of range");
    static_assert(Bits + Position <= 8 * sizeof(StorageType), "Bitfield out of range");
    static_assert(std::is_trivially_copyable_v<T>, "T must be trivially copyable");

    static constexpr std::size_t position = Position;
    static constexpr std::size_t bits = Bits;
    static constexpr StorageType mask =
        (std::numeric_limits<StorageType>::max() >> (8 * sizeof(StorageType) - Bits))
        << Position;

    BitField() = default;
    BitField(const BitField&) = default;
    BitField& operator=(const BitField&) = default;
    BitField(T val) = delete;

    [[nodiscard]] static constexpr StorageType FormatValue(const T& value) {
        return (static_cast<StorageType>(value) << Position) & mask;
    }

    [[nodiscard]] static constexpr T ExtractValue(const StorageType& storage) {
        if constexpr (std::numeric_limits<UnderlyingType>::is_signed) {
            constexpr std::size_t shift = 8 * sizeof(StorageType) - Bits;
            return static_cast<T>(static_cast<UnderlyingType>(storage << (shift - Position)) >>
                                  shift);
        } else {
            return static_cast<T>((storage & mask) >> Position);
        }
    }

    constexpr BitField& operator=(T val) {
        Assign(val);
        return *this;
    }

    constexpr void Assign(const T& value) {
        storage = (storage & ~mask) | FormatValue(value);
    }

    [[nodiscard]] constexpr T Value() const {
        return ExtractValue(storage);
    }

    [[nodiscard]] constexpr operator T() const {
        return Value();
    }

    [[nodiscard]] constexpr explicit operator bool() const {
        return Value() != T{};
    }

    [[nodiscard]] static constexpr std::size_t StartBit() {
        return Position;
    }

    [[nodiscard]] static constexpr std::size_t NumBits() {
        return Bits;
    }

private:
    StorageTypeWithEndian storage;
};

template <std::size_t Position, std::size_t Bits, typename T>
struct fmt::formatter<BitField<Position, Bits, T>> : fmt::formatter<T> {
    template <typename FormatContext>
    auto format(const BitField<Position, Bits, T>& bitfield, FormatContext& ctx) const {
        return fmt::formatter<T>::format(bitfield.Value(), ctx);
    }
};
