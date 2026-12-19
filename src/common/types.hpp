#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace wasmnx {

using u8 = std::uint8_t;
using u16 = std::uint16_t;
using u32 = std::uint32_t;
using u64 = std::uint64_t;
using i8 = std::int8_t;
using i16 = std::int16_t;
using i32 = std::int32_t;
using i64 = std::int64_t;
using f32 = float;
using f64 = double;

using VAddr = u64;
using PAddr = u64;

struct Result {
    u32 raw = 0;

    constexpr Result() = default;
    constexpr explicit Result(u32 v) : raw(v) {}
    constexpr Result(u32 module, u32 desc) : raw((module & 0x1FFu) | ((desc & 0x1FFFu) << 9)) {}

    constexpr bool IsSuccess() const { return raw == 0; }
    constexpr bool IsFailure() const { return raw != 0; }
    constexpr u32 Module() const { return raw & 0x1FFu; }
    constexpr u32 Description() const { return (raw >> 9) & 0x1FFFu; }

    constexpr bool operator==(const Result& o) const = default;
};

inline constexpr Result ResultSuccess{0};

}  // namespace wasmnx
