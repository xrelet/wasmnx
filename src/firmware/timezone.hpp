#pragma once

#include <array>
#include <cstddef>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "common/types.hpp"

namespace wasmnx::firmware {

// Exact Horizon OS nn::time::TimeTypeInfo layout (0x10 bytes).
struct TimeTypeInfo {
    i32 gmt_offset = 0;         // Seconds east of UTC
    u8 is_dst = 0;
    u8 pad1[3]{};
    i32 abbr_index = 0;
    u8 is_std = 0;
    u8 is_gmt = 0;
    u16 pad2 = 0;
};
static_assert(sizeof(TimeTypeInfo) == 0x10);

// Exact Horizon OS nn::time::TimeZoneRule layout (0x4000 bytes).
struct TimeZoneRule {
    static constexpr std::size_t kSize           = 0x4000;
    static constexpr std::size_t kMaxTypes       = 128;
    static constexpr std::size_t kMaxChars       = 50;
    static constexpr std::size_t kMaxLeaps       = 50;
    static constexpr std::size_t kMaxTimes       = 1000;
    static constexpr std::size_t kNameMax        = 255;
    static constexpr std::size_t kCharsArraySize = 2 * (kNameMax + 1);  // 512

    i32 time_count = 0;
    i32 type_count = 0;
    i32 char_count = 0;
    u8 go_back = 0;
    u8 go_ahead = 0;
    u8 pad0[2]{};
    std::array<i64, kMaxTimes> ats{};
    std::array<u8, kMaxTimes> types{};
    std::array<TimeTypeInfo, kMaxTypes> ttis{};
    std::array<char, kCharsArraySize> chars{};
    i32 default_type = 0;
    u8 reserved[kSize - 0x2D3C]{};
};
static_assert(sizeof(TimeZoneRule) == TimeZoneRule::kSize);
static_assert(offsetof(TimeZoneRule, ats) == 0x10);
static_assert(offsetof(TimeZoneRule, types) == 0x1F50);
static_assert(offsetof(TimeZoneRule, ttis) == 0x2338);
static_assert(offsetof(TimeZoneRule, chars) == 0x2B38);
static_assert(offsetof(TimeZoneRule, default_type) == 0x2D38);

// Exact Horizon OS nn::time::CalendarTime layout (0x08 bytes).
struct CalendarTime {
    i16 year = 0;
    i8 month = 0;   // 1..12
    i8 day = 0;     // 1..31
    i8 hour = 0;    // 0..23
    i8 minute = 0;  // 0..59
    i8 second = 0;  // 0..59
    i8 pad = 0;

    constexpr bool operator==(const CalendarTime& o) const {
        return year == o.year && month == o.month && day == o.day &&
               hour == o.hour && minute == o.minute && second == o.second;
    }
};
static_assert(sizeof(CalendarTime) == 0x08);

// Exact Horizon OS nn::time::CalendarAdditionalInfo layout (0x18 bytes).
struct CalendarAdditionalInfo {
    u32 day_of_week = 0;      // 0 = Sunday .. 6 = Saturday
    u32 day_of_year = 0;      // 0..365
    char timezone_name[8]{};  // Null-padded abbreviation (up to 8 bytes)
    u8 is_dst = 0;
    u8 pad[3]{};
    i32 gmt_offset = 0;       // Seconds east of UTC

    std::string_view TimeZoneAbbreviation() const {
        std::size_t len = 0;
        while (len < sizeof(timezone_name) && timezone_name[len] != '\0') ++len;
        return std::string_view(timezone_name, len);
    }
};
static_assert(sizeof(CalendarAdditionalInfo) == 0x18);

struct CalendarInfo {
    CalendarTime time{};
    CalendarAdditionalInfo additional_info{};
};

// Parses Horizon/IANA TZif v1/v2/v3 binaries and POSIX TZ strings into Horizon TimeZoneRule,
// and implements Horizon ITimeZoneService ToCalendarTime / ToPosixTime conversions.
class TimeZoneParser {
public:
    static bool ParseTimeZoneBinary(std::span<const u8> tzif_bytes, TimeZoneRule& out_rule);
    static bool ParsePosixTz(std::string_view posix_tz, TimeZoneRule& out_rule);

    static bool ToCalendarTime(const TimeZoneRule& rule, i64 posix_time, CalendarInfo& out_calendar);
    static bool ToPosixTime(const TimeZoneRule& rule, const CalendarTime& calendar_time, i64& out_posix_time);

    // Returns all valid POSIX timestamps matching `calendar_time` (0 in DST spring-forward gap,
    // 1 normally, 2 in DST fall-back overlap ordered earliest-first).
    static std::vector<i64> ToPosixTimes(const TimeZoneRule& rule, const CalendarTime& calendar_time);
};

}  // namespace wasmnx::firmware
