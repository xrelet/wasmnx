#include "firmware/timezone.hpp"

#include <algorithm>
#include <cctype>
#include <cstring>
#include <limits>
#include <memory>

namespace wasmnx::firmware {

namespace {

constexpr i64 kSecondsPerMinute      = 60;
constexpr i64 kMinutesPerHour        = 60;
constexpr i64 kHoursPerDay           = 24;
constexpr i64 kSecondsPerHour        = kSecondsPerMinute * kMinutesPerHour;
constexpr i64 kSecondsPerDay         = kSecondsPerHour * kHoursPerDay;
constexpr i64 kYearsPerRepeat        = 400;
constexpr i64 kAverageSecondsPerYear = 31556952;
constexpr i64 kSecondsPerRepeat      = kYearsPerRepeat * kAverageSecondsPerYear;
constexpr std::size_t kTzifHeaderSize = 0x2C;

i32 LoadBE32(const u8* p) {
    u32 v = (static_cast<u32>(p[0]) << 24) |
            (static_cast<u32>(p[1]) << 16) |
            (static_cast<u32>(p[2]) << 8)  |
            static_cast<u32>(p[3]);
    return static_cast<i32>(v);
}

i64 LoadBE64(const u8* p) {
    u64 v = (static_cast<u64>(p[0]) << 56) |
            (static_cast<u64>(p[1]) << 48) |
            (static_cast<u64>(p[2]) << 40) |
            (static_cast<u64>(p[3]) << 32) |
            (static_cast<u64>(p[4]) << 24) |
            (static_cast<u64>(p[5]) << 16) |
            (static_cast<u64>(p[6]) << 8)  |
            static_cast<u64>(p[7]);
    return static_cast<i64>(v);
}

constexpr bool IsLeapYear(i64 y) {
    return (y % 4 == 0) && ((y % 100 != 0) || (y % 400 == 0));
}

constexpr int DaysInMonth(i64 y, int m) {
    constexpr int kDays[12] = {31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31};
    if (m == 2 && IsLeapYear(y)) return 29;
    return kDays[m - 1];
}

// Howard Hinnant's proleptic Gregorian days-since-1970-01-01 algorithms (O(1), exact).
constexpr i64 DaysFromCivil(i64 y, int m, int d) {
    y -= (m <= 2) ? 1 : 0;
    const i64 era = (y >= 0 ? y : y - 399) / 400;
    const u64 yoe = static_cast<u64>(y - era * 400);                                      // [0, 399]
    const u64 doy = (153u * static_cast<u64>(m + (m > 2 ? -3 : 9)) + 2u) / 5u + static_cast<u64>(d) - 1u;  // [0, 365]
    const u64 doe = yoe * 365u + yoe / 4u - yoe / 100u + doy;                             // [0, 146096]
    return era * 146097 + static_cast<i64>(doe) - 719468;
}

struct CivilDate {
    i64 year = 0;
    int month = 1;  // 1..12
    int day = 1;    // 1..31
    u32 day_of_year = 0;  // 0..365
    u32 day_of_week = 0;  // 0 = Sunday .. 6 = Saturday
};

constexpr CivilDate CivilFromDays(i64 z) {
    const i64 dow = ((z + 4) % 7 + 7) % 7;
    const i64 shifted = z + 719468;
    const i64 era = (shifted >= 0 ? shifted : shifted - 146096) / 146097;
    const u64 doe = static_cast<u64>(shifted - era * 146097);                             // [0, 146096]
    const u64 yoe = (doe - doe / 1460u + doe / 36524u - doe / 146096u) / 365u;            // [0, 399]
    const i64 y = static_cast<i64>(yoe) + era * 400;
    const u64 doy = doe - (365u * yoe + yoe / 4u - yoe / 100u);                           // [0, 365]
    const u64 mp = (5u * doy + 2u) / 153u;                                                // [0, 11]
    const u64 d = doy - (153u * mp + 2u) / 5u + 1u;                                       // [1, 31]
    const u64 m = mp < 10 ? mp + 3u : mp - 9u;                                            // [1, 12]
    const i64 final_year = y + (m <= 2 ? 1 : 0);
    const i64 jan1 = DaysFromCivil(final_year, 1, 1);

    CivilDate out{};
    out.year = final_year;
    out.month = static_cast<int>(m);
    out.day = static_cast<int>(d);
    out.day_of_year = static_cast<u32>(z - jan1);
    out.day_of_week = static_cast<u32>(dow);
    return out;
}

constexpr u32 DayOfWeekFromDays(i64 days) {
    return static_cast<u32>(((days + 4) % 7 + 7) % 7);
}

int CompareCStr(const char* a, const char* b, std::size_t max_len) {
    for (std::size_t i = 0; i < max_len; ++i) {
        if (a[i] != b[i]) return static_cast<unsigned char>(a[i]) - static_cast<unsigned char>(b[i]);
        if (a[i] == '\0') return 0;
    }
    return 0;
}

bool TimeTypeEquals(const TimeZoneRule& rule, u8 a_idx, u8 b_idx) {
    if (a_idx >= rule.type_count || b_idx >= rule.type_count) return false;
    const TimeTypeInfo& a = rule.ttis[a_idx];
    const TimeTypeInfo& b = rule.ttis[b_idx];
    if (a.gmt_offset != b.gmt_offset ||
        a.is_dst != b.is_dst ||
        a.is_std != b.is_std ||
        a.is_gmt != b.is_gmt) {
        return false;
    }
    if (a.abbr_index < 0 || b.abbr_index < 0 ||
        a.abbr_index >= static_cast<i32>(TimeZoneRule::kCharsArraySize) ||
        b.abbr_index >= static_cast<i32>(TimeZoneRule::kCharsArraySize)) {
        return false;
    }
    std::size_t max_len = TimeZoneRule::kCharsArraySize -
                          static_cast<std::size_t>(std::max(a.abbr_index, b.abbr_index));
    return CompareCStr(rule.chars.data() + a.abbr_index, rule.chars.data() + b.abbr_index, max_len) == 0;
}

// ============================================================================
// POSIX TZ string parser (RFC 8536 section 3.3.1 / IEEE 1003.1)
// ============================================================================
enum class PosixRuleType {
    JulianDay,          // Jn (1..365, never counts Feb 29)
    DayOfYear,          // n  (0..365, counts Feb 29 in leap years)
    MonthNthDayOfWeek,  // Mm.w.d
};

struct PosixDstRule {
    PosixRuleType type = PosixRuleType::JulianDay;
    int month = 1;
    int week = 1;
    int day = 0;
    i64 transition_time = 2 * kSecondsPerHour;
};

bool ParseDigits(std::string_view s, std::size_t& pos, i32& out_val, i32 min_v, i32 max_v) {
    if (pos >= s.size() || !std::isdigit(static_cast<unsigned char>(s[pos]))) return false;
    i64 val = 0;
    while (pos < s.size() && std::isdigit(static_cast<unsigned char>(s[pos]))) {
        val = val * 10 + (s[pos] - '0');
        if (val > max_v) return false;
        ++pos;
    }
    if (val < min_v) return false;
    out_val = static_cast<i32>(val);
    return true;
}

bool ParseTzName(std::string_view s, std::size_t& pos, std::string_view& out_name) {
    if (pos >= s.size()) return false;
    if (s[pos] == '<') {
        ++pos;
        std::size_t start = pos;
        while (pos < s.size() && s[pos] != '>') ++pos;
        if (pos >= s.size() || pos == start) return false;
        out_name = s.substr(start, pos - start);
        ++pos;
        return true;
    }
    std::size_t start = pos;
    while (pos < s.size()) {
        char c = s[pos];
        if (std::isdigit(static_cast<unsigned char>(c)) || c == ',' || c == '-' || c == '+' || c == ';') {
            break;
        }
        ++pos;
    }
    if (pos == start) return false;
    out_name = s.substr(start, pos - start);
    return true;
}

bool ParseTzOffset(std::string_view s, std::size_t& pos, i64& out_seconds, i32 max_hours = 167) {
    if (pos >= s.size()) return false;
    bool neg = false;
    if (s[pos] == '-') {
        neg = true;
        ++pos;
    } else if (s[pos] == '+') {
        ++pos;
    }

    i32 hh = 0, mm = 0, ss = 0;
    if (!ParseDigits(s, pos, hh, 0, max_hours)) return false;
    i64 total = static_cast<i64>(hh) * kSecondsPerHour;
    if (pos < s.size() && s[pos] == ':') {
        ++pos;
        if (!ParseDigits(s, pos, mm, 0, 59)) return false;
        total += static_cast<i64>(mm) * kSecondsPerMinute;
        if (pos < s.size() && s[pos] == ':') {
            ++pos;
            if (!ParseDigits(s, pos, ss, 0, 60)) return false;
            total += ss;
        }
    }
    out_seconds = neg ? -total : total;
    return true;
}

bool ParseDstRule(std::string_view s, std::size_t& pos, PosixDstRule& out_rule) {
    out_rule = {};
    if (pos >= s.size()) return false;

    if (s[pos] == 'J') {
        ++pos;
        out_rule.type = PosixRuleType::JulianDay;
        i32 d = 0;
        if (!ParseDigits(s, pos, d, 1, 365)) return false;
        out_rule.day = d;
    } else if (s[pos] == 'M') {
        ++pos;
        out_rule.type = PosixRuleType::MonthNthDayOfWeek;
        i32 m = 0, w = 0, d = 0;
        if (!ParseDigits(s, pos, m, 1, 12)) return false;
        if (pos >= s.size() || s[pos] != '.') return false;
        ++pos;
        if (!ParseDigits(s, pos, w, 1, 5)) return false;
        if (pos >= s.size() || s[pos] != '.') return false;
        ++pos;
        if (!ParseDigits(s, pos, d, 0, 6)) return false;
        out_rule.month = m;
        out_rule.week = w;
        out_rule.day = d;
    } else if (std::isdigit(static_cast<unsigned char>(s[pos]))) {
        out_rule.type = PosixRuleType::DayOfYear;
        i32 d = 0;
        if (!ParseDigits(s, pos, d, 0, 365)) return false;
        out_rule.day = d;
    } else {
        return false;
    }

    if (pos < s.size() && s[pos] == '/') {
        ++pos;
        if (!ParseTzOffset(s, pos, out_rule.transition_time, 167)) return false;
    } else {
        out_rule.transition_time = 2 * kSecondsPerHour;
    }
    return true;
}

i64 ComputeTransitionUtc(i64 year, const PosixDstRule& rule, i64 posix_offset) {
    i64 day_offset = 0;
    switch (rule.type) {
        case PosixRuleType::JulianDay: {
            day_offset = rule.day - 1;
            if (IsLeapYear(year) && rule.day >= 60) {
                ++day_offset;
            }
            return (DaysFromCivil(year, 1, 1) + day_offset) * kSecondsPerDay +
                   rule.transition_time + posix_offset;
        }
        case PosixRuleType::DayOfYear: {
            return (DaysFromCivil(year, 1, 1) + rule.day) * kSecondsPerDay +
                   rule.transition_time + posix_offset;
        }
        case PosixRuleType::MonthNthDayOfWeek: {
            const i64 first_of_month = DaysFromCivil(year, rule.month, 1);
            const int dow_first = static_cast<int>(DayOfWeekFromDays(first_of_month));
            int d = rule.day - dow_first;
            if (d < 0) d += 7;
            const int dim = DaysInMonth(year, rule.month);
            for (int w = 1; w < rule.week; ++w) {
                if (d + 7 >= dim) break;
                d += 7;
            }
            return (first_of_month + d) * kSecondsPerDay + rule.transition_time + posix_offset;
        }
    }
    return 0;
}

bool ParsePosixTzInternal(std::string_view s, TimeZoneRule& out_rule, i64 start_year) {
    out_rule = {};
    if (s.empty()) return false;

    std::size_t pos = 0;
    std::string_view std_name;
    if (!ParseTzName(s, pos, std_name)) return false;

    i64 std_offset = 0;
    if (!ParseTzOffset(s, pos, std_offset, 167)) return false;

    std::size_t char_count = std_name.size() + 1;
    if (char_count > TimeZoneRule::kCharsArraySize) return false;

    std::string_view dst_name;
    i64 dst_offset = 0;

    if (pos < s.size()) {
        if (!ParseTzName(s, pos, dst_name)) return false;
        char_count += dst_name.size() + 1;
        if (char_count > TimeZoneRule::kCharsArraySize) return false;

        if (pos < s.size() && s[pos] != ',' && s[pos] != ';') {
            if (!ParseTzOffset(s, pos, dst_offset, 167)) return false;
        } else {
            dst_offset = std_offset - kSecondsPerHour;
        }

        std::string_view rule_part;
        if (pos == s.size()) {
            rule_part = ",M4.1.0,M10.5.0";
        } else {
            rule_part = s.substr(pos);
        }

        if (rule_part.empty() || (rule_part[0] != ',' && rule_part[0] != ';')) {
            return false;
        }

        std::size_t rpos = 1;
        PosixDstRule start_rule{};
        PosixDstRule end_rule{};
        if (!ParseDstRule(rule_part, rpos, start_rule)) return false;
        if (rpos >= rule_part.size() || rule_part[rpos] != ',') return false;
        ++rpos;
        if (!ParseDstRule(rule_part, rpos, end_rule)) return false;
        if (rpos != rule_part.size()) return false;

        out_rule.type_count = 2;
        out_rule.ttis[0].gmt_offset = static_cast<i32>(-dst_offset);
        out_rule.ttis[0].is_dst = 1;
        out_rule.ttis[0].abbr_index = static_cast<i32>(std_name.size() + 1);

        out_rule.ttis[1].gmt_offset = static_cast<i32>(-std_offset);
        out_rule.ttis[1].is_dst = 0;
        out_rule.ttis[1].abbr_index = 0;

        out_rule.default_type = 1;

        i32 time_count = 0;
        const i64 year_limit = start_year + kYearsPerRepeat + 1;
        i64 year = start_year;
        for (; year < year_limit; ++year) {
            i64 start_utc = ComputeTransitionUtc(year, start_rule, std_offset);
            i64 end_utc = ComputeTransitionUtc(year, end_rule, dst_offset);
            const i64 year_seconds = (IsLeapYear(year) ? 366 : 365) * kSecondsPerDay;

            bool reversed = end_utc < start_utc;
            if (reversed) {
                std::swap(start_utc, end_utc);
            }

            if (reversed || (start_utc < end_utc && (end_utc - start_utc < year_seconds + (std_offset - dst_offset)))) {
                if (time_count > static_cast<i32>(TimeZoneRule::kMaxTimes) - 2) {
                    break;
                }
                out_rule.ats[time_count] = start_utc;
                out_rule.types[time_count++] = reversed ? 1u : 0u;
                out_rule.ats[time_count] = end_utc;
                out_rule.types[time_count++] = reversed ? 0u : 1u;
            }
        }

        out_rule.time_count = time_count;
        if (time_count == 0) {
            out_rule.type_count = 1;
            out_rule.default_type = 0;
        } else if (year - start_year > kYearsPerRepeat) {
            out_rule.go_back = 1;
            out_rule.go_ahead = 1;
        }
    } else {
        out_rule.type_count = 1;
        out_rule.time_count = 0;
        out_rule.default_type = 0;
        out_rule.ttis[0].gmt_offset = static_cast<i32>(-std_offset);
        out_rule.ttis[0].is_dst = 0;
        out_rule.ttis[0].abbr_index = 0;
    }

    out_rule.char_count = static_cast<i32>(char_count);
    std::memcpy(out_rule.chars.data(), std_name.data(), std_name.size());
    out_rule.chars[std_name.size()] = '\0';
    if (!dst_name.empty()) {
        std::memcpy(out_rule.chars.data() + std_name.size() + 1, dst_name.data(), dst_name.size());
        out_rule.chars[std_name.size() + 1 + dst_name.size()] = '\0';
    }
    return true;
}

struct TzifHeaderParsed {
    u8 version = 0;
    i32 ttis_gmt_count = 0;
    i32 ttis_std_count = 0;
    i32 leap_count = 0;
    i32 time_count = 0;
    i32 type_count = 0;
    i32 char_count = 0;
};

bool ReadTzifHeader(std::span<const u8> data, TzifHeaderParsed& out) {
    if (data.size() < kTzifHeaderSize) return false;
    if (data[0] != 'T' || data[1] != 'Z' || data[2] != 'i' || data[3] != 'f') return false;
    out.version = data[4];
    out.ttis_gmt_count = LoadBE32(data.data() + 20);
    out.ttis_std_count = LoadBE32(data.data() + 24);
    out.leap_count     = LoadBE32(data.data() + 28);
    out.time_count     = LoadBE32(data.data() + 32);
    out.type_count     = LoadBE32(data.data() + 36);
    out.char_count     = LoadBE32(data.data() + 40);
    return true;
}

bool ValidateHeaderCounts(const TzifHeaderParsed& h) {
    if (h.leap_count < 0 || h.leap_count >= static_cast<i32>(TimeZoneRule::kMaxLeaps)) return false;
    if (h.type_count <= 0 || h.type_count >= static_cast<i32>(TimeZoneRule::kMaxTypes)) return false;
    if (h.time_count < 0 || h.time_count >= static_cast<i32>(TimeZoneRule::kMaxTimes)) return false;
    if (h.char_count < 0 || h.char_count >= static_cast<i32>(TimeZoneRule::kCharsArraySize)) return false;
    if (h.ttis_std_count != h.type_count && h.ttis_std_count != 0) return false;
    if (h.ttis_gmt_count != h.type_count && h.ttis_gmt_count != 0) return false;
    return true;
}

u64 ComputeBlockSize(const TzifHeaderParsed& h, std::size_t time_size) {
    return static_cast<u64>(h.time_count) * (time_size + 1) +
           static_cast<u64>(h.type_count) * 6 +
           static_cast<u64>(h.char_count) +
           static_cast<u64>(h.leap_count) * (time_size + 4) +
           static_cast<u64>(h.ttis_std_count) +
           static_cast<u64>(h.ttis_gmt_count);
}

bool ToCalendarTimeCore(const TimeZoneRule& rule, i64 posix_time, CalendarInfo& out_calendar, int depth) {
    if (rule.type_count <= 0 || rule.type_count > static_cast<i32>(TimeZoneRule::kMaxTypes) ||
        rule.time_count < 0 || rule.time_count > static_cast<i32>(TimeZoneRule::kMaxTimes) ||
        depth > 4) {
        return false;
    }

    if (rule.time_count > 0 &&
        ((rule.go_back && posix_time < rule.ats[0]) ||
         (rule.go_ahead && posix_time > rule.ats[rule.time_count - 1]))) {
        const bool before = posix_time < rule.ats[0];
        const i64 diff = before ? (rule.ats[0] - posix_time) : (posix_time - rule.ats[rule.time_count - 1]);
        const i64 cycles = (diff - 1) / kSecondsPerRepeat + 1;
        const i64 years = cycles * kYearsPerRepeat;
        const i64 shift_seconds = cycles * kSecondsPerRepeat;
        const i64 shifted = before ? (posix_time + shift_seconds) : (posix_time - shift_seconds);

        if (shifted < rule.ats[0] || shifted > rule.ats[rule.time_count - 1]) {
            return false;
        }
        if (!ToCalendarTimeCore(rule, shifted, out_calendar, depth + 1)) {
            return false;
        }
        const i64 adjusted_year = static_cast<i64>(out_calendar.time.year) + (before ? -years : years);
        if (adjusted_year < std::numeric_limits<i16>::min() ||
            adjusted_year > std::numeric_limits<i16>::max()) {
            return false;
        }
        out_calendar.time.year = static_cast<i16>(adjusted_year);
        return true;
    }

    i32 tti_idx = rule.default_type;
    if (rule.time_count > 0 && posix_time >= rule.ats[0]) {
        // Binary search for largest index i such that rule.ats[i] <= posix_time.
        i32 lo = 1;
        i32 hi = rule.time_count;
        while (lo < hi) {
            i32 mid = lo + ((hi - lo) >> 1);
            if (posix_time < rule.ats[mid]) {
                hi = mid;
            } else {
                lo = mid + 1;
            }
        }
        tti_idx = static_cast<i32>(rule.types[lo - 1]);
    }

    if (tti_idx < 0 || tti_idx >= rule.type_count) {
        return false;
    }

    const TimeTypeInfo& tti = rule.ttis[tti_idx];
    // Split (posix_time + gmt_offset) into floor-divided days and [0, 86399] seconds without overflow.
    i64 days = posix_time / kSecondsPerDay;
    i64 rem = posix_time % kSecondsPerDay + static_cast<i64>(tti.gmt_offset);
    while (rem < 0) {
        rem += kSecondsPerDay;
        --days;
    }
    while (rem >= kSecondsPerDay) {
        rem -= kSecondsPerDay;
        ++days;
    }

    const CivilDate civil = CivilFromDays(days);
    if (civil.year < std::numeric_limits<i16>::min() || civil.year > std::numeric_limits<i16>::max()) {
        return false;
    }

    out_calendar = {};
    out_calendar.time.year   = static_cast<i16>(civil.year);
    out_calendar.time.month  = static_cast<i8>(civil.month);
    out_calendar.time.day    = static_cast<i8>(civil.day);
    out_calendar.time.hour   = static_cast<i8>(rem / kSecondsPerHour);
    rem %= kSecondsPerHour;
    out_calendar.time.minute = static_cast<i8>(rem / kSecondsPerMinute);
    out_calendar.time.second = static_cast<i8>(rem % kSecondsPerMinute);

    out_calendar.additional_info.day_of_week = civil.day_of_week;
    out_calendar.additional_info.day_of_year = civil.day_of_year;
    out_calendar.additional_info.is_dst = tti.is_dst ? 1u : 0u;
    out_calendar.additional_info.gmt_offset = tti.gmt_offset;

    if (tti.abbr_index >= 0 && tti.abbr_index < static_cast<i32>(TimeZoneRule::kCharsArraySize)) {
        const char* abbr = rule.chars.data() + tti.abbr_index;
        std::size_t max_avail = TimeZoneRule::kCharsArraySize - static_cast<std::size_t>(tti.abbr_index);
        std::size_t len = 0;
        while (len < 8 && len < max_avail && abbr[len] != '\0') {
            out_calendar.additional_info.timezone_name[len] = abbr[len];
            ++len;
        }
    }

    return true;
}

}  // namespace

bool TimeZoneParser::ParsePosixTz(std::string_view posix_tz, TimeZoneRule& out_rule) {
    return ParsePosixTzInternal(posix_tz, out_rule, 1970 - kYearsPerRepeat / 2);
}

bool TimeZoneParser::ParseTimeZoneBinary(std::span<const u8> tzif_bytes, TimeZoneRule& out_rule) {
    out_rule = {};
    TzifHeaderParsed hdr{};
    if (!ReadTzifHeader(tzif_bytes, hdr)) return false;

    std::span<const u8> active = tzif_bytes;
    std::size_t time_size = 8;

    if (hdr.version == '2' || hdr.version == '3') {
        // Distinguish standard RFC 8536 TZif v2/v3 (v1 32-bit prefix followed by second TZif header)
        // from Horizon/Nintendo single-block TZif v2/v3 (64-bit data directly after first header).
        if (ValidateHeaderCounts(hdr)) {
            const u64 v1_end = kTzifHeaderSize + ComputeBlockSize(hdr, 4);
            if (v1_end + kTzifHeaderSize <= tzif_bytes.size() &&
                tzif_bytes[v1_end + 0] == 'T' && tzif_bytes[v1_end + 1] == 'Z' &&
                tzif_bytes[v1_end + 2] == 'i' && tzif_bytes[v1_end + 3] == 'f') {
                active = tzif_bytes.subspan(static_cast<std::size_t>(v1_end));
                if (!ReadTzifHeader(active, hdr)) return false;
            }
        }
        time_size = 8;
    } else if (hdr.version == 0) {
        // TZif v1 (32-bit timestamps)
        time_size = 4;
    } else {
        return false;
    }

    if (!ValidateHeaderCounts(hdr)) return false;

    const u64 body_size = ComputeBlockSize(hdr, time_size);
    if (kTzifHeaderSize + body_size > active.size()) return false;

    const u8* p = active.data() + kTzifHeaderSize;

    // 1. Transition times (deduplicating equal timestamps as Horizon/tzcode does).
    i32 raw_time_count = hdr.time_count;
    i32 time_count = 0;
    for (i32 i = 0; i < raw_time_count; ++i) {
        i64 at = (time_size == 8) ? LoadBE64(p) : static_cast<i64>(LoadBE32(p));
        p += time_size;

        out_rule.types[i] = 1;
        if (time_count != 0 && at <= out_rule.ats[time_count - 1]) {
            if (at < out_rule.ats[time_count - 1]) return false;
            out_rule.types[i - 1] = 0;
            --time_count;
        }
        out_rule.ats[time_count++] = at;
    }

    // 2. Transition type indices.
    i32 kept = 0;
    for (i32 i = 0; i < raw_time_count; ++i) {
        u8 t = *p++;
        if (static_cast<i32>(t) >= hdr.type_count) return false;
        if (out_rule.types[i] != 0) {
            out_rule.types[kept++] = t;
        }
    }
    out_rule.time_count = kept;
    out_rule.type_count = hdr.type_count;
    out_rule.char_count = hdr.char_count;

    // 3. TimeTypeInfo records (6 bytes each: be32 utoff, u8 isdst, u8 abbr_idx).
    for (i32 i = 0; i < hdr.type_count; ++i) {
        TimeTypeInfo& tti = out_rule.ttis[i];
        tti.gmt_offset = LoadBE32(p);
        p += 4;
        if (p[0] >= 2) return false;
        tti.is_dst = p[0];
        ++p;
        u8 abbr_idx = *p++;
        if (static_cast<i32>(abbr_idx) >= hdr.char_count) return false;
        tti.abbr_index = static_cast<i32>(abbr_idx);
    }

    // 4. Time zone designation string table.
    if (hdr.char_count > 0) {
        std::memcpy(out_rule.chars.data(), p, static_cast<std::size_t>(hdr.char_count));
        p += hdr.char_count;
    }
    out_rule.chars[hdr.char_count] = '\0';

    // 5. Leap second records (skipped per Horizon/POSIX TimeZoneRule).
    p += static_cast<std::size_t>(hdr.leap_count) * (time_size + 4);

    // 6. Standard/wall indicators (isstd).
    for (i32 i = 0; i < hdr.type_count; ++i) {
        if (hdr.ttis_std_count == 0) {
            out_rule.ttis[i].is_std = 0;
        } else {
            if (*p >= 2) return false;
            out_rule.ttis[i].is_std = *p++;
        }
    }

    // 7. UT/local indicators (isut / ttisgmt).
    for (i32 i = 0; i < hdr.type_count; ++i) {
        if (hdr.ttis_gmt_count == 0) {
            out_rule.ttis[i].is_gmt = 0;
        } else {
            if (*p >= 2) return false;
            out_rule.ttis[i].is_gmt = *p++;
        }
    }

    // 8. Optional v2/v3 footer: "\n<POSIX-TZ>\n"
    const std::size_t consumed = static_cast<std::size_t>(p - active.data());
    const std::size_t remaining = active.size() - consumed;
    if (time_size == 8 && remaining > 2 && p[0] == '\n' && p[remaining - 1] == '\n' &&
        out_rule.type_count + 2 <= static_cast<i32>(TimeZoneRule::kMaxTypes)) {
        std::string_view posix_str(reinterpret_cast<const char*>(p + 1), remaining - 2);
        if (!posix_str.empty() && posix_str.size() <= TimeZoneRule::kNameMax) {
            i64 start_year = 1970 - kYearsPerRepeat / 2;
            if (out_rule.time_count > 0) {
                const i64 last_days = out_rule.ats[out_rule.time_count - 1] / kSecondsPerDay;
                const i64 last_year = CivilFromDays(last_days).year;
                start_year = std::max(start_year, last_year - 1);
            }

            auto temp_rule_ptr = std::make_unique<TimeZoneRule>();
            TimeZoneRule& temp_rule = *temp_rule_ptr;
            if (ParsePosixTzInternal(posix_str, temp_rule, start_year)) {
                int matched_abbrs = 0;
                i32 char_cnt = out_rule.char_count;
                for (i32 i = 0; i < temp_rule.type_count; ++i) {
                    const char* temp_abbr = temp_rule.chars.data() + temp_rule.ttis[i].abbr_index;
                    std::size_t abbr_len = std::strlen(temp_abbr);

                    i32 j = 0;
                    for (; j < char_cnt; ++j) {
                        if (CompareCStr(out_rule.chars.data() + j, temp_abbr,
                                        TimeZoneRule::kCharsArraySize - static_cast<std::size_t>(j)) == 0) {
                            temp_rule.ttis[i].abbr_index = j;
                            ++matched_abbrs;
                            break;
                        }
                    }
                    if (j >= char_cnt &&
                        static_cast<std::size_t>(j) + abbr_len + 1 < TimeZoneRule::kCharsArraySize) {
                        std::memcpy(out_rule.chars.data() + j, temp_abbr, abbr_len + 1);
                        char_cnt = j + static_cast<i32>(abbr_len) + 1;
                        temp_rule.ttis[i].abbr_index = j;
                        ++matched_abbrs;
                    }
                }

                if (matched_abbrs == temp_rule.type_count) {
                    out_rule.char_count = char_cnt;

                    while (out_rule.time_count > 1 &&
                           out_rule.types[out_rule.time_count - 1] == out_rule.types[out_rule.time_count - 2]) {
                        --out_rule.time_count;
                    }

                    i32 i = 0;
                    for (; i < temp_rule.time_count; ++i) {
                        if (out_rule.time_count == 0 || out_rule.ats[out_rule.time_count - 1] < temp_rule.ats[i]) {
                            break;
                        }
                    }

                    while (i < temp_rule.time_count &&
                           out_rule.time_count < static_cast<i32>(TimeZoneRule::kMaxTimes)) {
                        out_rule.ats[out_rule.time_count] = temp_rule.ats[i];
                        out_rule.types[out_rule.time_count] =
                            static_cast<u8>(out_rule.type_count + temp_rule.types[i]);
                        ++out_rule.time_count;
                        ++i;
                    }

                    for (i32 k = 0; k < temp_rule.type_count; ++k) {
                        out_rule.ttis[out_rule.type_count++] = temp_rule.ttis[k];
                    }
                }
            }
        }
    }

    if (out_rule.type_count == 0) return false;

    // Determine 400-year Gregorian repeat flags.
    if (out_rule.time_count > 1) {
        for (i32 i = 1; i < out_rule.time_count; ++i) {
            if (TimeTypeEquals(out_rule, out_rule.types[i], out_rule.types[0]) &&
                (out_rule.ats[i] - out_rule.ats[0]) == kSecondsPerRepeat) {
                out_rule.go_back = 1;
                break;
            }
        }
        for (i32 i = out_rule.time_count - 2; i >= 0; --i) {
            if (TimeTypeEquals(out_rule, out_rule.types[out_rule.time_count - 1], out_rule.types[i]) &&
                (out_rule.ats[out_rule.time_count - 1] - out_rule.ats[i]) == kSecondsPerRepeat) {
                out_rule.go_ahead = 1;
                break;
            }
        }
    }

    // Compute default_type per tzcode / Horizon rules.
    i32 default_type = 0;
    bool type0_used = false;
    for (i32 i = 0; i < out_rule.time_count; ++i) {
        if (out_rule.types[i] == 0) {
            type0_used = true;
            break;
        }
    }

    if (!type0_used) {
        default_type = 0;
    } else {
        default_type = -1;
        if (out_rule.time_count > 0 && out_rule.ttis[out_rule.types[0]].is_dst) {
            default_type = static_cast<i32>(out_rule.types[0]);
            while (--default_type >= 0) {
                if (!out_rule.ttis[default_type].is_dst) break;
            }
        }
        if (default_type < 0) {
            default_type = 0;
            while (out_rule.ttis[default_type].is_dst) {
                if (++default_type >= out_rule.type_count) {
                    default_type = 0;
                    break;
                }
            }
        }
    }

    out_rule.default_type = default_type;
    return true;
}

bool TimeZoneParser::ToCalendarTime(const TimeZoneRule& rule, i64 posix_time, CalendarInfo& out_calendar) {
    return ToCalendarTimeCore(rule, posix_time, out_calendar, 0);
}

std::vector<i64> TimeZoneParser::ToPosixTimes(const TimeZoneRule& rule, const CalendarTime& calendar_time) {
    std::vector<i64> results;
    if (rule.type_count <= 0 || rule.type_count > static_cast<i32>(TimeZoneRule::kMaxTypes)) {
        return results;
    }
    if (calendar_time.month < 1 || calendar_time.month > 12 ||
        calendar_time.day < 1 || calendar_time.day > DaysInMonth(calendar_time.year, calendar_time.month) ||
        calendar_time.hour < 0 || calendar_time.hour > 23 ||
        calendar_time.minute < 0 || calendar_time.minute > 59 ||
        calendar_time.second < 0 || calendar_time.second > 59) {
        return results;
    }

    const i64 civil_as_utc = DaysFromCivil(calendar_time.year, calendar_time.month, calendar_time.day) * kSecondsPerDay +
                             static_cast<i64>(calendar_time.hour) * kSecondsPerHour +
                             static_cast<i64>(calendar_time.minute) * kSecondsPerMinute +
                             static_cast<i64>(calendar_time.second);

    // Collect unique GMT offsets present in the rule; any valid POSIX timestamp t MUST satisfy
    // t == civil_as_utc - gmt_offset for one of the rule's local time types.
    std::array<i32, TimeZoneRule::kMaxTypes> unique_offsets{};
    std::size_t unique_count = 0;
    for (i32 i = 0; i < rule.type_count; ++i) {
        i32 off = rule.ttis[i].gmt_offset;
        bool seen = false;
        for (std::size_t k = 0; k < unique_count; ++k) {
            if (unique_offsets[k] == off) {
                seen = true;
                break;
            }
        }
        if (!seen) {
            unique_offsets[unique_count++] = off;
        }
    }

    // Sort offsets descending so candidate timestamps (civil_as_utc - off) are tested earliest-first.
    std::sort(unique_offsets.begin(), unique_offsets.begin() + unique_count, std::greater<i32>{});

    for (std::size_t i = 0; i < unique_count; ++i) {
        i64 candidate = civil_as_utc - static_cast<i64>(unique_offsets[i]);
        CalendarInfo check{};
        if (ToCalendarTime(rule, candidate, check) && check.time == calendar_time) {
            results.push_back(candidate);
        }
    }

    return results;
}

bool TimeZoneParser::ToPosixTime(const TimeZoneRule& rule, const CalendarTime& calendar_time, i64& out_posix_time) {
    auto times = ToPosixTimes(rule, calendar_time);
    if (times.empty()) return false;
    out_posix_time = times.front();
    return true;
}

}  // namespace wasmnx::firmware
