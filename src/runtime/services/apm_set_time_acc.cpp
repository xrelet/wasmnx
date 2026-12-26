#include "runtime/services/services.hpp"
#include "runtime/services/default_avatar_jpeg.hpp"

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <optional>

namespace wasmnx::runtime {

namespace {

// ============================================================================
// apm / apm:p
// ============================================================================
class ApmSessionService final : public IService {
public:
    const char* Name() const override { return "apm::ISession"; }

    Result HandleCommand(IpcContext& ctx) override {
        switch (ctx.req.command_id) {
            case 0: {  // SetPerformanceConfiguration(u32 mode, u32 config)
                u32 mode = ctx.req.ReadArgOr<u32>(0);
                u32 cfg = ctx.req.ReadArgOr<u32>(4);
                if (mode < 2) configs_[mode] = cfg;
                return svc_result::kSuccess;
            }
            case 1: {  // GetPerformanceConfiguration(u32 mode) -> u32 config
                u32 mode = ctx.req.ReadArgOr<u32>(0);
                ctx.resp.Push<u32>(mode < 2 ? configs_[mode] : configs_[0]);
                return svc_result::kSuccess;
            }
            default:
                return svc_result::kSuccess;
        }
    }

private:
    u32 configs_[2] = {0x00020003u, 0x00020004u};
};

class ApmManagerService final : public IService {
public:
    explicit ApmManagerService(HorizonServices& services) : services_(services) {}
    const char* Name() const override { return "apm"; }

    Result HandleCommand(IpcContext& ctx) override {
        switch (ctx.req.command_id) {
            case 0:  // OpenSession
                return ctx.PushInterface(std::make_shared<ApmSessionService>());
            case 1:  // GetPerformanceMode -> u32
                ctx.resp.Push<u32>(services_.OperationMode() ? 1u : 0u);
                return svc_result::kSuccess;
            case 6:  // IsCpuOverclockEnabled -> bool
                ctx.resp.Push<u8>(0);
                return svc_result::kSuccess;
            default:
                return svc_result::kSuccess;
        }
    }

private:
    HorizonServices& services_;
};

// ============================================================================
// set & set:sys
// ============================================================================
constexpr u64 MakeLangCode(const char* s) {
    u64 v = 0;
    for (int i = 0; i < 8 && s[i] != '\0'; ++i) {
        v |= static_cast<u64>(static_cast<u8>(s[i])) << (i * 8);
    }
    return v;
}

constexpr std::array<u64, 20> kAvailableLanguages = {
    MakeLangCode("ja"),
    MakeLangCode("en-US"),
    MakeLangCode("fr"),
    MakeLangCode("de"),
    MakeLangCode("it"),
    MakeLangCode("es"),
    MakeLangCode("zh-CN"),
    MakeLangCode("ko"),
    MakeLangCode("nl"),
    MakeLangCode("pt"),
    MakeLangCode("ru"),
    MakeLangCode("zh-TW"),
    MakeLangCode("en-GB"),
    MakeLangCode("fr-CA"),
    MakeLangCode("es-419"),
    MakeLangCode("zh-Hans"),
    MakeLangCode("zh-Hant"),
    MakeLangCode("pt-BR"),
    MakeLangCode("pl"),
    MakeLangCode("th"),
};

constexpr std::size_t kPre400MaxLanguages = 0x0F;

class SetService final : public IService {
public:
    explicit SetService(HorizonServices& services) : services_(services) {}
    const char* Name() const override { return "set"; }

    Result HandleCommand(IpcContext& ctx) override {
        switch (ctx.req.command_id) {
            case 0: {  // GetLanguageCode -> u64
                ctx.resp.Push<u64>(services_.LanguageCode());
                return svc_result::kSuccess;
            }
            case 1:    // GetAvailableLanguageCodes (C pointer buffer, pre-4.0.0 max 15)
            case 5: {  // GetAvailableLanguageCodes2 (B map alias buffer)
                u64 cap = (ctx.req.command_id == 1) ? ctx.OutPointerSize(0) : ctx.OutBufferSize(0);
                if (cap == 0) cap = ctx.OutAutoBufferSize(0);
                std::size_t max_n = static_cast<std::size_t>(cap / sizeof(u64));
                std::size_t limit = (ctx.req.command_id == 1)
                                        ? std::min(kPre400MaxLanguages, kAvailableLanguages.size())
                                        : kAvailableLanguages.size();
                std::size_t count = std::min(max_n, limit);
                if (count > 0) {
                    if (ctx.req.command_id == 1 && ctx.OutPointerSize(0) > 0) {
                        ctx.WriteOutPointer(kAvailableLanguages.data(), count * sizeof(u64), 0);
                    } else {
                        ctx.WriteOutAutoBuffer(kAvailableLanguages.data(), count * sizeof(u64), 0);
                    }
                }
                ctx.resp.Push<i32>(static_cast<i32>(count));
                return svc_result::kSuccess;
            }
            case 2: {  // MakeLanguageCode(i32 index) -> u64
                i32 idx = ctx.req.ReadArgOr<i32>(0, 1);
                u64 code = (idx >= 0 && static_cast<std::size_t>(idx) < kAvailableLanguages.size())
                               ? kAvailableLanguages[static_cast<std::size_t>(idx)]
                               : services_.LanguageCode();
                ctx.resp.Push<u64>(code);
                return svc_result::kSuccess;
            }
            case 3: {  // GetAvailableLanguageCodeCount
                ctx.resp.Push<i32>(static_cast<i32>(kPre400MaxLanguages));
                return svc_result::kSuccess;
            }
            case 6: {  // GetAvailableLanguageCodeCount2
                ctx.resp.Push<i32>(static_cast<i32>(kAvailableLanguages.size()));
                return svc_result::kSuccess;
            }
            case 4: {  // GetRegionCode -> i32
                ctx.resp.Push<i32>(services_.RegionCode());
                return svc_result::kSuccess;
            }
            case 8: {  // GetQuestFlag -> bool
                ctx.resp.Push<u8>(services_.SnapshotSystemSettings().quest_flag ? 1u : 0u);
                return svc_result::kSuccess;
            }
            case 11: {  // GetDeviceNickName -> OutBuf(0x80)
                std::array<u8, 0x80> nick{};
                std::string cur = services_.DeviceNickname();
                std::size_t n = std::min<std::size_t>(cur.size(), nick.size() - 1);
                std::memcpy(nick.data(), cur.data(), n);
                if (ctx.OutAutoBufferSize(0) > 0) {
                    ctx.WriteOutAutoBuffer(nick.data(), nick.size(), 0);
                } else {
                    ctx.resp.raw_data.insert(ctx.resp.raw_data.end(), nick.begin(), nick.end());
                }
                return svc_result::kSuccess;
            }
            default:
                return svc_result::kSuccess;
        }
    }

private:
    HorizonServices& services_;
};

// ============================================================================
// Horizon Time / TimeZone Structs & Pure-64-bit Calendar / TZIF Helpers
// ============================================================================
struct SteadyClockTimePoint {
    i64 time_point = 0;
    std::array<u8, 16> clock_source_id{
        0x57, 0x4E, 0x58, 0x54, 0x49, 0x4D, 0x45, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01
    };
};
static_assert(sizeof(SteadyClockTimePoint) == 0x18);

struct SystemClockContext {
    i64 offset = 0;
    SteadyClockTimePoint steady_time_point{};
};
static_assert(sizeof(SystemClockContext) == 0x20);

struct CalendarTime {
    i16 year = 2026;
    i8 month = 1;
    i8 day = 1;
    i8 hour = 0;
    i8 minute = 0;
    i8 second = 0;
    i8 pad = 0;
};
static_assert(sizeof(CalendarTime) == 8);

struct CalendarAdditionalInfo {
    i32 day_of_week = 0;
    i32 day_of_year = 0;
    char tz_name[8] = "UTC";
    i32 is_dst = 0;
    i32 utc_offset_sec = 0;
};
static_assert(sizeof(CalendarAdditionalInfo) == 0x18);

struct ClockSnapshotStruct {
    SystemClockContext user_context{};
    SystemClockContext network_context{};
    i64 user_time = 0;
    i64 network_time = 0;
    CalendarTime user_calendar_time{};
    CalendarTime network_calendar_time{};
    CalendarAdditionalInfo user_calendar_additional_time{};
    CalendarAdditionalInfo network_calendar_additional_time{};
    SteadyClockTimePoint steady_clock_time_point{};
    std::array<char, 0x24> location_name{};
    u8 is_automatic_correction_enabled = 1;
    u8 type = 0;
    u16 unk_CE = 0;
};
static_assert(sizeof(ClockSnapshotStruct) == 0xD0);

// Horizon OS nn::time::TimeZoneRule layout (0x4000 bytes)
constexpr std::size_t kTzMaxTimes = 1000;
constexpr std::size_t kTzMaxTypes = 128;
constexpr std::size_t kTzMaxChars = 50;
constexpr std::size_t kTzCharsSize = 512;  // 2 * (255 + 1)

struct TzTypeInfo {
    i32 tt_utoff = 0;
    u8 tt_isdst = 0;
    u8 pad0[3]{};
    i32 tt_desigidx = 0;
    u8 tt_ttisstd = 0;
    u8 tt_ttisut = 0;
    u8 pad1[2]{};
};
static_assert(sizeof(TzTypeInfo) == 0x10);

struct TimeZoneRule {
    i32 timecnt = 0;
    i32 typecnt = 0;
    i32 charcnt = 0;
    u8 goback = 0;
    u8 goahead = 0;
    u8 padding0[2]{};
    std::array<i64, kTzMaxTimes> ats{};
    std::array<u8, kTzMaxTimes> types{};
    std::array<TzTypeInfo, kTzMaxTypes> ttis{};
    std::array<char, kTzCharsSize> chars{};
    i32 defaulttype = 0;
    std::array<u8, 0x12C4> padding1{};
};
static_assert(offsetof(TimeZoneRule, ats) == 0x0010);
static_assert(offsetof(TimeZoneRule, types) == 0x1F50);
static_assert(offsetof(TimeZoneRule, ttis) == 0x2338);
static_assert(offsetof(TimeZoneRule, chars) == 0x2B38);
static_assert(offsetof(TimeZoneRule, defaulttype) == 0x2D38);
static_assert(sizeof(TimeZoneRule) == 0x4000);

struct HomeMenuSchemeStruct {
    // Console housing colors, bytes in R, G, B, A order
    u32 main_color = 0xFF323232u;
    u32 back_color = 0xFF323232u;
    u32 sub_color = 0xFFFFFFFFu;
    u32 bezel_color = 0xFFFFFFFFu;
    u32 extra_color = 0xFF000000u;
};
static_assert(sizeof(HomeMenuSchemeStruct) == 0x14);

struct InitialLaunchSettingsStruct {
    // Bit 0: InitialLaunchCompletionFlag, Bit 8: InitialLaunchUserAdditionFlag, Bit 16: InitialLaunchTimestampFlag
    u32 flags = 0x00010101u;
    u32 pad = 0;
    SteadyClockTimePoint timestamp{};
};
static_assert(sizeof(InitialLaunchSettingsStruct) == 0x20);

struct EulaVersionStruct {
    u32 version = 0x7FFF0000u;  // Major version 0x7FFF satisfies all FW EULA checks
    i32 region_code = 1;        // 0=JPN, 1=USA, 2=EUR, 3=AUS, 4=HTK
    i32 clock_type = 0;         // NetworkSystemClock
    u32 pad = 0;
    i64 network_clock_time = 0;
    SteadyClockTimePoint steady_clock_time{};
};
static_assert(sizeof(EulaVersionStruct) == 0x30);

constexpr u64 kTimeZoneBinaryDataId = 0x010000000000080EULL;

struct BuiltinTzEntry {
    const char* name;
    i32 std_offset_sec;
};

constexpr std::array<BuiltinTzEntry, 33> kBuiltinTimeZones = {{
    {"UTC", 0},
    {"Etc/GMT", 0},
    {"Pacific/Honolulu", -10 * 3600},
    {"America/Anchorage", -9 * 3600},
    {"America/Los_Angeles", -8 * 3600},
    {"America/Denver", -7 * 3600},
    {"America/Chicago", -6 * 3600},
    {"America/Mexico_City", -6 * 3600},
    {"America/New_York", -5 * 3600},
    {"America/Toronto", -5 * 3600},
    {"America/Sao_Paulo", -3 * 3600},
    {"America/Argentina/Buenos_Aires", -3 * 3600},
    {"Atlantic/Azores", -1 * 3600},
    {"Europe/London", 0},
    {"Europe/Lisbon", 0},
    {"Europe/Paris", 1 * 3600},
    {"Europe/Berlin", 1 * 3600},
    {"Europe/Madrid", 1 * 3600},
    {"Europe/Rome", 1 * 3600},
    {"Europe/Amsterdam", 1 * 3600},
    {"Europe/Warsaw", 1 * 3600},
    {"Africa/Cairo", 2 * 3600},
    {"Europe/Athens", 2 * 3600},
    {"Europe/Moscow", 3 * 3600},
    {"Asia/Dubai", 4 * 3600},
    {"Asia/Kolkata", 5 * 3600 + 1800},
    {"Asia/Bangkok", 7 * 3600},
    {"Asia/Shanghai", 8 * 3600},
    {"Asia/Singapore", 8 * 3600},
    {"Asia/Hong_Kong", 8 * 3600},
    {"Asia/Taipei", 8 * 3600},
    {"Asia/Seoul", 9 * 3600},
    {"Asia/Tokyo", 9 * 3600},
}};

std::optional<i32> LookupBuiltinTzOffset(std::string_view name) {
    if (name == "UTC" || name == "Etc/UTC" || name == "GMT" || name == "Etc/GMT" || name == "Etc/GMT0") {
        return 0;
    }
    if (name.rfind("Etc/GMT", 0) == 0 && name.size() > 7) {
        char sign = name[7];
        if (sign == '+' || sign == '-') {
            std::string num_s(name.substr(8));
            char* endp = nullptr;
            long hours = std::strtol(num_s.c_str(), &endp, 10);
            if (endp && *endp == '\0' && hours >= 0 && hours <= 14) {
                // POSIX Etc/GMT+N is West of Greenwich (-N hours)
                return static_cast<i32>((sign == '+' ? -hours : hours) * 3600L);
            }
        }
    }
    for (const auto& e : kBuiltinTimeZones) {
        if (name == e.name) return e.std_offset_sec;
    }
    if (name == "Australia/Brisbane") return 10 * 3600;
    if (name == "Australia/Sydney") return 10 * 3600;
    if (name == "Pacific/Auckland") return 12 * 3600;
    return std::nullopt;
}

std::string FormatUtcOffsetAbbr(i32 offset_sec) {
    if (offset_sec == 0) return "UTC";
    char sign = offset_sec >= 0 ? '+' : '-';
    i64 abs_sec = offset_sec >= 0 ? static_cast<i64>(offset_sec) : -static_cast<i64>(offset_sec);
    i32 hours = static_cast<i32>(abs_sec / 3600);
    i32 mins = static_cast<i32>((abs_sec % 3600) / 60);
    char buf[16];
    if (mins == 0) {
        std::snprintf(buf, sizeof(buf), "%c%02d", sign, hours);
    } else {
        std::snprintf(buf, sizeof(buf), "%c%02d%02d", sign, hours, mins);
    }
    return buf;
}

void SynthesizeTimeZoneRule(i32 utc_offset_sec, std::string_view abbr_override, TimeZoneRule& out) {
    out = {};
    out.timecnt = 0;
    out.typecnt = 1;
    out.goback = 0;
    out.goahead = 0;
    out.defaulttype = 0;
    out.ttis[0].tt_utoff = utc_offset_sec;
    out.ttis[0].tt_isdst = 0;
    out.ttis[0].tt_desigidx = 0;
    out.ttis[0].tt_ttisstd = 0;
    out.ttis[0].tt_ttisut = 0;

    std::string abbr = abbr_override.empty() ? FormatUtcOffsetAbbr(utc_offset_sec)
                                             : std::string(abbr_override);
    if (abbr.size() > 7) abbr.resize(7);
    std::memcpy(out.chars.data(), abbr.data(), abbr.size());
    out.chars[abbr.size()] = '\0';
    out.charcnt = static_cast<i32>(abbr.size() + 1);
}

i32 ReadBeI32(const u8* p) {
    u32 v = (static_cast<u32>(p[0]) << 24) |
            (static_cast<u32>(p[1]) << 16) |
            (static_cast<u32>(p[2]) << 8) |
            static_cast<u32>(p[3]);
    return static_cast<i32>(v);
}

i64 ReadBeI64(const u8* p) {
    u64 v = (static_cast<u64>(p[0]) << 56) |
            (static_cast<u64>(p[1]) << 48) |
            (static_cast<u64>(p[2]) << 40) |
            (static_cast<u64>(p[3]) << 32) |
            (static_cast<u64>(p[4]) << 24) |
            (static_cast<u64>(p[5]) << 16) |
            (static_cast<u64>(p[6]) << 8) |
            static_cast<u64>(p[7]);
    return static_cast<i64>(v);
}

bool ParseTzifBinary(std::span<const u8> binary, TimeZoneRule& out) {
    if (binary.size() < 0x2C || std::memcmp(binary.data(), "TZif", 4) != 0) {
        return false;
    }

    auto read_header = [&](std::size_t off, i32& utcnt, i32& stdcnt, i32& leapcnt,
                           i32& timecnt, i32& typecnt, i32& charcnt) -> bool {
        if (off + 0x2C > binary.size() || std::memcmp(binary.data() + off, "TZif", 4) != 0) {
            return false;
        }
        utcnt = ReadBeI32(binary.data() + off + 0x14);
        stdcnt = ReadBeI32(binary.data() + off + 0x18);
        leapcnt = ReadBeI32(binary.data() + off + 0x1C);
        timecnt = ReadBeI32(binary.data() + off + 0x20);
        typecnt = ReadBeI32(binary.data() + off + 0x24);
        charcnt = ReadBeI32(binary.data() + off + 0x28);
        return utcnt >= 0 && stdcnt >= 0 && leapcnt >= 0 &&
               timecnt >= 0 && typecnt > 0 && charcnt >= 0;
    };

    i32 utcnt = 0, stdcnt = 0, leapcnt = 0, timecnt = 0, typecnt = 0, charcnt = 0;
    if (!read_header(0, utcnt, stdcnt, leapcnt, timecnt, typecnt, charcnt)) {
        return false;
    }

    auto body_size = [](i32 ut, i32 st, i32 lp, i32 tm, i32 ty, i32 ch, std::size_t stored) -> u64 {
        return static_cast<u64>(tm) * stored +
               static_cast<u64>(tm) +
               static_cast<u64>(ty) * 6ULL +
               static_cast<u64>(ch) +
               static_cast<u64>(lp) * (stored + 4ULL) +
               static_cast<u64>(st) +
               static_cast<u64>(ut);
    };

    std::size_t hdr_off = 0;
    std::size_t stored = 8;

    const u64 v1_body = body_size(utcnt, stdcnt, leapcnt, timecnt, typecnt, charcnt, 4);
    const u64 v2_body = body_size(utcnt, stdcnt, leapcnt, timecnt, typecnt, charcnt, 8);

    // Check standard POSIX TZif v2/v3 (32-bit block followed by second TZif header with 64-bit block)
    if (0x2CULL + v1_body + 0x2CULL <= binary.size() &&
        std::memcmp(binary.data() + 0x2C + v1_body, "TZif", 4) == 0) {
        hdr_off = static_cast<std::size_t>(0x2CULL + v1_body);
        if (!read_header(hdr_off, utcnt, stdcnt, leapcnt, timecnt, typecnt, charcnt)) {
            return false;
        }
        stored = 8;
    } else if (0x2CULL + v2_body <= binary.size() &&
               (0x2CULL + v2_body == binary.size() || binary[static_cast<std::size_t>(0x2CULL + v2_body)] == '\n')) {
        // Nintendo Switch stripped 64-bit TZif (no v1 prefix)
        hdr_off = 0;
        stored = 8;
    } else if (0x2CULL + v1_body <= binary.size()) {
        // Legacy 32-bit TZif v1
        hdr_off = 0;
        stored = 4;
    } else {
        return false;
    }

    if (timecnt > static_cast<i32>(kTzMaxTimes) ||
        typecnt > static_cast<i32>(kTzMaxTypes) ||
        charcnt > static_cast<i32>(kTzMaxChars)) {
        return false;
    }
    if (!((stdcnt == 0 || stdcnt == typecnt) && (utcnt == 0 || utcnt == typecnt))) {
        return false;
    }
    const u64 need = body_size(utcnt, stdcnt, leapcnt, timecnt, typecnt, charcnt, stored);
    if (hdr_off + 0x2CULL + need > binary.size()) {
        return false;
    }

    out = {};
    out.timecnt = timecnt;
    out.typecnt = typecnt;
    out.charcnt = charcnt;

    const u8* p = binary.data() + hdr_off + 0x2C;
    for (i32 i = 0; i < timecnt; ++i) {
        out.ats[static_cast<std::size_t>(i)] = (stored == 8) ? ReadBeI64(p) : static_cast<i64>(ReadBeI32(p));
        p += stored;
    }
    for (i32 i = 0; i < timecnt; ++i) {
        u8 typ = *p++;
        if (typ >= static_cast<u8>(typecnt)) return false;
        out.types[static_cast<std::size_t>(i)] = typ;
    }
    for (i32 i = 0; i < typecnt; ++i) {
        auto& ti = out.ttis[static_cast<std::size_t>(i)];
        ti.tt_utoff = ReadBeI32(p);
        p += 4;
        u8 isdst = *p++;
        u8 desig = *p++;
        if (isdst > 1 || (charcnt > 0 && desig >= static_cast<u8>(charcnt))) return false;
        ti.tt_isdst = isdst;
        ti.tt_desigidx = static_cast<i32>(desig);
    }
    if (charcnt > 0) {
        std::memcpy(out.chars.data(), p, static_cast<std::size_t>(charcnt));
        p += charcnt;
    }
    out.chars[static_cast<std::size_t>(charcnt)] = '\0';

    // Skip leap seconds
    p += static_cast<std::size_t>(leapcnt) * (stored + 4);

    for (i32 i = 0; i < typecnt; ++i) {
        out.ttis[static_cast<std::size_t>(i)].tt_ttisstd = (stdcnt > 0) ? (*p++ ? 1u : 0u) : 0u;
    }
    for (i32 i = 0; i < typecnt; ++i) {
        out.ttis[static_cast<std::size_t>(i)].tt_ttisut = (utcnt > 0) ? (*p++ ? 1u : 0u) : 0u;
    }

    // Determine defaulttype (matches Olson/Eden heuristic)
    out.defaulttype = 0;
    if (timecnt > 0) {
        bool type0_used = false;
        for (i32 i = 0; i < timecnt; ++i) {
            if (out.types[static_cast<std::size_t>(i)] == 0) {
                type0_used = true;
                break;
            }
        }
        if (type0_used) {
            for (i32 i = 0; i < typecnt; ++i) {
                if (!out.ttis[static_cast<std::size_t>(i)].tt_isdst) {
                    out.defaulttype = i;
                    break;
                }
            }
        }
    }
    return true;
}

bool ValidateTimeZoneRule(const TimeZoneRule& rule) {
    if (rule.typecnt <= 0 || rule.typecnt > static_cast<i32>(kTzMaxTypes)) return false;
    if (rule.timecnt < 0 || rule.timecnt > static_cast<i32>(kTzMaxTimes)) return false;
    if (rule.charcnt < 0 || rule.charcnt > static_cast<i32>(kTzCharsSize)) return false;
    if (rule.defaulttype < 0 || rule.defaulttype >= rule.typecnt) return false;
    for (i32 i = 0; i < rule.timecnt; ++i) {
        if (rule.types[static_cast<std::size_t>(i)] >= static_cast<u8>(rule.typecnt)) return false;
    }
    for (i32 i = 0; i < rule.typecnt; ++i) {
        if (rule.ttis[static_cast<std::size_t>(i)].tt_desigidx < 0 ||
            static_cast<std::size_t>(rule.ttis[static_cast<std::size_t>(i)].tt_desigidx) >= rule.chars.size()) {
            return false;
        }
    }
    return true;
}

i32 FindTimeZoneTypeIndex(const TimeZoneRule& rule, i64 posix_utc) {
    if (rule.timecnt <= 0 || posix_utc < rule.ats[0]) {
        return rule.defaulttype;
    }
    i32 lo = 1;
    i32 hi = rule.timecnt;
    while (lo < hi) {
        i32 mid = (lo + hi) >> 1;
        if (posix_utc < rule.ats[static_cast<std::size_t>(mid)]) {
            hi = mid;
        } else {
            lo = mid + 1;
        }
    }
    return static_cast<i32>(rule.types[static_cast<std::size_t>(lo - 1)]);
}

// Pure 64-bit proleptic Gregorian civil calendar (Howard Hinnant algorithm)
void PosixLocalToCalendar(i64 posix_local, CalendarTime& out_ct, i32& out_wday, i32& out_yday) {
    i64 days = posix_local / 86400LL;
    i64 rem = posix_local % 86400LL;
    if (rem < 0) {
        rem += 86400LL;
        --days;
    }
    out_ct.hour = static_cast<i8>(rem / 3600LL);
    out_ct.minute = static_cast<i8>((rem % 3600LL) / 60LL);
    out_ct.second = static_cast<i8>(rem % 60LL);
    out_ct.pad = 0;

    i32 wday = static_cast<i32>((days + 4LL) % 7LL);
    if (wday < 0) wday += 7;
    out_wday = wday;

    const i64 z = days + 719468LL;
    const i64 era = (z >= 0 ? z : z - 146096LL) / 146097LL;
    const u64 doe = static_cast<u64>(z - era * 146097LL);
    const u64 yoe = (doe - doe / 1460ULL + doe / 36524ULL - doe / 146096ULL) / 365ULL;
    i64 y = static_cast<i64>(yoe) + era * 400LL;
    const u64 doy = doe - (365ULL * yoe + yoe / 4ULL - yoe / 100ULL);
    const u64 mp = (5ULL * doy + 2ULL) / 153ULL;
    const u64 d = doy - (153ULL * mp + 2ULL) / 5ULL + 1ULL;
    const u64 m = (mp < 10ULL) ? (mp + 3ULL) : (mp - 9ULL);
    y += (m <= 2ULL) ? 1LL : 0LL;

    out_ct.year = static_cast<i16>(y);
    out_ct.month = static_cast<i8>(m);
    out_ct.day = static_cast<i8>(d);

    const bool is_leap = (y % 4 == 0) && ((y % 100 != 0) || (y % 400 == 0));
    static constexpr i32 kMonthStart[12] = {0, 31, 59, 90, 120, 151, 181, 212, 243, 273, 304, 334};
    out_yday = kMonthStart[m - 1] + static_cast<i32>(d - 1) + ((m > 2ULL && is_leap) ? 1 : 0);
}

i64 CalendarToPosixLocal(const CalendarTime& ct) {
    const i64 y = static_cast<i64>(ct.year);
    const i64 m = std::clamp<i64>(ct.month, 1, 12);
    const i64 d = std::clamp<i64>(ct.day, 1, 31);
    const i64 yy = y - (m <= 2 ? 1 : 0);
    const i64 era = (yy >= 0 ? yy : yy - 399) / 400;
    const u64 yoe = static_cast<u64>(yy - era * 400);
    const u64 doy = (153ULL * static_cast<u64>(m > 2 ? m - 3 : m + 9) + 2ULL) / 5ULL +
                    static_cast<u64>(d) - 1ULL;
    const u64 doe = yoe * 365ULL + yoe / 4ULL - yoe / 100ULL + doy;
    const i64 days = era * 146097LL + static_cast<i64>(doe) - 719468LL;
    return days * 86400LL +
           static_cast<i64>(ct.hour) * 3600LL +
           static_cast<i64>(ct.minute) * 60LL +
           static_cast<i64>(ct.second);
}

void EvaluateRuleToCalendar(i64 posix_utc, const TimeZoneRule& rule,
                            CalendarTime& out_ct, CalendarAdditionalInfo& out_add) {
    const i32 type_idx = FindTimeZoneTypeIndex(rule, posix_utc);
    const auto& ti = rule.ttis[static_cast<std::size_t>(type_idx)];

    i32 wday = 0;
    i32 yday = 0;
    PosixLocalToCalendar(posix_utc + static_cast<i64>(ti.tt_utoff), out_ct, wday, yday);

    out_add = {};
    out_add.day_of_week = wday;
    out_add.day_of_year = yday;
    out_add.is_dst = ti.tt_isdst ? 1 : 0;
    out_add.utc_offset_sec = ti.tt_utoff;

    const char* abbr_src = &rule.chars[static_cast<std::size_t>(ti.tt_desigidx)];
    std::size_t max_len = std::min<std::size_t>(
        sizeof(out_add.tz_name) - 1,
        rule.chars.size() - static_cast<std::size_t>(ti.tt_desigidx));
    std::size_t n = 0;
    while (n < max_len && abbr_src[n] != '\0') ++n;
    std::memcpy(out_add.tz_name, abbr_src, n);
    out_add.tz_name[n] = '\0';
}

void EvaluateRuleToPosix(const CalendarTime& ct, const TimeZoneRule& rule,
                         i64 out_times[2], u32& out_count) {
    out_count = 0;
    const i64 local_secs = CalendarToPosixLocal(ct);

    if (rule.timecnt <= 0) {
        const i32 utoff = rule.ttis[static_cast<std::size_t>(rule.defaulttype)].tt_utoff;
        out_times[0] = local_secs - static_cast<i64>(utoff);
        out_count = 1;
        return;
    }

    // Collect distinct offsets and check which candidate UTC timestamps map back to ct
    std::vector<i64> matches;
    for (i32 t = 0; t < rule.typecnt; ++t) {
        const i64 cand = local_secs - static_cast<i64>(rule.ttis[static_cast<std::size_t>(t)].tt_utoff);
        if (std::find(matches.begin(), matches.end(), cand) != matches.end()) continue;
        CalendarTime check_ct{};
        CalendarAdditionalInfo check_add{};
        EvaluateRuleToCalendar(cand, rule, check_ct, check_add);
        if (check_ct.year == ct.year && check_ct.month == ct.month && check_ct.day == ct.day &&
            check_ct.hour == ct.hour && check_ct.minute == ct.minute && check_ct.second == ct.second) {
            matches.push_back(cand);
        }
    }
    if (matches.empty()) {
        // Fallback: use transition offset closest to local_secs
        const i32 type_idx = FindTimeZoneTypeIndex(rule, local_secs);
        out_times[0] = local_secs - static_cast<i64>(rule.ttis[static_cast<std::size_t>(type_idx)].tt_utoff);
        out_count = 1;
        return;
    }
    std::sort(matches.begin(), matches.end());
    out_count = static_cast<u32>(std::min<std::size_t>(matches.size(), 2));
    for (u32 i = 0; i < out_count; ++i) {
        out_times[i] = matches[i];
    }
}

bool TryLoadFirmwareTzifRule(HorizonServices& services, std::string_view location_name, TimeZoneRule& out) {
    auto tz_storage = services.OpenSystemDataRomFs(kTimeZoneBinaryDataId);
    if (!tz_storage) return false;
    fs::RomFs romfs;
    if (!romfs.Open(tz_storage)) return false;
    std::string path = "/zoneinfo/";
    path.append(location_name);
    auto f = romfs.OpenFile(path);
    if (!f || f->GetSize() == 0 || f->GetSize() > 0x10000) return false;
    std::vector<u8> bytes = f->ReadAll();
    return ParseTzifBinary(bytes, out);
}

void ResolveTimeZoneRule(HorizonServices& services, std::string_view requested_name, TimeZoneRule& out) {
    const auto state = services.SnapshotSystemSettings();
    const std::string_view name = requested_name.empty() ? std::string_view(state.timezone_name) : requested_name;

    // If caller asks for active timezone and user explicitly configured a non-zero UTC offset on "UTC",
    // honor the explicit offset rather than a static 0-offset firmware UTC file.
    const bool explicit_utc_override =
        (name == state.timezone_name && name == "UTC" && state.utc_offset_seconds != 0);

    if (!explicit_utc_override && TryLoadFirmwareTzifRule(services, name, out)) {
        return;
    }

    i32 offset_sec = 0;
    if (name == state.timezone_name) {
        offset_sec = state.utc_offset_seconds;
    } else if (auto builtin = LookupBuiltinTzOffset(name)) {
        offset_sec = *builtin;
    } else {
        offset_sec = state.utc_offset_seconds;
    }

    SynthesizeTimeZoneRule(offset_sec, {}, out);
}

std::vector<std::string> LoadAvailableTimeZoneNames(HorizonServices& services) {
    std::vector<std::string> names;
    if (auto tz_storage = services.OpenSystemDataRomFs(kTimeZoneBinaryDataId)) {
        fs::RomFs romfs;
        if (romfs.Open(tz_storage)) {
            if (auto f = romfs.OpenFile("/binaryList.txt")) {
                auto bytes = f->ReadAll();
                std::string cur;
                for (u8 b : bytes) {
                    char c = static_cast<char>(b);
                    if (c == '\r') continue;
                    if (c == '\n') {
                        if (!cur.empty()) {
                            names.push_back(std::move(cur));
                            cur.clear();
                        }
                    } else if (c == '\0') {
                        break;
                    } else {
                        cur.push_back(c);
                    }
                }
                if (!cur.empty()) names.push_back(std::move(cur));
            }
        }
    }
    if (names.empty()) {
        names.reserve(kBuiltinTimeZones.size() + 4);
        for (const auto& e : kBuiltinTimeZones) {
            names.emplace_back(e.name);
        }
        names.emplace_back("Australia/Brisbane");
        names.emplace_back("Australia/Sydney");
        names.emplace_back("Pacific/Auckland");
    }
    const std::string active = services.TimeZoneName();
    if (!active.empty() && std::find(names.begin(), names.end(), active) == names.end()) {
        names.push_back(active);
    }
    return names;
}

std::string LoadTimeZoneVersion(HorizonServices& services) {
    if (auto tz_storage = services.OpenSystemDataRomFs(kTimeZoneBinaryDataId)) {
        fs::RomFs romfs;
        if (romfs.Open(tz_storage)) {
            if (auto f = romfs.OpenFile("/version.txt")) {
                auto bytes = f->ReadAll();
                std::string ver;
                for (u8 b : bytes) {
                    char c = static_cast<char>(b);
                    if (c == '\r' || c == '\n' || c == '\0') break;
                    ver.push_back(c);
                }
                if (!ver.empty()) return ver;
            }
        }
    }
    return "2024a";
}

void ApplyDeviceTimeZoneChange(HorizonServices& services, std::string new_tz, bool mark_dirty) {
    if (new_tz.size() > 0x23) new_tz.resize(0x23);
    if (new_tz.empty()) return;

    // Resolve updated UTC offset for this timezone if firmware TZIF or built-in table recognizes it
    std::optional<i32> resolved_offset;
    TimeZoneRule fw_rule{};
    if (TryLoadFirmwareTzifRule(services, new_tz, fw_rule)) {
        const i32 type_idx = FindTimeZoneTypeIndex(fw_rule, services.CurrentPosixSeconds());
        resolved_offset = fw_rule.ttis[static_cast<std::size_t>(type_idx)].tt_utoff;
    } else if (auto builtin = LookupBuiltinTzOffset(new_tz)) {
        resolved_offset = *builtin;
    }

    const i64 steady_now = services.CurrentSteadySeconds();
    services.MutateSystemSettings([&](SystemSettingsState& s) {
        s.timezone_name = new_tz;
        s.device_timezone_updated_time = steady_now;
        if (resolved_offset.has_value()) {
            s.utc_offset_seconds = *resolved_offset;
        }
    }, mark_dirty, /*sync_time_shmem=*/false);
}

std::string ReadLocationNameArg(const IpcContext& ctx) {
    if (!ctx.req.raw_data.empty()) {
        const std::size_t cap = std::min<std::size_t>(ctx.req.raw_data.size(), 0x24);
        std::size_t len = 0;
        while (len < cap && ctx.req.raw_data[len] != 0) ++len;
        if (len > 0) {
            return std::string(reinterpret_cast<const char*>(ctx.req.raw_data.data()), len);
        }
    }
    return ctx.ReadInPath(0);
}

std::string ReadCStringFromBytes(const std::vector<u8>& buf, std::size_t max_len) {
    const std::size_t cap = std::min(buf.size(), max_len);
    std::size_t len = 0;
    while (len < cap && buf[len] != 0) ++len;
    return std::string(reinterpret_cast<const char*>(buf.data()), len);
}

std::optional<std::vector<u8>> LookupSettingsItem(std::string_view category, std::string_view name) {
    auto to_bytes = [](const auto& v) {
        std::vector<u8> out(sizeof(v));
        std::memcpy(out.data(), &v, sizeof(v));
        return out;
    };
    if (category == "hbloader") {
        if (name == "applet_heap_size") return to_bytes(u64{0});
        if (name == "applet_heap_reservation_size") return to_bytes(u64{0x8600000});
    } else if (category == "time") {
        if (name == "notify_time_to_fs_interval_seconds") return to_bytes(i32{600});
        if (name == "standard_network_clock_sufficient_accuracy_minutes") return to_bytes(i32{43200});
        if (name == "standard_steady_clock_rtc_update_interval_minutes") return to_bytes(i32{5});
        if (name == "standard_steady_clock_test_offset_minutes") return to_bytes(i32{0});
        if (name == "standard_user_clock_initial_year") return to_bytes(i32{2023});
    } else if (category == "hid") {
        if (name == "has_rail_interface") return to_bytes(u8{1});
        if (name == "has_sio_mcu") return to_bytes(u8{1});
    } else if (category == "hid_debug") {
        if (name == "enables_debugpad" || name == "manages_devices" ||
            name == "manages_touch_ic_i2c" || name == "enables_rail" || name == "force_handheld") {
            return to_bytes(u8{1});
        }
        if (name == "emulate_future_device" || name == "emulate_mcu_hardware_error" ||
            name == "emulate_firmware_update_failure" || name == "ble_disabled" ||
            name == "dscale_disabled" || name == "touch_firmware_auto_update_disabled") {
            return to_bytes(u8{0});
        }
        if (name == "failure_firmware_update") return to_bytes(i32{0});
        if (name == "disabled_features_per_id") return std::vector<u8>(0xA8, 0);
    } else if (category == "mii") {
        if (name == "is_db_test_mode_enabled") return to_bytes(u8{0});
    } else if (category == "settings_debug") {
        if (name == "is_debug_mode_enabled") return to_bytes(u8{0});
    } else if (category == "err") {
        if (name == "applet_auto_close") return to_bytes(u8{0});
    }
    return std::nullopt;
}

SystemClockContext BuildLiveClockContext(const HorizonServices& services) {
    const auto s = services.SnapshotSystemSettings();
    const i64 steady_s = services.CurrentSteadySeconds();
    const i64 posix_s = services.CurrentPosixSeconds();
    SystemClockContext c{};
    c.offset = posix_s - steady_s;
    c.steady_time_point.time_point = steady_s;
    c.steady_time_point.clock_source_id = s.clock_source_id;
    return c;
}

class SetSysService final : public IService {
public:
    explicit SetSysService(HorizonServices& services) : services_(services) {}
    const char* Name() const override { return "set:sys"; }

    Result HandleCommand(IpcContext& ctx) override {
        switch (ctx.req.command_id) {
            case 0: {  // SetLanguageCode(u64 lang)
                u64 lang = ctx.req.ReadArgOr<u64>(0, services_.LanguageCode());
                if (lang != 0) services_.SetLanguageCode(lang, /*mark_dirty=*/true);
                return svc_result::kSuccess;
            }
            case 1: {  // SetNetworkSettings(InBuf)
                auto data = ctx.ReadInAutoBuffer(0);
                services_.MutateSystemSettings([&](SystemSettingsState& s) {
                    s.network_settings = std::move(data);
                }, /*mark_dirty=*/true);
                return svc_result::kSuccess;
            }
            case 2: {  // GetNetworkSettings -> Out<i32 count>, OutBuf
                const auto s = services_.SnapshotSystemSettings();
                const u64 cap = ctx.OutAutoBufferSize(0);
                const std::size_t entry_sz = 0x400;
                const std::size_t avail = s.network_settings.size() / entry_sz;
                const std::size_t max_n = static_cast<std::size_t>(cap / entry_sz);
                const std::size_t count = std::min(avail, max_n);
                if (count > 0) {
                    ctx.WriteOutAutoBuffer(s.network_settings.data(), count * entry_sz, 0);
                }
                ctx.resp.Push<i32>(static_cast<i32>(count));
                return svc_result::kSuccess;
            }
            case 3:    // GetFirmwareVersion (0x100 bytes; clears revision_minor byte [5])
            case 4: {  // GetFirmwareVersion2 (exact 0x100 bytes)
                auto fv = services_.SystemVersionRaw();
                if (ctx.req.command_id == 3) {
                    fv[5] = 0;
                }
                // Atmosphere setsys_mitm-style custom display_version for qlaunch & maintenanceMenu
                const u64 pid = ctx.kernel.Process().ProgramId();
                if (pid == 0x0100000000001000ULL || pid == 0x0100000000001015ULL) {
                    char base_ver[0x19]{};
                    std::memcpy(base_ver, fv.data() + 0x68, 0x18);
                    base_ver[0x18] = '\0';
                    std::string ver(base_ver);
                    if (ver.find("|WasmNX") == std::string::npos) {
                        std::string formatted = ver + "|WasmNX";
                        const std::string app_version = services_.SnapshotSystemSettings().app_version;
                        if (!app_version.empty()) {
                            formatted += " " + app_version;
                        }
                        if (formatted.size() > 0x17) {
                            formatted.resize(0x17);
                        }
                        std::memset(fv.data() + 0x68, 0, 0x18);
                        std::memcpy(fv.data() + 0x68, formatted.data(), formatted.size());
                    }
                }
                if (ctx.OutPointerSize(0) > 0) {
                    ctx.WriteOutPointer(fv.data(), fv.size(), 0);
                } else {
                    ctx.WriteOutAutoBuffer(fv.data(), fv.size(), 0);
                }
                return svc_result::kSuccess;
            }
            case 7: {  // GetLockScreenFlag -> bool
                ctx.resp.Push<u8>(services_.SnapshotSystemSettings().lock_screen_flag ? 1u : 0u);
                return svc_result::kSuccess;
            }
            case 8: {  // SetLockScreenFlag(bool)
                const bool v = ctx.req.ReadArgOr<u8>(0, 0) != 0;
                services_.MutateSystemSettings([v](SystemSettingsState& s) {
                    s.lock_screen_flag = v;
                }, /*mark_dirty=*/true);
                return svc_result::kSuccess;
            }
            case 9: {  // GetBacklightSettings -> 0x2C bytes
                const auto bl = services_.SnapshotSystemSettings().backlight_settings;
                ctx.resp.raw_data.insert(ctx.resp.raw_data.end(), bl.begin(), bl.end());
                return svc_result::kSuccess;
            }
            case 10: {  // SetBacklightSettings(0x2C bytes)
                if (ctx.req.raw_data.size() >= 0x2C) {
                    services_.MutateSystemSettings([&](SystemSettingsState& s) {
                        std::memcpy(s.backlight_settings.data(), ctx.req.raw_data.data(), 0x2C);
                    }, /*mark_dirty=*/true);
                }
                return svc_result::kSuccess;
            }
            case 13: {  // GetExternalSteadyClockSourceId -> ClockSourceId (16 bytes)
                const auto id = services_.SnapshotSystemSettings().clock_source_id;
                ctx.resp.raw_data.insert(ctx.resp.raw_data.end(), id.begin(), id.end());
                return svc_result::kSuccess;
            }
            case 14: {  // SetExternalSteadyClockSourceId(16 bytes)
                if (ctx.req.raw_data.size() >= 16) {
                    services_.MutateSystemSettings([&](SystemSettingsState& s) {
                        std::memcpy(s.clock_source_id.data(), ctx.req.raw_data.data(), 16);
                    }, /*mark_dirty=*/true, /*sync_time_shmem=*/true);
                }
                return svc_result::kSuccess;
            }
            case 15:    // GetUserSystemClockContext
            case 58: {  // GetNetworkSystemClockContext
                ctx.resp.Push(BuildLiveClockContext(services_));
                return svc_result::kSuccess;
            }
            case 16:    // SetUserSystemClockContext
            case 59: {  // SetNetworkSystemClockContext
                SystemClockContext in_ctx{};
                if (ctx.req.ReadArg(0, in_ctx)) {
                    const i64 steady_s = services_.CurrentSteadySeconds();
                    const i64 target_posix = in_ctx.offset + steady_s;
                    const i64 host_now = static_cast<i64>(std::time(nullptr));
                    services_.SetRtcOffsetSeconds(target_posix - host_now, /*mark_dirty=*/true);
                }
                return svc_result::kSuccess;
            }
            case 17: {  // GetAccountSettings -> AccountSettings (4 bytes)
                ctx.resp.Push<u32>(services_.SnapshotSystemSettings().account_settings_flags);
                return svc_result::kSuccess;
            }
            case 18: {  // SetAccountSettings(u32)
                const u32 flags = ctx.req.ReadArgOr<u32>(0, 0);
                services_.MutateSystemSettings([flags](SystemSettingsState& s) {
                    s.account_settings_flags = flags;
                }, /*mark_dirty=*/true);
                return svc_result::kSuccess;
            }
            case 19: {  // GetAudioVolume(u32 target) -> AudioVolume (8 bytes)
                const u32 target = ctx.req.ReadArgOr<u32>(0, 0);
                const auto s = services_.SnapshotSystemSettings();
                const auto& vol = (target == 1) ? s.audio_volume_headphone : s.audio_volume_speaker;
                ctx.resp.raw_data.insert(ctx.resp.raw_data.end(), vol.begin(), vol.end());
                return svc_result::kSuccess;
            }
            case 20: {  // SetAudioVolume(u32 target, AudioVolume 8B)
                const u32 target = ctx.req.ReadArgOr<u32>(0, 0);
                if (ctx.req.raw_data.size() >= 12) {
                    services_.MutateSystemSettings([&](SystemSettingsState& s) {
                        auto& vol = (target == 1) ? s.audio_volume_headphone : s.audio_volume_speaker;
                        std::memcpy(vol.data(), ctx.req.raw_data.data() + 4, 8);
                    }, /*mark_dirty=*/true);
                }
                return svc_result::kSuccess;
            }
            case 21: {  // GetEulaVersions -> (i32 count, OutBuf EulaVersion[0x30])
                const auto s = services_.SnapshotSystemSettings();
                const u64 out_cap = ctx.OutAutoBufferSize(0);
                const std::size_t max_entries = static_cast<std::size_t>(out_cap / sizeof(EulaVersionStruct));
                if (!s.eula_versions.empty()) {
                    const std::size_t count = std::min(max_entries, s.eula_versions.size());
                    if (count > 0) {
                        ctx.WriteOutAutoBuffer(s.eula_versions.data(), count * sizeof(EulaVersionStruct), 0);
                    }
                    ctx.resp.Push<i32>(static_cast<i32>(count));
                    return svc_result::kSuccess;
                }
                if ((s.initial_launch_flags & 1u) == 0u) {
                    ctx.resp.Push<i32>(0);
                    return svc_result::kSuccess;
                }
                const std::size_t count = std::min<std::size_t>(max_entries, 5);
                if (count > 0) {
                    std::vector<EulaVersionStruct> entries(count);
                    const i64 posix_now = services_.CurrentPosixSeconds();
                    const i64 steady_now = services_.CurrentSteadySeconds();
                    for (std::size_t i = 0; i < count; ++i) {
                        entries[i].version = 0x7FFF0000u;
                        entries[i].region_code = static_cast<i32>(i);
                        entries[i].clock_type = 0;
                        entries[i].network_clock_time = posix_now;
                        entries[i].steady_clock_time.time_point = steady_now;
                        entries[i].steady_clock_time.clock_source_id = s.clock_source_id;
                    }
                    ctx.WriteOutAutoBuffer(entries.data(), entries.size() * sizeof(EulaVersionStruct), 0);
                }
                ctx.resp.Push<i32>(static_cast<i32>(count));
                return svc_result::kSuccess;
            }
            case 22: {  // SetEulaVersions(InBuf EulaVersion[0x30][])
                const auto raw = ctx.ReadInAutoBuffer(0);
                const std::size_t count = std::min<std::size_t>(raw.size() / sizeof(EulaVersionStruct), 32);
                std::vector<std::array<u8, 0x30>> entries(count);
                for (std::size_t i = 0; i < count; ++i) {
                    std::memcpy(entries[i].data(), raw.data() + i * sizeof(EulaVersionStruct),
                                sizeof(EulaVersionStruct));
                }
                services_.MutateSystemSettings([&](SystemSettingsState& s) {
                    s.eula_versions = std::move(entries);
                }, /*mark_dirty=*/true);
                return svc_result::kSuccess;
            }
            case 23: {  // GetColorSetId -> u32 (0 = BasicWhite, 1 = BasicBlack)
                ctx.resp.Push<u32>(static_cast<u32>(services_.ColorSetId()));
                return svc_result::kSuccess;
            }
            case 24: {  // SetColorSetId(u32)
                const u32 id = ctx.req.ReadArgOr<u32>(0, 1u);
                services_.SetColorSetId(static_cast<i32>(id), /*mark_dirty=*/true);
                return svc_result::kSuccess;
            }
            case 25: {  // GetConsoleInformationUploadFlag -> bool
                ctx.resp.Push<u8>(services_.SnapshotSystemSettings().console_info_upload_flag ? 1u : 0u);
                return svc_result::kSuccess;
            }
            case 26: {  // SetConsoleInformationUploadFlag(bool)
                const bool v = ctx.req.ReadArgOr<u8>(0, 0) != 0;
                services_.MutateSystemSettings([v](SystemSettingsState& s) {
                    s.console_info_upload_flag = v;
                }, /*mark_dirty=*/true);
                return svc_result::kSuccess;
            }
            case 27: {  // GetAutomaticApplicationDownloadFlag -> bool
                ctx.resp.Push<u8>(services_.SnapshotSystemSettings().auto_app_download_flag ? 1u : 0u);
                return svc_result::kSuccess;
            }
            case 28: {  // SetAutomaticApplicationDownloadFlag(bool)
                const bool v = ctx.req.ReadArgOr<u8>(0, 0) != 0;
                services_.MutateSystemSettings([v](SystemSettingsState& s) {
                    s.auto_app_download_flag = v;
                }, /*mark_dirty=*/true);
                return svc_result::kSuccess;
            }
            case 29: {  // GetNotificationSettings -> NotificationSettings (0x18 bytes)
                const auto ns = services_.SnapshotSystemSettings().notification_settings;
                ctx.resp.Push(ns);
                return svc_result::kSuccess;
            }
            case 30: {  // SetNotificationSettings(0x18 bytes)
                NotificationSettingsState ns{};
                if (ctx.req.ReadArg(0, ns)) {
                    services_.MutateSystemSettings([ns](SystemSettingsState& s) {
                        s.notification_settings = ns;
                    }, /*mark_dirty=*/true);
                }
                return svc_result::kSuccess;
            }
            case 31: {  // GetAccountNotificationSettings -> i32 count, OutArray<0x18B>
                const auto s = services_.SnapshotSystemSettings();
                const u64 cap = ctx.OutAutoBufferSize(0);
                const std::size_t max_n = static_cast<std::size_t>(cap / 0x18);
                const std::size_t count = std::min(s.account_notification_settings.size(), max_n);
                if (count > 0) {
                    ctx.WriteOutAutoBuffer(s.account_notification_settings.data(), count * 0x18, 0);
                }
                ctx.resp.Push<i32>(static_cast<i32>(count));
                return svc_result::kSuccess;
            }
            case 32: {  // SetAccountNotificationSettings(InArray<0x18B>)
                const auto raw = ctx.ReadInAutoBuffer(0);
                const std::size_t count = std::min<std::size_t>(raw.size() / 0x18, 8);
                std::vector<std::array<u8, 0x18>> entries(count);
                for (std::size_t i = 0; i < count; ++i) {
                    std::memcpy(entries[i].data(), raw.data() + i * 0x18, 0x18);
                }
                services_.MutateSystemSettings([&](SystemSettingsState& s) {
                    s.account_notification_settings = std::move(entries);
                }, /*mark_dirty=*/true);
                return svc_result::kSuccess;
            }
            case 35: {  // GetVibrationMasterVolume -> f32
                ctx.resp.Push<f32>(services_.SnapshotSystemSettings().vibration_master_volume);
                return svc_result::kSuccess;
            }
            case 36: {  // SetVibrationMasterVolume(f32)
                const f32 vol = ctx.req.ReadArgOr<f32>(0, 1.0f);
                services_.MutateSystemSettings([vol](SystemSettingsState& s) {
                    s.vibration_master_volume = vol;
                }, /*mark_dirty=*/true);
                return svc_result::kSuccess;
            }
            case 37: {  // GetSettingsItemValueSize(InPtr category[0x48], InPtr name[0x48]) -> u64
                auto cat_buf = ctx.ReadInPointer(0);
                if (cat_buf.empty()) cat_buf = ctx.ReadInBuffer(0);
                auto name_buf = ctx.ReadInPointer(1);
                if (name_buf.empty()) name_buf = ctx.ReadInBuffer(1);
                const std::string cat = ReadCStringFromBytes(cat_buf, 0x48);
                const std::string name = ReadCStringFromBytes(name_buf, 0x48);
                if (auto val = LookupSettingsItem(cat, name)) {
                    ctx.resp.Push<u64>(static_cast<u64>(val->size()));
                } else {
                    ctx.resp.Push<u64>(0);
                }
                return svc_result::kSuccess;
            }
            case 38: {  // GetSettingsItemValue(Out<u64>, OutBuf, InPtr category, InPtr name)
                auto cat_buf = ctx.ReadInPointer(0);
                if (cat_buf.empty()) cat_buf = ctx.ReadInBuffer(0);
                auto name_buf = ctx.ReadInPointer(1);
                if (name_buf.empty()) name_buf = ctx.ReadInBuffer(1);
                const std::string cat = ReadCStringFromBytes(cat_buf, 0x48);
                const std::string name = ReadCStringFromBytes(name_buf, 0x48);
                if (auto val = LookupSettingsItem(cat, name)) {
                    const u64 cap = ctx.OutAutoBufferSize(0);
                    const std::size_t n = std::min<std::size_t>(val->size(), static_cast<std::size_t>(cap));
                    if (n > 0) ctx.WriteOutAutoBuffer(val->data(), n, 0);
                    ctx.resp.Push<u64>(static_cast<u64>(n));
                } else {
                    ctx.resp.Push<u64>(0);
                }
                return svc_result::kSuccess;
            }
            case 39: {  // GetTvSettings -> TvSettings (0x20 bytes)
                const auto tv = services_.SnapshotSystemSettings().tv_settings;
                ctx.resp.Push(tv);
                return svc_result::kSuccess;
            }
            case 40: {  // SetTvSettings(TvSettings 0x20 bytes)
                TvSettingsState tv{};
                if (ctx.req.ReadArg(0, tv)) {
                    services_.MutateSystemSettings([tv](SystemSettingsState& s) {
                        s.tv_settings = tv;
                    }, /*mark_dirty=*/true);
                }
                return svc_result::kSuccess;
            }
            case 41: {  // GetEdid -> 0x100B if OutBuf provided, else i32(0)
                if (ctx.OutAutoBufferSize(0) >= 0x100) {
                    std::array<u8, 0x100> edid{};
                    ctx.WriteOutAutoBuffer(edid.data(), edid.size(), 0);
                } else {
                    ctx.resp.Push<i32>(0);
                }
                return svc_result::kSuccess;
            }
            case 43: {  // GetAudioOutputMode(u32 target) -> u32
                const u32 target = ctx.req.ReadArgOr<u32>(0, 1u);
                const auto s = services_.SnapshotSystemSettings();
                const u32 mode = (target < s.audio_output_modes.size()) ? s.audio_output_modes[target] : 1u;
                ctx.resp.Push<u32>(mode);
                return svc_result::kSuccess;
            }
            case 44: {  // SetAudioOutputMode(u32 target, u32 mode)
                const u32 target = ctx.req.ReadArgOr<u32>(0, 1u);
                const u32 mode = ctx.req.ReadArgOr<u32>(4, 1u);
                services_.MutateSystemSettings([target, mode](SystemSettingsState& s) {
                    if (target < s.audio_output_modes.size()) {
                        s.audio_output_modes[target] = mode;
                    }
                }, /*mark_dirty=*/true);
                return svc_result::kSuccess;
            }
            case 45: {  // GetSpeakerAutoMuteFlag -> bool
                ctx.resp.Push<u8>(services_.SnapshotSystemSettings().speaker_auto_mute_flag ? 1u : 0u);
                return svc_result::kSuccess;
            }
            case 46: {  // SetSpeakerAutoMuteFlag(bool)
                const bool v = ctx.req.ReadArgOr<u8>(0, 1) != 0;
                services_.MutateSystemSettings([v](SystemSettingsState& s) {
                    s.speaker_auto_mute_flag = v;
                }, /*mark_dirty=*/true);
                return svc_result::kSuccess;
            }
            case 47: {  // GetQuestFlag -> u8
                ctx.resp.Push<u8>(services_.SnapshotSystemSettings().quest_flag);
                return svc_result::kSuccess;
            }
            case 48: {  // SetQuestFlag(u8)
                const u8 v = ctx.req.ReadArgOr<u8>(0, 0);
                services_.MutateSystemSettings([v](SystemSettingsState& s) {
                    s.quest_flag = v;
                }, /*mark_dirty=*/true);
                return svc_result::kSuccess;
            }
            case 49: {  // GetDataDeletionSettings -> 8 bytes
                ctx.resp.Push<u64>(0);
                return svc_result::kSuccess;
            }
            case 51: {  // GetInitialSystemAppletProgramId -> u64 (qlaunch)
                ctx.resp.Push<u64>(0x0100000000001000ULL);
                return svc_result::kSuccess;
            }
            case 52: {  // GetOverlayDispProgramId -> u64
                ctx.resp.Push<u64>(0x010000000000100CULL);
                return svc_result::kSuccess;
            }
            case 53: {  // GetDeviceTimeZoneLocationName -> char[0x24]
                std::array<char, 0x24> tz{};
                const std::string cur = services_.TimeZoneName();
                const std::size_t n = std::min<std::size_t>(cur.size(), tz.size() - 1);
                std::memcpy(tz.data(), cur.data(), n);
                ctx.resp.raw_data.insert(ctx.resp.raw_data.end(), tz.begin(), tz.end());
                return svc_result::kSuccess;
            }
            case 54: {  // SetDeviceTimeZoneLocationName(char[0x24])
                std::string tz = ReadLocationNameArg(ctx);
                if (!tz.empty()) {
                    ApplyDeviceTimeZoneChange(services_, std::move(tz), /*mark_dirty=*/true);
                }
                return svc_result::kSuccess;
            }
            case 57: {  // SetRegionCode(i32)
                const i32 region = ctx.req.ReadArgOr<i32>(0, 1);
                services_.SetRegionCode(region, /*mark_dirty=*/true);
                return svc_result::kSuccess;
            }
            case 60: {  // IsUserSystemClockAutomaticCorrectionEnabled -> bool
                ctx.resp.Push<u8>(services_.AutoTimeCorrection() ? 1u : 0u);
                return svc_result::kSuccess;
            }
            case 61: {  // SetUserSystemClockAutomaticCorrectionEnabled(bool)
                const bool enabled = ctx.req.ReadArgOr<u8>(0, 1) != 0;
                services_.SetAutoTimeCorrection(enabled, /*mark_dirty=*/true);
                return svc_result::kSuccess;
            }
            case 62: {  // GetDebugModeFlag -> bool
                ctx.resp.Push<u8>(0);
                return svc_result::kSuccess;
            }
            case 63: {  // GetPrimaryAlbumStorage -> u32
                ctx.resp.Push<u32>(services_.SnapshotSystemSettings().primary_album_storage);
                return svc_result::kSuccess;
            }
            case 64: {  // SetPrimaryAlbumStorage(u32)
                const u32 storage = ctx.req.ReadArgOr<u32>(0, 0);
                services_.MutateSystemSettings([storage](SystemSettingsState& s) {
                    s.primary_album_storage = storage;
                }, /*mark_dirty=*/true);
                return svc_result::kSuccess;
            }
            case 65: {  // GetUsb30EnableFlag -> bool
                ctx.resp.Push<u8>(services_.SnapshotSystemSettings().usb30_enabled ? 1u : 0u);
                return svc_result::kSuccess;
            }
            case 66: {  // SetUsb30EnableFlag(bool)
                const bool v = ctx.req.ReadArgOr<u8>(0, 1) != 0;
                services_.MutateSystemSettings([v](SystemSettingsState& s) {
                    s.usb30_enabled = v;
                }, /*mark_dirty=*/true);
                return svc_result::kSuccess;
            }
            case 67: {  // GetBatteryLot -> char[0x18]
                char lot[0x18] = "BHACHZZAD00000000000";
                ctx.resp.raw_data.insert(ctx.resp.raw_data.end(), lot, lot + sizeof(lot));
                return svc_result::kSuccess;
            }
            case 68: {  // GetSerialNumber -> char[0x18]
                char sn[0x18] = "XAW00000000000";
                ctx.resp.raw_data.insert(ctx.resp.raw_data.end(), sn, sn + sizeof(sn));
                return svc_result::kSuccess;
            }
            case 69: {  // GetNfcEnableFlag -> bool
                ctx.resp.Push<u8>(services_.SnapshotSystemSettings().nfc_enabled ? 1u : 0u);
                return svc_result::kSuccess;
            }
            case 70: {  // SetNfcEnableFlag(bool)
                const bool v = ctx.req.ReadArgOr<u8>(0, 1) != 0;
                services_.MutateSystemSettings([v](SystemSettingsState& s) {
                    s.nfc_enabled = v;
                }, /*mark_dirty=*/true);
                return svc_result::kSuccess;
            }
            case 71: {  // GetSleepSettings -> SleepSettings (0x0C bytes)
                const auto ss = services_.SnapshotSystemSettings().sleep_settings;
                ctx.resp.Push(ss);
                return svc_result::kSuccess;
            }
            case 72: {  // SetSleepSettings(SleepSettings 0x0C bytes)
                SleepSettingsState ss{};
                if (ctx.req.ReadArg(0, ss)) {
                    services_.MutateSystemSettings([ss](SystemSettingsState& s) {
                        s.sleep_settings = ss;
                    }, /*mark_dirty=*/true);
                }
                return svc_result::kSuccess;
            }
            case 73: {  // GetWirelessLanEnableFlag -> bool
                ctx.resp.Push<u8>(services_.SnapshotSystemSettings().wireless_lan_enabled ? 1u : 0u);
                return svc_result::kSuccess;
            }
            case 74: {  // SetWirelessLanEnableFlag(bool)
                const bool v = ctx.req.ReadArgOr<u8>(0, 1) != 0;
                services_.MutateSystemSettings([v](SystemSettingsState& s) {
                    s.wireless_lan_enabled = v;
                }, /*mark_dirty=*/true);
                return svc_result::kSuccess;
            }
            case 75: {  // GetInitialLaunchSettings -> InitialLaunchSettings (0x20 bytes)
                const auto s = services_.SnapshotSystemSettings();
                InitialLaunchSettingsStruct init{};
                init.flags = s.initial_launch_flags;
                init.timestamp.time_point = s.initial_launch_timestamp
                                                ? s.initial_launch_timestamp
                                                : services_.CurrentSteadySeconds();
                init.timestamp.clock_source_id = s.clock_source_id;
                ctx.resp.Push(init);
                return svc_result::kSuccess;
            }
            case 76: {  // SetInitialLaunchSettings(InitialLaunchSettings 0x20 bytes)
                InitialLaunchSettingsStruct init{};
                if (ctx.req.ReadArg(0, init)) {
                    services_.MutateSystemSettings([init](SystemSettingsState& s) {
                        s.initial_launch_flags = init.flags;
                        s.initial_launch_timestamp = init.timestamp.time_point;
                    }, /*mark_dirty=*/true);
                }
                return svc_result::kSuccess;
            }
            case 77: {  // GetDeviceNickName -> OutBuf(0x80)
                std::array<u8, 0x80> nick{};
                const std::string cur = services_.DeviceNickname();
                const std::size_t n = std::min<std::size_t>(cur.size(), nick.size() - 1);
                std::memcpy(nick.data(), cur.data(), n);
                if (ctx.OutAutoBufferSize(0) > 0) {
                    ctx.WriteOutAutoBuffer(nick.data(), nick.size(), 0);
                } else {
                    ctx.resp.raw_data.insert(ctx.resp.raw_data.end(), nick.begin(), nick.end());
                }
                return svc_result::kSuccess;
            }
            case 78: {  // SetDeviceNickName(InBuf 0x80, fallback raw_data)
                std::string nick;
                auto buf = ctx.ReadInAutoBuffer(0);
                if (!buf.empty()) {
                    nick = ReadCStringFromBytes(buf, 0x7F);
                } else if (!ctx.req.raw_data.empty()) {
                    nick = ReadCStringFromBytes(ctx.req.raw_data, 0x7F);
                }
                services_.SetDeviceNickname(std::move(nick), /*mark_dirty=*/true);
                return svc_result::kSuccess;
            }
            case 79: {  // GetProductModel -> i32 (1 = NX)
                ctx.resp.Push<i32>(1);
                return svc_result::kSuccess;
            }
            case 88: {  // GetBluetoothEnableFlag -> bool
                ctx.resp.Push<u8>(services_.SnapshotSystemSettings().bluetooth_enabled ? 1u : 0u);
                return svc_result::kSuccess;
            }
            case 89: {  // SetBluetoothEnableFlag(bool)
                const bool v = ctx.req.ReadArgOr<u8>(0, 1) != 0;
                services_.MutateSystemSettings([v](SystemSettingsState& s) {
                    s.bluetooth_enabled = v;
                }, /*mark_dirty=*/true);
                return svc_result::kSuccess;
            }
            case 90: {  // GetMiiAuthorId -> Uuid (16 bytes)
                ctx.resp.Push(mii::kAuthorId);
                return svc_result::kSuccess;
            }
            case 95: {  // GetAutoUpdateEnableFlag -> bool
                ctx.resp.Push<u8>(services_.SnapshotSystemSettings().auto_update_enabled ? 1u : 0u);
                return svc_result::kSuccess;
            }
            case 96: {  // SetAutoUpdateEnableFlag(bool)
                const bool v = ctx.req.ReadArgOr<u8>(0, 0) != 0;
                services_.MutateSystemSettings([v](SystemSettingsState& s) {
                    s.auto_update_enabled = v;
                }, /*mark_dirty=*/true);
                return svc_result::kSuccess;
            }
            case 99: {  // GetBatteryPercentageFlag -> bool
                ctx.resp.Push<u8>(services_.SnapshotSystemSettings().battery_percentage_flag ? 1u : 0u);
                return svc_result::kSuccess;
            }
            case 100: {  // SetBatteryPercentageFlag(bool)
                const bool v = ctx.req.ReadArgOr<u8>(0, 1) != 0;
                services_.MutateSystemSettings([v](SystemSettingsState& s) {
                    s.battery_percentage_flag = v;
                }, /*mark_dirty=*/true);
                return svc_result::kSuccess;
            }
            case 105: {  // SetExternalSteadyClockInternalOffset(i64)
                const i64 off = ctx.req.ReadArgOr<i64>(0, 0);
                services_.MutateSystemSettings([off](SystemSettingsState& s) {
                    s.external_steady_clock_internal_offset = off;
                }, /*mark_dirty=*/true);
                return svc_result::kSuccess;
            }
            case 106: {  // GetExternalSteadyClockInternalOffset -> i64
                ctx.resp.Push<i64>(services_.SnapshotSystemSettings().external_steady_clock_internal_offset);
                return svc_result::kSuccess;
            }
            case 111: {  // GetBluetoothAfhEnableFlag -> bool
                ctx.resp.Push<u8>(services_.SnapshotSystemSettings().bluetooth_afh_enabled ? 1u : 0u);
                return svc_result::kSuccess;
            }
            case 112: {  // SetBluetoothAfhEnableFlag(bool)
                const bool v = ctx.req.ReadArgOr<u8>(0, 1) != 0;
                services_.MutateSystemSettings([v](SystemSettingsState& s) {
                    s.bluetooth_afh_enabled = v;
                }, /*mark_dirty=*/true);
                return svc_result::kSuccess;
            }
            case 113: {  // GetBluetoothBoostEnableFlag -> bool
                ctx.resp.Push<u8>(services_.SnapshotSystemSettings().bluetooth_boost_enabled ? 1u : 0u);
                return svc_result::kSuccess;
            }
            case 114: {  // SetBluetoothBoostEnableFlag(bool)
                const bool v = ctx.req.ReadArgOr<u8>(0, 1) != 0;
                services_.MutateSystemSettings([v](SystemSettingsState& s) {
                    s.bluetooth_boost_enabled = v;
                }, /*mark_dirty=*/true);
                return svc_result::kSuccess;
            }
            case 115: {  // GetInRepairProcessEnableFlag -> bool
                ctx.resp.Push<u8>(services_.SnapshotSystemSettings().in_repair_process_enabled ? 1u : 0u);
                return svc_result::kSuccess;
            }
            case 116: {  // SetInRepairProcessEnableFlag(bool)
                const bool v = ctx.req.ReadArgOr<u8>(0, 0) != 0;
                services_.MutateSystemSettings([v](SystemSettingsState& s) {
                    s.in_repair_process_enabled = v;
                }, /*mark_dirty=*/true);
                return svc_result::kSuccess;
            }
            case 118:    // SetHeadphoneVolumeUpdateFlag / legacy fallback
            case 168: {  // GetThemeId -> 0x80 bytes
                if (ctx.OutAutoBufferSize(0) > 0) {
                    std::array<u8, 0x80> theme{};
                    ctx.WriteOutAutoBuffer(theme.data(), theme.size(), 0);
                } else if (ctx.req.command_id == 168) {
                    ctx.resp.PushZero(0x80);
                } else {
                    ctx.resp.Push<i32>(0);
                }
                return svc_result::kSuccess;
            }
            case 120: {  // GetPushNotificationActivityModeOnSleep -> i32
                ctx.resp.Push<i32>(services_.SnapshotSystemSettings().push_notification_activity_mode_on_sleep);
                return svc_result::kSuccess;
            }
            case 121: {  // SetPushNotificationActivityModeOnSleep(i32)
                const i32 mode = ctx.req.ReadArgOr<i32>(0, 0);
                services_.MutateSystemSettings([mode](SystemSettingsState& s) {
                    s.push_notification_activity_mode_on_sleep = mode;
                }, /*mark_dirty=*/true);
                return svc_result::kSuccess;
            }
            case 124: {  // GetErrorReportSharePermission -> u32
                ctx.resp.Push<u32>(services_.SnapshotSystemSettings().error_report_share_permission);
                return svc_result::kSuccess;
            }
            case 125: {  // SetErrorReportSharePermission(u32)
                const u32 perm = ctx.req.ReadArgOr<u32>(0, 0);
                services_.MutateSystemSettings([perm](SystemSettingsState& s) {
                    s.error_report_share_permission = perm;
                }, /*mark_dirty=*/true);
                return svc_result::kSuccess;
            }
            case 126: {  // GetAppletLaunchFlags -> u32
                ctx.resp.Push<u32>(services_.SnapshotSystemSettings().applet_launch_flags);
                return svc_result::kSuccess;
            }
            case 127: {  // SetAppletLaunchFlags(u32)
                const u32 flags = ctx.req.ReadArgOr<u32>(0, 0);
                services_.MutateSystemSettings([flags](SystemSettingsState& s) {
                    s.applet_launch_flags = flags;
                }, /*mark_dirty=*/true);
                return svc_result::kSuccess;
            }
            case 136: {  // GetKeyboardLayout -> u32
                ctx.resp.Push<u32>(services_.SnapshotSystemSettings().keyboard_layout);
                return svc_result::kSuccess;
            }
            case 137: {  // SetKeyboardLayout(u32)
                const u32 layout = ctx.req.ReadArgOr<u32>(0, 1u);
                services_.MutateSystemSettings([layout](SystemSettingsState& s) {
                    s.keyboard_layout = layout;
                }, /*mark_dirty=*/true);
                return svc_result::kSuccess;
            }
            case 138:    // GetWebInspectorFlag -> bool
            case 186: {  // GetMemoryUsageRateFlag -> bool
                ctx.resp.Push<u8>(0);
                return svc_result::kSuccess;
            }
            case 139:    // GetAllowedSslHosts -> i32 count = 0
            case 315: {  // GetHttpAuthConfigs -> i32 count = 0
                ctx.resp.Push<i32>(0);
                return svc_result::kSuccess;
            }
            case 140: {  // GetHostFsMountPoint -> OutBuf(0x100)
                std::array<u8, 0x100> mp{};
                ctx.WriteOutAutoBuffer(mp.data(), mp.size(), 0);
                return svc_result::kSuccess;
            }
            case 149: {  // GetRebootlessSystemUpdateVersion -> 0x40 bytes
                std::array<u8, 0x40> ver{};
                std::memcpy(ver.data() + 0x20, "0.0.0", 5);
                ctx.resp.raw_data.insert(ctx.resp.raw_data.end(), ver.begin(), ver.end());
                return svc_result::kSuccess;
            }
            case 150: {  // GetDeviceTimeZoneLocationUpdatedTime -> SteadyClockTimePoint (0x18)
                const auto s = services_.SnapshotSystemSettings();
                SteadyClockTimePoint tp{};
                tp.time_point = s.device_timezone_updated_time;
                tp.clock_source_id = s.clock_source_id;
                ctx.resp.Push(tp);
                return svc_result::kSuccess;
            }
            case 151: {  // SetDeviceTimeZoneLocationUpdatedTime(SteadyClockTimePoint)
                SteadyClockTimePoint tp{};
                if (ctx.req.ReadArg(0, tp)) {
                    services_.MutateSystemSettings([tp](SystemSettingsState& s) {
                        s.device_timezone_updated_time = tp.time_point;
                    }, /*mark_dirty=*/true);
                }
                return svc_result::kSuccess;
            }
            case 152: {  // GetUserSystemClockAutomaticCorrectionUpdatedTime -> SteadyClockTimePoint (0x18)
                const auto s = services_.SnapshotSystemSettings();
                SteadyClockTimePoint tp{};
                tp.time_point = s.user_clock_updated_time;
                tp.clock_source_id = s.clock_source_id;
                ctx.resp.Push(tp);
                return svc_result::kSuccess;
            }
            case 153: {  // SetUserSystemClockAutomaticCorrectionUpdatedTime(SteadyClockTimePoint)
                SteadyClockTimePoint tp{};
                if (ctx.req.ReadArg(0, tp)) {
                    services_.MutateSystemSettings([tp](SystemSettingsState& s) {
                        s.user_clock_updated_time = tp.time_point;
                    }, /*mark_dirty=*/true);
                }
                return svc_result::kSuccess;
            }
            case 154: {  // GetAccountOnlineStorageSettings / legacy fallback
                ctx.resp.Push<i32>(1);
                return svc_result::kSuccess;
            }
            case 174: {  // GetHomeMenuScheme -> HomeMenuScheme (0x14 bytes)
                HomeMenuSchemeStruct scheme{};
                ctx.resp.Push(scheme);
                return svc_result::kSuccess;
            }
            case 183: {  // GetPlatformRegion -> i32 (1 = Global)
                ctx.resp.Push<i32>(services_.SnapshotSystemSettings().platform_region);
                return svc_result::kSuccess;
            }
            case 184: {  // SetPlatformRegion(i32)
                const i32 pr = ctx.req.ReadArgOr<i32>(0, 1);
                services_.MutateSystemSettings([pr](SystemSettingsState& s) {
                    s.platform_region = pr;
                }, /*mark_dirty=*/true);
                return svc_result::kSuccess;
            }
            case 185:    // GetHomeMenuSchemeModel -> u32
            case 201: {  // GetFieldTestingFlag -> bool(false)
                ctx.resp.Push<u32>(0);
                return svc_result::kSuccess;
            }
            case 187: {  // GetTouchScreenMode -> u32 (1 = Standard)
                ctx.resp.Push<u32>(services_.SnapshotSystemSettings().touch_screen_mode);
                return svc_result::kSuccess;
            }
            case 188: {  // SetTouchScreenMode(u32)
                const u32 mode = ctx.req.ReadArgOr<u32>(0, 1u);
                services_.MutateSystemSettings([mode](SystemSettingsState& s) {
                    s.touch_screen_mode = mode;
                }, /*mark_dirty=*/true);
                return svc_result::kSuccess;
            }
            case 203: {  // GetPanelCrcMode -> i32
                ctx.resp.Push<i32>(services_.SnapshotSystemSettings().panel_crc_mode);
                return svc_result::kSuccess;
            }
            case 204: {  // SetPanelCrcMode(i32)
                const i32 mode = ctx.req.ReadArgOr<i32>(0, 0);
                services_.MutateSystemSettings([mode](SystemSettingsState& s) {
                    s.panel_crc_mode = mode;
                }, /*mark_dirty=*/true);
                return svc_result::kSuccess;
            }
            case 319: {  // GetAccountUserSettings (FW 21.0+) -> u32 count = 0 + OutBuf(0x40)
                if (ctx.OutAutoBufferSize(0) > 0) {
                    std::array<u8, 0x40> zero{};
                    ctx.WriteOutAutoBuffer(zero.data(), zero.size(), 0);
                }
                ctx.resp.Push<u32>(0);
                return svc_result::kSuccess;
            }
            case 321: {  // GetDefaultAccountUserSettings (FW 21.0+) -> 0x40 bytes
                ctx.resp.PushZero(0x40);
                return svc_result::kSuccess;
            }
            default:
                return svc_result::kSuccess;
        }
    }

private:
    HorizonServices& services_;
};

// ============================================================================
// time:u / time:s / time:a / time:r
// ============================================================================
class SystemClockService final : public IService {
public:
    explicit SystemClockService(HorizonServices& services)
        : services_(services), op_event_(KEventPair::Create(false)) {
        services_.RegisterTimeOperationEvent(op_event_.writable);
    }
    const char* Name() const override { return "ISystemClock"; }

    Result HandleCommand(IpcContext& ctx) override {
        switch (ctx.req.command_id) {
            case 0: {  // GetCurrentTime -> i64 posix_time
                ctx.resp.Push<i64>(services_.CurrentPosixSeconds());
                return svc_result::kSuccess;
            }
            case 1: {  // SetCurrentTime(i64 requested_posix)
                i64 requested = 0;
                if (ctx.req.ReadArg(0, requested)) {
                    const i64 host_now = static_cast<i64>(std::time(nullptr));
                    services_.SetRtcOffsetSeconds(requested - host_now, /*mark_dirty=*/true);
                }
                return svc_result::kSuccess;
            }
            case 2: {  // GetSystemClockContext -> SystemClockContext (0x20 bytes)
                ctx.resp.Push(BuildLiveClockContext(services_));
                return svc_result::kSuccess;
            }
            case 3: {  // SetSystemClockContext(SystemClockContext)
                SystemClockContext in_ctx{};
                if (ctx.req.ReadArg(0, in_ctx)) {
                    const i64 steady_s = services_.CurrentSteadySeconds();
                    const i64 requested = in_ctx.offset + steady_s;
                    const i64 host_now = static_cast<i64>(std::time(nullptr));
                    services_.SetRtcOffsetSeconds(requested - host_now, /*mark_dirty=*/true);
                }
                return svc_result::kSuccess;
            }
            case 4:  // GetOperationEventReadableHandle
                return ctx.PushCopyHandle(op_event_.readable);
            default:
                return svc_result::kSuccess;
        }
    }

private:
    HorizonServices& services_;
    KEventPair op_event_;
};

class SteadyClockService final : public IService {
public:
    explicit SteadyClockService(HorizonServices& services) : services_(services) {}
    const char* Name() const override { return "ISteadyClock"; }

    Result HandleCommand(IpcContext& ctx) override {
        switch (ctx.req.command_id) {
            case 0: {  // GetCurrentTimePoint -> SteadyClockTimePoint (0x18 bytes)
                SteadyClockTimePoint tp{};
                tp.time_point = services_.CurrentSteadySeconds();
                tp.clock_source_id = services_.SnapshotSystemSettings().clock_source_id;
                ctx.resp.Push(tp);
                return svc_result::kSuccess;
            }
            case 2: {  // GetTestOffset -> i64
                ctx.resp.Push<i64>(services_.SnapshotSystemSettings().steady_clock_test_offset);
                return svc_result::kSuccess;
            }
            case 3: {  // SetTestOffset(i64)
                const i64 off = ctx.req.ReadArgOr<i64>(0, 0);
                services_.MutateSystemSettings([off](SystemSettingsState& s) {
                    s.steady_clock_test_offset = off;
                }, /*mark_dirty=*/false);
                return svc_result::kSuccess;
            }
            case 100: {  // GetRtcValue -> i64/u64
                ctx.resp.Push<i64>(services_.CurrentPosixSeconds());
                return svc_result::kSuccess;
            }
            case 101: {  // IsRtcResetDetected -> bool
                ctx.resp.Push<u8>(0);
                return svc_result::kSuccess;
            }
            case 102: {  // GetSetupResultValue -> Result (0)
                ctx.resp.Push<u32>(0);
                return svc_result::kSuccess;
            }
            case 200: {  // GetInternalOffset -> i64 (ns)
                ctx.resp.Push<i64>(
                    services_.SnapshotSystemSettings().external_steady_clock_internal_offset * 1000000000LL);
                return svc_result::kSuccess;
            }
            default:
                return svc_result::kSuccess;
        }
    }

private:
    HorizonServices& services_;
};

class TimeZoneService final : public IService {
public:
    explicit TimeZoneService(HorizonServices& services)
        : services_(services), op_event_(KEventPair::Create(false)) {}
    const char* Name() const override { return "ITimeZoneService"; }

    Result HandleCommand(IpcContext& ctx) override {
        switch (ctx.req.command_id) {
            case 0: {  // GetDeviceLocationName -> char[0x24]
                std::array<char, 0x24> tz{};
                const std::string cur = services_.TimeZoneName();
                const std::size_t n = std::min<std::size_t>(cur.size(), tz.size() - 1);
                std::memcpy(tz.data(), cur.data(), n);
                ctx.resp.raw_data.insert(ctx.resp.raw_data.end(), tz.begin(), tz.end());
                return svc_result::kSuccess;
            }
            case 1: {  // SetDeviceLocationName(char[0x24])
                std::string tz = ReadLocationNameArg(ctx);
                if (!tz.empty()) {
                    ApplyDeviceTimeZoneChange(services_, std::move(tz), /*mark_dirty=*/true);
                    if (op_event_.writable) op_event_.writable->Signal();
                }
                return svc_result::kSuccess;
            }
            case 2: {  // GetTotalLocationNameCount -> u32
                const auto names = LoadAvailableTimeZoneNames(services_);
                ctx.resp.Push<u32>(static_cast<u32>(names.size()));
                return svc_result::kSuccess;
            }
            case 3: {  // LoadLocationNameList(u32 index) -> Out<u32 count>, OutArray<char[0x24]>
                const u32 index = ctx.req.ReadArgOr<u32>(0, 0);
                const auto names = LoadAvailableTimeZoneNames(services_);
                const u64 cap = ctx.OutAutoBufferSize(0);
                const std::size_t max_n = static_cast<std::size_t>(cap / 0x24);
                std::size_t count = 0;
                if (index < names.size() && max_n > 0) {
                    count = std::min(max_n, names.size() - static_cast<std::size_t>(index));
                    std::vector<std::array<char, 0x24>> out_names(count);
                    for (std::size_t i = 0; i < count; ++i) {
                        const auto& s = names[static_cast<std::size_t>(index) + i];
                        const std::size_t n = std::min<std::size_t>(s.size(), 0x23);
                        std::memcpy(out_names[i].data(), s.data(), n);
                    }
                    ctx.WriteOutAutoBuffer(out_names.data(), out_names.size() * 0x24, 0);
                }
                ctx.resp.Push<u32>(static_cast<u32>(count));
                return svc_result::kSuccess;
            }
            case 4: {  // LoadTimeZoneRule(LocationName 0x24B, OutBuffer<0x4000>)
                const std::string name = ReadLocationNameArg(ctx);
                TimeZoneRule rule{};
                ResolveTimeZoneRule(services_, name, rule);
                const u64 cap = ctx.OutAutoBufferSize(0);
                const std::size_t n = std::min<std::size_t>(sizeof(rule), static_cast<std::size_t>(cap));
                if (n > 0) {
                    ctx.WriteOutAutoBuffer(&rule, n, 0);
                }
                return svc_result::kSuccess;
            }
            case 5: {  // GetTimeZoneRuleVersion -> char[0x10]
                std::array<char, 0x10> ver{};
                const std::string v = LoadTimeZoneVersion(services_);
                const std::size_t n = std::min<std::size_t>(v.size(), ver.size() - 1);
                std::memcpy(ver.data(), v.data(), n);
                ctx.resp.raw_data.insert(ctx.resp.raw_data.end(), ver.begin(), ver.end());
                return svc_result::kSuccess;
            }
            case 6: {  // GetDeviceLocationNameAndUpdatedTime -> char[0x24] + pad(4) + SteadyClockTimePoint(0x18)
                const auto s = services_.SnapshotSystemSettings();
                std::array<char, 0x24> tz{};
                const std::size_t n = std::min<std::size_t>(s.timezone_name.size(), tz.size() - 1);
                std::memcpy(tz.data(), s.timezone_name.data(), n);
                ctx.resp.raw_data.insert(ctx.resp.raw_data.end(), tz.begin(), tz.end());
                ctx.resp.Align(8);
                SteadyClockTimePoint tp{};
                tp.time_point = s.device_timezone_updated_time;
                tp.clock_source_id = s.clock_source_id;
                ctx.resp.Push(tp);
                return svc_result::kSuccess;
            }
            case 7: {  // SetDeviceLocationNameWithTimeZoneRule(LocationName 0x24B, InAutoBuffer binary)
                std::string tz = ReadLocationNameArg(ctx);
                const auto bin = ctx.ReadInAutoBuffer(0);
                TimeZoneRule parsed{};
                std::optional<i32> offset_override;
                if (!bin.empty() && ParseTzifBinary(bin, parsed)) {
                    const i32 type_idx = FindTimeZoneTypeIndex(parsed, services_.CurrentPosixSeconds());
                    offset_override = parsed.ttis[static_cast<std::size_t>(type_idx)].tt_utoff;
                }
                if (!tz.empty()) {
                    if (offset_override.has_value()) {
                        const i64 steady_now = services_.CurrentSteadySeconds();
                        services_.MutateSystemSettings([&](SystemSettingsState& s) {
                            if (tz.size() > 0x23) tz.resize(0x23);
                            s.timezone_name = tz;
                            s.utc_offset_seconds = *offset_override;
                            s.device_timezone_updated_time = steady_now;
                        }, /*mark_dirty=*/true);
                    } else {
                        ApplyDeviceTimeZoneChange(services_, std::move(tz), /*mark_dirty=*/true);
                    }
                    if (op_event_.writable) op_event_.writable->Signal();
                }
                return svc_result::kSuccess;
            }
            case 8: {  // ParseTimeZoneBinary(InAutoBuffer binary, OutBuffer<0x4000>)
                const auto bin = ctx.ReadInAutoBuffer(0);
                TimeZoneRule rule{};
                if (!ParseTzifBinary(bin, rule)) {
                    ResolveTimeZoneRule(services_, {}, rule);
                }
                const u64 cap = ctx.OutAutoBufferSize(0);
                const std::size_t n = std::min<std::size_t>(sizeof(rule), static_cast<std::size_t>(cap));
                if (n > 0) {
                    ctx.WriteOutAutoBuffer(&rule, n, 0);
                }
                return svc_result::kSuccess;
            }
            case 20:  // GetDeviceLocationNameOperationEventReadableHandle
                return ctx.PushCopyHandle(op_event_.readable);
            case 100: {  // ToCalendarTime(i64 posix, InBuf<0x4000> rule) -> CalendarTime + CalendarAdditionalInfo
                const i64 posix = ctx.req.ReadArgOr<i64>(0, services_.CurrentPosixSeconds());
                const auto rule_bytes = ctx.ReadInAutoBuffer(0);
                TimeZoneRule rule{};
                bool have_rule = false;
                if (rule_bytes.size() >= sizeof(TimeZoneRule)) {
                    std::memcpy(&rule, rule_bytes.data(), sizeof(TimeZoneRule));
                    have_rule = ValidateTimeZoneRule(rule);
                }
                if (!have_rule) {
                    ResolveTimeZoneRule(services_, {}, rule);
                }
                CalendarTime ct{};
                CalendarAdditionalInfo add{};
                EvaluateRuleToCalendar(posix, rule, ct, add);
                ctx.resp.Push(ct);
                ctx.resp.Push(add);
                return svc_result::kSuccess;
            }
            case 101: {  // ToCalendarTimeWithMyRule(i64 posix) -> CalendarTime + CalendarAdditionalInfo
                const i64 posix = ctx.req.ReadArgOr<i64>(0, services_.CurrentPosixSeconds());
                TimeZoneRule rule{};
                ResolveTimeZoneRule(services_, {}, rule);
                CalendarTime ct{};
                CalendarAdditionalInfo add{};
                EvaluateRuleToCalendar(posix, rule, ct, add);
                ctx.resp.Push(ct);
                ctx.resp.Push(add);
                return svc_result::kSuccess;
            }
            case 201: {  // ToPosixTime(CalendarTime, InBuf<0x4000> rule) -> u32 count, OutPointer<i64[]>
                const CalendarTime ct = ctx.req.ReadArgOr<CalendarTime>(0);
                const auto rule_bytes = ctx.ReadInAutoBuffer(0);
                TimeZoneRule rule{};
                bool have_rule = false;
                if (rule_bytes.size() >= sizeof(TimeZoneRule)) {
                    std::memcpy(&rule, rule_bytes.data(), sizeof(TimeZoneRule));
                    have_rule = ValidateTimeZoneRule(rule);
                }
                if (!have_rule) {
                    ResolveTimeZoneRule(services_, {}, rule);
                }
                i64 times[2]{};
                u32 count = 0;
                EvaluateRuleToPosix(ct, rule, times, count);
                const u64 cap = (ctx.OutPointerSize(0) > 0) ? ctx.OutPointerSize(0) : ctx.OutAutoBufferSize(0);
                const u32 max_n = static_cast<u32>(cap / sizeof(i64));
                const u32 to_write = std::min(count, max_n);
                if (to_write > 0) {
                    if (ctx.OutPointerSize(0) > 0) {
                        ctx.WriteOutPointer(times, to_write * sizeof(i64), 0);
                    } else {
                        ctx.WriteOutAutoBuffer(times, to_write * sizeof(i64), 0);
                    }
                }
                ctx.resp.Push<u32>(to_write);
                return svc_result::kSuccess;
            }
            case 202: {  // ToPosixTimeWithMyRule(CalendarTime) -> u32 count, OutPointer<i64[]>
                const CalendarTime ct = ctx.req.ReadArgOr<CalendarTime>(0);
                TimeZoneRule rule{};
                ResolveTimeZoneRule(services_, {}, rule);
                i64 times[2]{};
                u32 count = 0;
                EvaluateRuleToPosix(ct, rule, times, count);
                const u64 cap = (ctx.OutPointerSize(0) > 0) ? ctx.OutPointerSize(0) : ctx.OutAutoBufferSize(0);
                const u32 max_n = static_cast<u32>(cap / sizeof(i64));
                const u32 to_write = std::min(count, max_n);
                if (to_write > 0) {
                    if (ctx.OutPointerSize(0) > 0) {
                        ctx.WriteOutPointer(times, to_write * sizeof(i64), 0);
                    } else {
                        ctx.WriteOutAutoBuffer(times, to_write * sizeof(i64), 0);
                    }
                }
                ctx.resp.Push<u32>(to_write);
                return svc_result::kSuccess;
            }
            default:
                return svc_result::kSuccess;
        }
    }

private:
    HorizonServices& services_;
    KEventPair op_event_;
};

class TimeStaticService final : public IService {
public:
    TimeStaticService(HorizonServices& services, const char* name)
        : services_(services), name_(name) {
        services_.EnsureTimeSharedMemory();
    }

    const char* Name() const override { return name_; }

    Result HandleCommand(IpcContext& ctx) override {
        switch (ctx.req.command_id) {
            case 0:  // GetStandardUserSystemClock
            case 1:  // GetStandardNetworkSystemClock
            case 4:  // GetStandardLocalSystemClock
            case 5:  // GetEphemeralNetworkSystemClock
                return ctx.PushInterface(std::make_shared<SystemClockService>(services_));
            case 2:  // GetStandardSteadyClock
                return ctx.PushInterface(std::make_shared<SteadyClockService>(services_));
            case 3:  // GetTimeZoneService
                return ctx.PushInterface(std::make_shared<TimeZoneService>(services_));
            case 20:  // GetSharedMemoryNativeHandle
                return ctx.PushCopyHandle(services_.EnsureTimeSharedMemory());
            case 50: {  // SetStandardSteadyClockInternalOffset(i64 offset_ns)
                const i64 offset_ns = ctx.req.ReadArgOr<i64>(0, 0);
                services_.MutateSystemSettings([offset_ns](SystemSettingsState& s) {
                    s.external_steady_clock_internal_offset = offset_ns / 1000000000LL;
                }, /*mark_dirty=*/true);
                return svc_result::kSuccess;
            }
            case 51: {  // GetStandardSteadyClockRtcValue -> i64
                ctx.resp.Push<i64>(services_.CurrentPosixSeconds());
                return svc_result::kSuccess;
            }
            case 100: {  // IsStandardUserSystemClockAutomaticCorrectionEnabled -> bool
                ctx.resp.Push<u8>(services_.AutoTimeCorrection() ? 1u : 0u);
                return svc_result::kSuccess;
            }
            case 101: {  // SetStandardUserSystemClockAutomaticCorrectionEnabled(bool)
                const bool enabled = ctx.req.ReadArgOr<u8>(0, 1) != 0;
                services_.SetAutoTimeCorrection(enabled, /*mark_dirty=*/true);
                return svc_result::kSuccess;
            }
            case 102: {  // GetStandardUserSystemClockInitialYear -> i32
                ctx.resp.Push<i32>(2023);
                return svc_result::kSuccess;
            }
            case 200: {  // IsStandardNetworkSystemClockAccuracySufficient -> bool
                ctx.resp.Push<u8>(1);
                return svc_result::kSuccess;
            }
            case 201: {  // GetStandardUserSystemClockAutomaticCorrectionUpdatedTime -> SteadyClockTimePoint
                const auto s = services_.SnapshotSystemSettings();
                SteadyClockTimePoint tp{};
                tp.time_point = s.user_clock_updated_time;
                tp.clock_source_id = s.clock_source_id;
                ctx.resp.Push(tp);
                return svc_result::kSuccess;
            }
            case 300: {  // CalculateMonotonicSystemClockBaseTimePoint(SystemClockContext) -> i64
                SystemClockContext c{};
                ctx.req.ReadArg(0, c);
                const i64 steady_s = services_.CurrentSteadySeconds();
                const i64 uptime_s = HorizonServices::CurrentUptimeNs() / 1000000000LL;
                ctx.resp.Push<i64>((c.offset + steady_s) - uptime_s);
                return svc_result::kSuccess;
            }
            case 400: {  // GetClockSnapshot(u8 TimeType) -> OutPointer(ClockSnapshot 0xD0B)
                const u8 type = ctx.req.ReadArgOr<u8>(0, 0);
                const SystemClockContext live_ctx = BuildLiveClockContext(services_);
                WriteClockSnapshot(ctx, type, live_ctx, live_ctx);
                return svc_result::kSuccess;
            }
            case 401: {  // GetClockSnapshotFromSystemClockContext(u8 type, pad7, user_ctx, net_ctx)
                const u8 type = ctx.req.ReadArgOr<u8>(0, 0);
                SystemClockContext user_ctx = BuildLiveClockContext(services_);
                SystemClockContext net_ctx = user_ctx;
                ctx.req.ReadArg(8, user_ctx);
                ctx.req.ReadArg(0x28, net_ctx);
                WriteClockSnapshot(ctx, type, user_ctx, net_ctx);
                return svc_result::kSuccess;
            }
            case 500: {  // CalculateStandardUserSystemClockDifferenceByUser(InPtr a, InPtr b) -> i64 ns
                auto a_bytes = ctx.ReadInPointer(0);
                auto b_bytes = ctx.ReadInPointer(1);
                i64 diff_ns = 0;
                if (a_bytes.size() >= sizeof(ClockSnapshotStruct) &&
                    b_bytes.size() >= sizeof(ClockSnapshotStruct)) {
                    ClockSnapshotStruct a{}, b{};
                    std::memcpy(&a, a_bytes.data(), sizeof(a));
                    std::memcpy(&b, b_bytes.data(), sizeof(b));
                    if (a.user_context.steady_time_point.clock_source_id ==
                        b.user_context.steady_time_point.clock_source_id) {
                        diff_ns = (b.user_context.offset - a.user_context.offset) * 1000000000LL;
                    }
                }
                ctx.resp.Push<i64>(diff_ns);
                return svc_result::kSuccess;
            }
            case 501: {  // CalculateSpanBetween(InPtr a, InPtr b) -> i64 ns
                auto a_bytes = ctx.ReadInPointer(0);
                auto b_bytes = ctx.ReadInPointer(1);
                i64 span_ns = 0;
                if (a_bytes.size() >= sizeof(ClockSnapshotStruct) &&
                    b_bytes.size() >= sizeof(ClockSnapshotStruct)) {
                    ClockSnapshotStruct a{}, b{};
                    std::memcpy(&a, a_bytes.data(), sizeof(a));
                    std::memcpy(&b, b_bytes.data(), sizeof(b));
                    if (a.steady_clock_time_point.clock_source_id ==
                        b.steady_clock_time_point.clock_source_id) {
                        span_ns = (b.steady_clock_time_point.time_point -
                                   a.steady_clock_time_point.time_point) * 1000000000LL;
                    } else {
                        span_ns = (b.network_time - a.network_time) * 1000000000LL;
                    }
                }
                ctx.resp.Push<i64>(span_ns);
                return svc_result::kSuccess;
            }
            default:
                return svc_result::kSuccess;
        }
    }

private:
    void WriteClockSnapshot(IpcContext& ctx, u8 type,
                            const SystemClockContext& user_ctx,
                            const SystemClockContext& net_ctx) {
        const auto s = services_.SnapshotSystemSettings();
        const i64 steady_s = services_.CurrentSteadySeconds();

        ClockSnapshotStruct snap{};
        snap.user_context = user_ctx;
        snap.network_context = net_ctx;
        snap.steady_clock_time_point.time_point = steady_s;
        snap.steady_clock_time_point.clock_source_id = s.clock_source_id;
        snap.is_automatic_correction_enabled = s.auto_time_correction ? 1u : 0u;
        snap.type = type;

        const std::size_t n = std::min<std::size_t>(s.timezone_name.size(), snap.location_name.size() - 1);
        std::memcpy(snap.location_name.data(), s.timezone_name.data(), n);

        snap.user_time = user_ctx.offset + steady_s;
        snap.network_time = net_ctx.offset + steady_s;

        TimeZoneRule rule{};
        ResolveTimeZoneRule(services_, {}, rule);
        EvaluateRuleToCalendar(snap.user_time, rule, snap.user_calendar_time, snap.user_calendar_additional_time);
        EvaluateRuleToCalendar(snap.network_time, rule, snap.network_calendar_time, snap.network_calendar_additional_time);

        if (ctx.OutPointerSize(0) > 0) {
            ctx.WriteOutPointer(&snap, sizeof(snap), 0);
        } else {
            ctx.WriteOutAutoBuffer(&snap, sizeof(snap), 0);
        }
    }

    HorizonServices& services_;
    const char* name_;
};

// ============================================================================
// acc:u0 / acc:u1 / acc:su / acc:aa
// ============================================================================
struct AccountProfileBase {
    std::array<u8, 16> uid{};
    u64 last_edit_timestamp = 0;
    char nickname[32]{};
};
static_assert(sizeof(AccountProfileBase) == 0x38);

struct AccountUserData {
    u8 version = 1;       // FW 18+/23.6.0 requires byte 0 == 1 or rejects UserData
    u8 has_mii = 0;
    u8 extra_flags = 0;
    u8 reserved_03 = 0;
    u32 icon_id = kDefaultAccountIconId;
    u32 bg_color_id = kDefaultAccountBgColorId;
    u32 reserved_0c = 0;
    std::array<u8, 16> mii_id{};
    u8 reserved_20[0x60]{};
};
static_assert(sizeof(AccountUserData) == 0x80);

// Deterministic non-zero 16-byte hash for IProfile::GetImageId / GetLargeImageId / GetProfileDigest
std::array<u8, 16> ComputeDigest16(const u8* data, std::size_t len, u64 seed_lo, u64 seed_hi) {
    u64 h1 = 0xCBF29CE484222325ULL ^ seed_lo;
    u64 h2 = 0x84222325CBF29CE4ULL ^ seed_hi;
    for (std::size_t i = 0; i < len; ++i) {
        h1 ^= static_cast<u64>(data[i]);
        h1 *= 0x100000001B3ULL;
        h2 ^= static_cast<u64>(data[i]) + (i * 0x9E3779B97F4A7C15ULL);
        h2 *= 0x100000001B3ULL;
    }
    if (h1 == 0 && h2 == 0) h1 = 1;
    std::array<u8, 16> out{};
    std::memcpy(out.data() + 0, &h1, 8);
    std::memcpy(out.data() + 8, &h2, 8);
    return out;
}

AccountProfileBase MakeAccountProfileBaseFromRecord(const AccountProfileRecord& rec) {
    AccountProfileBase base{};
    base.uid = rec.uid;
    base.last_edit_timestamp = rec.last_edit_timestamp;
    const std::string& nick = rec.nickname.empty() ? std::string("WasmNX") : rec.nickname;
    const std::size_t n = std::min<std::size_t>(nick.size(), sizeof(base.nickname) - 1);
    std::memcpy(base.nickname, nick.data(), n);
    return base;
}

AccountUserData MakeAccountUserDataFromRecord(const AccountProfileRecord& rec) {
    AccountUserData ud{};
    if (rec.has_raw_user_data) {
        std::memcpy(&ud, rec.raw_user_data.data(), sizeof(ud));
        if (ud.version == 0) ud.version = 1;
        ud.bg_color_id = NormalizeSwitchBgColorId(ud.bg_color_id);
        return ud;
    }
    ud.version = 1;
    ud.icon_id = rec.icon_id;
    ud.bg_color_id = NormalizeSwitchBgColorId(rec.bg_color_id);
    ud.mii_id = rec.mii_id;
    return ud;
}

class AccountNotifierService final : public IService {
public:
    enum class Kind { Registration, StateChange, ProfileUpdate };

    AccountNotifierService(HorizonServices& services, Kind kind)
        : event_(KEventPair::Create(false)) {
        switch (kind) {
            case Kind::Registration:
                services.RegisterAccountRegistrationNotifier(event_.writable);
                break;
            case Kind::StateChange:
                services.RegisterAccountStateChangeNotifier(event_.writable);
                break;
            case Kind::ProfileUpdate:
                services.RegisterAccountProfileUpdateNotifier(event_.writable);
                break;
        }
    }

    const char* Name() const override { return "acc::INotifier"; }

    Result HandleCommand(IpcContext& ctx) override {
        switch (ctx.req.command_id) {
            case 0:  // GetSystemEvent -> CopyHandle
                return ctx.PushCopyHandle(event_.readable);
            default:
                return svc_result::kSuccess;
        }
    }

private:
    KEventPair event_;
};

class AccountAsyncContextService final : public IService {
public:
    AccountAsyncContextService() : event_(KEventPair::Create(true)) {}
    const char* Name() const override { return "acc::IAsyncContext"; }

    Result HandleCommand(IpcContext& ctx) override {
        switch (ctx.req.command_id) {
            case 0:  // GetSystemEvent -> CopyHandle
                return ctx.PushCopyHandle(event_.readable);
            case 1:  // Cancel
            case 3:  // GetResult
                return svc_result::kSuccess;
            case 2:  // HasDone -> bool
                ctx.resp.Push<u8>(1);
                return svc_result::kSuccess;
            default:
                return svc_result::kSuccess;
        }
    }

private:
    KEventPair event_;
};

class AccountProfileService : public IService {
public:
    AccountProfileService(HorizonServices& services, std::array<u8, 16> uid, bool editor = false)
        : services_(services), uid_(uid), editor_(editor) {}
    const char* Name() const override { return editor_ ? "IProfileEditor" : "IProfile"; }

    Result HandleCommand(IpcContext& ctx) override {
        switch (ctx.req.command_id) {
            case 0: {  // Get -> out ProfileBase + OutPointer(0x80 UserData)
                auto rec = services_.GetUserProfile(uid_);
                if (!rec) return acc_result::kUserNotFound;
                AccountProfileBase base = MakeAccountProfileBaseFromRecord(*rec);
                ctx.resp.Push(base);
                AccountUserData ud = MakeAccountUserDataFromRecord(*rec);
                if (ctx.OutPointerSize(0) > 0) {
                    ctx.WriteOutPointer(&ud, sizeof(ud), 0);
                } else {
                    ctx.WriteOutAutoBuffer(&ud, sizeof(ud), 0);
                }
                return svc_result::kSuccess;
            }
            case 1: {  // GetBase -> out ProfileBase
                auto rec = services_.GetUserProfile(uid_);
                if (!rec) return acc_result::kUserNotFound;
                AccountProfileBase base = MakeAccountProfileBaseFromRecord(*rec);
                ctx.resp.Push(base);
                return svc_result::kSuccess;
            }
            case 10:    // GetImageSize -> u32
            case 20: {  // GetLargeImageSize (18.0+) -> u32
                auto rec = services_.GetUserProfile(uid_);
                if (!rec) return acc_result::kUserNotFound;
                const std::size_t sz = rec->avatar_jpeg.empty()
                                           ? kDefaultAvatarJpeg.size()
                                           : rec->avatar_jpeg.size();
                ctx.resp.Push<u32>(static_cast<u32>(sz));
                return svc_result::kSuccess;
            }
            case 11:    // LoadImage -> u32
            case 21: {  // LoadLargeImage (18.0+) -> u32
                auto rec = services_.GetUserProfile(uid_);
                if (!rec) return acc_result::kUserNotFound;
                const u8* img_ptr = rec->avatar_jpeg.empty() ? kDefaultAvatarJpeg.data() : rec->avatar_jpeg.data();
                const std::size_t img_sz = rec->avatar_jpeg.empty() ? kDefaultAvatarJpeg.size() : rec->avatar_jpeg.size();
                const u64 cap = ctx.OutAutoBufferSize(0);
                const std::size_t n = std::min<std::size_t>(img_sz, static_cast<std::size_t>(cap));
                if (n > 0) {
                    ctx.WriteOutAutoBuffer(img_ptr, n, 0);
                }
                ctx.resp.Push<u32>(static_cast<u32>(n));
                return svc_result::kSuccess;
            }
            case 30:    // GetImageId (18.0+) -> u8[16]
            case 40: {  // GetLargeImageId (18.0+/20.0+) -> u8[16]
                auto rec = services_.GetUserProfile(uid_);
                if (!rec) return acc_result::kUserNotFound;
                const u8* img_ptr = rec->avatar_jpeg.empty() ? kDefaultAvatarJpeg.data() : rec->avatar_jpeg.data();
                const std::size_t img_sz = rec->avatar_jpeg.empty() ? kDefaultAvatarJpeg.size() : rec->avatar_jpeg.size();
                u64 uid_lo = 0, uid_hi = 0;
                std::memcpy(&uid_lo, uid_.data() + 0, 8);
                std::memcpy(&uid_hi, uid_.data() + 8, 8);
                const auto img_id = ComputeDigest16(
                    img_ptr, img_sz, uid_lo ^ static_cast<u64>(ctx.req.command_id), uid_hi ^ static_cast<u64>(img_sz));
                ctx.resp.raw_data.insert(ctx.resp.raw_data.end(), img_id.begin(), img_id.end());
                return svc_result::kSuccess;
            }
            case 100:    // IProfileEditor::Store(ProfileBase, InPointer UserData)
            case 101:    // IProfileEditor::StoreWithImage(ProfileBase, InPointer UserData, InBuffer Image)
            case 110: {  // IProfileEditor::StoreWithLargeImage(18.0+, identical wire layout to 101)
                if (!editor_) return svc_result::kSuccess;
                auto existing = services_.GetUserProfile(uid_);
                if (!existing) return acc_result::kUserNotFound;

                AccountProfileBase base{};
                std::string nick = existing->nickname;
                u64 ts = existing->last_edit_timestamp;
                if (ctx.req.ReadArg(0, base)) {
                    base.nickname[sizeof(base.nickname) - 1] = '\0';
                    if (base.nickname[0] != '\0') {
                        nick = base.nickname;
                    }
                    if (base.last_edit_timestamp != 0) {
                        ts = base.last_edit_timestamp;
                    }
                }

                const bool with_image = (ctx.req.command_id == 101 || ctx.req.command_id == 110);
                std::vector<u8> ud_bytes;
                std::vector<u8> img_bytes;
                if (!with_image) {
                    ud_bytes = ctx.ReadInPointer(0);
                    if (ud_bytes.empty()) ud_bytes = ctx.ReadInBuffer(0);
                } else {
                    if (!ctx.req.send_statics.empty()) {
                        ud_bytes = ctx.ReadInPointer(0);
                        if (!ctx.req.send_buffers.empty()) {
                            img_bytes = ctx.ReadInBuffer(0);
                        } else if (ctx.req.send_statics.size() > 1) {
                            img_bytes = ctx.ReadInPointer(1);
                        }
                    } else if (ctx.req.send_buffers.size() >= 2) {
                        ud_bytes = ctx.ReadInBuffer(0);
                        img_bytes = ctx.ReadInBuffer(1);
                    } else {
                        img_bytes = ctx.ReadInAutoBuffer(0);
                    }
                }

                u32 icon_id = existing->icon_id;
                u32 bg_color_id = existing->bg_color_id;
                std::array<u8, 16> mii_id = existing->mii_id;
                std::array<u8, 0x80> raw_ud{};
                const std::array<u8, 0x80>* raw_ud_ptr = nullptr;
                if (ud_bytes.size() >= 0x20) {
                    std::memcpy(raw_ud.data(), ud_bytes.data(), std::min(ud_bytes.size(), raw_ud.size()));
                    if (raw_ud[0] == 0) raw_ud[0] = 1;
                    AccountUserData ud{};
                    std::memcpy(&ud, raw_ud.data(), sizeof(ud));
                    icon_id = ud.icon_id;
                    bg_color_id = NormalizeSwitchBgColorId(ud.bg_color_id);
                    mii_id = ud.mii_id;
                    raw_ud_ptr = &raw_ud;
                }

                return services_.StoreUserProfile(
                    uid_, nick, ts, icon_id, bg_color_id, mii_id,
                    (with_image && !img_bytes.empty()) ? &img_bytes : nullptr,
                    raw_ud_ptr);
            }
            default:
                return svc_result::kSuccess;
        }
    }

private:
    HorizonServices& services_;
    std::array<u8, 16> uid_;
    bool editor_ = false;
};

class AccountManagerService final : public IService {
public:
    explicit AccountManagerService(const char* name) : name_(name) {}
    const char* Name() const override { return name_; }

    Result HandleCommand(IpcContext& ctx) override {
        switch (ctx.req.command_id) {
            case 0:    // CheckAvailability
            case 160:  // StoreOpenContext
            case 203:  // DeleteRegistrationInfoLocally
                return svc_result::kSuccess;
            case 1:    // GetAccountId -> u64
            case 120:  // GetNintendoAccountId -> u64
                ctx.resp.Push<u64>(0x0000000100000001ULL);
                return svc_result::kSuccess;
            case 2:    // EnsureIdTokenCacheAsync -> IAsyncContext
            case 140:  // SyncAccountInfoAsync -> IAsyncContext
            case 201:  // RegisterAsync -> IAsyncContext
            case 202:  // UnregisterAsync -> IAsyncContext
                return ctx.PushInterface(std::make_shared<AccountAsyncContextService>());
            case 3: {  // LoadIdTokenCache -> u32 size
                ctx.resp.Push<u32>(0);
                return svc_result::kSuccess;
            }
            case 130: {  // GetNintendoAccountUserResourceCacheForApplication
                ctx.resp.Push<u64>(0x0000000100000001ULL);
                std::array<u8, 0x68> cache{};
                ctx.WriteOutPointer(cache.data(), cache.size(), 0);
                return svc_result::kSuccess;
            }
            case 200:    // IAdministrator::IsRegistered / IManager::IsLinkedWithNintendoAccount -> bool(false)
            case 250: {  // IAdministrator::IsLinkedWithNintendoAccount -> bool(false)
                ctx.resp.Push<u8>(0);
                return svc_result::kSuccess;
            }
            default:
                return svc_result::kSuccess;
        }
    }

private:
    const char* name_;
};

class BaasAccessTokenAccessorService final : public IService {
public:
    const char* Name() const override { return "acc:aa"; }

    Result HandleCommand(IpcContext& ctx) override {
        switch (ctx.req.command_id) {
            case 0:   // EnsureCacheAsync(Uid) -> IAsyncContext
            case 50:  // RegisterNotificationTokenAsync -> IAsyncContext
            case 51:  // UnregisterNotificationTokenAsync -> IAsyncContext
                return ctx.PushInterface(std::make_shared<AccountAsyncContextService>());
            case 1: {  // LoadCache(Uid) -> u32 size
                ctx.resp.Push<u32>(0);
                return svc_result::kSuccess;
            }
            case 2: {  // GetDeviceAccountId(Uid) -> u64
                ctx.resp.Push<u64>(0x0000000100000001ULL);
                return svc_result::kSuccess;
            }
            default:
                return svc_result::kSuccess;
        }
    }
};

class AccountService final : public IService {
public:
    AccountService(HorizonServices& services, const char* name, bool is_system_service)
        : services_(services), name_(name), is_system_service_(is_system_service) {}
    const char* Name() const override { return name_; }

    Result HandleCommand(IpcContext& ctx) override {
        auto write_committed_uids = [&]() {
            const bool use_ptr = (ctx.OutPointerSize(0) > 0);
            const u64 cap = use_ptr ? ctx.OutPointerSize(0) : ctx.OutAutoBufferSize(0);
            if (cap == 0) return;
            const std::size_t buf_sz = static_cast<std::size_t>(std::min<u64>(cap, 65536ULL));
            std::vector<u8> buf(buf_sz, 0);
            const auto uids = services_.ListCommittedUserIds();
            const std::size_t max_uids = std::min<std::size_t>(
                std::min<std::size_t>(uids.size(), HorizonServices::kMaxAccounts),
                buf_sz / 16u);
            for (std::size_t i = 0; i < max_uids; ++i) {
                std::memcpy(buf.data() + i * 16u, uids[i].data(), 16u);
            }
            if (use_ptr) {
                ctx.WriteOutPointer(buf.data(), buf.size(), 0);
            } else {
                ctx.WriteOutAutoBuffer(buf.data(), buf.size(), 0);
            }
        };

        switch (ctx.req.command_id) {
            case 0: {  // GetUserCount -> i32 (0..8 committed users)
                ctx.resp.Push<i32>(static_cast<i32>(services_.CommittedUserCount()));
                return svc_result::kSuccess;
            }
            case 1: {  // GetUserExistence(Uid) -> bool
                std::array<u8, 16> q{};
                ctx.req.ReadArg(0, q);
                ctx.resp.Push<u8>(services_.HasCommittedUser(q) ? 1u : 0u);
                return svc_result::kSuccess;
            }
            case 2:    // ListAllUsers
            case 3:    // ListOpenUsers
            case 60:   // ListOpenContextStoredUsers (acc:u1/su)
            case 131:  // ListOpenContextStoredUsers
            case 141: {  // ListQualifiedUsers (acc:u0)
                write_committed_uids();
                return svc_result::kSuccess;
            }
            case 4: {   // GetLastOpenedUser -> Uid (16 bytes; all-zero if 0 users)
                const auto uid = services_.LastOpenedUserId();
                ctx.resp.raw_data.insert(ctx.resp.raw_data.end(), uid.begin(), uid.end());
                return svc_result::kSuccess;
            }
            case 5: {  // GetProfile(Uid) -> IProfile
                std::array<u8, 16> q{};
                ctx.req.ReadArg(0, q);
                if (!services_.HasAnyUser(q)) {
                    return acc_result::kUserNotFound;
                }
                return ctx.PushInterface(std::make_shared<AccountProfileService>(services_, q, false));
            }
            case 6: {  // GetProfileDigest(Uid) -> 16 bytes
                std::array<u8, 16> q{};
                ctx.req.ReadArg(0, q);
                auto rec = services_.GetUserProfile(q);
                if (!rec) {
                    return acc_result::kUserNotFound;
                }
                const AccountProfileBase base = MakeAccountProfileBaseFromRecord(*rec);
                const AccountUserData ud = MakeAccountUserDataFromRecord(*rec);
                const u8* img_ptr = rec->avatar_jpeg.empty() ? kDefaultAvatarJpeg.data() : rec->avatar_jpeg.data();
                const std::size_t img_sz = rec->avatar_jpeg.empty() ? kDefaultAvatarJpeg.size() : rec->avatar_jpeg.size();
                std::vector<u8> combined(sizeof(base) + sizeof(ud) + img_sz);
                std::memcpy(combined.data(), &base, sizeof(base));
                std::memcpy(combined.data() + sizeof(base), &ud, sizeof(ud));
                std::memcpy(combined.data() + sizeof(base) + sizeof(ud), img_ptr, img_sz);
                const auto digest = ComputeDigest16(combined.data(), combined.size(), 0x50524F46ULL, rec->last_edit_timestamp);
                ctx.resp.raw_data.insert(ctx.resp.raw_data.end(), digest.begin(), digest.end());
                return svc_result::kSuccess;
            }
            case 50: {  // IsUserRegistrationRequestPermitted -> bool
                const bool permitted =
                    is_system_service_ && (services_.CommittedUserCount() < HorizonServices::kMaxAccounts);
                ctx.resp.Push<u8>(permitted ? 1u : 0u);
                return svc_result::kSuccess;
            }
            case 51:    // TrySelectUserWithoutInteractionDeprecated -> Uid (16 bytes)
            case 52: {  // TrySelectUserWithoutInteraction (19.0.0+) -> Uid (16 bytes)
                const auto uids = services_.ListCommittedUserIds();
                if (services_.IsFloatingAttachPending() && !uids.empty()) {
                    // Attaching an already-running external game via PopFloatingApplicationForDevelopment:
                    // supply the active profile immediately so qlaunch never prompts Player Select.
                    auto active = services_.ActiveUserId();
                    if (HorizonServices::IsZeroUid(active)) {
                        active = uids[0];
                    }
                    ctx.resp.raw_data.insert(ctx.resp.raw_data.end(), active.begin(), active.end());
                    return svc_result::kSuccess;
                }
                const bool skip = (services_.SnapshotSystemSettings().account_settings_flags & 1u) != 0u;
                if (uids.size() == 1 && skip) {
                    ctx.resp.raw_data.insert(ctx.resp.raw_data.end(), uids[0].begin(), uids[0].end());
                } else {
                    ctx.resp.PushZero(16);
                }
                return svc_result::kSuccess;
            }
            case 100: {  // acc:u0 InitializeApplicationInfo; acc:u1/su GetUserRegistrationNotifier
                if (is_system_service_) {
                    return ctx.PushInterface(std::make_shared<AccountNotifierService>(
                        services_, AccountNotifierService::Kind::Registration));
                }
                return svc_result::kSuccess;
            }
            case 101: {  // acc:u0 GetBaasAccountManagerForApplication(Uid); acc:u1/su GetUserStateChangeNotifier
                if (is_system_service_) {
                    return ctx.PushInterface(std::make_shared<AccountNotifierService>(
                        services_, AccountNotifierService::Kind::StateChange));
                }
                std::array<u8, 16> q{};
                if (ctx.req.ReadArg(0, q) && services_.HasCommittedUser(q)) {
                    services_.SetLastOpenedUserId(q);
                }
                return ctx.PushInterface(std::make_shared<AccountManagerService>("IManagerForApplication"));
            }
            case 102: {  // GetBaasAccountManagerForSystemService(Uid) -> IManagerForSystemService
                return ctx.PushInterface(std::make_shared<AccountManagerService>("IManagerForSystemService"));
            }
            case 103: {  // GetBaasUserAvailabilityChangeNotifier -> INotifier
                return ctx.PushInterface(std::make_shared<AccountNotifierService>(
                    services_, AccountNotifierService::Kind::StateChange));
            }
            case 104: {  // GetProfileUpdateNotifier(Uid) -> INotifier
                return ctx.PushInterface(std::make_shared<AccountNotifierService>(
                    services_, AccountNotifierService::Kind::ProfileUpdate));
            }
            case 105: {  // CheckNetworkServiceAvailabilityAsync -> IAsyncContext
                return ctx.PushInterface(std::make_shared<AccountAsyncContextService>());
            }
            case 110: {  // StoreSaveDataThumbnail(Uid, [ApplicationId], InBuffer data)
                std::array<u8, 16> q{};
                ctx.req.ReadArg(0, q);
                const u64 app_id = (is_system_service_ && ctx.req.raw_data.size() >= 24)
                    ? ctx.req.ReadArgOr<u64>(16, 0)
                    : ctx.kernel.Process().ProgramId();
                auto bytes = ctx.ReadInBuffer(0);
                if (bytes.empty()) bytes = ctx.ReadInAutoBuffer(0);
                if (!HorizonServices::IsZeroUid(q) && !bytes.empty()) {
                    services_.StoreSaveDataThumbnail(q, app_id, bytes);
                }
                return svc_result::kSuccess;
            }
            case 111: {  // ClearSaveDataThumbnail(Uid, [ApplicationId])
                std::array<u8, 16> q{};
                ctx.req.ReadArg(0, q);
                const u64 app_id = (is_system_service_ && ctx.req.raw_data.size() >= 24)
                    ? ctx.req.ReadArgOr<u64>(16, 0)
                    : ctx.kernel.Process().ProgramId();
                services_.ClearSaveDataThumbnail(q, app_id);
                return svc_result::kSuccess;
            }
            case 112: {  // LoadSaveDataThumbnail(Uid, ApplicationId) -> (u32 actual_size, OutBuffer)
                std::array<u8, 16> q{};
                ctx.req.ReadArg(0, q);
                const u64 app_id = ctx.req.ReadArgOr<u64>(16, 0);
                auto data = services_.LoadSaveDataThumbnail(q, app_id);
                if (!data || data->empty()) {
                    return acc_result::kSaveDataThumbnailEmpty;
                }
                const u64 cap = ctx.OutBufferSize(0) > 0 ? ctx.OutBufferSize(0) : ctx.OutAutoBufferSize(0);
                const u32 to_write = static_cast<u32>(std::min<u64>(data->size(), cap));
                if (to_write > 0) {
                    if (ctx.OutBufferSize(0) > 0) {
                        ctx.WriteOutBuffer(data->data(), to_write, 0);
                    } else {
                        ctx.WriteOutAutoBuffer(data->data(), to_write, 0);
                    }
                }
                ctx.resp.Push<u32>(to_write);
                return svc_result::kSuccess;
            }
            case 113: {  // GetSaveDataThumbnailExistence(Uid, ApplicationId) -> bool
                std::array<u8, 16> q{};
                ctx.req.ReadArg(0, q);
                const u64 app_id = ctx.req.ReadArgOr<u64>(16, 0);
                ctx.resp.Push<u8>(services_.HasSaveDataThumbnail(q, app_id) ? 1u : 0u);
                return svc_result::kSuccess;
            }
            case 160:  // InitializeApplicationInfoV2
            case 299:  // SuspendBackgroundDaemon
                return svc_result::kSuccess;
            case 130:  // LoadOpenContext
                return ctx.PushInterface(std::make_shared<AccountManagerService>("IManagerForApplication"));
            case 140: {  // acc:u0 InitializeApplicationInfoRestricted; acc:u1/su ListQualifiedUsers
                if (is_system_service_) {
                    write_committed_uids();
                }
                return svc_result::kSuccess;
            }
            case 150: {  // IsUserAccountSwitchLocked -> bool
                ctx.resp.Push<u8>(0);
                return svc_result::kSuccess;
            }
            case 190: {  // GetUserLastOpenedApplication -> u32, u64
                ctx.resp.Push<u32>(0);
                ctx.resp.Push<u32>(0);
                ctx.resp.Push<u64>(0);
                return svc_result::kSuccess;
            }
            case 200: {  // BeginUserRegistration -> Uid (16 bytes)
                std::array<u8, 16> new_uid{};
                Result r = services_.BeginUserRegistration(new_uid);
                if (r.IsFailure()) return r;
                ctx.resp.raw_data.insert(ctx.resp.raw_data.end(), new_uid.begin(), new_uid.end());
                return svc_result::kSuccess;
            }
            case 201: {  // CompleteUserRegistration(Uid)
                std::array<u8, 16> q{};
                ctx.req.ReadArg(0, q);
                return services_.CompleteUserRegistration(q, false);
            }
            case 202: {  // CancelUserRegistration(Uid)
                std::array<u8, 16> q{};
                ctx.req.ReadArg(0, q);
                return services_.CancelUserRegistration(q);
            }
            case 203: {  // DeleteUser(Uid)
                std::array<u8, 16> q{};
                ctx.req.ReadArg(0, q);
                return services_.DeleteUser(q);
            }
            case 204: {  // SetUserPosition(u32 pos, pad u32, Uid)
                const u32 pos = ctx.req.ReadArgOr<u32>(0, 0);
                std::array<u8, 16> q{};
                if (ctx.req.raw_data.size() >= 24) {
                    ctx.req.ReadArg(8, q);
                } else {
                    ctx.req.ReadArg(4, q);
                }
                return services_.SetUserPosition(pos, q);
            }
            case 205: {  // GetProfileEditor(Uid) -> IProfileEditor
                std::array<u8, 16> q{};
                ctx.req.ReadArg(0, q);
                if (!services_.HasAnyUser(q)) {
                    return acc_result::kUserNotFound;
                }
                return ctx.PushInterface(std::make_shared<AccountProfileService>(services_, q, true));
            }
            case 206: {  // CompleteUserRegistrationForcibly(Uid)
                std::array<u8, 16> q{};
                ctx.req.ReadArg(0, q);
                return services_.CompleteUserRegistration(q, true);
            }
            case 250: {  // GetBaasAccountAdministrator(Uid) -> IAdministrator
                return ctx.PushInterface(std::make_shared<AccountManagerService>("IAdministrator"));
            }
            default:
                return svc_result::kSuccess;
        }
    }

private:
    HorizonServices& services_;
    const char* name_;
    bool is_system_service_ = false;
};

}  // namespace

void RegisterApmSetTimeAccServices(HorizonKernel& kernel, HorizonServices& services) {
    kernel.RegisterService("apm", [&services]() { return std::make_shared<ApmManagerService>(services); });
    kernel.RegisterService("apm:p", [&services]() { return std::make_shared<ApmManagerService>(services); });
    kernel.RegisterService("set", [&services]() { return std::make_shared<SetService>(services); });
    kernel.RegisterService("time:u", [&services]() { return std::make_shared<TimeStaticService>(services, "time:u"); });
    kernel.RegisterService("acc:u0", [&services]() {
        return std::make_shared<AccountService>(services, "acc:u0", false);
    });
    kernel.RegisterService("acc:u1", [&services]() {
        return std::make_shared<AccountService>(services, "acc:u1", true);
    });

    RegisterPrivilegedOrProfileService(kernel, services, "set:sys", [&services]() { return std::make_shared<SetSysService>(services); });
    RegisterPrivilegedOrProfileService(kernel, services, "time:s", [&services]() { return std::make_shared<TimeStaticService>(services, "time:s"); });
    RegisterPrivilegedOrProfileService(kernel, services, "time:a", [&services]() { return std::make_shared<TimeStaticService>(services, "time:a"); });
    RegisterPrivilegedOrProfileService(kernel, services, "time:r", [&services]() { return std::make_shared<TimeStaticService>(services, "time:r"); });
    RegisterPrivilegedOrProfileService(kernel, services, "acc:su", [&services]() {
        return std::make_shared<AccountService>(services, "acc:su", true);
    });
    RegisterPrivilegedOrProfileService(kernel, services, "acc:aa", []() {
        return std::make_shared<BaasAccessTokenAccessorService>();
    });
}

}  // namespace wasmnx::runtime
