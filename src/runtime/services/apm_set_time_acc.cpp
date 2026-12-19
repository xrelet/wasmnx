#include "runtime/services/services.hpp"

#include <chrono>
#include <cstring>
#include <ctime>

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

constexpr std::array<u64, 17> kAvailableLanguages = {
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
};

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
            case 1:    // GetAvailableLanguageCodes (C pointer buffer)
            case 5: {  // GetAvailableLanguageCodes2 (B map alias buffer)
                u64 cap = (ctx.req.command_id == 1) ? ctx.OutPointerSize(0) : ctx.OutBufferSize(0);
                if (cap == 0) cap = ctx.OutAutoBufferSize(0);
                std::size_t max_n = static_cast<std::size_t>(cap / sizeof(u64));
                std::size_t count = std::min(max_n, kAvailableLanguages.size());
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
            case 3:  // GetAvailableLanguageCodeCount
            case 6: {  // GetAvailableLanguageCodeCount2
                ctx.resp.Push<i32>(static_cast<i32>(kAvailableLanguages.size()));
                return svc_result::kSuccess;
            }
            case 4: {  // GetRegionCode -> i32 (1 = USA)
                ctx.resp.Push<i32>(1);
                return svc_result::kSuccess;
            }
            case 8: {  // GetQuestFlag -> bool
                ctx.resp.Push<u8>(0);
                return svc_result::kSuccess;
            }
            default:
                return svc_result::kSuccess;
        }
    }

private:
    HorizonServices& services_;
};

i64 CurrentPosixSeconds() {
    return std::chrono::duration_cast<std::chrono::seconds>(
               std::chrono::system_clock::now().time_since_epoch())
        .count();
}

i64 CurrentSteadySeconds() {
    static const auto kBoot = std::chrono::steady_clock::now();
    return std::chrono::duration_cast<std::chrono::seconds>(
               std::chrono::steady_clock::now() - kBoot)
        .count();
}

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

struct TvSettingsStruct {
    u32 flags = 0;
    u32 tv_resolution = 0;      // Auto
    u32 hdmi_content_type = 4;  // Game
    u32 rgb_range = 1;          // Full
    u32 cmu_mode = 0;           // None
    f32 tv_underscan = 1.0f;
    f32 tv_gamma = 1.0f;
    f32 contrast_ratio = 1.0f;
};
static_assert(sizeof(TvSettingsStruct) == 0x20);

struct SleepSettingsStruct {
    u32 flags = 0;
    u32 handheld_sleep_plan = 5;  // Never
    u32 console_sleep_plan = 5;   // Never
};
static_assert(sizeof(SleepSettingsStruct) == 0x0C);

struct NotificationSettingsStruct {
    u32 flags = 0;
    u32 volume = 1;  // Low
    u32 head_hour = 9;
    u32 head_minute = 0;
    u32 tail_hour = 21;
    u32 tail_minute = 0;
};
static_assert(sizeof(NotificationSettingsStruct) == 0x18);

struct HomeMenuSchemeStruct {
    u32 main_color = 0xFF2D2D2Du;
    u32 back_color = 0xFF1E1E1Eu;
    u32 sub_color = 0xFF3A3A3Au;
    u32 bezel_color = 0xFF101010u;
    u32 extra_color = 0xFF00C3E3u;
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

class SetSysService final : public IService {
public:
    explicit SetSysService(HorizonServices& services) : services_(services) {}
    const char* Name() const override { return "set:sys"; }

    Result HandleCommand(IpcContext& ctx) override {
        switch (ctx.req.command_id) {
            case 0: {  // SetLanguageCode(u64 lang)
                u64 lang = ctx.req.ReadArgOr<u64>(0, services_.LanguageCode());
                if (lang != 0) services_.SetLanguageCode(lang);
                return svc_result::kSuccess;
            }
            case 3:    // GetFirmwareVersion (0x100 bytes; clears revision_minor byte [5])
            case 4: {  // GetFirmwareVersion2 (exact 0x100 bytes)
                auto fv = services_.SystemVersionRaw();
                if (ctx.req.command_id == 3) {
                    fv[5] = 0;
                }
                if (ctx.OutPointerSize(0) > 0) {
                    ctx.WriteOutPointer(fv.data(), fv.size(), 0);
                } else {
                    ctx.WriteOutAutoBuffer(fv.data(), fv.size(), 0);
                }
                return svc_result::kSuccess;
            }
            case 7: {  // GetLockScreenFlag -> bool
                ctx.resp.Push<u8>(0);
                return svc_result::kSuccess;
            }
            case 9: {  // GetBacklightSettings -> 0x2C bytes
                std::array<u8, 0x2C> bl{};
                f32 one = 1.0f;
                std::memcpy(bl.data() + 4, &one, sizeof(one));
                ctx.resp.raw_data.insert(ctx.resp.raw_data.end(), bl.begin(), bl.end());
                return svc_result::kSuccess;
            }
            case 13: {  // GetExternalSteadyClockSourceId -> ClockSourceId (16 bytes)
                SteadyClockTimePoint tp{};
                ctx.resp.raw_data.insert(ctx.resp.raw_data.end(),
                                         tp.clock_source_id.begin(), tp.clock_source_id.end());
                return svc_result::kSuccess;
            }
            case 14:  // SetExternalSteadyClockSourceId
            case 40:  // SetTvSettings
            case 54:  // SetDeviceTimeZoneLocationName
            case 72:  // SetSleepSettings
            case 105: // SetExternalSteadyClockInternalOffset
            case 151: // SetDeviceTimeZoneLocationUpdatedTime
                return svc_result::kSuccess;
            case 15:    // GetUserSystemClockContext
            case 58: {  // GetNetworkSystemClockContext
                SystemClockContext c{};
                c.offset = CurrentPosixSeconds() - CurrentSteadySeconds();
                c.steady_time_point.time_point = CurrentSteadySeconds();
                ctx.resp.Push(c);
                return svc_result::kSuccess;
            }
            case 17: {  // GetAccountSettings -> AccountSettings (4 bytes)
                ctx.resp.Push<u32>(0);
                return svc_result::kSuccess;
            }
            case 19: {  // GetAudioVolume -> AudioVolume (8 bytes)
                ctx.resp.Push<f32>(1.0f);
                ctx.resp.Push<u32>(0);
                return svc_result::kSuccess;
            }
            case 21: {  // GetEulaVersions -> (i32 count, OutBuf EulaVersion[0x30])
                const u64 out_cap = ctx.OutAutoBufferSize(0);
                const std::size_t max_entries = static_cast<std::size_t>(out_cap / sizeof(EulaVersionStruct));
                const std::size_t count = std::min<std::size_t>(max_entries, 5);
                if (count > 0) {
                    std::vector<EulaVersionStruct> entries(count);
                    const i64 posix_now = CurrentPosixSeconds();
                    const i64 steady_now = CurrentSteadySeconds();
                    for (std::size_t i = 0; i < count; ++i) {
                        entries[i].version = 0x7FFF0000u;
                        entries[i].region_code = static_cast<i32>(i);
                        entries[i].clock_type = 0;
                        entries[i].network_clock_time = posix_now;
                        entries[i].steady_clock_time.time_point = steady_now;
                    }
                    ctx.WriteOutAutoBuffer(entries.data(), entries.size() * sizeof(EulaVersionStruct), 0);
                }
                ctx.resp.Push<i32>(static_cast<i32>(count));
                return svc_result::kSuccess;
            }
            case 22:  // SetEulaVersions
                return svc_result::kSuccess;
            case 23: {  // GetColorSetId -> i32 (0 = BasicWhite, 1 = BasicBlack)
                ctx.resp.Push<i32>(services_.ColorSetId());
                return svc_result::kSuccess;
            }
            case 24: {  // SetColorSetId
                services_.SetColorSetId(ctx.req.ReadArgOr<i32>(0, 1));
                return svc_result::kSuccess;
            }
            case 29: {  // GetNotificationSettings -> NotificationSettings (0x18 bytes)
                NotificationSettingsStruct ns{};
                ctx.resp.Push(ns);
                return svc_result::kSuccess;
            }
            case 31: {  // GetAccountNotificationSettings -> i32 count = 0
                ctx.resp.Push<i32>(0);
                return svc_result::kSuccess;
            }
            case 35: {  // GetVibrationMasterVolume -> f32
                ctx.resp.Push<f32>(vibration_master_volume_);
                return svc_result::kSuccess;
            }
            case 36: {  // SetVibrationMasterVolume
                vibration_master_volume_ = ctx.req.ReadArgOr<f32>(0, 1.0f);
                return svc_result::kSuccess;
            }
            case 37: {  // GetSettingsItemValueSize -> u64
                ctx.resp.Push<u64>(0);
                return svc_result::kSuccess;
            }
            case 38: {  // GetSettingsItemValue -> u64 actual_size
                ctx.resp.Push<u64>(0);
                return svc_result::kSuccess;
            }
            case 39: {  // GetTvSettings -> TvSettings (0x20 bytes)
                TvSettingsStruct tv{};
                ctx.resp.Push(tv);
                return svc_result::kSuccess;
            }
            case 41: {  // GetAccountNotificationSettings (alt) -> i32 count = 0
                ctx.resp.Push<i32>(0);
                return svc_result::kSuccess;
            }
            case 43: {  // GetAudioOutputMode -> i32 (1 = Stereo)
                ctx.resp.Push<i32>(1);
                return svc_result::kSuccess;
            }
            case 47:    // GetForceMuteOnHeadphoneRemoved / GetQuestFlag -> bool (false)
            case 49: {  // GetQuestFlag -> bool (false)
                ctx.resp.Push<u8>(0);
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
                char tz[0x24] = "UTC";
                ctx.resp.raw_data.insert(ctx.resp.raw_data.end(), tz, tz + sizeof(tz));
                return svc_result::kSuccess;
            }
            case 60: {  // IsUserSystemClockAutomaticCorrectionEnabled -> bool
                ctx.resp.Push<u8>(1);
                return svc_result::kSuccess;
            }
            case 62: {  // GetDebugModeFlag -> bool
                ctx.resp.Push<u8>(0);
                return svc_result::kSuccess;
            }
            case 68: {  // GetSerialNumber -> char[0x18]
                char sn[0x18] = "XAW00000000000";
                ctx.resp.raw_data.insert(ctx.resp.raw_data.end(), sn, sn + sizeof(sn));
                return svc_result::kSuccess;
            }
            case 71: {  // GetSleepSettings -> SleepSettings (0x0C bytes)
                SleepSettingsStruct ss{};
                ctx.resp.Push(ss);
                return svc_result::kSuccess;
            }
            case 75: {  // GetInitialLaunchSettings -> InitialLaunchSettings (0x20 bytes)
                InitialLaunchSettingsStruct init{};
                init.timestamp.time_point = CurrentSteadySeconds();
                ctx.resp.Push(init);
                return svc_result::kSuccess;
            }
            case 76:  // SetInitialLaunchSettings
                return svc_result::kSuccess;
            case 77: {  // GetDeviceNickName -> OutBuf(0x80)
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
            case 78: {  // SetDeviceNickName(InBuf 0x80)
                std::string nick = ctx.ReadInPath(0);
                if (!nick.empty()) services_.SetDeviceNickname(std::move(nick));
                return svc_result::kSuccess;
            }
            case 79: {  // GetProductModel -> i32 (1 = NX)
                ctx.resp.Push<i32>(1);
                return svc_result::kSuccess;
            }
            case 90: {  // GetMiiAuthorId -> Uuid (16 bytes)
                auto uid = services_.DefaultUserId();
                ctx.resp.raw_data.insert(ctx.resp.raw_data.end(), uid.begin(), uid.end());
                return svc_result::kSuccess;
            }
            case 106: {  // GetExternalSteadyClockInternalOffset -> i64
                ctx.resp.Push<i64>(0);
                return svc_result::kSuccess;
            }
            case 118:    // GetPrimaryAlbumStorage / ThemeId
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
            case 150:    // GetDeviceTimeZoneLocationUpdatedTime -> SteadyClockTimePoint (0x18)
            case 152: {  // GetUserSystemClockAutomaticCorrectionUpdatedTime -> SteadyClockTimePoint (0x18)
                SteadyClockTimePoint tp{};
                tp.time_point = CurrentSteadySeconds();
                ctx.resp.Push(tp);
                return svc_result::kSuccess;
            }
            case 154:    // GetWirelessLanEnableFlag / GetPlatformRegion -> i32(1)
            case 187: {  // GetPlatformRegion -> i32 (1 = Global)
                ctx.resp.Push<i32>(1);
                return svc_result::kSuccess;
            }
            case 174: {  // GetHomeMenuScheme -> HomeMenuScheme (0x14 bytes)
                HomeMenuSchemeStruct scheme{};
                ctx.resp.Push(scheme);
                return svc_result::kSuccess;
            }
            case 185:    // FW 20.0+
            case 201:    // GetFieldTestingFlag -> bool(false)
            case 319:    // FW 20.0+
            case 321: {  // FW 20.0+
                ctx.resp.Push<u32>(0);
                return svc_result::kSuccess;
            }
            default:
                return svc_result::kSuccess;
        }
    }

private:
    HorizonServices& services_;
    f32 vibration_master_volume_ = 1.0f;
};

// ============================================================================
// time:u / time:s / time:a / time:r
// ============================================================================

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
    u32 day_of_week = 0;
    u32 day_of_year = 0;
    char tz_name[8] = "UTC";
    u8 is_dst = 0;
    u8 pad[3]{};
    i32 utc_offset_sec = 0;
};
static_assert(sizeof(CalendarAdditionalInfo) == 0x18);

class SystemClockService final : public IService {
public:
    SystemClockService() : op_event_(KEventPair::Create(false)) {}
    const char* Name() const override { return "ISystemClock"; }

    Result HandleCommand(IpcContext& ctx) override {
        switch (ctx.req.command_id) {
            case 0: {  // GetCurrentTime -> i64 posix_time
                ctx.resp.Push<i64>(CurrentPosixSeconds());
                return svc_result::kSuccess;
            }
            case 1:  // SetCurrentTime
                return svc_result::kSuccess;
            case 2: {  // GetSystemClockContext -> SystemClockContext (0x20 bytes)
                SystemClockContext c{};
                c.offset = CurrentPosixSeconds() - CurrentSteadySeconds();
                c.steady_time_point.time_point = CurrentSteadySeconds();
                ctx.resp.Push(c);
                return svc_result::kSuccess;
            }
            case 3:  // SetSystemClockContext
                return svc_result::kSuccess;
            case 4:  // GetOperationEventReadableHandle
                return ctx.PushCopyHandle(op_event_.readable);
            default:
                return svc_result::kSuccess;
        }
    }

private:
    KEventPair op_event_;
};

class SteadyClockService final : public IService {
public:
    const char* Name() const override { return "ISteadyClock"; }

    Result HandleCommand(IpcContext& ctx) override {
        switch (ctx.req.command_id) {
            case 0: {  // GetCurrentTimePoint -> SteadyClockTimePoint (0x18 bytes)
                SteadyClockTimePoint tp{};
                tp.time_point = CurrentSteadySeconds();
                ctx.resp.Push(tp);
                return svc_result::kSuccess;
            }
            case 2: {  // GetTestOffset -> i64
                ctx.resp.Push<i64>(0);
                return svc_result::kSuccess;
            }
            case 3:  // SetTestOffset
                return svc_result::kSuccess;
            case 100: {  // GetRtcValue -> u64
                ctx.resp.Push<u64>(static_cast<u64>(CurrentPosixSeconds()));
                return svc_result::kSuccess;
            }
            case 101: {  // IsRtcResetDetected -> bool
                ctx.resp.Push<u8>(0);
                return svc_result::kSuccess;
            }
            default:
                return svc_result::kSuccess;
        }
    }
};

class TimeZoneService final : public IService {
public:
    const char* Name() const override { return "ITimeZoneService"; }

    Result HandleCommand(IpcContext& ctx) override {
        switch (ctx.req.command_id) {
            case 0: {  // GetDeviceLocationName -> char[0x24]
                char tz[0x24] = "UTC";
                ctx.resp.raw_data.insert(ctx.resp.raw_data.end(), tz, tz + sizeof(tz));
                return svc_result::kSuccess;
            }
            case 2: {  // GetTotalLocationNameCount -> u32
                ctx.resp.Push<u32>(1);
                return svc_result::kSuccess;
            }
            case 5: {  // GetTimeZoneRuleVersion -> char[0x10]
                char ver[0x10] = "2024a";
                ctx.resp.raw_data.insert(ctx.resp.raw_data.end(), ver, ver + sizeof(ver));
                return svc_result::kSuccess;
            }
            case 100:    // ToCalendarTime(i64 posix, InBuf rule) -> CalendarTime + CalendarAdditionalInfo
            case 101: {  // ToCalendarTimeWithMyRule(i64 posix) -> CalendarTime + CalendarAdditionalInfo
                i64 posix = ctx.req.ReadArgOr<i64>(0, CurrentPosixSeconds());
                std::time_t tt = static_cast<std::time_t>(posix);
                std::tm gm{};
                gmtime_r(&tt, &gm);

                CalendarTime ct{};
                ct.year = static_cast<i16>(gm.tm_year + 1900);
                ct.month = static_cast<i8>(gm.tm_mon + 1);
                ct.day = static_cast<i8>(gm.tm_mday);
                ct.hour = static_cast<i8>(gm.tm_hour);
                ct.minute = static_cast<i8>(gm.tm_min);
                ct.second = static_cast<i8>(gm.tm_sec);

                CalendarAdditionalInfo add{};
                add.day_of_week = static_cast<u32>(gm.tm_wday);
                add.day_of_year = static_cast<u32>(gm.tm_yday);
                add.utc_offset_sec = 0;

                ctx.resp.Push(ct);
                ctx.resp.Push(add);
                return svc_result::kSuccess;
            }
            case 201:    // ToPosixTime
            case 202: {  // ToPosixTimeWithMyRule
                CalendarTime ct = ctx.req.ReadArgOr<CalendarTime>(0);
                std::tm gm{};
                gm.tm_year = ct.year - 1900;
                gm.tm_mon = ct.month - 1;
                gm.tm_mday = ct.day;
                gm.tm_hour = ct.hour;
                gm.tm_min = ct.minute;
                gm.tm_sec = ct.second;
                i64 posix = static_cast<i64>(timegm(&gm));
                ctx.WriteOutPointer(&posix, sizeof(posix), 0);
                ctx.resp.Push<u32>(1);
                return svc_result::kSuccess;
            }
            default:
                return svc_result::kSuccess;
        }
    }
};

class TimeStaticService final : public IService {
public:
    explicit TimeStaticService(HorizonKernel& kernel, const char* name)
        : name_(name),
          time_shmem_(kernel.CreateSharedMemory(0x1000, MemoryPermission::ReadWrite, MemoryPermission::Read)) {}

    const char* Name() const override { return name_; }

    Result HandleCommand(IpcContext& ctx) override {
        switch (ctx.req.command_id) {
            case 0:  // GetStandardUserSystemClock
            case 1:  // GetStandardNetworkSystemClock
            case 4:  // GetStandardLocalSystemClock
            case 5:  // GetEphemeralNetworkSystemClock
                return ctx.PushInterface(std::make_shared<SystemClockService>());
            case 2:  // GetStandardSteadyClock
                return ctx.PushInterface(std::make_shared<SteadyClockService>());
            case 3:  // GetTimeZoneService
                return ctx.PushInterface(std::make_shared<TimeZoneService>());
            case 20:  // GetSharedMemoryNativeHandle
                return ctx.PushCopyHandle(time_shmem_);
            default:
                return svc_result::kSuccess;
        }
    }

private:
    const char* name_;
    std::shared_ptr<KSharedMemory> time_shmem_;
};

// ============================================================================
// acc:u0 / acc:u1 / acc:su
// ============================================================================
struct AccountProfileBase {
    std::array<u8, 16> uid{};
    u64 last_edit_timestamp = 0;
    char nickname[32]{};
};
static_assert(sizeof(AccountProfileBase) == 0x38);

AccountProfileBase MakeAccountProfileBase(const HorizonServices& services, std::array<u8, 16> uid) {
    AccountProfileBase base{};
    base.uid = uid;
    std::string nick = services.AccountNickname();
    if (nick.empty()) nick = "WasmNX";
    std::size_t n = std::min<std::size_t>(nick.size(), sizeof(base.nickname) - 1);
    std::memcpy(base.nickname, nick.data(), n);
    return base;
}

class AccountNotifierService final : public IService {
public:
    AccountNotifierService() : event_(KEventPair::Create(false)) {}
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
                AccountProfileBase base = MakeAccountProfileBase(services_, uid_);
                ctx.resp.Push(base);
                std::array<u8, 0x80> user_data{};
                if (ctx.OutPointerSize(0) > 0) {
                    ctx.WriteOutPointer(user_data.data(), user_data.size(), 0);
                } else {
                    ctx.WriteOutAutoBuffer(user_data.data(), user_data.size(), 0);
                }
                return svc_result::kSuccess;
            }
            case 1: {  // GetBase -> out ProfileBase
                AccountProfileBase base = MakeAccountProfileBase(services_, uid_);
                ctx.resp.Push(base);
                return svc_result::kSuccess;
            }
            case 10: {  // GetImageSize -> u32
                ctx.resp.Push<u32>(0);
                return svc_result::kSuccess;
            }
            case 11: {  // LoadImage -> u32
                ctx.resp.Push<u32>(0);
                return svc_result::kSuccess;
            }
            case 100:    // IProfileEditor::Store(ProfileBase, InPointer UserData)
            case 101: {  // IProfileEditor::StoreWithImage(ProfileBase, InPointer UserData, InBuf Image)
                if (editor_) {
                    AccountProfileBase base{};
                    if (ctx.req.ReadArg(0, base)) {
                        base.nickname[sizeof(base.nickname) - 1] = '\0';
                        if (base.nickname[0] != '\0') {
                            services_.SetAccountNickname(base.nickname);
                        }
                    }
                }
                return svc_result::kSuccess;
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
                return svc_result::kSuccess;
            case 1:    // GetAccountId -> u64
            case 120:  // GetNintendoAccountId -> u64
                ctx.resp.Push<u64>(0x0000000100000001ULL);
                return svc_result::kSuccess;
            case 2:    // EnsureIdTokenCacheAsync -> IAsyncContext
            case 140:  // SyncAccountInfoAsync -> IAsyncContext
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
            case 200: {  // IsLinkedWithNintendoAccount -> bool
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

class AccountService final : public IService {
public:
    AccountService(HorizonServices& services, const char* name, bool is_system_service)
        : services_(services), name_(name), is_system_service_(is_system_service) {}
    const char* Name() const override { return name_; }

    Result HandleCommand(IpcContext& ctx) override {
        auto uid = services_.DefaultUserId();
        auto write_single_uid = [&]() {
            u64 cap = ctx.OutPointerSize(0);
            if (cap == 0) cap = ctx.OutAutoBufferSize(0);
            if (cap >= 16) {
                std::vector<u8> buf(static_cast<std::size_t>(cap), 0);
                std::memcpy(buf.data(), uid.data(), 16);
                if (ctx.OutPointerSize(0) > 0) {
                    ctx.WriteOutPointer(buf.data(), buf.size(), 0);
                } else {
                    ctx.WriteOutAutoBuffer(buf.data(), buf.size(), 0);
                }
            }
        };

        switch (ctx.req.command_id) {
            case 0: {  // GetUserCount -> i32
                ctx.resp.Push<i32>(1);
                return svc_result::kSuccess;
            }
            case 1: {  // GetUserExistence(Uid) -> bool
                std::array<u8, 16> q{};
                ctx.req.ReadArg(0, q);
                ctx.resp.Push<u8>(q == uid ? 1 : 0);
                return svc_result::kSuccess;
            }
            case 2:    // ListAllUsers
            case 3:    // ListOpenUsers
            case 60:   // ListOpenContextStoredUsers (acc:u1/su)
            case 131:  // ListOpenContextStoredUsers
            case 141: {  // ListQualifiedUsers (acc:u0)
                write_single_uid();
                return svc_result::kSuccess;
            }
            case 4:    // GetLastOpenedUser -> Uid (16 bytes)
            case 51: { // TrySelectUserWithoutInteraction -> Uid (16 bytes)
                ctx.resp.raw_data.insert(ctx.resp.raw_data.end(), uid.begin(), uid.end());
                return svc_result::kSuccess;
            }
            case 5: {  // GetProfile(Uid) -> IProfile
                return ctx.PushInterface(std::make_shared<AccountProfileService>(services_, uid, false));
            }
            case 6: {  // GetProfileDigest(Uid) -> 16 bytes
                ctx.resp.PushZero(16);
                return svc_result::kSuccess;
            }
            case 50: {  // IsUserRegistrationRequestPermitted -> bool
                ctx.resp.Push<u8>(1);
                return svc_result::kSuccess;
            }
            case 100: {  // acc:u0 InitializeApplicationInfo; acc:u1/su GetUserRegistrationNotifier
                if (is_system_service_) {
                    return ctx.PushInterface(std::make_shared<AccountNotifierService>());
                }
                return svc_result::kSuccess;
            }
            case 101: {  // acc:u0 GetBaasAccountManagerForApplication; acc:u1/su GetUserStateChangeNotifier
                if (is_system_service_) {
                    return ctx.PushInterface(std::make_shared<AccountNotifierService>());
                }
                return ctx.PushInterface(std::make_shared<AccountManagerService>("IManagerForApplication"));
            }
            case 102: {  // GetBaasAccountManagerForSystemService(Uid) -> IManagerForSystemService
                return ctx.PushInterface(std::make_shared<AccountManagerService>("IManagerForSystemService"));
            }
            case 103:    // GetBaasUserAvailabilityChangeNotifier -> INotifier
            case 104: {  // GetProfileUpdateNotifier(Uid) -> INotifier
                return ctx.PushInterface(std::make_shared<AccountNotifierService>());
            }
            case 105: {  // CheckNetworkServiceAvailabilityAsync -> IAsyncContext
                return ctx.PushInterface(std::make_shared<AccountAsyncContextService>());
            }
            case 110:  // StoreSaveDataThumbnail
            case 111:  // ClearSaveDataThumbnail
            case 112:  // LoadSaveDataThumbnail
            case 160:  // InitializeApplicationInfoV2
            case 200:  // BeginUserRegistration
            case 201:  // CompleteUserRegistration
            case 202:  // CancelUserRegistration
            case 203:  // DeleteUser
            case 204:  // SetUserPosition
            case 206:  // CompleteUserRegistrationForcibly
            case 299:  // SuspendBackgroundDaemon
                return svc_result::kSuccess;
            case 113: {  // GetSaveDataThumbnailExistence -> bool
                ctx.resp.Push<u8>(0);
                return svc_result::kSuccess;
            }
            case 130:  // LoadOpenContext
                return ctx.PushInterface(std::make_shared<AccountManagerService>("IManagerForApplication"));
            case 140: {  // acc:u0 InitializeApplicationInfoRestricted; acc:u1/su ListQualifiedUsers
                if (is_system_service_) {
                    write_single_uid();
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
            case 205: {  // GetProfileEditor(Uid) -> IProfileEditor
                return ctx.PushInterface(std::make_shared<AccountProfileService>(services_, uid, true));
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
    kernel.RegisterService("time:u", [&kernel]() { return std::make_shared<TimeStaticService>(kernel, "time:u"); });
    kernel.RegisterService("acc:u0", [&services]() {
        return std::make_shared<AccountService>(services, "acc:u0", false);
    });

    if (services.AllowSystemAppletServices()) {
        kernel.RegisterService("set:sys", [&services]() { return std::make_shared<SetSysService>(services); });
        kernel.RegisterService("time:s", [&kernel]() { return std::make_shared<TimeStaticService>(kernel, "time:s"); });
        kernel.RegisterService("time:a", [&kernel]() { return std::make_shared<TimeStaticService>(kernel, "time:a"); });
        kernel.RegisterService("time:r", [&kernel]() { return std::make_shared<TimeStaticService>(kernel, "time:r"); });
        kernel.RegisterService("acc:u1", [&services]() {
            return std::make_shared<AccountService>(services, "acc:u1", true);
        });
        kernel.RegisterService("acc:su", [&services]() {
            return std::make_shared<AccountService>(services, "acc:su", true);
        });
    }
}

}  // namespace wasmnx::runtime
