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

struct FirmwareVersionStruct {
    u8 major = 18;
    u8 minor = 1;
    u8 micro = 0;
    u8 pad0 = 0;
    u8 rev_major = 0;
    u8 rev_minor = 0;
    u8 pad1[2]{};
    char platform[0x20] = "NX";
    char version_hash[0x40] = "wasmnx0000000000000000000000000000000000";
    char display_version[0x18] = "18.1.0";
    char display_title[0x80] = "Nintendo Switch Firmware 18.1.0";
};
static_assert(sizeof(FirmwareVersionStruct) == 0x100);

class SetSysService final : public IService {
public:
    const char* Name() const override { return "set:sys"; }

    Result HandleCommand(IpcContext& ctx) override {
        switch (ctx.req.command_id) {
            case 3:    // GetFirmwareVersion
            case 4: {  // GetFirmwareVersion2
                FirmwareVersionStruct fv{};
                if (ctx.OutPointerSize(0) > 0) {
                    ctx.WriteOutPointer(&fv, sizeof(fv), 0);
                } else {
                    ctx.WriteOutAutoBuffer(&fv, sizeof(fv), 0);
                }
                return svc_result::kSuccess;
            }
            case 23: {  // GetColorSetId -> i32 (0 = BasicWhite, 1 = BasicBlack)
                ctx.resp.Push<i32>(color_set_id_);
                return svc_result::kSuccess;
            }
            case 24: {  // SetColorSetId
                color_set_id_ = ctx.req.ReadArgOr<i32>(0, 0);
                return svc_result::kSuccess;
            }
            case 35: {  // GetVibrationMasterVolume -> f32
                ctx.resp.Push<f32>(1.0f);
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
            case 53: {  // GetDeviceTimeZoneLocationName -> char[0x24]
                char tz[0x24] = "UTC";
                ctx.resp.raw_data.insert(ctx.resp.raw_data.end(), tz, tz + sizeof(tz));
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
            default:
                return svc_result::kSuccess;
        }
    }

private:
    i32 color_set_id_ = 1;  // Dark theme
};

// ============================================================================
// time:u / time:s / time:a / time:r
// ============================================================================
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
// acc:u0 / acc:u1
// ============================================================================
struct AccountProfileBase {
    std::array<u8, 16> uid{};
    u64 last_edit_timestamp = 0;
    char nickname[32] = "WasmNX";
};
static_assert(sizeof(AccountProfileBase) == 0x38);

class AccountProfileService final : public IService {
public:
    explicit AccountProfileService(std::array<u8, 16> uid) : uid_(uid) {}
    const char* Name() const override { return "IProfile"; }

    Result HandleCommand(IpcContext& ctx) override {
        switch (ctx.req.command_id) {
            case 0: {  // Get -> out ProfileBase + OutPointer(0x80 UserData)
                AccountProfileBase base{};
                base.uid = uid_;
                ctx.resp.Push(base);
                std::array<u8, 0x80> user_data{};
                ctx.WriteOutPointer(user_data.data(), user_data.size(), 0);
                return svc_result::kSuccess;
            }
            case 1: {  // GetBase -> out ProfileBase
                AccountProfileBase base{};
                base.uid = uid_;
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
            default:
                return svc_result::kSuccess;
        }
    }

private:
    std::array<u8, 16> uid_;
};

class AccountManagerForAppService final : public IService {
public:
    const char* Name() const override { return "IManagerForApplication"; }

    Result HandleCommand(IpcContext& ctx) override {
        switch (ctx.req.command_id) {
            case 0:  // CheckAvailability
            case 160:  // StoreOpenContext
                return svc_result::kSuccess;
            case 1:  // GetAccountId -> u64
                ctx.resp.Push<u64>(0x0000000100000001ULL);
                return svc_result::kSuccess;
            case 130: {  // GetNintendoAccountUserResourceCacheForApplication
                ctx.resp.Push<u64>(0x0000000100000001ULL);
                std::array<u8, 0x68> cache{};
                ctx.WriteOutPointer(cache.data(), cache.size(), 0);
                return svc_result::kSuccess;
            }
            default:
                return svc_result::kSuccess;
        }
    }
};

class AccountService final : public IService {
public:
    explicit AccountService(HorizonServices& services) : services_(services) {}
    const char* Name() const override { return "acc:u0"; }

    Result HandleCommand(IpcContext& ctx) override {
        auto uid = services_.DefaultUserId();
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
            case 131:  // ListOpenContextStoredUsers
            case 141: {  // ListQualifiedUsers
                // Write default UID into C pointer buffer (16 bytes per UID, rest zeroed)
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
                return svc_result::kSuccess;
            }
            case 4:    // GetLastOpenedUser -> Uid (16 bytes)
            case 51: { // TrySelectUserWithoutInteraction -> Uid (16 bytes)
                ctx.resp.raw_data.insert(ctx.resp.raw_data.end(), uid.begin(), uid.end());
                return svc_result::kSuccess;
            }
            case 5: {  // GetProfile(Uid) -> IProfile
                return ctx.PushInterface(std::make_shared<AccountProfileService>(uid));
            }
            case 50: {  // IsUserRegistrationRequestPermitted -> bool
                ctx.resp.Push<u8>(1);
                return svc_result::kSuccess;
            }
            case 100:  // InitializeApplicationInfo
            case 140:  // InitializeApplicationInfoRestricted
            case 160:  // InitializeApplicationInfoV2
            case 110:  // StoreSaveDataThumbnail
            case 111:  // ClearSaveDataThumbnail
                return svc_result::kSuccess;
            case 101:  // GetBaasAccountManagerForApplication / GetManagerForApplication
            case 130:  // LoadOpenContext
                return ctx.PushInterface(std::make_shared<AccountManagerForAppService>());
            case 150: {  // IsUserAccountSwitchLocked -> bool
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

}  // namespace

void RegisterApmSetTimeAccServices(HorizonKernel& kernel, HorizonServices& services) {
    kernel.RegisterService("apm", [&services]() { return std::make_shared<ApmManagerService>(services); });
    kernel.RegisterService("apm:p", [&services]() { return std::make_shared<ApmManagerService>(services); });
    kernel.RegisterService("set", [&services]() { return std::make_shared<SetService>(services); });
    kernel.RegisterService("time:u", [&kernel]() { return std::make_shared<TimeStaticService>(kernel, "time:u"); });
    kernel.RegisterService("acc:u0", [&services]() { return std::make_shared<AccountService>(services); });

    if (services.AllowSystemAppletServices()) {
        kernel.RegisterService("set:sys", []() { return std::make_shared<SetSysService>(); });
        kernel.RegisterService("time:s", [&kernel]() { return std::make_shared<TimeStaticService>(kernel, "time:s"); });
        kernel.RegisterService("time:a", [&kernel]() { return std::make_shared<TimeStaticService>(kernel, "time:a"); });
        kernel.RegisterService("time:r", [&kernel]() { return std::make_shared<TimeStaticService>(kernel, "time:r"); });
        kernel.RegisterService("acc:u1", [&services]() { return std::make_shared<AccountService>(services); });
    }
}

}  // namespace wasmnx::runtime
