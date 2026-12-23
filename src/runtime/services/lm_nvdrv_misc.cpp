#include "runtime/services/services.hpp"
#include "runtime/ldn/virtual_network.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <string>
#include <unordered_map>

#ifdef WASMNX_HAS_LIBOPUS
#include <opus.h>
#include <opus_multistream.h>
#endif

namespace wasmnx::runtime {

namespace {

// ============================================================================
// lm (Nintendo SDK nn::diag binary log packet decoder)
// ============================================================================
class LmLoggerService final : public IService {
public:
    const char* Name() const override { return "lm::ILogger"; }

    Result HandleCommand(IpcContext& ctx) override {
        switch (ctx.req.command_id) {
            case 0: {  // Log(InAutoBuffer packet)
                auto pkt = ctx.ReadInAutoBuffer(0);
                DecodeAndLogPacket(ctx.kernel, pkt);
                return svc_result::kSuccess;
            }
            case 1:  // SetDestination
                return svc_result::kSuccess;
            default:
                return svc_result::kSuccess;
        }
    }

private:
    static void DecodeAndLogPacket(HorizonKernel& kernel, const std::vector<u8>& pkt) {
        // nn::diag::detail::LogPacketHeader is 24 bytes:
        // u64 pid, u64 tid, u8 flags, u8 pad, u8 severity, u8 verbosity, u32 payload_size
        if (pkt.size() < 24) return;
        std::size_t off = 24;
        std::string text;
        std::string module_name;
        std::string func_name;

        while (off + 2 <= pkt.size()) {
            u8 key = pkt[off++];
            u8 len = pkt[off++];
            if (off + len > pkt.size()) break;
            std::string_view val(reinterpret_cast<const char*>(pkt.data() + off), len);
            off += len;

            switch (key) {
                case 2: text.append(val); break;        // TextLog
                case 5: func_name = std::string(val); break;
                case 6: module_name = std::string(val); break;
                default: break;
            }
        }

        if (!text.empty()) {
            std::string line = "[lm]";
            if (!module_name.empty()) {
                line += "[" + module_name + "]";
            }
            if (!func_name.empty()) {
                line += " " + func_name + ":";
            }
            line += " " + text;
            kernel.AppendLog(line);
        }
    }
};

class LmService final : public IService {
public:
    const char* Name() const override { return "lm"; }

    Result HandleCommand(IpcContext& ctx) override {
        switch (ctx.req.command_id) {
            case 0:  // OpenLogger
                return ctx.PushInterface(std::make_shared<LmLoggerService>());
            default:
                return svc_result::kSuccess;
        }
    }
};

// ============================================================================
// nvdrv / nvdrv:a / nvdrv:s / nvdrv:t (real Host1x/NVDEC/VIC/nvmap + GPU stub)
// ============================================================================
class NvDrvService final : public IService {
public:
    NvDrvService(const char* name, HorizonServices& services)
        : name_(name), services_(services), event_(KEventPair::Create(true)) {}
    const char* Name() const override { return name_; }

    Result HandleCommand(IpcContext& ctx) override {
        switch (ctx.req.command_id) {
            case 0: {  // Open(InBuf path) -> out i32 fd, out u32 nv_result
                std::string dev = ctx.ReadInPath(0);
                i32 fd = next_fd_++;
                open_fds_[fd] = std::move(dev);
                ctx.resp.Push<i32>(fd);
                ctx.resp.Push<u32>(0);  // NvResult::Success
                return svc_result::kSuccess;
            }
            case 1:    // Ioctl -> out u32 nv_result
            case 11:   // Ioctl2 -> out u32 nv_result
            case 12: { // Ioctl3 -> out u32 nv_result
                const i32 fd = ctx.req.ReadArgOr<i32>(0, -1);
                const u32 ioctl_cmd = ctx.req.ReadArgOr<u32>(4, 0);
                auto in_buf = ctx.ReadInAutoBuffer(0);
                const u64 out_sz = ctx.OutAutoBufferSize(0);

                auto it = open_fds_.find(fd);
                if (it != open_fds_.end() && video::VideoSubsystem::HandlesDevicePath(it->second)) {
                    const std::size_t arg_sz = std::max<std::size_t>(in_buf.size(), static_cast<std::size_t>(out_sz));
                    std::vector<u8> args(arg_sz, 0);
                    if (!in_buf.empty()) {
                        std::memcpy(args.data(), in_buf.data(), in_buf.size());
                    }

                    std::vector<u8> inline_in;
                    if (ctx.req.command_id == 11) {
                        if (ctx.req.send_buffers.size() > 1 && ctx.req.send_buffers[1].size > 0) {
                            inline_in = ctx.ReadInBuffer(1);
                        } else if (ctx.req.send_statics.size() > 1 && ctx.req.send_statics[1].size > 0) {
                            inline_in = ctx.ReadInPointer(1);
                        } else if (!ctx.req.send_buffers.empty() && ctx.req.send_buffers[0].size > 0 &&
                                   !ctx.req.send_statics.empty() && ctx.req.send_statics[0].size > 0) {
                            inline_in = ctx.ReadInPointer(0);
                        }
                    }

                    std::vector<u8> inline_out;
                    u64 inline_out_sz = 0;
                    if (ctx.req.command_id == 12) {
                        inline_out_sz = ctx.OutAutoBufferSize(1);
                        if (inline_out_sz > 0) {
                            inline_out.assign(static_cast<std::size_t>(inline_out_sz), 0);
                        }
                    }

                    const u32 nv_res = services_.Video().HandleIoctl(
                        it->second, ioctl_cmd, args.data(), args.size(), inline_in, inline_out);

                    if (out_sz > 0 && !args.empty()) {
                        ctx.WriteOutAutoBuffer(args.data(),
                                               std::min<std::size_t>(args.size(), static_cast<std::size_t>(out_sz)), 0);
                    }
                    if (ctx.req.command_id == 12 && !inline_out.empty()) {
                        ctx.WriteOutAutoBuffer(inline_out.data(), inline_out.size(), 1);
                    }
                    ctx.resp.Push<u32>(nv_res);
                    return svc_result::kSuccess;
                }

                // Existing GPU/unknown device passthrough stub (keeps NVN/Sonic Mania unaffected)
                if (out_sz > 0) {
                    std::vector<u8> out(static_cast<std::size_t>(out_sz), 0);
                    if (!in_buf.empty()) {
                        std::memcpy(out.data(), in_buf.data(), std::min(in_buf.size(), out.size()));
                    }
                    ctx.WriteOutAutoBuffer(out.data(), out.size(), 0);
                }
                ctx.resp.Push<u32>(0);
                return svc_result::kSuccess;
            }
            case 2: {  // Close(i32 fd) -> out u32 nv_result
                i32 fd = ctx.req.ReadArgOr<i32>(0);
                open_fds_.erase(fd);
                ctx.resp.Push<u32>(0);
                return svc_result::kSuccess;
            }
            case 3:    // Initialize -> out u32 nv_result
            case 5:    // MapSharedMem -> out u32 nv_result
            case 7:    // SetAruidWithoutCheck -> out u32 nv_result
            case 8:    // SetAruid -> out u32 nv_result
            case 10: { // InitializeDevtools -> out u32 nv_result
                ctx.resp.Push<u32>(0);
                return svc_result::kSuccess;
            }
            case 4: {  // QueryEvent(i32 fd, u32 event_id) -> out u32 nv_result, CopyHandle event
                ctx.resp.Push<u32>(0);
                return ctx.PushCopyHandle(event_.readable);
            }
            case 6: {  // GetStatus -> NvStatus(0x20 bytes) + nv_result(4)
                ctx.resp.PushZero(0x20);
                ctx.resp.Push<u32>(0);
                return svc_result::kSuccess;
            }
            case 9:   // DumpStatus
            case 13:  // SetGraphicsFirmwareMemoryMarginEnabled
                return svc_result::kSuccess;
            default:
                ctx.resp.Push<u32>(0);
                return svc_result::kSuccess;
        }
    }

private:
    const char* name_;
    HorizonServices& services_;
    i32 next_fd_ = 1;
    std::unordered_map<i32, std::string> open_fds_;
    KEventPair event_;
};

// ============================================================================
// aoc:u (Add-On Content / DLC stub)
// ============================================================================
class AocService final : public IService {
public:
    AocService() : changed_event_(KEventPair::Create(false)) {}
    const char* Name() const override { return "aoc:u"; }

    Result HandleCommand(IpcContext& ctx) override {
        switch (ctx.req.command_id) {
            case 2:  // CountAddOnContent
            case 3:  // ListAddOnContent
                ctx.resp.Push<i32>(0);
                return svc_result::kSuccess;
            case 8:  // GetAddOnContentListChangedEvent
            case 10: // GetAddOnContentListChangedEventWithProcessId
                return ctx.PushCopyHandle(changed_event_.readable);
            default:
                return svc_result::kSuccess;
        }
    }

private:
    KEventPair changed_event_;
};

// ============================================================================
// pctl / pctl:a / pctl:s / pctl:r (Parental Controls, Eden FW 20+ layout)
// ============================================================================
class PctlSessionService final : public IService {
public:
    PctlSessionService()
        : sync_event_(KEventPair::Create(false)),
          play_timer_event_(KEventPair::Create(false)),
          unlinked_event_(KEventPair::Create(false)),
          ext_play_timer_event_(KEventPair::Create(false)),
          error_ctx_event_(KEventPair::Create(false)) {}
    const char* Name() const override { return "IParentalControlService"; }

    Result HandleCommand(IpcContext& ctx) override {
        switch (ctx.req.command_id) {
            case 1:      // Initialize
            case 1001:   // CheckFreeCommunicationPermission
            case 1002:   // ConfirmLaunchApplicationPermission
            case 1003:   // ConfirmResumeApplicationPermission
            case 1004:   // ConfirmSnsPostPermission
            case 1005:   // ConfirmSystemSettingsPermission
            case 1007:   // RevertRestrictionTemporaryUnlocked
            case 1008:   // EnterRestrictedSystemSettings
            case 1009:   // LeaveRestrictedSystemSettings
            case 1011:   // RevertRestrictedSystemSettingsEntered
            case 1013:   // ConfirmStereoVisionPermission
            case 1014:   // ConfirmPlayableApplicationVideoOld
            case 1015:   // ConfirmPlayableApplicationVideo
            case 1016:   // ConfirmShowNewsPermission
            case 1017:   // EndFreeCommunication
            case 1018:   // IsFreeCommunicationAvailable (returns Result only)
            case 1019:   // ConfirmLaunchApplicationPermission (v2)
            case 1020:   // ConfirmLaunchSharedApplicationPermission (20.0.0+)
            case 1021:   // TryBeginFreeCommunicationForStreamPlay (21.0.0+)
            case 1022:   // EndFreeCommunicationForStreamPlay (21.0.0+)
            case 1033:   // SetSafetyLevel
            case 1036:   // SetCustomSafetyLevelSettings
            case 1038:   // SetDefaultRatingOrganization
            case 1042:   // AddToFreeCommunicationApplicationList
            case 1043:   // DeleteSettings
            case 1045:   // UpdateFreeCommunicationApplicationList
            case 1046:   // DisableFeaturesForReset
            case 1047:   // NotifyApplicationDownloadStarted
            case 1048:   // NotifyNetworkProfileCreated
            case 1049:   // ResetFreeCommunicationApplicationList
            case 1050:   // AddToFreeCommunicationApplicationList (20.0.0+)
            case 1051:   // NotifyApplicationDownloadStarted (20.0.0+)
            case 1063:   // SetStereoVisionRestriction
            case 1064:   // ResetConfirmedStereoVisionPermission
            case 1451:   // StartPlayTimer
            case 1452:   // StopPlayTimer
            case 1471:   // NotifyWrongPinCodeInputManyTimes
            case 1472:   // CancelNetworkRequest
            case 1474:   // ClearUnlinkedEvent
            case 1601:   // DisableAllFeatures
            case 1602:   // PostEnableAllFeatures
            case 1941:   // DeletePairing
            case 1951:   // SetPlayTimerSettingsForDebug
            case 1953:   // SetPlayTimerAlarmDisabledForDebug
            case 195101: // SetPlayTimerSettings (18.0.0+)
            case 2024:   // RollbackCopyPairing
                return svc_result::kSuccess;

            // Boolean queries that MUST return false (0) when parental controls are off
            case 1006:   // IsRestrictionTemporaryUnlocked -> bool(false)
            case 1010:   // IsRestrictedSystemSettingsEntered -> bool(false)
            case 1031:   // IsRestrictionEnabled -> bool(false)
            case 1062:   // GetStereoVisionRestriction -> bool(false)
            case 1403:   // IsPairingActive -> bool(false)
            case 1453:   // IsPlayTimerEnabled -> bool(false)
            case 1455:   // IsRestrictedByPlayTimer -> bool(false)
            case 1458:   // IsPlayTimerAlarmDisabled -> bool(false)
            case 1603:   // IsAllFeaturesDisabled -> bool(false)
            case 1954:   // IsBedtimeAlarmEnabled -> bool(false)
            case 2023:   // IsFromPairingActiveDevice -> bool(false)
                ctx.resp.Push<u8>(0);
                return svc_result::kSuccess;

            case 1061:   // ConfirmStereoVisionRestrictionConfigurable -> ResultNoRestrictionEnabled (142, 181)
                return Result(142, 181);

            case 1065:   // IsStereoVisionPermitted -> bool(true)
                ctx.resp.Push<u8>(1);
                return svc_result::kSuccess;

            case 1012:   // GetRestrictedFeatures -> u32(0)
            case 1032:   // GetSafetyLevel -> u32(0)
            case 1037:   // GetDefaultRatingOrganization -> u32(0)
            case 1039:   // GetFreeCommunicationApplicationListCount -> s32(0)
            case 1206:   // GetPinCodeLength -> s32(0)
            case 1424:   // GetAccountState -> u32(0)
            case 1956:   // GetBedtimeAlarmTimeHour -> u32(0)
            case 1957:   // GetBedtimeAlarmTimeMinute -> u32(0)
                ctx.resp.Push<u32>(0);
                return svc_result::kSuccess;

            case 1035: { // GetCurrentSettings -> RestrictionSettings (3 bytes, all 0)
                ctx.resp.Push<u8>(0);  // rating_age
                ctx.resp.Push<u8>(0);  // sns_post_restriction
                ctx.resp.Push<u8>(0);  // free_communication_restriction
                return svc_result::kSuccess;
            }

            case 1406:   // GetSettingsLastUpdated -> i64(0)
            case 1426:   // GetPostEventInterval -> i64(0)
            case 1955:   // GetBedtimeAlarmTime -> (u32 hour, u32 minute)
                ctx.resp.Push<u64>(0);
                return svc_result::kSuccess;

            case 1432:   // GetSynchronizationEvent -> CopyHandle
                return ctx.PushCopyHandle(sync_event_.readable);

            case 1454:   // GetPlayTimerRemainingTime -> s32(INT32_MAX)
                ctx.resp.Push<i32>(0x7FFFFFFF);
                return svc_result::kSuccess;

            case 1456: { // GetPlayTimerSettingsOld -> PlayTimerSettingsOld (0x34 bytes)
                std::array<u8, 0x34> settings{};
                if (ctx.OutAutoBufferSize(0) >= settings.size()) {
                    ctx.WriteOutAutoBuffer(settings.data(), settings.size(), 0);
                } else {
                    ctx.resp.PushZero(settings.size());
                }
                return svc_result::kSuccess;
            }

            case 145601: { // GetPlayTimerSettings (18.0.0+/21.0.0+) -> PlayTimerSettings (0x44 bytes)
                std::array<u8, 0x44> settings{};
                if (ctx.OutAutoBufferSize(0) >= settings.size()) {
                    ctx.WriteOutAutoBuffer(settings.data(), settings.size(), 0);
                } else {
                    ctx.resp.PushZero(settings.size());
                }
                return svc_result::kSuccess;
            }

            case 1457:   // GetPlayTimerEventToRequestSuspension -> CopyHandle
                return ctx.PushCopyHandle(play_timer_event_.readable);

            case 1459:   // GetPlayTimerRemainingTimeDisplayInfo (0x18 bytes, state = 7 NotConfigured!)
            case 1460: { // Unknown1460 (0x18 bytes, state = 7 NotConfigured!)
                // CRITICAL: PlayTimerDisplayState::TimesUp == 0, NotConfigured == 7.
                // Returning 0 triggers a spurious "Time's Up" popup on Home Menu boot!
                ctx.resp.Push<u64>(7u);  // byte 0 = PlayTimerDisplayState::NotConfigured (7), 7 bytes pad
                ctx.resp.Push<u64>(0);   // unknown_08
                ctx.resp.Push<u64>(0);   // remaining_time
                return svc_result::kSuccess;
            }

            case 1473:   // GetUnlinkedEvent -> CopyHandle
                return ctx.PushCopyHandle(unlinked_event_.readable);

            case 1475:   // GetExtendedPlayTimerEvent (18.0.0+) -> CopyHandle
                return ctx.PushCopyHandle(ext_play_timer_event_.readable);

            case 3001:   // GetErrorContextChangedEvent (20.0.0+) -> CopyHandle
                return ctx.PushCopyHandle(error_ctx_event_.readable);

            default:
                return svc_result::kSuccess;
        }
    }

private:
    KEventPair sync_event_;
    KEventPair play_timer_event_;
    KEventPair unlinked_event_;
    KEventPair ext_play_timer_event_;
    KEventPair error_ctx_event_;
};

// ============================================================================
// mm:u (nn::mm::detail::IManager - Multimedia clock rate manager)
// ============================================================================
class MmNvService final : public IService {
public:
    const char* Name() const override { return "mm:u"; }

    Result HandleCommand(IpcContext& ctx) override {
        switch (ctx.req.command_id) {
            case 0: {  // InitializeOld(u32 module, u32 fgm_priority, u32 auto_clear_event)
                u32 mod = ctx.req.ReadArgOr<u32>(0, 0);
                module_clocks_.try_emplace(mod, 0u);
                return svc_result::kSuccess;
            }
            case 1: {  // FinalizeOld(u32 module)
                u32 mod = ctx.req.ReadArgOr<u32>(0, 0);
                module_clocks_.erase(mod);
                return svc_result::kSuccess;
            }
            case 2: {  // SetAndWaitOld(u32 module, u32 clock_rate_min, u32 timeout)
                u32 mod = ctx.req.ReadArgOr<u32>(0, 0);
                u32 rate = ctx.req.ReadArgOr<u32>(4, 0);
                module_clocks_[mod] = rate;
                return svc_result::kSuccess;
            }
            case 3: {  // GetOld(u32 module) -> out u32 clock_rate_actual
                u32 mod = ctx.req.ReadArgOr<u32>(0, 0);
                u32 rate = 0;
                if (auto it = module_clocks_.find(mod); it != module_clocks_.end()) {
                    rate = it->second;
                }
                ctx.resp.Push<u32>(rate);
                return svc_result::kSuccess;
            }
            case 4: {  // Initialize(u32 module, u32 fgm_priority, u32 auto_clear_event) -> out u32 request_id
                u32 mod = ctx.req.ReadArgOr<u32>(0, 0);
                u32 id = next_id_++;
                sessions_[id] = {mod, 0u};
                ctx.resp.Push<u32>(id);
                return svc_result::kSuccess;
            }
            case 5: {  // Finalize(u32 request_id)
                u32 id = ctx.req.ReadArgOr<u32>(0, 0);
                sessions_.erase(id);
                return svc_result::kSuccess;
            }
            case 6: {  // SetAndWait(u32 request_id, u32 clock_rate_min, u32 timeout)
                u32 id = ctx.req.ReadArgOr<u32>(0, 0);
                u32 rate = ctx.req.ReadArgOr<u32>(4, 0);
                if (auto it = sessions_.find(id); it != sessions_.end()) {
                    it->second.second = rate;
                    module_clocks_[it->second.first] = rate;
                }
                return svc_result::kSuccess;
            }
            case 7: {  // Get(u32 request_id) -> out u32 clock_rate_actual
                u32 id = ctx.req.ReadArgOr<u32>(0, 0);
                u32 rate = 0;
                if (auto it = sessions_.find(id); it != sessions_.end()) {
                    rate = it->second.second;
                }
                ctx.resp.Push<u32>(rate);
                return svc_result::kSuccess;
            }
            default:
                return svc_result::kSuccess;
        }
    }

private:
    u32 next_id_ = 1;
    std::unordered_map<u32, u32> module_clocks_;
    std::unordered_map<u32, std::pair<u32, u32>> sessions_;
};

class PctlFactoryService final : public IService {
public:
    const char* Name() const override { return "pctl:a"; }

    Result HandleCommand(IpcContext& ctx) override {
        switch (ctx.req.command_id) {
            case 0:  // CreateService
            case 1:  // CreateServiceEx
                return ctx.PushInterface(std::make_shared<PctlSessionService>());
            default:
                return svc_result::kSuccess;
        }
    }
};

// ============================================================================
// prepo:u (Play Report stub) & generic permissive stubs
// ============================================================================
class GenericStubService final : public IService {
public:
    explicit GenericStubService(const char* name) : name_(name) {}
    const char* Name() const override { return name_; }

    Result HandleCommand(IpcContext&) override {
        return svc_result::kSuccess;
    }

private:
    const char* name_;
};

class NifmNetworkProfileService final : public IService {
public:
    explicit NifmNetworkProfileService(std::array<u8, 16> uuid) : uuid_(uuid) {}
    const char* Name() const override { return "nifm::INetworkProfile"; }

    Result HandleCommand(IpcContext& ctx) override {
        switch (ctx.req.command_id) {
            case 0:  // Update(InPointer 0x17C) -> Uuid(16B)
            case 1:  // PersistOld(Uuid) -> Uuid(16B)
            case 2:  // Persist -> Uuid(16B)
                ctx.resp.raw_data.insert(ctx.resp.raw_data.end(), uuid_.begin(), uuid_.end());
                return svc_result::kSuccess;
            default:
                return svc_result::kSuccess;
        }
    }

private:
    std::array<u8, 16> uuid_{};
};

class NifmRequestService final : public IService {
public:
    explicit NifmRequestService(u32 preset = 2u)
        : preset_(preset),
          event1_(KEventPair::Create(false)),
          event2_(KEventPair::Create(false)) {}

    const char* Name() const override { return "nifm::IRequest"; }

    Result HandleCommand(IpcContext& ctx) override {
        switch (ctx.req.command_id) {
            case 0: {  // GetRequestState -> u32 (1 = Error/Unaccepted, 2 = OnHold, 3 = Accepted)
                ctx.resp.Push<u32>(state_);
                return svc_result::kSuccess;
            }
            case 1: {  // GetResult
                return result_;
            }
            case 2: {  // GetSystemEventReadableHandles -> (CopyHandle ev1, CopyHandle ev2)
                Result r = ctx.PushCopyHandle(event1_.readable);
                if (r.IsFailure()) return r;
                return ctx.PushCopyHandle(event2_.readable);
            }
            case 3: {  // Cancel
                state_ = 1u;
                result_ = Result{110, 112};  // NifmResult::Canceled
                if (event1_.writable) event1_.writable->Signal();
                return svc_result::kSuccess;
            }
            case 4: {  // Submit
                // Scan, local, and None presets succeed immediately so Wi-Fi scanning works;
                // Internet presets fail immediately with NetworkNotFound (never stall in OnHold).
                const bool is_internet_preset =
                    (preset_ == 0u || preset_ == 1u || preset_ == 3u ||
                     (preset_ >= 6u && preset_ <= 10u) || preset_ == 15u || preset_ == 16u);
                if (!is_internet_preset) {
                    state_ = 3u;  // Accepted
                    result_ = svc_result::kSuccess;
                } else {
                    state_ = 1u;  // Error / Unaccepted
                    result_ = Result{110, 1100};  // NifmResult::NetworkNotFound
                }
                if (event1_.writable) event1_.writable->Signal();
                return svc_result::kSuccess;
            }
            case 6: {  // SetRequirementPreset(u32 preset)
                preset_ = ctx.req.ReadArgOr<u32>(0, preset_);
                return svc_result::kSuccess;
            }
            case 5:   // SetRequirement
            case 8:   // SetPriority
            case 9:   // SetNetworkProfileId
            case 10:  // SetRejectable
            case 11:  // SetConnectionConfirmationOption
            case 12:  // SetPersistent
            case 13:  // SetInstant
            case 14:  // SetSustainable
            case 15:  // SetRawPriority
            case 16:  // SetGreedy
            case 17:  // SetSharable
            case 18:  // SetRequirementByRevision
            case 23:  // SetKeptInSleep
            case 24:  // RegisterSocketDescriptor
            case 25:  // UnregisterSocketDescriptor
                return svc_result::kSuccess;
            case 20: {  // GetRevision -> u32
                ctx.resp.Push<u32>(0);
                return svc_result::kSuccess;
            }
            case 21: {  // GetAppletInfo(u32 theme_color, OutMapAlias) -> ErrorHandlingFailure when offline
                return Result{110, 180};  // NifmResult::ErrorHandlingFailure
            }
            case 22: {  // GetAdditionalInfo(OutAutoSelect 0x410B) -> u32 size
                ctx.resp.Push<u32>(0);
                return svc_result::kSuccess;
            }
            case 26: {  // GetNetworkAccessStatus (FW 21.0+) -> OutPointer 0x100B
                std::array<u8, 0x100> status{};
                if (ctx.OutPointerSize(0) > 0) {
                    ctx.WriteOutPointer(status.data(),
                                        std::min<std::size_t>(status.size(), static_cast<std::size_t>(ctx.OutPointerSize(0))), 0);
                } else if (ctx.OutAutoBufferSize(0) > 0) {
                    ctx.WriteOutAutoBuffer(status.data(),
                                           std::min<std::size_t>(status.size(), static_cast<std::size_t>(ctx.OutAutoBufferSize(0))), 0);
                }
                return svc_result::kSuccess;
            }
            default:
                return svc_result::kSuccess;
        }
    }

private:
    u32 preset_ = 2u;
    u32 state_ = 1u;  // 1 = NotSubmitted / Error
    Result result_{110, 101};
    KEventPair event1_;
    KEventPair event2_;
};

class NifmScanRequestService final : public IService {
public:
    NifmScanRequestService() : done_event_(KEventPair::Create(true)) {}
    const char* Name() const override { return "nifm::IScanRequest"; }

    Result HandleCommand(IpcContext& ctx) override {
        switch (ctx.req.command_id) {
            case 0:  // Submit
                if (done_event_.writable) done_event_.writable->Signal();
                return svc_result::kSuccess;
            case 1:  // IsProcessing -> bool(false)
                ctx.resp.Push<u8>(0);
                return svc_result::kSuccess;
            case 2:  // GetResult
            case 4:  // SetChannels
            case 5:  // Cancel
                return svc_result::kSuccess;
            case 3:  // GetSystemEventReadableHandle -> CopyHandle (signaled)
                return ctx.PushCopyHandle(done_event_.readable);
            default:
                return svc_result::kSuccess;
        }
    }

private:
    KEventPair done_event_;
};

class NifmGeneralService final : public IService {
public:
    NifmGeneralService() : telemetry_event_(KEventPair::Create(false)) {}
    const char* Name() const override { return "nifm::IGeneralService"; }

    Result HandleCommand(IpcContext& ctx) override {
        switch (ctx.req.command_id) {
            case 1: {  // GetClientId -> writes u32(1) to OutPointer(0) (OutAutoBuffer fallback)
                const u32 client_id = 1u;
                if (ctx.OutPointerSize(0) >= sizeof(u32)) {
                    ctx.WriteOutPointer(&client_id, sizeof(client_id), 0);
                } else if (ctx.OutAutoBufferSize(0) >= sizeof(u32)) {
                    ctx.WriteOutAutoBuffer(&client_id, sizeof(client_id), 0);
                } else {
                    ctx.resp.Push<u32>(client_id);
                }
                return svc_result::kSuccess;
            }
            case 2:  // CreateScanRequest -> IScanRequest
                return ctx.PushInterface(std::make_shared<NifmScanRequestService>());
            case 4: {  // CreateRequest(u32 preset) -> IRequest
                const u32 preset = ctx.req.ReadArgOr<u32>(0, 2u);
                return ctx.PushInterface(std::make_shared<NifmRequestService>(preset));
            }
            case 5:   // GetCurrentNetworkProfile -> NotConnected when offline
            case 15:  // GetCurrentIpConfigInfo -> NotConnected when offline
            case 36:  // GetCurrentAccessPoint -> NotConnected when offline
                return Result{110, 106};  // NifmResult::NotConnected
            case 6: {  // EnumerateNetworkInterfaces(u32 filter) -> (i32 count, OutAutoSelect 8B SfNetworkInterfaceInfo[])
                const u32 filter = ctx.req.ReadArgOr<u32>(0, 0u);
                if (filter == 2u) {
                    // Ethernet only -> none available
                    ctx.resp.Push<i32>(0);
                    return svc_result::kSuccess;
                }
                // FW 23.6.0 SfNetworkInterfaceInfo (8B): [0]=type(1=Wi-Fi), [1..6]=MAC, [7]=available(1)
                const std::array<u8, 8> wifi_iface{1u, 0x02u, 0x57u, 0x4Eu, 0x58u, 0x00u, 0x01u, 1u};
                const u64 cap = ctx.OutAutoBufferSize(0);
                if (cap >= wifi_iface.size()) {
                    ctx.WriteOutAutoBuffer(wifi_iface.data(), wifi_iface.size(), 0);
                    ctx.resp.Push<i32>(1);
                } else {
                    ctx.resp.Push<i32>(0);
                }
                return svc_result::kSuccess;
            }
            case 7:   // EnumerateNetworkProfiles -> i32(0)
            case 11:  // GetScanData -> i32(0)
            case 35:  // GetScanData V2 -> i32(0)
            case 38:  // GetAllowedChannels -> i32(0)
            case 47:  // GetScanData V3 (FW 19.0+/23.6.0) -> i32(0)
                ctx.resp.Push<i32>(0);
                return svc_result::kSuccess;
            case 8: {  // GetNetworkProfile(Uuid 16B) -> OutPointer 0x17CB
                return Result{110, 106};
            }
            case 9: {  // SetNetworkProfile(InPointer 0x17CB) -> Uuid(16B)
                auto in = ctx.ReadInPointer(0);
                if (in.empty()) in = ctx.ReadInAutoBuffer(0);
                std::array<u8, 16> uuid = MakeProfileUuid(in);
                ctx.resp.raw_data.insert(ctx.resp.raw_data.end(), uuid.begin(), uuid.end());
                return svc_result::kSuccess;
            }
            case 10:  // RemoveNetworkProfile(Uuid)
            case 19:  // SetEthernetCommunicationEnabled(bool)
            case 33:  // ConfirmSystemAvailability
                return svc_result::kSuccess;
            case 12:  // GetCurrentIpAddress -> 127.0.0.1
                ctx.resp.Push<u32>(0x0100007Fu);
                return svc_result::kSuccess;
            case 14: {  // CreateTemporaryNetworkProfile(InPointer 0x17CB) -> (Uuid 16B, INetworkProfile)
                auto in = ctx.ReadInPointer(0);
                if (in.empty()) in = ctx.ReadInAutoBuffer(0);
                std::array<u8, 16> uuid = MakeProfileUuid(in);
                ctx.resp.raw_data.insert(ctx.resp.raw_data.end(), uuid.begin(), uuid.end());
                return ctx.PushInterface(std::make_shared<NifmNetworkProfileService>(uuid));
            }
            case 16:  // SetWirelessCommunicationEnabled(bool)
                wireless_enabled_ = (ctx.req.ReadArgOr<u8>(0, 1) != 0);
                return svc_result::kSuccess;
            case 17:  // IsWirelessCommunicationEnabled -> bool (true = Airplane Mode OFF!)
                ctx.resp.Push<u8>(wireless_enabled_ ? 1u : 0u);
                return svc_result::kSuccess;
            case 18: {  // GetInternetConnectionStatus -> offline state so starter offers "Set Up Later"
                struct ConnStatus { u8 type; u8 bars; u8 state; u8 pad; };
                ctx.resp.Push(ConnStatus{0u, 0u, 0u, 0u});
                return svc_result::kSuccess;
            }
            case 20:  // IsEthernetCommunicationEnabled -> false
            case 21:  // IsAnyInternetRequestAccepted -> false
            case 22:  // IsAnyForegroundRequestAccepted -> false
            case 44:  // IsWiredConnectionAvailable -> false
            case 45:  // IsNetworkEmulationFeatureEnabled -> false
                ctx.resp.Push<u8>(0);
                return svc_result::kSuccess;
            case 25:  // GetSsidListVersion -> 16B
                ctx.resp.PushZero(16);
                return svc_result::kSuccess;
            case 27: {  // GetDefaultIpSetting -> OutPointer 0xC2B
                std::array<u8, 0xC2> def_ip{};
                def_ip[0x00] = 1u;  // ip_setting.is_automatic
                def_ip[0x0D] = 1u;  // dns_setting.is_automatic
                const u16 mtu = 1500u;
                std::memcpy(def_ip.data() + 0xC0, &mtu, sizeof(mtu));
                if (ctx.OutPointerSize(0) > 0) {
                    ctx.WriteOutPointer(def_ip.data(),
                                        std::min<std::size_t>(def_ip.size(), static_cast<std::size_t>(ctx.OutPointerSize(0))), 0);
                } else if (ctx.OutAutoBufferSize(0) > 0) {
                    ctx.WriteOutAutoBuffer(def_ip.data(),
                                           std::min<std::size_t>(def_ip.size(), static_cast<std::size_t>(ctx.OutAutoBufferSize(0))), 0);
                }
                return svc_result::kSuccess;
            }
            case 31:  // GetTelemetrySystemEventReadableHandle -> CopyHandle
                return ctx.PushCopyHandle(telemetry_event_.readable);
            default:
                return svc_result::kSuccess;
        }
    }

private:
    std::array<u8, 16> MakeProfileUuid(const std::vector<u8>& in) {
        std::array<u8, 16> uuid{};
        if (in.size() >= 0xD2) {
            std::memcpy(uuid.data(), in.data() + 0xC2, 16);
        }
        bool non_zero = false;
        for (u8 b : uuid) {
            if (b != 0) {
                non_zero = true;
                break;
            }
        }
        if (!non_zero) {
            const u64 id = ++next_profile_id_;
            std::memcpy(uuid.data(), &id, sizeof(id));
            uuid[15] = 0x57u;
        }
        return uuid;
    }

    bool wireless_enabled_ = true;
    u64 next_profile_id_ = 1;
    KEventPair telemetry_event_;
};

class NifmStaticService final : public IService {
public:
    explicit NifmStaticService(const char* name = "nifm:u") : name_(name) {}
    const char* Name() const override { return name_; }

    Result HandleCommand(IpcContext& ctx) override {
        switch (ctx.req.command_id) {
            case 4:  // CreateGeneralServiceOld
            case 5:  // CreateGeneralService
                return ctx.PushInterface(std::make_shared<NifmGeneralService>());
            default:
                return svc_result::kSuccess;
        }
    }

private:
    const char* name_;
};

class SharedFontService final : public IService {
public:
    explicit SharedFontService(HorizonServices& services) : services_(services) {}
    const char* Name() const override { return "pl:u"; }

    Result HandleCommand(IpcContext& ctx) override {
        switch (ctx.req.command_id) {
            case 0: {  // RequestLoad(font_type)
                return svc_result::kSuccess;
            }
            case 1: {  // GetLoadState(font_type) -> u32 (1 = Loaded)
                ctx.resp.Push<u32>(1);
                return svc_result::kSuccess;
            }
            case 2: {  // GetSize(font_type) -> u32
                const u32 type = ctx.req.ReadArgOr<u32>(0, 0);
                const u32 sz = (type < 7) ? services_.SharedFontEntries()[type].size : 0;
                ctx.resp.Push<u32>(sz);
                return svc_result::kSuccess;
            }
            case 3: {  // GetSharedMemoryAddressOffset(font_type) -> u32
                const u32 type = ctx.req.ReadArgOr<u32>(0, 0);
                const u32 off = (type < 7) ? services_.SharedFontEntries()[type].offset : 0;
                ctx.resp.Push<u32>(off);
                return svc_result::kSuccess;
            }
            case 4: {  // GetSharedMemoryNativeHandle -> CopyHandle
                auto shmem = services_.EnsureSharedFontMemory();
                return ctx.PushCopyHandle(std::move(shmem));
            }
            case 5: {  // GetSharedFontInOrderOfPriority(language_code)
                const auto& entries = services_.SharedFontEntries();
                u64 lang_raw = ctx.req.ReadArgOr<u64>(0, 0);
                char lang_buf[9]{};
                std::memcpy(lang_buf, &lang_raw, 8);
                std::string_view lang(lang_buf);

                std::array<u32, 6> order{};
                if (lang == "zh-Hans" || lang == "zh-CN") {
                    order = {5, 1, 2, 0, 3, 4};
                } else if (lang == "zh-Hant" || lang == "zh-TW") {
                    order = {5, 3, 0, 1, 4, 2};
                } else if (lang == "ko") {
                    order = {5, 4, 0, 1, 3, 2};
                } else {
                    order = {5, 0, 1, 3, 4, 2};
                }
                const u32 max_slots = static_cast<u32>(std::min<u64>(
                    {6ULL,
                     ctx.OutAutoBufferSize(0) / sizeof(u32),
                     ctx.OutAutoBufferSize(1) / sizeof(u32),
                     ctx.OutAutoBufferSize(2) / sizeof(u32)}));
                u32 types[6]{};
                u32 offsets[6]{};
                u32 sizes[6]{};
                u32 count = 0;
                for (u32 idx : order) {
                    if (count >= max_slots) break;
                    if (entries[idx].loaded && entries[idx].size > 0) {
                        types[count] = idx;
                        offsets[count] = entries[idx].offset;
                        sizes[count] = entries[idx].size;
                        ++count;
                    }
                }
                const std::size_t bytes = sizeof(u32) * count;
                if (bytes > 0) {
                    ctx.WriteOutAutoBuffer(types, bytes, 0);
                    ctx.WriteOutAutoBuffer(offsets, bytes, 1);
                    ctx.WriteOutAutoBuffer(sizes, bytes, 2);
                }
                ctx.resp.Push<u32>(1);      // loaded flag (padded to u32)
                ctx.resp.Push<u32>(count);
                return svc_result::kSuccess;
            }
            case 6: {  // GetSharedFontInOrderOfPriorityForSystem(language_code)
                const auto& entries = services_.SharedFontEntries();
                u64 lang_raw = ctx.req.ReadArgOr<u64>(0, 0);
                char lang_buf[9]{};
                std::memcpy(lang_buf, &lang_raw, 8);
                std::string_view lang(lang_buf);

                // Horizon OS caps GetSharedFontInOrderOfPriority* at 6 fonts (nn::pl::SharedFontType max 6).
                // Returning 7 fonts pushes index 6 (Korean) past starter's 6-slot MultiScalableFont table.
                const u32 max_slots = static_cast<u32>(std::min<u64>(
                    {6ULL,
                     ctx.OutAutoBufferSize(0) / sizeof(u32),
                     ctx.OutAutoBufferSize(1) / sizeof(u32),
                     ctx.OutAutoBufferSize(2) / sizeof(u32)}));

                const u32 ext_slot = (entries[6].loaded && entries[6].size > 0) ? 6u : 5u;
                std::array<u32, 6> order{};
                if (lang == "zh-Hans" || lang == "zh-CN") {
                    order = {ext_slot, 1, 2, 0, 3, 4};
                } else if (lang == "zh-Hant" || lang == "zh-TW") {
                    order = {ext_slot, 3, 0, 1, 4, 2};
                } else if (lang == "ko") {
                    order = {ext_slot, 4, 0, 1, 3, 2};
                } else {
                    order = {ext_slot, 0, 1, 3, 4, 2};
                }
                u32 types[6]{};
                u32 offsets[6]{};
                u32 sizes[6]{};
                u32 count = 0;
                for (u32 idx : order) {
                    if (count >= max_slots) break;
                    if (idx < 7 && entries[idx].loaded && entries[idx].size > 0) {
                        types[count] = idx;
                        offsets[count] = entries[idx].offset;
                        sizes[count] = entries[idx].size;
                        ++count;
                    }
                }
                const std::size_t bytes = sizeof(u32) * count;
                if (bytes > 0) {
                    ctx.WriteOutAutoBuffer(types, bytes, 0);
                    ctx.WriteOutAutoBuffer(offsets, bytes, 1);
                    ctx.WriteOutAutoBuffer(sizes, bytes, 2);
                }
                ctx.resp.Push<u32>(1);      // loaded flag (padded to u32)
                ctx.resp.Push<u32>(count);
                return svc_result::kSuccess;
            }
            default:
                return svc_result::kSuccess;
        }
    }

private:
    HorizonServices& services_;
};

class BcatUserProgressService final : public IService {
public:
    BcatUserProgressService() : event_(KEventPair::Create(true)) {}
    const char* Name() const override { return "IDeliveryCacheProgressService"; }

    Result HandleCommand(IpcContext& ctx) override {
        switch (ctx.req.command_id) {
            case 0:  // GetEvent -> CopyHandle
                return ctx.PushCopyHandle(event_.readable);
            case 1: {  // GetImpl -> 0x200 bytes (status = 9 Done)
                std::array<u8, 0x200> impl{};
                const i32 status_done = 9;
                std::memcpy(impl.data(), &status_done, sizeof(status_done));
                ctx.WriteOutAutoBuffer(impl.data(), impl.size(), 0);
                return svc_result::kSuccess;
            }
            default:
                return svc_result::kSuccess;
        }
    }

private:
    KEventPair event_;
};

class BcatSubService final : public IService {
public:
    explicit BcatSubService(const char* name) : name_(name) {}
    const char* Name() const override { return name_; }

    Result HandleCommand(IpcContext& ctx) override {
        switch (ctx.req.command_id) {
            case 0:   // CreateFileService (on IDeliveryCacheStorageService) / GetProgress (IBcatService)
                if (std::string_view(name_) == "IDeliveryCacheStorageService") {
                    return ctx.PushInterface(std::make_shared<GenericStubService>("IDeliveryCacheFileService"));
                }
                return svc_result::kSuccess;
            case 1:   // CreateDirectoryService (on IDeliveryCacheStorageService)
                if (std::string_view(name_) == "IDeliveryCacheStorageService") {
                    return ctx.PushInterface(std::make_shared<GenericStubService>("IDeliveryCacheDirectoryService"));
                }
                return svc_result::kSuccess;
            case 10:  // EnumerateDeliveryCacheDirectory -> i32 count = 0
                ctx.resp.Push<i32>(0);
                return svc_result::kSuccess;
            case 10100:  // RequestSyncDeliveryCache
            case 10101:  // RequestSyncDeliveryCacheWithDirectoryName
            case 20100:  // RequestSyncDeliveryCacheWithApplicationId
            case 20101:  // RequestSyncDeliveryCacheWithApplicationIdAndDirectoryName
            case 20300:  // GetDeliveryCacheStorageUpdateNotifier
            case 20301:  // RequestSuspendDeliveryTask
                return ctx.PushInterface(std::make_shared<BcatUserProgressService>());
            default:
                return svc_result::kSuccess;
        }
    }

private:
    const char* name_;
};

class EctxContextRegistrarService final : public IService {
public:
    const char* Name() const override { return "ectx::IContextRegistrar"; }

    Result HandleCommand(IpcContext& ctx) override {
        switch (ctx.req.command_id) {
            case 0: {  // Complete(u32 unk, InBuffer context_bytes) -> out u32 unk
                auto data = ctx.ReadInAutoBuffer(0);
                if (!data.empty()) {
                    std::string printable;
                    printable.reserve(std::min<std::size_t>(data.size(), 160));
                    for (u8 ch : data) {
                        if (ch >= 0x20 && ch <= 0x7e) {
                            printable.push_back(static_cast<char>(ch));
                            if (printable.size() >= 160) break;
                        } else if (!printable.empty() && printable.back() != ' ') {
                            printable.push_back(' ');
                        }
                    }
                    if (printable.size() >= 4) {
                        ctx.kernel.AppendLog("[ectx:aw] " + printable);
                    }
                }
                ctx.resp.Push<u32>(0);
                return svc_result::kSuccess;
            }
            default:
                return svc_result::kSuccess;
        }
    }
};

class EctxWriterService final : public IService {
public:
    explicit EctxWriterService(const char* name) : name_(name) {}
    const char* Name() const override { return name_; }

    Result HandleCommand(IpcContext& ctx) override {
        switch (ctx.req.command_id) {
            case 0:  // CreateContextRegistrar -> IContextRegistrar
                return ctx.PushInterface(std::make_shared<EctxContextRegistrarService>());
            case 1:  // CommitContext
            case 2:  // RemoveContext
            default:
                return svc_result::kSuccess;
        }
    }

private:
    const char* name_;
};

class SslConnectionService final : public IService {
public:
    const char* Name() const override { return "ISslConnection"; }

    Result HandleCommand(IpcContext& ctx) override {
        switch (ctx.req.command_id) {
            case 0: {  // SetSocketDescriptor(i32 fd) -> i32 out_fd
                socket_fd_ = ctx.req.ReadArgOr<i32>(0, -1);
                ctx.resp.Push<i32>(socket_fd_);
                return svc_result::kSuccess;
            }
            case 1: {  // SetHostName(InBuffer hostname)
                auto in = ctx.ReadInAutoBuffer(0);
                std::size_t len = 0;
                while (len < in.size() && in[len] != 0) ++len;
                host_name_.assign(reinterpret_cast<const char*>(in.data()), len);
                return svc_result::kSuccess;
            }
            case 2: {  // SetVerifyOption(u32 option)
                verify_option_ = ctx.req.ReadArgOr<u32>(0, 0);
                return svc_result::kSuccess;
            }
            case 3: {  // SetIoMode(u32 io_mode)
                io_mode_ = ctx.req.ReadArgOr<u32>(0, 1);
                return svc_result::kSuccess;
            }
            case 4: {  // GetSocketDescriptor -> i32
                ctx.resp.Push<i32>(socket_fd_);
                return svc_result::kSuccess;
            }
            case 5: {  // GetHostName -> (u32 len, OutAutoBuffer)
                const u64 cap = ctx.OutAutoBufferSize(0);
                const std::size_t n = std::min<std::size_t>(host_name_.size(), static_cast<std::size_t>(cap));
                if (n > 0) ctx.WriteOutAutoBuffer(host_name_.data(), n, 0);
                ctx.resp.Push<u32>(static_cast<u32>(n));
                return svc_result::kSuccess;
            }
            case 6: {  // GetVerifyOption -> u32
                ctx.resp.Push<u32>(verify_option_);
                return svc_result::kSuccess;
            }
            case 7: {  // GetIoMode -> u32
                ctx.resp.Push<u32>(io_mode_);
                return svc_result::kSuccess;
            }
            case 8:   // DoHandshake -> clean offline SSL error
            case 9:   // DoHandshakeGetServerCert -> clean offline SSL error
            case 10:  // Read
            case 11:  // Write
            case 13:  // Peek
                return Result{123, 205};  // SSL::ErrorSocketClosed / offline
            case 12:  // Pending -> i32(0)
                ctx.resp.Push<i32>(0);
                return svc_result::kSuccess;
            case 14:  // Poll -> u32(0)
            case 16:  // GetNeededServerCertBufferSize -> u32(0)
            case 18:  // GetSessionCacheMode -> u32(0)
            case 21:  // GetRenegotiationMode -> u32(0)
                ctx.resp.Push<u32>(0);
                return svc_result::kSuccess;
            case 15:  // GetVerifyCertError -> kSuccess
            case 17:  // SetSessionCacheMode
            case 19:  // FlushSessionCache
            case 20:  // SetRenegotiationMode
            case 22:  // SetOption
            case 26:  // SetNextAlpnProto
                return svc_result::kSuccess;
            case 23:  // GetOption -> bool(false)
                ctx.resp.Push<u8>(0);
                return svc_result::kSuccess;
            default:
                return svc_result::kSuccess;
        }
    }

private:
    i32 socket_fd_ = -1;
    u32 verify_option_ = 0;
    u32 io_mode_ = 1;
    std::string host_name_;
};

// ============================================================================
// bsd:u / bsd:a / bsd:s (BSD Sockets + EventFd for WebKit/Applets)
// ============================================================================
class BsdSocketService final : public IService {
public:
    explicit BsdSocketService(const char* name) : name_(name) {}
    ~BsdSocketService() override {
        if (net_) {
            for (const auto& [fd, id] : sockets_) net_->SocketClose(id);
        }
    }
    const char* Name() const override { return name_; }

    Result HandleCommand(IpcContext& ctx) override {
        constexpr i32 kEBadf = 9;
        constexpr i32 kEAgain = 35;
        constexpr i32 kENetUnreach = 51;

        auto push_pair = [&](i32 ret, i32 err) {
            ctx.resp.Push<i32>(ret);
            ctx.resp.Push<i32>(err);
            return svc_result::kSuccess;
        };

        switch (ctx.req.command_id) {
            case 0: {  // RegisterClient -> u32 bsd_errno = 0
                ctx.resp.Push<u32>(0);
                return svc_result::kSuccess;
            }
            case 1: {  // StartMonitoring
                return svc_result::kSuccess;
            }
            case 2:    // Socket(u32 domain, u32 type, u32 protocol)
            case 3: {  // SocketExempt
                // Sockets exist only on the virtual LDN subnet; without a room or an ldn network
                // they stay unreachable, as before.
                ldn::VirtualNetwork& net = ldn::NetworkFor(ctx.kernel);
                if (!net.SocketsAvailable()) return push_pair(-1, kENetUnreach);
                return OpenSocket(ctx, net);
            }
            case 4: {  // Open -> (-1, ENETUNREACH)
                return push_pair(-1, kENetUnreach);
            }
            case 5:  // Select
                return Select(ctx);
            case 6:  // Poll(i32 nfds, i32 timeout, InAutoBuffer pollfd[]) -> (i32 ready, i32 errno)
                return Poll(ctx);
            case 8:   // Recv(fd, flags)
            case 9:   // RecvFrom(fd, flags)
            case 25: {  // Read(fd)
                const i32 fd = ctx.req.ReadArgOr<i32>(0, -1);
                if (ctx.req.command_id == 25) {
                    if (auto it = event_fds_.find(fd); it != event_fds_.end()) {
                        if (it->second == 0) {
                            return push_pair(-1, kEAgain);
                        }
                        const u64 val = it->second;
                        it->second = 0;
                        if (ctx.OutAutoBufferSize(0) >= sizeof(u64)) {
                            ctx.WriteOutAutoBuffer(&val, sizeof(val), 0);
                            return push_pair(static_cast<i32>(sizeof(u64)), 0);
                        }
                        return push_pair(0, 0);
                    }
                }
                const u32 flags = ctx.req.command_id == 25 ? 0u : ctx.req.ReadArgOr<u32>(4, 0);
                return Receive(ctx, fd, flags, ctx.req.command_id == 9);
            }
            case 10:    // Send(fd, flags, in data)
            case 11:    // SendTo(fd, flags, in data, in sockaddr)
            case 24: {  // Write(fd, in data)
                const i32 fd = ctx.req.ReadArgOr<i32>(0, -1);
                if (ctx.req.command_id == 24) {
                    if (auto it = event_fds_.find(fd); it != event_fds_.end()) {
                        auto in = ctx.ReadInAutoBuffer(0);
                        u64 inc = 1;
                        if (in.size() >= sizeof(u64)) {
                            std::memcpy(&inc, in.data(), sizeof(u64));
                        }
                        it->second += inc;
                        return push_pair(static_cast<i32>(in.size()), 0);
                    }
                }
                return SendData(ctx, fd, ctx.req.command_id == 11);
            }
            case 12: {  // Accept(fd) -> (ret, errno, addrlen)
                return Accept(ctx);
            }
            case 13:    // Bind(fd, in sockaddr)
            case 14: {  // Connect(fd, in sockaddr)
                const i32 fd = ctx.req.ReadArgOr<i32>(0, -1);
                const i32 id = SocketId(fd);
                if (!id) return push_pair(-1, kEBadf);
                ldn::SockAddr addr{};
                if (!ReadSockAddr(ctx.ReadInAutoBuffer(0), addr)) return push_pair(-1, ldn::bsd_errno::kInval);
                if (ctx.req.command_id == 14) return Connect(ctx, fd, id, addr);
                const i32 r = net_->SocketBind(id, addr);
                LogAddr(ctx, "bind", fd, addr, r);
                return r < 0 ? push_pair(-1, -r) : push_pair(0, 0);
            }
            case 15:    // GetPeerName(fd) -> (ret, errno, addrlen)
            case 16: {  // GetSockName(fd)
                const i32 fd = ctx.req.ReadArgOr<i32>(0, -1);
                const i32 id = SocketId(fd);
                ldn::SockAddr addr{};
                i32 r = -kEBadf;
                if (id) {
                    r = ctx.req.command_id == 15 ? net_->SocketGetPeer(id, addr) : net_->SocketGetName(id, addr);
                }
                if (r < 0) {
                    ctx.resp.Push<i32>(-1);
                    ctx.resp.Push<i32>(-r);
                    ctx.resp.Push<u32>(0);
                    return svc_result::kSuccess;
                }
                if (ctx.req.command_id == 16 && addr.ip == 0 && net_->Online()) addr.ip = net_->LocalIp();
                WriteSockAddr(ctx, addr, 0);
                ctx.resp.Push<i32>(0);
                ctx.resp.Push<i32>(0);
                ctx.resp.Push<u32>(16);
                return svc_result::kSuccess;
            }
            case 17:  // GetSockOpt(fd, level, optname) -> (ret, errno, optlen)
                return GetSockOpt(ctx);
            case 18: {  // Listen(fd, backlog)
                const i32 fd = ctx.req.ReadArgOr<i32>(0, -1);
                const i32 id = SocketId(fd);
                if (!id) return push_pair(-1, kEBadf);
                const i32 r = net_->SocketListen(id, ctx.req.ReadArgOr<i32>(4, 1));
                return r < 0 ? push_pair(-1, -r) : push_pair(0, 0);
            }
            case 19:  // Ioctl(fd, request, bufcount)
                return Ioctl(ctx);
            case 20: {  // Fcntl(i32 fd, i32 cmd, i32 arg)
                const i32 fd = ctx.req.ReadArgOr<i32>(0, -1);
                if (event_fds_.count(fd)) {
                    return push_pair(0, 0);
                }
                const i32 id = SocketId(fd);
                if (!id) return push_pair(-1, kEBadf);
                const i32 cmd = ctx.req.ReadArgOr<i32>(4, 0);
                const i32 arg = ctx.req.ReadArgOr<i32>(8, 0);
                if (cmd == kFGetFl) return push_pair(net_->SocketNonBlocking(id) ? kONonBlock : 0, 0);
                if (cmd == kFSetFl) {
                    net_->SocketSetNonBlocking(id, (arg & kONonBlock) != 0);
                    return push_pair(0, 0);
                }
                return push_pair(0, 0);
            }
            case 21:  // SetSockOpt(fd, level, optname, in optval)
                return SetSockOpt(ctx);
            case 22: {  // Shutdown(fd, how)
                const i32 fd = ctx.req.ReadArgOr<i32>(0, -1);
                const i32 id = SocketId(fd);
                if (!id) return push_pair(-1, kEBadf);
                net_->SocketShutdown(id, ctx.req.ReadArgOr<i32>(4, 2));
                return push_pair(0, 0);
            }
            case 23: {  // ShutdownAllSockets(how)
                const i32 how = ctx.req.ReadArgOr<i32>(0, 2);
                if (net_) {
                    for (const auto& [fd, id] : sockets_) net_->SocketShutdown(id, how);
                }
                return push_pair(0, 0);
            }
            case 26: {  // Close(i32 fd) -> (0, 0)
                const i32 fd = ctx.req.ReadArgOr<i32>(0, -1);
                event_fds_.erase(fd);
                if (auto it = sockets_.find(fd); it != sockets_.end()) {
                    net_->SocketClose(it->second);
                    sockets_.erase(it);
                }
                return push_pair(0, 0);
            }
            case 31: {  // EventFd(u64 initval, i32 flags) -> (i32 fd, i32 errno = 0)
                const u64 initval = ctx.req.ReadArgOr<u64>(0, 0);
                i32 fd = next_event_fd_++;
                while (sockets_.count(fd)) fd = next_event_fd_++;
                event_fds_[fd] = initval;
                return push_pair(fd, 0);
            }
            default:
                return push_pair(-1, kENetUnreach);
        }
    }

private:
    static constexpr i32 kAfInet = 2;
    static constexpr i32 kEAfNoSupport = 97;
    static constexpr i32 kFGetFl = 3;
    static constexpr i32 kFSetFl = 4;
    static constexpr i32 kONonBlock = 0x800;
    static constexpr u32 kMsgPeek = 0x2;
    static constexpr u32 kMsgDontWait = 0x80;
    static constexpr i32 kSolSocket = 0xFFFF;
    static constexpr i32 kSoReuseAddr = 0x4;
    static constexpr i32 kSoBroadcast = 0x20;
    static constexpr i32 kSoReusePort = 0x200;
    static constexpr i32 kSoSndBuf = 0x1001;
    static constexpr i32 kSoRcvBuf = 0x1002;
    static constexpr i32 kSoRcvTimeo = 0x1006;
    static constexpr i32 kSoError = 0x1007;
    static constexpr i32 kSoType = 0x1008;
    static constexpr u32 kFionRead = 0x4004667Fu;
    static constexpr u32 kFionBio = 0x8004667Eu;
    static constexpr i16 kPollIn = 0x1;
    static constexpr i16 kPollPri = 0x2;
    static constexpr i16 kPollOut = 0x4;
    static constexpr i16 kPollErr = 0x8;
    static constexpr i16 kPollRdNorm = 0x40;
    static constexpr i16 kPollWrNorm = 0x4;
    static constexpr std::size_t kMaxDatagram = 65535;
    static constexpr i64 kConnectTimeoutNs = 10'000'000'000LL;

    // Socket traffic is high volume; cap diagnostics per service.
    template <typename... Args>
    void Log(IpcContext& ctx, const char* fmt, Args... args) {
        if (log_budget_ == 0) return;
        --log_budget_;
        char buf[160];
        std::snprintf(buf, sizeof(buf), fmt, args...);
        ctx.kernel.AppendLog(buf);
    }

    void LogAddr(IpcContext& ctx, const char* what, i32 fd, const ldn::SockAddr& addr, i32 result) {
        Log(ctx, "[bsd] %s fd=%d %u.%u.%u.%u:%u -> %d", what, fd, addr.ip >> 24, (addr.ip >> 16) & 0xFF,
            (addr.ip >> 8) & 0xFF, addr.ip & 0xFF, addr.port, result);
    }

    i32 SocketId(i32 fd) const {
        auto it = sockets_.find(fd);
        return it == sockets_.end() ? 0 : it->second;
    }

    i32 AllocFd() const {
        for (i32 fd = 3;; ++fd) {
            if (!sockets_.count(fd) && !event_fds_.count(fd)) return fd;
        }
    }

    // sockaddr_in: u8 len, u8 family, u16 port (BE), u32 addr (BE), u8 zero[8]
    static bool ReadSockAddr(const std::vector<u8>& raw, ldn::SockAddr& out) {
        if (raw.size() < 8) return false;
        out.port = static_cast<u16>((raw[2] << 8) | raw[3]);
        out.ip = (u32{raw[4]} << 24) | (u32{raw[5]} << 16) | (u32{raw[6]} << 8) | u32{raw[7]};
        return true;
    }

    static void WriteSockAddr(const IpcContext& ctx, const ldn::SockAddr& addr, std::size_t idx) {
        u8 raw[16]{};
        raw[0] = 16;
        raw[1] = kAfInet;
        raw[2] = static_cast<u8>(addr.port >> 8);
        raw[3] = static_cast<u8>(addr.port);
        raw[4] = static_cast<u8>(addr.ip >> 24);
        raw[5] = static_cast<u8>(addr.ip >> 16);
        raw[6] = static_cast<u8>(addr.ip >> 8);
        raw[7] = static_cast<u8>(addr.ip);
        const u64 cap = ctx.OutAutoBufferSize(idx);
        if (cap > 0) ctx.WriteOutAutoBuffer(raw, static_cast<std::size_t>(std::min<u64>(cap, sizeof(raw))), idx);
    }

    Result Push(IpcContext& ctx, i32 ret, i32 err) {
        ctx.resp.Push<i32>(ret);
        ctx.resp.Push<i32>(err);
        return svc_result::kSuccess;
    }

    Result OpenSocket(IpcContext& ctx, ldn::VirtualNetwork& net) {
        const i32 domain = ctx.req.ReadArgOr<i32>(0, 0);
        const u32 type = ctx.req.ReadArgOr<u32>(4, 0);
        const u32 protocol = ctx.req.ReadArgOr<u32>(8, 0);
        if (domain != kAfInet) return Push(ctx, -1, kEAfNoSupport);
        const i32 id = net.SocketCreate(type, protocol);
        if (id < 0) return Push(ctx, -1, -id);
        net_ = &net;
        const i32 fd = AllocFd();
        sockets_[fd] = id;
        Log(ctx, "[bsd] socket fd=%d type=0x%X proto=%u", fd, type, protocol);
        return Push(ctx, fd, 0);
    }

    Result Connect(IpcContext& ctx, i32 fd, i32 id, const ldn::SockAddr& addr) {
        i32 r = ctx.IsRetry() ? net_->SocketConnectStatus(id) : net_->SocketConnect(id, addr);
        if (r == -ldn::bsd_errno::kInProgress) {
            const i32 now = net_->SocketConnectStatus(id);
            if (now != r) {
                r = now;
            } else if (!net_->SocketNonBlocking(id)) {
                const i32 ids[1] = {id};
                if (!ctx.RetryTimedOut() && ctx.Defer(net_->SocketWaiter({}, ids), kConnectTimeoutNs)) {
                    return svc_result::kSuccess;
                }
                r = -ldn::bsd_errno::kTimedOut;
            }
        }
        LogAddr(ctx, "connect", fd, addr, r);
        return r < 0 ? Push(ctx, -1, -r) : Push(ctx, 0, 0);
    }

    // Accept(fd) -> (ret, errno, addrlen, out sockaddr)
    Result Accept(IpcContext& ctx) {
        const i32 fd = ctx.req.ReadArgOr<i32>(0, -1);
        const i32 id = SocketId(fd);
        ldn::SockAddr peer{};
        const i32 child = id ? net_->SocketAccept(id, &peer) : -ldn::bsd_errno::kBadf;
        if (child == -ldn::bsd_errno::kAgain && !net_->SocketNonBlocking(id) && !ctx.RetryTimedOut()) {
            const i32 ids[1] = {id};
            if (ctx.Defer(net_->SocketWaiter(ids), net_->SocketRecvTimeoutNs(id))) return svc_result::kSuccess;
        }
        if (child < 0) {
            ctx.resp.Push<i32>(-1);
            ctx.resp.Push<i32>(-child);
            ctx.resp.Push<u32>(0);
            return svc_result::kSuccess;
        }
        const i32 child_fd = AllocFd();
        sockets_[child_fd] = child;
        LogAddr(ctx, "accept", fd, peer, child_fd);
        WriteSockAddr(ctx, peer, 0);
        ctx.resp.Push<i32>(child_fd);
        ctx.resp.Push<i32>(0);
        ctx.resp.Push<u32>(16);
        return svc_result::kSuccess;
    }

    Result Receive(IpcContext& ctx, i32 fd, u32 flags, bool with_addr) {
        auto fail = [&](i32 err) {
            ctx.resp.Push<i32>(-1);
            ctx.resp.Push<i32>(err);
            if (with_addr) ctx.resp.Push<u32>(0);
            return svc_result::kSuccess;
        };
        const i32 id = SocketId(fd);
        if (!id || !net_->SocketExists(id)) return fail(ldn::bsd_errno::kBadf);
        const std::size_t cap = static_cast<std::size_t>(std::min<u64>(ctx.OutAutoBufferSize(0), kMaxDatagram));
        std::vector<u8> buf(cap);
        ldn::SockAddr from{};
        const i32 n = net_->SocketRecvFrom(id, buf, &from, (flags & kMsgPeek) != 0);
        if (n == -ldn::bsd_errno::kAgain && (flags & kMsgDontWait) == 0 && !net_->SocketNonBlocking(id) &&
            !ctx.RetryTimedOut()) {
            const i32 ids[1] = {id};
            if (ctx.Defer(net_->SocketWaiter(ids), net_->SocketRecvTimeoutNs(id))) return svc_result::kSuccess;
        }
        if (n < 0) return fail(-n);
        if (n > 0) ctx.WriteOutAutoBuffer(buf.data(), static_cast<std::size_t>(n), 0);
        ctx.resp.Push<i32>(n);
        ctx.resp.Push<i32>(0);
        if (with_addr) {
            WriteSockAddr(ctx, from, 1);
            ctx.resp.Push<u32>(16);
        }
        return svc_result::kSuccess;
    }

    Result SendData(IpcContext& ctx, i32 fd, bool with_addr) {
        const i32 id = SocketId(fd);
        if (!id) return Push(ctx, -1, ldn::bsd_errno::kBadf);
        const auto data = ctx.ReadInAutoBuffer(0);
        ldn::SockAddr to{};
        const bool has_to = with_addr && ReadSockAddr(ctx.ReadInAutoBuffer(1), to);
        const i32 r = net_->SocketSendTo(id, has_to ? &to : nullptr, data);
        const u32 flags = ctx.req.command_id == 24 ? 0u : ctx.req.ReadArgOr<u32>(4, 0);
        if (r == -ldn::bsd_errno::kAgain) {
            const i32 ids[1] = {id};
            if ((flags & kMsgDontWait) == 0 && !net_->SocketNonBlocking(id) && !ctx.RetryTimedOut() &&
                ctx.Defer(net_->SocketWaiter({}, ids), -1)) {
                return svc_result::kSuccess;
            }
            return Push(ctx, -1, -r);
        }
        if (r < 0) {
            Log(ctx, "[bsd] send fd=%d to %u.%u.%u.%u:%u len=%zu -> errno %d", fd, to.ip >> 24, (to.ip >> 16) & 0xFF,
                (to.ip >> 8) & 0xFF, to.ip & 0xFF, to.port, data.size(), -r);
        }
        return r < 0 ? Push(ctx, -1, -r) : Push(ctx, r, 0);
    }

    Result SetSockOpt(IpcContext& ctx) {
        const i32 fd = ctx.req.ReadArgOr<i32>(0, -1);
        const i32 level = ctx.req.ReadArgOr<i32>(4, 0);
        const i32 opt = ctx.req.ReadArgOr<i32>(8, 0);
        const i32 id = SocketId(fd);
        if (!id) return Push(ctx, -1, ldn::bsd_errno::kBadf);
        const auto val = ctx.ReadInAutoBuffer(0);
        i32 flag = 0;
        if (val.size() >= 4) std::memcpy(&flag, val.data(), 4);
        Log(ctx, "[bsd] setsockopt fd=%d level=0x%X opt=0x%X len=%zu val=%d", fd, level, opt, val.size(), flag);
        if (level == kSolSocket) {
            switch (opt) {
                case kSoReuseAddr:
                case kSoReusePort:
                    net_->SocketSetReuseAddr(id, flag != 0);
                    break;
                case kSoBroadcast:
                    net_->SocketSetBroadcast(id, flag != 0);
                    break;
                case kSoRcvTimeo: {
                    i64 sec = 0;
                    i64 usec = 0;
                    if (val.size() >= 16) {
                        std::memcpy(&sec, val.data(), 8);
                        std::memcpy(&usec, val.data() + 8, 8);
                    } else if (val.size() >= 8) {
                        i32 s32 = 0;
                        i32 us32 = 0;
                        std::memcpy(&s32, val.data(), 4);
                        std::memcpy(&us32, val.data() + 4, 4);
                        sec = s32;
                        usec = us32;
                    }
                    const i64 ns = sec * 1'000'000'000LL + usec * 1'000LL;
                    net_->SocketSetRecvTimeoutNs(id, ns > 0 ? ns : -1);
                    break;
                }
                default:
                    break;
            }
        }
        return Push(ctx, 0, 0);
    }

    Result GetSockOpt(IpcContext& ctx) {
        const i32 fd = ctx.req.ReadArgOr<i32>(0, -1);
        const i32 level = ctx.req.ReadArgOr<i32>(4, 0);
        const i32 opt = ctx.req.ReadArgOr<i32>(8, 0);
        const i32 id = SocketId(fd);
        if (!id) {
            ctx.resp.Push<i32>(-1);
            ctx.resp.Push<i32>(ldn::bsd_errno::kBadf);
            ctx.resp.Push<u32>(0);
            return svc_result::kSuccess;
        }
        i32 value = 0;
        if (level == kSolSocket) {
            switch (opt) {
                case kSoType:
                    value = static_cast<i32>(net_->SocketType(id));
                    break;
                case kSoSndBuf:
                case kSoRcvBuf:
                    value = 0x40000;
                    break;
                case kSoError:
                    value = net_->SocketError(id, true);
                    break;
                default:
                    value = 0;
                    break;
            }
        }
        const u64 cap = ctx.OutAutoBufferSize(0);
        if (cap > 0) ctx.WriteOutAutoBuffer(&value, static_cast<std::size_t>(std::min<u64>(cap, 4)), 0);
        ctx.resp.Push<i32>(0);
        ctx.resp.Push<i32>(0);
        ctx.resp.Push<u32>(4);
        return svc_result::kSuccess;
    }

    Result Ioctl(IpcContext& ctx) {
        const i32 fd = ctx.req.ReadArgOr<i32>(0, -1);
        const u32 request = ctx.req.ReadArgOr<u32>(4, 0);
        const i32 id = SocketId(fd);
        if (!id) return Push(ctx, -1, ldn::bsd_errno::kBadf);
        if (request == kFionRead) {
            const u32 pending = static_cast<u32>(net_->SocketPendingBytes(id));
            if (ctx.OutAutoBufferSize(0) >= 4) ctx.WriteOutAutoBuffer(&pending, 4, 0);
            return Push(ctx, 0, 0);
        }
        if (request == kFionBio) {
            const auto in = ctx.ReadInAutoBuffer(0);
            i32 on = 0;
            if (in.size() >= 4) std::memcpy(&on, in.data(), 4);
            net_->SocketSetNonBlocking(id, on != 0);
            return Push(ctx, 0, 0);
        }
        Log(ctx, "[bsd] ioctl fd=%d request=0x%X unsupported", fd, request);
        return Push(ctx, -1, ldn::bsd_errno::kInval);
    }

    // Blocks (through the deferral) only when every polled descriptor is a virtual socket;
    // eventfds are written by other guest threads and are reported without waiting.
    Result Poll(IpcContext& ctx) {
        auto fds = ctx.ReadInAutoBuffer(0);
        const i32 timeout_ms = ctx.req.ReadArgOr<i32>(4, 0);
        i32 ready = 0;
        bool any_event_fd = false;
        std::vector<i32> wait_ids;
        std::vector<i32> write_ids;
        // struct pollfd { i32 fd; i16 events; i16 revents; } = 8 bytes
        for (std::size_t off = 0; off + 8 <= fds.size(); off += 8) {
            i32 fd = -1;
            i16 events = 0;
            i16 revents = 0;
            std::memcpy(&fd, fds.data() + off + 0, 4);
            std::memcpy(&events, fds.data() + off + 4, 2);
            if (auto it = event_fds_.find(fd); it != event_fds_.end()) {
                any_event_fd = true;
                if ((events & kPollIn) != 0 && it->second != 0) {
                    revents |= kPollIn;
                }
            } else if (const i32 id = SocketId(fd)) {
                if ((events & (kPollIn | kPollRdNorm | kPollPri)) != 0 && net_->SocketReadable(id)) {
                    revents |= static_cast<i16>(events & (kPollIn | kPollRdNorm));
                }
                if ((events & (kPollOut | kPollWrNorm)) != 0) {
                    if (net_->SocketWritable(id)) revents |= static_cast<i16>(events & (kPollOut | kPollWrNorm));
                    write_ids.push_back(id);
                }
                if (net_->SocketError(id, false) != 0) revents |= kPollErr;
                if ((events & (kPollIn | kPollRdNorm)) != 0) wait_ids.push_back(id);
            }
            if (revents != 0) ++ready;
            std::memcpy(fds.data() + off + 6, &revents, 2);
        }
        const bool can_wait = !any_event_fd && !(wait_ids.empty() && write_ids.empty());
        if (ready == 0 && timeout_ms != 0 && can_wait && !ctx.RetryTimedOut()) {
            const i64 timeout_ns = timeout_ms < 0 ? -1 : static_cast<i64>(timeout_ms) * 1'000'000LL;
            if (ctx.Defer(net_->SocketWaiter(wait_ids, write_ids), timeout_ns)) return svc_result::kSuccess;
        }
        if (!fds.empty() && ctx.OutAutoBufferSize(0) > 0) {
            const std::size_t n = std::min<std::size_t>(
                fds.size(), static_cast<std::size_t>(ctx.OutAutoBufferSize(0)));
            ctx.WriteOutAutoBuffer(fds.data(), n, 0);
        }
        return Push(ctx, ready, 0);
    }

    // Select(u32 nfds, timeval timeout, bool null_timeout, 3x in fd_set) -> 3x out fd_set
    Result Select(IpcContext& ctx) {
        const i32 nfds = std::clamp(ctx.req.ReadArgOr<i32>(0, 0), 0, 1024);
        const i64 sec = ctx.req.ReadArgOr<i64>(8, 0);
        const i64 usec = ctx.req.ReadArgOr<i64>(16, 0);
        const bool infinite = ctx.req.ReadArgOr<u8>(24, 0) != 0;
        std::vector<u8> sets[3];
        for (std::size_t i = 0; i < 3; ++i) sets[i] = ctx.ReadInAutoBuffer(i);
        auto is_set = [&](const std::vector<u8>& s, i32 fd) {
            return static_cast<std::size_t>(fd / 8) < s.size() && (s[fd / 8] >> (fd % 8)) & 1;
        };
        std::vector<u8> out[3];
        for (std::size_t i = 0; i < 3; ++i) out[i].assign(sets[i].size(), 0);
        i32 ready = 0;
        bool any_event_fd = false;
        std::vector<i32> wait_ids;
        std::vector<i32> write_ids;
        for (i32 fd = 0; fd < nfds; ++fd) {
            const bool want_r = is_set(sets[0], fd);
            const bool want_w = is_set(sets[1], fd);
            if (!want_r && !want_w) continue;
            bool rd = false;
            bool wr = true;
            if (auto it = event_fds_.find(fd); it != event_fds_.end()) {
                any_event_fd = true;
                rd = it->second != 0;
            } else if (const i32 id = SocketId(fd)) {
                rd = net_->SocketReadable(id);
                wr = net_->SocketWritable(id);
                if (want_r) wait_ids.push_back(id);
                if (want_w) write_ids.push_back(id);
            } else {
                continue;
            }
            if (want_r && rd) {
                out[0][fd / 8] |= static_cast<u8>(1u << (fd % 8));
                ++ready;
            }
            if (want_w && wr) {
                out[1][fd / 8] |= static_cast<u8>(1u << (fd % 8));
                ++ready;
            }
        }
        const i64 timeout_ns = infinite ? -1 : sec * 1'000'000'000LL + usec * 1'000LL;
        const bool can_wait = !any_event_fd && !(wait_ids.empty() && write_ids.empty());
        if (ready == 0 && timeout_ns != 0 && can_wait && !ctx.RetryTimedOut()) {
            if (ctx.Defer(net_->SocketWaiter(wait_ids, write_ids), timeout_ns)) return svc_result::kSuccess;
        }
        for (std::size_t i = 0; i < 3; ++i) {
            const u64 cap = ctx.OutAutoBufferSize(i);
            if (cap > 0 && !out[i].empty()) {
                ctx.WriteOutAutoBuffer(out[i].data(), static_cast<std::size_t>(std::min<u64>(cap, out[i].size())), i);
            }
        }
        return Push(ctx, ready, 0);
    }

    const char* name_;
    i32 next_event_fd_ = 100;
    std::unordered_map<i32, u64> event_fds_;
    std::unordered_map<i32, i32> sockets_;  // fd -> VirtualNetwork socket id
    ldn::VirtualNetwork* net_ = nullptr;
    u32 log_budget_ = 256;
};

// ============================================================================
// csrng (Cryptographic PRNG for WebKit / SSL / Applets)
// ============================================================================
class CsrngService final : public IService {
public:
    CsrngService() {
        const u64 seed = static_cast<u64>(std::time(nullptr)) ^
                         static_cast<u64>(HorizonServices::CurrentUptimeNs()) ^
                         0x9E3779B97F4A7C15ULL;
        state_ = seed ? seed : 0x5741534D4E58524EULL;
    }
    const char* Name() const override { return "csrng"; }

    Result HandleCommand(IpcContext& ctx) override {
        switch (ctx.req.command_id) {
            case 0: {  // GetRandomBytes(OutAutoBuffer)
                const u64 cap = ctx.OutAutoBufferSize(0);
                if (cap > 0) {
                    const std::size_t n = static_cast<std::size_t>(std::min<u64>(cap, 1024ULL * 1024ULL));
                    std::vector<u8> buf(n);
                    std::size_t i = 0;
                    while (i < n) {
                        state_ += 0x9E3779B97F4A7C15ULL;
                        u64 z = state_;
                        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
                        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
                        z ^= (z >> 31);
                        const std::size_t chunk = std::min<std::size_t>(sizeof(z), n - i);
                        std::memcpy(buf.data() + i, &z, chunk);
                        i += chunk;
                    }
                    if (std::all_of(buf.begin(), buf.end(), [](u8 b) { return b == 0; })) {
                        buf[0] = 0xA5u;
                    }
                    ctx.WriteOutAutoBuffer(buf.data(), buf.size(), 0);
                }
                return svc_result::kSuccess;
            }
            default:
                return svc_result::kSuccess;
        }
    }

private:
    u64 state_ = 0x5741534D4E58524EULL;
};

class SslContextService final : public IService {
public:
    const char* Name() const override { return "ISslContext"; }

    Result HandleCommand(IpcContext& ctx) override {
        switch (ctx.req.command_id) {
            case 2:  // CreateConnection -> ISslConnection
                return ctx.PushInterface(std::make_shared<SslConnectionService>());
            case 3:  // GetConnectionCount -> u32(0)
                ctx.resp.Push<u32>(0);
                return svc_result::kSuccess;
            case 4:  // ImportServerPki -> u64(1)
            case 5:  // ImportClientPki -> u64(1)
                ctx.resp.Push<u64>(1);
                return svc_result::kSuccess;
            default:
                return svc_result::kSuccess;
        }
    }
};

class SslService final : public IService {
public:
    explicit SslService(const char* name) : name_(name) {}
    const char* Name() const override { return name_; }

    Result HandleCommand(IpcContext& ctx) override {
        switch (ctx.req.command_id) {
            case 0:  // CreateContext -> ISslContext
                return ctx.PushInterface(std::make_shared<SslContextService>());
            case 1:  // GetContextCount -> u32(0)
                ctx.resp.Push<u32>(0);
                return svc_result::kSuccess;
            case 2:  // GetCertificates -> u32(0)
            case 3:  // GetCertificateBufSize -> u32(0)
                ctx.resp.Push<u32>(0);
                return svc_result::kSuccess;
            case 5:  // SetInterfaceVersion
            case 6:  // FlushSessionCache
                return svc_result::kSuccess;
            default:
                return svc_result::kSuccess;
        }
    }

private:
    const char* name_;
};

class BcatUserCreatorService final : public IService {
public:
    const char* Name() const override { return "bcat:u"; }

    Result HandleCommand(IpcContext& ctx) override {
        switch (ctx.req.command_id) {
            case 0:  // CreateBcatService
                return ctx.PushInterface(std::make_shared<BcatSubService>("IBcatService"));
            case 1:  // CreateDeliveryCacheStorageService
            case 2:  // CreateDeliveryCacheStorageServiceWithApplicationId
                return ctx.PushInterface(std::make_shared<BcatSubService>("IDeliveryCacheStorageService"));
            default:
                return svc_result::kSuccess;
        }
    }
};

// ============================================================================
// bt (IBluetoothUser), btm:u (IBtmUser / IBtmUserCore), hwopus (IHardwareOpusDecoderManager)
// ============================================================================
class BluetoothUserService final : public IService {
public:
    BluetoothUserService() : ble_event_(KEventPair::Create(false)) {}

    const char* Name() const override { return "bt"; }

    Result HandleCommand(IpcContext& ctx) override {
        switch (ctx.req.command_id) {
            case 8: {  // GetLeEventInfo -> (u32 event_type=0, OutBuffer zeroed)
                const u64 out_sz = ctx.OutAutoBufferSize(0);
                if (out_sz > 0) {
                    std::vector<u8> zeros(static_cast<std::size_t>(out_sz), 0);
                    ctx.WriteOutAutoBuffer(zeros.data(), zeros.size(), 0);
                }
                ctx.resp.Push<u32>(0);
                return svc_result::kSuccess;
            }
            case 9: {  // RegisterBleEvent -> CopyHandle(KReadableEvent)
                return ctx.PushCopyHandle(ble_event_.readable);
            }
            default:
                return svc_result::kSuccess;
        }
    }

private:
    KEventPair ble_event_;
};

class BtmUserCoreService final : public IService {
public:
    BtmUserCoreService()
        : scan_event_(KEventPair::Create(false)),
          conn_event_(KEventPair::Create(false)),
          pair_event_(KEventPair::Create(false)),
          disc_event_(KEventPair::Create(false)),
          mtu_event_(KEventPair::Create(false)) {}

    const char* Name() const override { return "btm::IBtmUserCore"; }

    Result HandleCommand(IpcContext& ctx) override {
        auto zero_recv = [&]() {
            const u64 out_sz = ctx.OutAutoBufferSize(0);
            if (out_sz > 0) {
                std::vector<u8> zeros(static_cast<std::size_t>(out_sz), 0);
                ctx.WriteOutAutoBuffer(zeros.data(), zeros.size(), 0);
            }
        };

        switch (ctx.req.command_id) {
            case 0:  // AcquireBleScanEvent -> (bool ok=true, CopyHandle)
                ctx.resp.Push<u8>(1);
                return ctx.PushCopyHandle(scan_event_.readable);
            case 17: // AcquireBleConnectionEvent -> (bool ok=true, CopyHandle)
                ctx.resp.Push<u8>(1);
                return ctx.PushCopyHandle(conn_event_.readable);
            case 21: // AcquireBlePairingEvent -> (bool ok=true, CopyHandle)
                ctx.resp.Push<u8>(1);
                return ctx.PushCopyHandle(pair_event_.readable);
            case 26: // AcquireBleServiceDiscoveryEvent -> (bool ok=true, CopyHandle)
                ctx.resp.Push<u8>(1);
                return ctx.PushCopyHandle(disc_event_.readable);
            case 33: // AcquireBleMtuConfigEvent -> (bool ok=true, CopyHandle)
                ctx.resp.Push<u8>(1);
                return ctx.PushCopyHandle(mtu_event_.readable);
            case 1:  // GetBleScanFilterParameter -> 8 zero bytes
                ctx.resp.PushZero(8);
                return svc_result::kSuccess;
            case 2:  // GetBleScanFilterParameter2 -> 20 zero bytes
                ctx.resp.PushZero(20);
                return svc_result::kSuccess;
            case 5:  // GetBleScanResultsForGeneral
            case 10: // GetBleScanResultsForSmartDevice
            case 20: // BleGetConnectionState
            case 25: // BleGetPairedDevices
            case 27: // GetGattServices
            case 28: // GetGattService
            case 29: // GetGattIncludedServices
            case 30: // GetBelongingGattService
            case 31: // GetGattCharacteristics
            case 32: // GetGattDescriptors
                zero_recv();
                ctx.resp.Push<u8>(0);
                return svc_result::kSuccess;
            case 35: // GetBleMtu -> u16(23)
                ctx.resp.Push<u16>(23);
                return svc_result::kSuccess;
            default:
                return svc_result::kSuccess;
        }
    }

private:
    KEventPair scan_event_;
    KEventPair conn_event_;
    KEventPair pair_event_;
    KEventPair disc_event_;
    KEventPair mtu_event_;
};

class BtmUserService final : public IService {
public:
    const char* Name() const override { return "btm:u"; }

    Result HandleCommand(IpcContext& ctx) override {
        switch (ctx.req.command_id) {
            case 0:  // GetCore -> IBtmUserCore
                return ctx.PushInterface(std::make_shared<BtmUserCoreService>());
            default:
                return svc_result::kSuccess;
        }
    }
};

class HardwareOpusDecoderService final : public IService {
public:
    HardwareOpusDecoderService(u32 sample_rate, u32 channel_count)
        : sample_rate_(ValidateSampleRate(sample_rate)),
          channel_count_(std::clamp<u32>(channel_count > 0 ? channel_count : 2u, 1u, 2u)),
          is_multistream_(false) {
#ifdef WASMNX_HAS_LIBOPUS
        int err = OPUS_OK;
        decoder_ = opus_decoder_create(static_cast<opus_int32>(sample_rate_),
                                       static_cast<int>(channel_count_), &err);
        if (err != OPUS_OK) {
            decoder_ = nullptr;
        }
#endif
    }

    HardwareOpusDecoderService(u32 sample_rate,
                               u32 channel_count,
                               u32 total_streams,
                               u32 stereo_streams,
                               const u8* channel_mapping)
        : sample_rate_(ValidateSampleRate(sample_rate)),
          channel_count_(std::clamp<u32>(channel_count > 0 ? channel_count : 2u, 1u, 255u)),
          is_multistream_(true) {
#ifdef WASMNX_HAS_LIBOPUS
        const u32 streams = std::clamp<u32>(total_streams > 0 ? total_streams : 1u, 1u, 255u);
        const u32 coupled = std::min<u32>(stereo_streams, streams);
        u8 default_map[256]{};
        for (u32 i = 0; i < 256; ++i) {
            default_map[i] = static_cast<u8>(i);
        }
        const unsigned char* mapping = channel_mapping ? channel_mapping : default_map;
        int err = OPUS_OK;
        ms_decoder_ = opus_multistream_decoder_create(
            static_cast<opus_int32>(sample_rate_),
            static_cast<int>(channel_count_),
            static_cast<int>(streams),
            static_cast<int>(coupled),
            mapping,
            &err);
        if (err != OPUS_OK) {
            ms_decoder_ = nullptr;
        }
#else
        (void)total_streams;
        (void)stereo_streams;
        (void)channel_mapping;
#endif
    }

    ~HardwareOpusDecoderService() override {
#ifdef WASMNX_HAS_LIBOPUS
        if (decoder_) {
            opus_decoder_destroy(decoder_);
            decoder_ = nullptr;
        }
        if (ms_decoder_) {
            opus_multistream_decoder_destroy(ms_decoder_);
            ms_decoder_ = nullptr;
        }
#endif
    }

    const char* Name() const override { return "hwopus::IHardwareOpusDecoder"; }

    Result HandleCommand(IpcContext& ctx) override {
        switch (ctx.req.command_id) {
            case 0:  // DecodeInterleavedOld
            case 2:  // DecodeInterleavedForMultiStreamOld
            case 4:  // DecodeInterleavedWithPerfOld
            case 5:  // DecodeInterleavedForMultiStreamWithPerfOld
            case 6:  // DecodeInterleavedWithPerfAndResetOld
            case 7:  // DecodeInterleavedForMultiStreamWithPerfAndResetOld
            case 8:  // DecodeInterleaved
            case 9: {  // DecodeInterleavedForMultiStream
                const auto t0 = std::chrono::steady_clock::now();
                const bool has_reset_flag = (ctx.req.command_id >= 6);
                const bool reset_requested = has_reset_flag && (ctx.req.ReadArgOr<u8>(0, 0) != 0);
                if (reset_requested) {
                    ResetDecoder();
                }

                auto in_data = ctx.ReadInAutoBuffer(0);
                u32 consumed = static_cast<u32>(in_data.size());
                u32 payload_len = 0;
                bool has_nx_header = false;
                if (in_data.size() >= 8) {
                    payload_len =
                        (static_cast<u32>(in_data[0]) << 24) |
                        (static_cast<u32>(in_data[1]) << 16) |
                        (static_cast<u32>(in_data[2]) << 8) |
                        static_cast<u32>(in_data[3]);
                    if (8ULL + static_cast<u64>(payload_len) <= in_data.size()) {
                        has_nx_header = true;
                        consumed = 8u + payload_len;
                    }
                }

                u32 decoded_samples = 0;
                const u64 out_sz = ctx.OutAutoBufferSize(0);
                const u32 frame_stride = channel_count_ * sizeof(i16);
                const u32 cap_samples =
                    (out_sz > 0 && frame_stride > 0)
                        ? static_cast<u32>(out_sz / frame_stride)
                        : 0u;
                // Maximum single Opus packet is 120 ms (5760 samples at 48 kHz).
                const u32 max_frame_samples = std::min<u32>(cap_samples, (sample_rate_ * 120u) / 1000u);

                if (max_frame_samples > 0) {
                    std::vector<i16> pcm_out(static_cast<std::size_t>(max_frame_samples) * channel_count_, 0);
#ifdef WASMNX_HAS_LIBOPUS
                    const unsigned char* pkt_ptr = nullptr;
                    opus_int32 pkt_len = 0;
                    if (has_nx_header) {
                        pkt_ptr = payload_len > 0 ? (in_data.data() + 8) : nullptr;
                        pkt_len = static_cast<opus_int32>(payload_len);
                    } else if (!in_data.empty()) {
                        pkt_ptr = in_data.data();
                        pkt_len = static_cast<opus_int32>(in_data.size());
                    }

                    int n = -1;
                    if (pkt_ptr && pkt_len > 0) {
                        if (is_multistream_ && ms_decoder_) {
                            n = opus_multistream_decode(
                                ms_decoder_, pkt_ptr, pkt_len,
                                pcm_out.data(), static_cast<int>(max_frame_samples), 0);
                        } else if (!is_multistream_ && decoder_) {
                            n = opus_decode(
                                decoder_, pkt_ptr, pkt_len,
                                pcm_out.data(), static_cast<int>(max_frame_samples), 0);
                        }
                    }

                    if (n > 0) {
                        decoded_samples = static_cast<u32>(n);
                        ctx.WriteOutAutoBuffer(
                            pcm_out.data(),
                            static_cast<std::size_t>(decoded_samples) * frame_stride,
                            0);
                    } else {
                        if (n < 0 && ctx.kernel.TraceIpcEnabled() && trace_err_count_ < 4) {
                            ++trace_err_count_;
                            char buf[128];
                            std::snprintf(buf, sizeof(buf),
                                          "[hwopus] decode err=%d pkt_len=%d in_sz=%zu ch=%u sr=%u",
                                          n, static_cast<int>(pkt_len), in_data.size(),
                                          channel_count_, sample_rate_);
                            ctx.kernel.AppendLog(buf);
                        }
                        decoded_samples = std::min<u32>(sample_rate_ / 50u, max_frame_samples);
                        ctx.WriteOutAutoBuffer(
                            pcm_out.data(),
                            static_cast<std::size_t>(decoded_samples) * frame_stride,
                            0);
                    }
#else
                    decoded_samples = std::min<u32>(sample_rate_ / 50u, max_frame_samples);
                    ctx.WriteOutAutoBuffer(
                        pcm_out.data(),
                        static_cast<std::size_t>(decoded_samples) * frame_stride,
                        0);
#endif
                }

                ctx.resp.Push<u32>(consumed);
                ctx.resp.Push<u32>(decoded_samples);
                if (ctx.req.command_id >= 4) {
                    const auto dt_us = static_cast<u64>(
                        std::chrono::duration_cast<std::chrono::microseconds>(
                            std::chrono::steady_clock::now() - t0).count());
                    ctx.resp.Push<u64>(std::max<u64>(dt_us, 10u));
                }
                return svc_result::kSuccess;
            }
            case 1:  // SetContext
            case 3:  // SetContextForMultiStream
                ResetDecoder();
                return svc_result::kSuccess;
            default:
                return svc_result::kSuccess;
        }
    }

private:
    static u32 ValidateSampleRate(u32 sr) {
        switch (sr) {
            case 8000:
            case 12000:
            case 16000:
            case 24000:
            case 48000:
                return sr;
            default:
                return 48000u;
        }
    }

    void ResetDecoder() {
#ifdef WASMNX_HAS_LIBOPUS
        if (decoder_) {
            opus_decoder_ctl(decoder_, OPUS_RESET_STATE);
        }
        if (ms_decoder_) {
            opus_multistream_decoder_ctl(ms_decoder_, OPUS_RESET_STATE);
        }
#endif
    }

    u32 sample_rate_;
    u32 channel_count_;
    bool is_multistream_ = false;
    u32 trace_err_count_ = 0;
#ifdef WASMNX_HAS_LIBOPUS
    OpusDecoder* decoder_ = nullptr;
    OpusMSDecoder* ms_decoder_ = nullptr;
#endif
};

class HardwareOpusDecoderManagerService final : public IService {
public:
    const char* Name() const override { return "hwopus"; }

    Result HandleCommand(IpcContext& ctx) override {
        switch (ctx.req.command_id) {
            case 0:  // OpenHardwareOpusDecoder
            case 4: { // OpenHardwareOpusDecoderEx
                const u32 sample_rate = ctx.req.ReadArgOr<u32>(0, 48000);
                const u32 channels = ctx.req.ReadArgOr<u32>(4, 2);
                return ctx.PushInterface(std::make_shared<HardwareOpusDecoderService>(sample_rate, channels));
            }
            case 2:  // OpenHardwareOpusDecoderForMultiStream
            case 6: { // OpenHardwareOpusDecoderForMultiStreamEx
                const bool is_ex = (ctx.req.command_id == 6);
                auto param_buf = ctx.ReadInAutoBuffer(0);
                u32 sample_rate = 48000;
                u32 channels = 2;
                u32 total_streams = 1;
                u32 stereo_streams = 1;
                const u8* mapping = nullptr;
                const std::size_t map_off = is_ex ? 0x18u : 0x10u;
                if (param_buf.size() >= map_off) {
                    std::memcpy(&sample_rate, param_buf.data() + 0x00, 4);
                    std::memcpy(&channels, param_buf.data() + 0x04, 4);
                    std::memcpy(&total_streams, param_buf.data() + 0x08, 4);
                    std::memcpy(&stereo_streams, param_buf.data() + 0x0C, 4);
                    if (param_buf.size() >= map_off + std::min<u32>(channels, 255u)) {
                        mapping = param_buf.data() + map_off;
                    }
                } else {
                    sample_rate = ctx.req.ReadArgOr<u32>(0, 48000);
                    channels = ctx.req.ReadArgOr<u32>(4, 2);
                }
                return ctx.PushInterface(std::make_shared<HardwareOpusDecoderService>(
                    sample_rate, channels, total_streams, stereo_streams, mapping));
            }
            case 1:  // GetWorkBufferSize
            case 5:  // GetWorkBufferSizeEx
            case 8: { // GetWorkBufferSizeExEx
                ctx.resp.Push<u32>(0x6100);
                return svc_result::kSuccess;
            }
            case 3:  // GetWorkBufferSizeForMultiStream
            case 7:  // GetWorkBufferSizeForMultiStreamEx
            case 9: { // GetWorkBufferSizeForMultiStreamExEx
                ctx.resp.Push<u32>(0x10000);
                return svc_result::kSuccess;
            }
            default:
                return svc_result::kSuccess;
        }
    }
};

}  // namespace

void RegisterLmNvdrvMiscServices(HorizonKernel& kernel, HorizonServices& services) {
    // Application SAC services (lean retail surface)
    kernel.RegisterService("lm",       []() { return std::make_shared<LmService>(); });
    kernel.RegisterService("nvdrv",    [&services]() { return std::make_shared<NvDrvService>("nvdrv", services); });
    kernel.RegisterService("aoc:u",    []() { return std::make_shared<AocService>(); });
    kernel.RegisterService("pctl",     []() { return std::make_shared<PctlFactoryService>(); });
    kernel.RegisterService("friend:u", []() { return CreateFriendService("friend:u"); });
    kernel.RegisterService("prepo:u",  []() { return std::make_shared<GenericStubService>("prepo:u"); });
    kernel.RegisterService("nifm:u",   []() { return std::make_shared<NifmStaticService>("nifm:u"); });
    kernel.RegisterService("ssl",      []() { return std::make_shared<SslService>("ssl"); });
    kernel.RegisterService("bsd:u",    []() { return std::make_shared<BsdSocketService>("bsd:u"); });
    kernel.RegisterService("pl:u",     [&services]() { return std::make_shared<SharedFontService>(services); });
    kernel.RegisterService("bcat:u",   []() { return std::make_shared<BcatUserCreatorService>(); });
    kernel.RegisterService("caps:su",  []() { return std::make_shared<GenericStubService>("caps:su"); });
    kernel.RegisterService("csrng",    []() { return std::make_shared<CsrngService>(); });
    kernel.RegisterService("hwopus",   []() { return std::make_shared<HardwareOpusDecoderManagerService>(); });
    kernel.RegisterService("ectx:aw",  []() { return std::make_shared<EctxWriterService>("ectx:aw"); });
    kernel.RegisterService("mm:u",     []() { return std::make_shared<MmNvService>(); });
    kernel.RegisterService("audrec:u", []() { return std::make_shared<GenericStubService>("audrec:u"); });
    kernel.RegisterService("codecctl", []() { return std::make_shared<GenericStubService>("codecctl"); });
    kernel.RegisterService("bt",       []() { return std::make_shared<BluetoothUserService>(); });
    kernel.RegisterService("btm:u",    []() { return std::make_shared<BtmUserService>(); });

    auto reg_priv = [&](const std::string& name, HorizonKernel::ServiceFactory factory) {
        RegisterPrivilegedOrProfileService(kernel, services, name, std::move(factory));
    };
    reg_priv("nvdrv:a",  [&services]() { return std::make_shared<NvDrvService>("nvdrv:a", services); });
    reg_priv("nvdrv:s",  [&services]() { return std::make_shared<NvDrvService>("nvdrv:s", services); });
    reg_priv("nvdrv:t",  [&services]() { return std::make_shared<NvDrvService>("nvdrv:t", services); });
    reg_priv("pctl:a",   []() { return std::make_shared<PctlFactoryService>(); });
    reg_priv("pctl:s",   []() { return std::make_shared<PctlFactoryService>(); });
    reg_priv("pctl:r",   []() { return std::make_shared<PctlFactoryService>(); });
    reg_priv("friend:a", []() { return CreateFriendService("friend:a"); });
    reg_priv("friend:m", []() { return CreateFriendService("friend:m"); });
    reg_priv("friend:s", []() { return CreateFriendService("friend:s"); });
    reg_priv("friend:v", []() { return CreateFriendService("friend:v"); });
    reg_priv("prepo:a",  []() { return std::make_shared<GenericStubService>("prepo:a"); });
    reg_priv("prepo:a2", []() { return std::make_shared<GenericStubService>("prepo:a2"); });
    reg_priv("prepo:m",  []() { return std::make_shared<GenericStubService>("prepo:m"); });
    reg_priv("prepo:s",  []() { return std::make_shared<GenericStubService>("prepo:s"); });
    reg_priv("bcat:a",   []() { return std::make_shared<BcatUserCreatorService>(); });
    reg_priv("bcat:s",   []() { return std::make_shared<BcatUserCreatorService>(); });
    reg_priv("nifm:a",   []() { return std::make_shared<NifmStaticService>("nifm:a"); });
    reg_priv("nifm:s",   []() { return std::make_shared<NifmStaticService>("nifm:s"); });
    reg_priv("pl:s",     [&services]() { return std::make_shared<SharedFontService>(services); });
    reg_priv("ssl:s",    []() { return std::make_shared<SslService>("ssl:s"); });
    reg_priv("bsd:a",    []() { return std::make_shared<BsdSocketService>("bsd:a"); });
    reg_priv("bsd:s",    []() { return std::make_shared<BsdSocketService>("bsd:s"); });
    reg_priv("bsdcfg",   []() { return std::make_shared<GenericStubService>("bsdcfg"); });
    reg_priv("caps:ss",  []() { return std::make_shared<GenericStubService>("caps:ss"); });
    reg_priv("caps:sc",  []() { return std::make_shared<GenericStubService>("caps:sc"); });
    reg_priv("caps:c",   []() { return std::make_shared<GenericStubService>("caps:c"); });
    reg_priv("pcv",      []() { return std::make_shared<GenericStubService>("pcv"); });
    reg_priv("ectx:w",   []() { return std::make_shared<EctxWriterService>("ectx:w"); });
    reg_priv("ectx:r",   []() { return std::make_shared<GenericStubService>("ectx:r"); });
}

}  // namespace wasmnx::runtime
