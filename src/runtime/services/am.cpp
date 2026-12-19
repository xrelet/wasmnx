#include "runtime/services/services.hpp"

#include <cstring>
#include <deque>

namespace wasmnx::runtime {

namespace {

// Switch IStorageAccessor (for AM IStorage)
class AppletStorageAccessor final : public IService {
public:
    explicit AppletStorageAccessor(std::shared_ptr<std::vector<u8>> data) : data_(std::move(data)) {}
    const char* Name() const override { return "IStorageAccessor"; }

    Result HandleCommand(IpcContext& ctx) override {
        switch (ctx.req.command_id) {
            case 0: {  // GetSize -> i64
                ctx.resp.Push<i64>(static_cast<i64>(data_->size()));
                return svc_result::kSuccess;
            }
            case 10: {  // Write(i64 offset, InAutoBuffer)
                i64 offset = ctx.req.ReadArgOr<i64>(0);
                auto in = ctx.ReadInAutoBuffer(0);
                if (offset >= 0 && static_cast<u64>(offset) + in.size() <= data_->size()) {
                    std::memcpy(data_->data() + offset, in.data(), in.size());
                }
                return svc_result::kSuccess;
            }
            case 11: {  // Read(i64 offset, OutAutoBuffer)
                i64 offset = ctx.req.ReadArgOr<i64>(0);
                u64 out_sz = ctx.OutAutoBufferSize(0);
                if (offset >= 0 && static_cast<u64>(offset) < data_->size()) {
                    u64 avail = data_->size() - static_cast<u64>(offset);
                    u64 n = std::min(out_sz, avail);
                    ctx.WriteOutAutoBuffer(data_->data() + offset, static_cast<std::size_t>(n), 0);
                }
                return svc_result::kSuccess;
            }
            default:
                return svc_result::kSuccess;
        }
    }

private:
    std::shared_ptr<std::vector<u8>> data_;
};

class AppletStorageService final : public IService {
public:
    explicit AppletStorageService(std::vector<u8> bytes)
        : data_(std::make_shared<std::vector<u8>>(std::move(bytes))) {}
    const char* Name() const override { return "IStorage(AM)"; }

    Result HandleCommand(IpcContext& ctx) override {
        switch (ctx.req.command_id) {
            case 0:  // Open -> IStorageAccessor
                return ctx.PushInterface(std::make_shared<AppletStorageAccessor>(data_));
            default:
                return sf_result::kUnknownCommandId;
        }
    }

private:
    std::shared_ptr<std::vector<u8>> data_;
};

class CommonStateGetterService final : public IService {
public:
    explicit CommonStateGetterService(HorizonServices& services)
        : services_(services),
          msg_event_(KEventPair::Create(true)),
          sleep_lock_event_(KEventPair::Create(true)),
          res_change_event_(KEventPair::Create(false)) {
        // Queue initial InFocusChanged message (0x0F = FocusStateChanged)
        messages_.push_back(0x0Fu);
    }

    const char* Name() const override { return "ICommonStateGetter"; }

    Result HandleCommand(IpcContext& ctx) override {
        switch (ctx.req.command_id) {
            case 0:  // GetEventHandle -> CopyHandle
                return ctx.PushCopyHandle(msg_event_.readable);
            case 1: {  // ReceiveMessage -> u32 AppletMessage
                if (messages_.empty()) {
                    if (msg_event_.writable) msg_event_.writable->Clear();
                    return am_result::kNoMessages;
                }
                u32 msg = messages_.front();
                messages_.pop_front();
                if (messages_.empty() && msg_event_.writable) {
                    msg_event_.writable->Clear();
                }
                ctx.resp.Push<u32>(msg);
                return svc_result::kSuccess;
            }
            case 5: {  // GetOperationMode -> u8 (0=Handheld, 1=Docked)
                ctx.resp.Push<u8>(services_.OperationMode());
                return svc_result::kSuccess;
            }
            case 6: {  // GetPerformanceMode -> u32 (0=Normal, 1=Boost/Docked)
                ctx.resp.Push<u32>(services_.OperationMode() ? 1u : 0u);
                return svc_result::kSuccess;
            }
            case 8: {  // GetBootMode -> u8 (0=Normal)
                ctx.resp.Push<u8>(0);
                return svc_result::kSuccess;
            }
            case 9: {  // GetCurrentFocusState -> u8 (1 = InFocus)
                ctx.resp.Push<u8>(1);
                return svc_result::kSuccess;
            }
            case 10:  // RequestToAcquireSleepLock
                return svc_result::kSuccess;
            case 13:  // GetAcquiredSleepLockEvent
                return ctx.PushCopyHandle(sleep_lock_event_.readable);
            case 50:  // IsVrModeEnabled -> bool
                ctx.resp.Push<u8>(0);
                return svc_result::kSuccess;
            case 60: {  // GetDefaultDisplayResolution -> u32 w, u32 h
                ctx.resp.Push<u32>(1280);
                ctx.resp.Push<u32>(720);
                return svc_result::kSuccess;
            }
            case 61:  // GetDefaultDisplayResolutionChangeEvent
                return ctx.PushCopyHandle(res_change_event_.readable);
            case 62:  // GetHdcpAuthenticationState
                ctx.resp.Push<i32>(0);
                return svc_result::kSuccess;
            case 66:  // SetCpuBoostMode
                return svc_result::kSuccess;
            case 91:  // GetCurrentPerformanceConfiguration
                ctx.resp.Push<u32>(0x00020004u);
                return svc_result::kSuccess;
            case 300:  // GetSettingsPlatformRegion
                ctx.resp.Push<u8>(1);  // Global
                return svc_result::kSuccess;
            default:
                return svc_result::kSuccess;
        }
    }

private:
    HorizonServices& services_;
    KEventPair msg_event_;
    KEventPair sleep_lock_event_;
    KEventPair res_change_event_;
    std::deque<u32> messages_;
};

class SelfControllerService final : public IService {
public:
    SelfControllerService()
        : launchable_event_(KEventPair::Create(true)),
          suspended_tick_event_(KEventPair::Create(false)) {}

    const char* Name() const override { return "ISelfController"; }

    Result HandleCommand(IpcContext& ctx) override {
        switch (ctx.req.command_id) {
            case 0:   // Exit
            case 1:   // LockExit
            case 2:   // UnlockExit
            case 3:   // EnterFatalSection
            case 4:   // LeaveFatalSection
            case 10:  // SetScreenShotPermission
            case 11:  // SetOperationModeChangedNotification
            case 12:  // SetPerformanceModeChangedNotification
            case 13:  // SetFocusHandlingMode
            case 14:  // SetRestartMessageEnabled
            case 16:  // SetOutOfFocusSuspendingEnabled
            case 19:  // SetAlbumImageOrientation
            case 41:  // IsSystemBufferSharingEnabled
            case 50:  // SetHandlesRequestToDisplay
            case 62:  // SetIdleTimeDetectionExtension
            case 65:  // ReportUserIsActive
            case 68:  // SetAutoSleepDisabled
            case 80:  // SetWirelessPriorityMode
            case 100: // SetAlbumImageTakenNotificationEnabled
            case 130: // SetRecordVolumeMuted
                return svc_result::kSuccess;
            case 9:   // GetLibraryAppletLaunchableEvent -> CopyHandle
                return ctx.PushCopyHandle(launchable_event_.readable);
            case 40: {  // CreateManagedDisplayLayer -> u64 layer_id
                ctx.resp.Push<u64>(1);
                return svc_result::kSuccess;
            }
            case 44: {  // CreateManagedDisplaySeparableLayer -> u64 disp_id, u64 rec_id
                ctx.resp.Push<u64>(1);
                ctx.resp.Push<u64>(2);
                return svc_result::kSuccess;
            }
            case 63:  // GetIdleTimeDetectionExtension
                ctx.resp.Push<u32>(0);
                return svc_result::kSuccess;
            case 67:  // IsIlluminanceAvailable
            case 69:  // IsAutoSleepDisabled
                ctx.resp.Push<u8>(0);
                return svc_result::kSuccess;
            case 90:  // GetAccumulatedSuspendedTickValue
                ctx.resp.Push<u64>(0);
                return svc_result::kSuccess;
            case 91:  // GetAccumulatedSuspendedTickChangedEvent
                return ctx.PushCopyHandle(suspended_tick_event_.readable);
            default:
                return svc_result::kSuccess;
        }
    }

private:
    KEventPair launchable_event_;
    KEventPair suspended_tick_event_;
};

class WindowControllerService final : public IService {
public:
    const char* Name() const override { return "IWindowController"; }

    Result HandleCommand(IpcContext& ctx) override {
        switch (ctx.req.command_id) {
            case 1: {  // GetAppletResourceUserId -> u64 aruid
                ctx.resp.Push<u64>(ctx.kernel.Process().Pid());
                return svc_result::kSuccess;
            }
            case 10:  // AcquireForegroundRights
            case 11:  // ReleaseForegroundRights
                return svc_result::kSuccess;
            default:
                return svc_result::kSuccess;
        }
    }
};

class AudioControllerService final : public IService {
public:
    const char* Name() const override { return "IAudioController"; }

    Result HandleCommand(IpcContext& ctx) override {
        switch (ctx.req.command_id) {
            case 0:  // SetExpectedMasterVolume
                main_vol_ = ctx.req.ReadArgOr<f32>(0, 1.0f);
                lib_vol_ = ctx.req.ReadArgOr<f32>(4, 1.0f);
                return svc_result::kSuccess;
            case 1:  // GetMainAppletExpectedMasterVolume
                ctx.resp.Push<f32>(main_vol_);
                return svc_result::kSuccess;
            case 2:  // GetLibraryAppletExpectedMasterVolume
                ctx.resp.Push<f32>(lib_vol_);
                return svc_result::kSuccess;
            default:
                return svc_result::kSuccess;
        }
    }

private:
    f32 main_vol_ = 1.0f;
    f32 lib_vol_ = 1.0f;
};

class DisplayControllerService final : public IService {
public:
    const char* Name() const override { return "IDisplayController"; }
    Result HandleCommand(IpcContext&) override { return svc_result::kSuccess; }
};

class LibraryAppletAccessorStub final : public IService {
public:
    LibraryAppletAccessorStub() : state_event_(KEventPair::Create(true)) {}
    const char* Name() const override { return "ILibraryAppletAccessor"; }

    Result HandleCommand(IpcContext& ctx) override {
        switch (ctx.req.command_id) {
            case 0:  // GetAppletStateChangedEvent
                return ctx.PushCopyHandle(state_event_.readable);
            case 1:  // IsCompleted
                ctx.resp.Push<u8>(1);
                return svc_result::kSuccess;
            case 30:  // GetResult
                return svc_result::kSuccess;
            case 101:  // PopOutData
                return ctx.PushInterface(std::make_shared<AppletStorageService>(std::vector<u8>(0x100, 0)));
            default:
                return svc_result::kSuccess;
        }
    }

private:
    KEventPair state_event_;
};

class LibraryAppletCreatorService final : public IService {
public:
    const char* Name() const override { return "ILibraryAppletCreator"; }

    Result HandleCommand(IpcContext& ctx) override {
        switch (ctx.req.command_id) {
            case 0:  // CreateLibraryApplet
                return ctx.PushInterface(std::make_shared<LibraryAppletAccessorStub>());
            case 10: {  // CreateStorage(i64 size)
                i64 sz = ctx.req.ReadArgOr<i64>(0, 0);
                std::size_t alloc = (sz > 0 && sz <= 4 * 1024 * 1024) ? static_cast<std::size_t>(sz) : 0;
                return ctx.PushInterface(std::make_shared<AppletStorageService>(std::vector<u8>(alloc, 0)));
            }
            default:
                return svc_result::kSuccess;
        }
    }
};

class ApplicationFunctionsService final : public IService {
public:
    explicit ApplicationFunctionsService(HorizonServices& services)
        : services_(services),
          gpu_err_event_(KEventPair::Create(false)),
          friend_inv_event_(KEventPair::Create(false)),
          notif_event_(KEventPair::Create(false)) {}

    const char* Name() const override { return "IApplicationFunctions"; }

    Result HandleCommand(IpcContext& ctx) override {
        switch (ctx.req.command_id) {
            case 1: {  // PopLaunchParameter(u32 kind) -> IStorage
                u32 kind = ctx.req.ReadArgOr<u32>(0, 1);
                if (kind == 1 && !popped_account_param_) {
                    popped_account_param_ = true;
                    // AccountPreselectedUser (0x88 bytes)
                    std::vector<u8> buf(0x88, 0);
                    u32 magic = 0xC79497CAu;
                    u32 is_selected = 1u;
                    auto uid = services_.DefaultUserId();
                    std::memcpy(buf.data() + 0, &magic, 4);
                    std::memcpy(buf.data() + 4, &is_selected, 4);
                    std::memcpy(buf.data() + 8, uid.data(), 16);
                    return ctx.PushInterface(std::make_shared<AppletStorageService>(std::move(buf)));
                }
                return am_result::kNoDataInChannel;
            }
            case 20: {  // EnsureSaveData -> i64 required_size = 0
                ctx.resp.Push<i64>(0);
                return svc_result::kSuccess;
            }
            case 21: {  // GetDesiredLanguage -> u64 LanguageCode
                ctx.resp.Push<u64>(services_.LanguageCode());
                return svc_result::kSuccess;
            }
            case 22:  // SetTerminateResult
            case 30:  // BeginBlockingHomeButtonShortAndLongPressed
            case 31:  // EndBlockingHomeButtonShortAndLongPressed
            case 32:  // BeginBlockingHomeButton
            case 33:  // EndBlockingHomeButton
            case 60:  // SetMediaPlaybackStateForApplication
            case 66:  // InitializeGamePlayRecording
            case 67:  // SetGamePlayRecordingState
            case 90:  // EnableApplicationCrashReport
                return svc_result::kSuccess;
            case 23: {  // GetDisplayVersion -> char[16]
                char ver[16] = "1.0.0";
                ctx.resp.raw_data.insert(ctx.resp.raw_data.end(), ver, ver + 16);
                return svc_result::kSuccess;
            }
            case 25: {  // ExtendSaveData -> i64 required_size = 0
                ctx.resp.Push<i64>(0);
                return svc_result::kSuccess;
            }
            case 26: {  // GetSaveDataSize -> i64 save, i64 journal
                ctx.resp.Push<i64>(16LL * 1024 * 1024);
                ctx.resp.Push<i64>(4LL * 1024 * 1024);
                return svc_result::kSuccess;
            }
            case 40: {  // NotifyRunning -> bool become_foreground = true
                ctx.resp.Push<u8>(1);
                return svc_result::kSuccess;
            }
            case 50: {  // GetPseudoDeviceId -> 16 bytes
                auto uid = services_.DefaultUserId();
                ctx.resp.raw_data.insert(ctx.resp.raw_data.end(), uid.begin(), uid.end());
                return svc_result::kSuccess;
            }
            case 65: {  // IsGamePlayRecordingSupported -> bool
                ctx.resp.Push<u8>(0);
                return svc_result::kSuccess;
            }
            case 130:  // GetGpuErrorDetectedSystemEvent
                return ctx.PushCopyHandle(gpu_err_event_.readable);
            case 140:  // GetFriendInvitationStorageChannelEvent
                return ctx.PushCopyHandle(friend_inv_event_.readable);
            case 150:  // GetNotificationStorageChannelEvent
                return ctx.PushCopyHandle(notif_event_.readable);
            default:
                return svc_result::kSuccess;
        }
    }

private:
    HorizonServices& services_;
    bool popped_account_param_ = false;
    KEventPair gpu_err_event_;
    KEventPair friend_inv_event_;
    KEventPair notif_event_;
};

class DebugFunctionsService final : public IService {
public:
    const char* Name() const override { return "IDebugFunctions"; }
    Result HandleCommand(IpcContext&) override { return svc_result::kSuccess; }
};

class ApplicationProxyService final : public IService {
public:
    explicit ApplicationProxyService(HorizonServices& services) : services_(services) {}
    const char* Name() const override { return "IApplicationProxy"; }

    Result HandleCommand(IpcContext& ctx) override {
        switch (ctx.req.command_id) {
            case 0:  return ctx.PushInterface(std::make_shared<CommonStateGetterService>(services_));
            case 1:  return ctx.PushInterface(std::make_shared<SelfControllerService>());
            case 2:  return ctx.PushInterface(std::make_shared<WindowControllerService>());
            case 3:  return ctx.PushInterface(std::make_shared<AudioControllerService>());
            case 4:  return ctx.PushInterface(std::make_shared<DisplayControllerService>());
            case 11: return ctx.PushInterface(std::make_shared<LibraryAppletCreatorService>());
            case 20: return ctx.PushInterface(std::make_shared<ApplicationFunctionsService>(services_));
            case 1000: return ctx.PushInterface(std::make_shared<DebugFunctionsService>());
            default: return sf_result::kUnknownCommandId;
        }
    }

private:
    HorizonServices& services_;
};

class AppletOEService final : public IService {
public:
    explicit AppletOEService(HorizonServices& services) : services_(services) {}
    const char* Name() const override { return "appletOE"; }

    Result HandleCommand(IpcContext& ctx) override {
        switch (ctx.req.command_id) {
            case 0:    // OpenApplicationProxy
            case 100:  // appletAE OpenSystemAppletProxy
            case 200:  // appletAE OpenLibraryAppletProxy
            case 201:  // appletAE OpenLibraryAppletProxyOld
                return ctx.PushInterface(std::make_shared<ApplicationProxyService>(services_));
            default:
                return sf_result::kUnknownCommandId;
        }
    }

private:
    HorizonServices& services_;
};

}  // namespace

void RegisterAmServices(HorizonKernel& kernel, HorizonServices& services) {
    kernel.RegisterService("appletOE", [&services]() { return std::make_shared<AppletOEService>(services); });
    if (services.AllowSystemAppletServices()) {
        kernel.RegisterService("appletAE", [&services]() { return std::make_shared<AppletOEService>(services); });
    }
}

}  // namespace wasmnx::runtime
