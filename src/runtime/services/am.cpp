#include "runtime/services/services.hpp"

#include <algorithm>
#include <cstring>
#include <deque>
#include <mutex>

namespace wasmnx::runtime {

namespace {

struct LibraryAppletInfo {
    u32 applet_id = 0;
    u32 mode = 0;  // 0 = AllForeground
};
static_assert(sizeof(LibraryAppletInfo) == 8);

struct AppletIdentityInfo {
    u32 applet_id = 0;
    u32 pad = 0;
    u64 application_id = 0;
};
static_assert(sizeof(AppletIdentityInfo) == 16);

// Switch IStorageAccessor (for AM IStorage)
class AppletStorageAccessor final : public IService {
public:
    explicit AppletStorageAccessor(std::shared_ptr<std::vector<u8>> data, bool read_only = false)
        : data_(std::move(data)), read_only_(read_only) {}
    const char* Name() const override { return "IStorageAccessor"; }

    Result HandleCommand(IpcContext& ctx) override {
        switch (ctx.req.command_id) {
            case 0: {  // GetSize -> i64
                ctx.resp.Push<i64>(static_cast<i64>(data_->size()));
                return svc_result::kSuccess;
            }
            case 10: {  // Write(i64 offset, InAutoBuffer)
                if (read_only_) return am_result::kInvalidParameters;
                i64 offset = ctx.req.ReadArgOr<i64>(0);
                auto in = ctx.ReadInAutoBuffer(0);
                if (offset < 0 || static_cast<u64>(offset) > data_->size()) {
                    return am_result::kInvalidParameters;
                }
                std::size_t avail = data_->size() - static_cast<std::size_t>(offset);
                std::size_t n = std::min(in.size(), avail);
                if (n > 0) {
                    std::memcpy(data_->data() + offset, in.data(), n);
                }
                return svc_result::kSuccess;
            }
            case 11: {  // Read(i64 offset, OutAutoBuffer)
                i64 offset = ctx.req.ReadArgOr<i64>(0);
                u64 out_sz = ctx.OutAutoBufferSize(0);
                if (offset < 0 || static_cast<u64>(offset) > data_->size()) {
                    return am_result::kInvalidParameters;
                }
                u64 avail = data_->size() - static_cast<u64>(offset);
                u64 n = std::min(out_sz, avail);
                if (n > 0) {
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
    bool read_only_ = false;
};

class AppletStorageService final : public IService {
public:
    explicit AppletStorageService(std::vector<u8> bytes, bool read_only = false)
        : data_(std::make_shared<std::vector<u8>>(std::move(bytes))),
          read_only_(read_only) {}
    const char* Name() const override { return "IStorage(AM)"; }

    const std::shared_ptr<std::vector<u8>>& Data() const { return data_; }

    Result HandleCommand(IpcContext& ctx) override {
        switch (ctx.req.command_id) {
            case 0:  // Open -> IStorageAccessor
                return ctx.PushInterface(std::make_shared<AppletStorageAccessor>(data_, read_only_));
            case 1:  // OpenTransferStorage -> ITransferStorageAccessor
                return ctx.PushInterface(std::make_shared<AppletStorageAccessor>(data_, read_only_));
            default:
                return sf_result::kUnknownCommandId;
        }
    }

private:
    std::shared_ptr<std::vector<u8>> data_;
    bool read_only_ = false;
};

std::optional<std::vector<u8>> ExtractStorageBytes(const IpcContext& ctx, std::size_t idx = 0) {
    auto iface = ctx.PopInInterface(idx);
    auto st = std::dynamic_pointer_cast<AppletStorageService>(iface);
    if (!st || !st->Data()) return std::nullopt;
    return *st->Data();
}

u64 ActiveMainApplicationId(HorizonServices& services, HorizonKernel& kernel) {
    if (u64 running_tid = services.RunningApplicationId(); running_tid != 0) {
        return running_tid;
    }
    if (u64 req_tid = services.RequestedLaunchTitleId(); req_tid != 0) {
        return req_tid;
    }
    const auto& titles = services.Titles();
    if (!titles.empty()) {
        return titles.front().title_id;
    }
    return kernel.Process().ProgramId();
}

class LockAccessorService final : public IService {
public:
    explicit LockAccessorService(HorizonServices* services = nullptr, bool is_home_writer_lock = false)
        : services_(services),
          is_home_writer_lock_(is_home_writer_lock),
          event_(KEventPair::Create(true)) {}
    ~LockAccessorService() override {
        if (is_home_writer_lock_ && services_ && locked_) {
            services_->SetHomeButtonWriterLocked(false);
        }
    }
    const char* Name() const override { return "ILockAccessor"; }

    Result HandleCommand(IpcContext& ctx) override {
        switch (ctx.req.command_id) {
            case 1: {  // TryLock(bool return_handle) -> (bool is_locked, CopyHandle event)
                bool return_handle = ctx.req.ReadArgOr<u8>(0, 0) != 0;
                locked_ = true;
                if (is_home_writer_lock_ && services_) {
                    services_->SetHomeButtonWriterLocked(true);
                }
                if (event_.writable) event_.writable->Signal();
                ctx.resp.Push<u8>(1);
                if (return_handle) {
                    return ctx.PushCopyHandle(event_.readable);
                }
                return svc_result::kSuccess;
            }
            case 2: {  // Unlock
                locked_ = false;
                if (is_home_writer_lock_ && services_) {
                    services_->SetHomeButtonWriterLocked(false);
                }
                if (event_.writable) event_.writable->Signal();
                return svc_result::kSuccess;
            }
            case 3:  // GetEvent -> CopyHandle
                return ctx.PushCopyHandle(event_.readable);
            case 4: {  // IsLocked -> bool
                ctx.resp.Push<u8>(locked_ ? 1 : 0);
                return svc_result::kSuccess;
            }
            default:
                return svc_result::kSuccess;
        }
    }

private:
    HorizonServices* services_ = nullptr;
    bool is_home_writer_lock_ = false;
    KEventPair event_;
    bool locked_ = false;
};

struct AppletLifecycleState {
    AppletLifecycleState(HorizonServices& services, bool is_app)
        : services_(services),
          is_application(is_app),
          msg_event(KEventPair::Create(true)),
          sleep_lock_event(KEventPair::Create(true)),
          res_change_event(KEventPair::Create(false)),
          hdcp_event(KEventPair::Create(false)),
          general_channel_event(KEventPair::Create(false)) {
        // Match Ryujinx AppletState & Eden LifecycleManager:
        // System/library applets (qlaunch) wait for ChangeIntoForeground (0x01) before
        // transitioning out of their initial black screen. Applications receive FocusStateChanged (0x0F).
        messages.push_back(0x01u);  // AppletMessage::ChangeIntoForeground
        if (is_application) {
            messages.push_back(0x0Fu);  // AppletMessage::FocusStateChanged
        }
        UpdateMessageEventLocked();
    }

    void PurgeStaleFloatingLocked() {
        if (services_.FloatingApplicationId() == 0ULL) {
            messages.erase(std::remove(messages.begin(), messages.end(), 60u), messages.end());
        }
    }

    void PushMessage(u32 msg) {
        std::lock_guard lock(mutex);
        PurgeStaleFloatingLocked();
        if (msg == 60u) {
            if (services_.FloatingApplicationId() == 0ULL) {
                UpdateMessageEventLocked();
                return;
            }
            if (std::find(messages.begin(), messages.end(), 60u) != messages.end()) {
                UpdateMessageEventLocked();
                return;
            }
        }
        if (msg == 0x01u) {
            in_foreground = true;
        } else if (msg == 0x02u) {
            in_foreground = false;
        }
        messages.push_back(msg);
        if (msg == 0x01u && handles_request_to_display) {
            messages.push_back(51u);  // AppletMessage::RequestToDisplay
        }
        UpdateMessageEventLocked();
    }

    void EnableStartupLogoDisappeared() {
        std::lock_guard lock(mutex);
        startup_logo_disappeared_pending = true;
        UpdateMessageEventLocked();
    }

    void RequestForeground() {
        std::lock_guard lock(mutex);
        const bool needs_fg = !foreground_requested || !in_foreground;
        foreground_requested = true;
        if (needs_fg) {
            bool already_queued = false;
            for (u32 m : messages) {
                if (m == 0x01u) {
                    already_queued = true;
                    break;
                }
            }
            if (!already_queued && (!foreground_acknowledged || !in_foreground)) {
                in_foreground = true;
                messages.push_back(0x01u);  // AppletMessage::ChangeIntoForeground
                if (handles_request_to_display) {
                    messages.push_back(51u);  // AppletMessage::RequestToDisplay
                }
            }
        }
        UpdateMessageEventLocked();
    }

    bool TryReceiveMessage(u32& out_msg) {
        std::lock_guard lock(mutex);
        PurgeStaleFloatingLocked();
        while (!messages.empty()) {
            out_msg = messages.front();
            messages.pop_front();
            if (out_msg == 60u && services_.FloatingApplicationId() == 0ULL) {
                continue;
            }
            if (out_msg == 0x01u) {
                foreground_acknowledged = true;
            }
            UpdateMessageEventLocked();
            return true;
        }
        if (startup_logo_disappeared_pending) {
            startup_logo_disappeared_pending = false;
            out_msg = 95u;  // AppletMessage::StartupLogoDisappeared (FW 21.0+)
            UpdateMessageEventLocked();
            return true;
        }
        UpdateMessageEventLocked();
        return false;
    }

    void UpdateMessageEvent() {
        std::lock_guard lock(mutex);
        UpdateMessageEventLocked();
    }

    void UpdateMessageEventLocked() {
        if (!msg_event.writable) return;
        PurgeStaleFloatingLocked();
        if (!messages.empty() || startup_logo_disappeared_pending) {
            msg_event.writable->Signal();
        } else {
            msg_event.writable->Clear();
        }
    }

    void SetHandlesRequestToDisplay(bool enable) {
        std::lock_guard lock(mutex);
        handles_request_to_display = enable;
        if (enable) {
            messages.push_back(51u);  // AppletMessage::RequestToDisplay
            UpdateMessageEventLocked();
        }
    }

    void NotifyReturnedToForeground() {
        std::lock_guard lock(mutex);
        in_foreground = true;
        bool already_queued = false;
        for (u32 m : messages) {
            if (m == 0x01u) {
                already_queued = true;
                break;
            }
        }
        if (!already_queued) {
            messages.push_back(0x01u);  // AppletMessage::ChangeIntoForeground
            if (handles_request_to_display) {
                messages.push_back(51u);  // AppletMessage::RequestToDisplay
            }
        }
        UpdateMessageEventLocked();
    }

    void PushGeneralChannel(std::vector<u8> bytes) {
        std::lock_guard lock(mutex);
        general_channel.push_back(std::move(bytes));
        if (general_channel_event.writable) {
            general_channel_event.writable->Signal();
        }
    }

    bool PopGeneralChannel(std::vector<u8>& out) {
        std::lock_guard lock(mutex);
        if (general_channel.empty()) {
            if (general_channel_event.writable) {
                general_channel_event.writable->Clear();
            }
            return false;
        }
        out = std::move(general_channel.front());
        general_channel.pop_front();
        if (general_channel.empty() && general_channel_event.writable) {
            general_channel_event.writable->Clear();
        }
        return true;
    }

    HorizonServices& services_;
    std::mutex mutex;
    bool is_application = true;
    bool in_foreground = true;
    bool foreground_requested = false;
    bool foreground_acknowledged = false;
    bool handles_request_to_display = false;
    bool startup_logo_disappeared_pending = false;
    KEventPair msg_event;
    KEventPair sleep_lock_event;
    KEventPair res_change_event;
    KEventPair hdcp_event;
    KEventPair general_channel_event;
    std::deque<u32> messages;
    std::deque<std::vector<u8>> general_channel;
};

class CommonStateGetterService final : public IService {
public:
    CommonStateGetterService(HorizonServices& services, std::shared_ptr<AppletLifecycleState> state)
        : services_(services),
          state_(std::move(state)) {}

    const char* Name() const override { return "ICommonStateGetter"; }

    Result HandleCommand(IpcContext& ctx) override {
        switch (ctx.req.command_id) {
            case 0:  // GetEventHandle -> CopyHandle
                return ctx.PushCopyHandle(state_->msg_event.readable);
            case 1: {  // ReceiveMessage -> u32 AppletMessage
                u32 msg = 0;
                if (!state_->TryReceiveMessage(msg)) {
                    return am_result::kNoMessages;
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
            case 9: {  // GetCurrentFocusState -> u8 (1 = InFocus, 2 = OutOfFocus)
                ctx.resp.Push<u8>(services_.CurrentFocusState());
                return svc_result::kSuccess;
            }
            case 10: {  // RequestToAcquireSleepLock
                if (state_->sleep_lock_event.writable) state_->sleep_lock_event.writable->Signal();
                return svc_result::kSuccess;
            }
            case 11:    // ReleaseSleepLock
            case 12: {  // ReleaseSleepLockTransiently
                if (state_->sleep_lock_event.writable) state_->sleep_lock_event.writable->Clear();
                return svc_result::kSuccess;
            }
            case 13:  // GetAcquiredSleepLockEvent
                return ctx.PushCopyHandle(state_->sleep_lock_event.readable);
            case 20: {  // PushToGeneralChannel(IStorage)
                if (auto bytes = ExtractStorageBytes(ctx, 0)) {
                    state_->PushGeneralChannel(std::move(*bytes));
                }
                return svc_result::kSuccess;
            }
            case 30:  // GetHomeButtonReaderLockAccessor -> ILockAccessor
            case 31:  // GetReaderLockAccessorEx(u32 button_type) -> ILockAccessor
                return ctx.PushInterface(std::make_shared<LockAccessorService>(&services_, false));
            case 32: {  // GetWriterLockAccessorEx(u32 button_type: 0=HomeButton) -> ILockAccessor
                const bool is_home_lock = (ctx.req.ReadArgOr<u32>(0, 0) == 0u);
                return ctx.PushInterface(std::make_shared<LockAccessorService>(&services_, is_home_lock));
            }
            case 100: {  // SetHandlingHomeButtonShortPressedEnabled(bool enabled)
                // Enables delivering DetectShortPressingHomeButton directly to this applet
                // (e.g. starter's SceneEndHome "Setup complete! Press HOME").
                const bool enabled = ctx.req.ReadArgOr<u8>(0, 0) != 0;
                services_.SetHandlingHomeButtonShortPressedEnabled(enabled);
                return svc_result::kSuccess;
            }
            case 50:  // IsVrModeEnabled -> bool
                ctx.resp.Push<u8>(0);
                return svc_result::kSuccess;
            case 51:  // SetVrModeEnabled
            case 52:  // SetLcdBacklightOffEnabled
            case 53:  // BeginVrModeEx
            case 54:  // EndVrModeEx
            case 66:  // SetCpuBoostMode
            case 900: // SetRequestExitToLibraryAppletAtExecuteNextProgramEnabled
                return svc_result::kSuccess;
            case 60: {  // GetDefaultDisplayResolution -> u32 w, u32 h
                ctx.resp.Push<u32>(1280);
                ctx.resp.Push<u32>(720);
                return svc_result::kSuccess;
            }
            case 61:  // GetDefaultDisplayResolutionChangeEvent
                return ctx.PushCopyHandle(state_->res_change_event.readable);
            case 62:  // GetHdcpAuthenticationState
                ctx.resp.Push<i32>(0);
                return svc_result::kSuccess;
            case 63:  // GetHdcpAuthenticationStateChangeEvent
                return ctx.PushCopyHandle(state_->hdcp_event.readable);
            case 68:  // GetBuiltInDisplayType -> s32 (0 = LCD)
                ctx.resp.Push<i32>(0);
                return svc_result::kSuccess;
            case 91:  // GetCurrentPerformanceConfiguration
                ctx.resp.Push<u32>(0x00020004u);
                return svc_result::kSuccess;
            case 120: {  // GetAppletLaunchedHistory -> (s32 count, OutArray<AppletId>)
                const u32 aid = services_.EffectiveSystemAppletKind();
                ctx.WriteOutAutoBuffer(&aid, sizeof(aid), 0);
                ctx.resp.Push<i32>(1);
                return svc_result::kSuccess;
            }
            case 130: {  // EnableStartupLogoDisappearedMessage (FW 21.0+)
                state_->EnableStartupLogoDisappeared();
                return svc_result::kSuccess;
            }
            case 200: {  // GetOperationModeSystemInfo -> u32
                ctx.resp.Push<u32>(0);
                return svc_result::kSuccess;
            }
            case 300:  // GetSettingsPlatformRegion
                ctx.resp.Push<u8>(1);  // Global
                return svc_result::kSuccess;
            case 610:  // FW 20.0+
            case 611:  // FW 20.0+
                ctx.resp.Push<u32>(0);
                return svc_result::kSuccess;
            default:
                return svc_result::kSuccess;
        }
    }

private:
    HorizonServices& services_;
    std::shared_ptr<AppletLifecycleState> state_;
};

class SelfControllerService final : public IService {
public:
    SelfControllerService(HorizonServices& services, std::shared_ptr<AppletLifecycleState> state)
        : services_(services),
          state_(std::move(state)),
          launchable_event_(KEventPair::Create(true)),
          suspended_tick_event_(KEventPair::Create(true)) {}

    const char* Name() const override { return "ISelfController"; }

    Result HandleCommand(IpcContext& ctx) override {
        switch (ctx.req.command_id) {
            case 0:   // Exit
                services_.SetLibraryAppletExitRequested(true);
                services_.PushHostWindowEvent(HostWindowEvent::AppletExited);
                return svc_result::kSuccess;
            case 1:   // LockExit
            case 2:   // UnlockExit
            case 3:   // EnterFatalSection
            case 4:   // LeaveFatalSection
            case 10:  // SetScreenShotPermission
            case 11:  // SetOperationModeChangedNotification
            case 12:  // SetPerformanceModeChangedNotification
            case 14:  // SetRestartMessageEnabled
            case 19:  // SetAlbumImageOrientation
            case 51:  // ApproveToDisplay
            case 62:  // SetIdleTimeDetectionExtension
            case 65:  // ReportUserIsActive
            case 68:  // SetAutoSleepDisabled
            case 80:  // SetWirelessPriorityMode
            case 100: // SetAlbumImageTakenNotificationEnabled
            case 120: // SaveCurrentScreenshot
            case 130: // SetRecordVolumeMuted
                return svc_result::kSuccess;
            case 16: {  // SetOutOfFocusSuspendingEnabled(bool enabled)
                const bool enabled = ctx.req.ReadArgOr<u8>(0, 0) != 0;
                services_.SetOutOfFocusSuspendingEnabled(enabled);
                return svc_result::kSuccess;
            }
            case 50: {  // SetHandlesRequestToDisplay(bool enable)
                const bool enable = ctx.req.ReadArgOr<u8>(0, 0) != 0;
                if (state_) {
                    state_->SetHandlesRequestToDisplay(enable);
                }
                return svc_result::kSuccess;
            }
            case 13: {  // SetFocusHandlingMode(bool notify, bool background, bool suspend)
                const bool notify_focus = ctx.req.ReadArgOr<u8>(0, 0) != 0;
                const bool notify_bg = ctx.req.ReadArgOr<u8>(1, 0) != 0;
                const bool bg_suspend = ctx.req.ReadArgOr<u8>(2, 1) != 0;
                services_.SetFocusHandlingMode(notify_focus, notify_bg, bg_suspend);
                if (state_) state_->UpdateMessageEvent();
                return svc_result::kSuccess;
            }
            case 9:   // GetLibraryAppletLaunchableEvent -> CopyHandle
                if (launchable_event_.writable) launchable_event_.writable->Signal();
                return ctx.PushCopyHandle(launchable_event_.readable);
            case 40: {  // CreateManagedDisplayLayer -> u64 layer_id
                ctx.resp.Push<u64>(1);
                return svc_result::kSuccess;
            }
            case 41:  // IsSystemBufferSharingEnabled -> enabled for system/library applets
                return services_.EnsureSharedBufferSession();
            case 42: {  // GetSystemSharedLayerHandle -> (u64 buffer_id, u64 layer_id)
                Result r = services_.EnsureSharedBufferSession();
                if (r.IsFailure()) return r;
                ctx.resp.Push<u64>(services_.SharedBufferId());
                ctx.resp.Push<u64>(services_.SharedLayerId());
                return svc_result::kSuccess;
            }
            case 43: {  // GetSystemSharedBufferHandle -> u64 buffer_id
                Result r = services_.EnsureSharedBufferSession();
                if (r.IsFailure()) return r;
                ctx.resp.Push<u64>(services_.SharedBufferId());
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
                ctx.resp.Push<u8>(1);
                return svc_result::kSuccess;
            case 69:  // IsAutoSleepDisabled
                ctx.resp.Push<u8>(0);
                return svc_result::kSuccess;
            case 71: {  // GetCurrentIlluminanceEx -> (bool over_limit, f32 illuminance)
                ctx.resp.Push<u8>(1);
                ctx.resp.PushZero(3);
                ctx.resp.Push<f32>(10000.0f);
                return svc_result::kSuccess;
            }
            case 90:  // GetAccumulatedSuspendedTickValue
                ctx.resp.Push<u64>(0);
                return svc_result::kSuccess;
            case 91:  // GetAccumulatedSuspendedTickChangedEvent
                return ctx.PushCopyHandle(suspended_tick_event_.readable);
            case 230:  // FW 20.0+ -> u16(0)
                ctx.resp.Push<u16>(0);
                return svc_result::kSuccess;
            case 240:  // FW 20.0+
                return svc_result::kSuccess;
            default:
                return svc_result::kSuccess;
        }
    }

private:
    HorizonServices& services_;
    std::shared_ptr<AppletLifecycleState> state_;
    KEventPair launchable_event_;
    KEventPair suspended_tick_event_;
};

class WindowControllerService final : public IService {
public:
    explicit WindowControllerService(HorizonServices& services) : services_(services) {}
    const char* Name() const override { return "IWindowController"; }

    Result HandleCommand(IpcContext& ctx) override {
        switch (ctx.req.command_id) {
            case 1: {  // GetAppletResourceUserId -> u64 aruid
                ctx.resp.Push<u64>(ctx.kernel.Process().Pid());
                return svc_result::kSuccess;
            }
            case 10:  // AcquireForegroundRights
            case 11:  // ReleaseForegroundRights
            case 12:  // RejectToChangeIntoBackground
                return svc_result::kSuccess;
            case 20: {  // SetAppletWindowVisibility(bool visible)
                const bool visible = ctx.req.ReadArgOr<u8>(0, 1) != 0;
                services_.SetOverlayWindowVisible(visible);
                return svc_result::kSuccess;
            }
            case 21:  // SetAppletGpuTimeSlice
                return svc_result::kSuccess;
            default:
                return svc_result::kSuccess;
        }
    }

private:
    HorizonServices& services_;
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
            case 3:  // ChangeMainAppletMasterVolume
            case 4:  // SetTransparentVolumeRate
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
    explicit DisplayControllerService(HorizonServices& services) : services_(services) {}
    const char* Name() const override { return "IDisplayController"; }
    Result HandleCommand(IpcContext& ctx) override {
        switch (ctx.req.command_id) {
            case 0:   // GetLastForegroundCaptureImage
                WriteCaptureBuffer(ctx, 0, 1);
                return svc_result::kSuccess;
            case 2:   // GetLastApplicationCaptureImage
                WriteCaptureBuffer(ctx, 1, 0);
                return svc_result::kSuccess;
            case 3:   // GetCallerAppletCaptureImage
                WriteCaptureBuffer(ctx, 2, 0);
                return svc_result::kSuccess;
            case 5: { // GetLastForegroundCaptureImageEx -> bool was_written
                WriteCaptureBuffer(ctx, 0, 1);
                ctx.resp.Push<u8>(1);
                return svc_result::kSuccess;
            }
            case 6: { // GetLastApplicationCaptureImageEx -> bool was_written
                WriteCaptureBuffer(ctx, 1, 0);
                ctx.resp.Push<u8>(1);
                return svc_result::kSuccess;
            }
            case 7: { // GetCallerAppletCaptureImageEx -> bool was_written
                WriteCaptureBuffer(ctx, 2, 0);
                ctx.resp.Push<u8>(1);
                return svc_result::kSuccess;
            }
            case 10:  // AcquireLastApplicationCaptureBuffer
            case 12:  // AcquireLastForegroundCaptureBuffer
            case 14:  // AcquireCallerAppletCaptureBuffer
                return am_result::kNotSupported;
            case 22: {  // AcquireLastApplicationCaptureSharedBuffer -> (bool was_written, s32 slot_idx=0)
                Result r = services_.EnsureSharedBufferSession();
                if (r.IsFailure()) return r;
                const bool written = services_.WriteSharedCaptureSlot(0u, 1u, 0u);
                ctx.resp.Push<u8>(written ? 1u : 0u);
                ctx.resp.PushZero(3);
                ctx.resp.Push<i32>(0);
                return svc_result::kSuccess;
            }
            case 24: {  // AcquireLastForegroundCaptureSharedBuffer -> (bool was_written, s32 slot_idx=1)
                Result r = services_.EnsureSharedBufferSession();
                if (r.IsFailure()) return r;
                const bool written = services_.WriteSharedCaptureSlot(1u, 0u, 1u);
                ctx.resp.Push<u8>(written ? 1u : 0u);
                ctx.resp.PushZero(3);
                ctx.resp.Push<i32>(1);
                return svc_result::kSuccess;
            }
            case 26: {  // AcquireCallerAppletCaptureSharedBuffer -> (bool was_written, s32 slot_idx=2)
                Result r = services_.EnsureSharedBufferSession();
                if (r.IsFailure()) return r;
                const bool written = services_.WriteSharedCaptureSlot(2u, 2u, 0u);
                ctx.resp.Push<u8>(written ? 1u : 0u);
                ctx.resp.PushZero(3);
                ctx.resp.Push<i32>(2);
                return svc_result::kSuccess;
            }
            case 20: {  // ClearCaptureBuffer(bool unk0 @ 0, i32 slot_idx @ 4, u32 rgba_color @ 8)
                const i32 slot_idx = ctx.req.ReadArgOr<i32>(4, -1);
                const u32 rgba_color = ctx.req.ReadArgOr<u32>(8, 0u);
                if (services_.SharedBufferEnabled() && slot_idx >= 0 && slot_idx < 3) {
                    services_.FillSharedBufferSlotColor(slot_idx, rgba_color);
                } else {
                    services_.ClearCaptureImages();
                }
                return svc_result::kSuccess;
            }
            case 8:   // TakeScreenShotOfOwnLayer
            case 11:  // ReleaseLastApplicationCaptureBuffer
            case 13:  // ReleaseLastForegroundCaptureBuffer
            case 15:  // ReleaseCallerAppletCaptureBuffer
            case 23:  // ReleaseLastApplicationCaptureSharedBuffer
            case 25:  // ReleaseLastForegroundCaptureSharedBuffer
            case 27:  // ReleaseCallerAppletCaptureSharedBuffer
                return svc_result::kSuccess;
            default:
                return svc_result::kSuccess;
        }
    }

private:
    void WriteCaptureBuffer(IpcContext& ctx, u32 primary_kind, u32 fallback_kind) const {
        const auto out_desc = ctx.GetOutAutoDesc(0);
        if (out_desc.address == 0 || out_desc.size == 0) return;
        const std::size_t write_sz =
            static_cast<std::size_t>(std::min<u64>(out_desc.size, HorizonServices::kCaptureImageBytes));
        std::vector<u8> img = services_.CopyCaptureImage(primary_kind);
        if (img.empty() && fallback_kind != primary_kind) {
            img = services_.CopyCaptureImage(fallback_kind);
        }
        if (!img.empty()) {
            if (img.size() < write_sz) {
                img.resize(write_sz, 0xFFu);
            }
            ctx.WriteOutAutoBuffer(img.data(), write_sz, 0);
            services_.NotifyHostRamWrite(out_desc.address, write_sz);
            return;
        }
        std::vector<u8> buf(write_sz, 0);
        for (std::size_t i = 0; i + 4 <= write_sz; i += 4) {
            buf[i + 0] = 0x18;
            buf[i + 1] = 0x1C;
            buf[i + 2] = 0x24;
            buf[i + 3] = 0xFF;
        }
        ctx.WriteOutAutoBuffer(buf.data(), buf.size(), 0);
        services_.NotifyHostRamWrite(out_desc.address, write_sz);
    }

    HorizonServices& services_;
};

class LibraryAppletAccessorService final : public IService {
public:
    struct SharedWaitState {
        std::mutex mutex;
        bool started = false;
        bool completed = false;
        bool out_data_ever_pushed = false;
        bool fallback_popped = false;
        u32 result = 0;
        std::deque<std::vector<u8>> out_data;
        std::deque<std::vector<u8>> interactive_out_data;
        KEventPair state_event;
        KEventPair out_data_event;
        KEventPair interactive_out_event;
        KEventPair exit_req_event;

        SharedWaitState()
            : state_event(KEventPair::Create(false)),
              out_data_event(KEventPair::Create(false)),
              interactive_out_event(KEventPair::Create(false)),
              exit_req_event(KEventPair::Create(false)) {}
    };

    LibraryAppletAccessorService(HorizonServices& services, u32 applet_id = 0, u32 mode = 0)
        : services_(services),
          applet_id_(applet_id),
          mode_(mode),
          wait_(std::make_shared<SharedWaitState>()) {
        if (!services_.LleLibraryAppletsAvailable()) {
            wait_->completed = true;
            if (wait_->state_event.writable) wait_->state_event.writable->Signal();
            if (wait_->out_data_event.writable) wait_->out_data_event.writable->Signal();
        }
    }

    const char* Name() const override { return "ILibraryAppletAccessor"; }

    PendingLibraryAppletRequest MakeRequest() const {
        PendingLibraryAppletRequest req{};
        req.applet_id = applet_id_;
        req.mode = mode_;
        req.suspend_caller_out_of_focus = suspend_caller_out_of_focus_;
        req.in_data_buffers = pushed_in_data_;
        return req;
    }

    // Routes the applet's output and completion to this accessor.
    void BeginWait() {
        const bool lle = services_.LleLibraryAppletsAvailable() && applet_id_ != 0;
        {
            std::lock_guard lock(wait_->mutex);
            wait_->started = true;
            if (lle) {
                wait_->completed = false;
                wait_->out_data_ever_pushed = false;
                wait_->fallback_popped = false;
                wait_->result = 0;
                wait_->out_data.clear();
                wait_->interactive_out_data.clear();
                if (wait_->state_event.writable) wait_->state_event.writable->Clear();
                if (wait_->out_data_event.writable) wait_->out_data_event.writable->Clear();
                if (wait_->interactive_out_event.writable) {
                    wait_->interactive_out_event.writable->Clear();
                }
            } else {
                wait_->completed = true;
                if (wait_->state_event.writable) wait_->state_event.writable->Signal();
                if (wait_->out_data_event.writable) wait_->out_data_event.writable->Signal();
            }
        }
        if (lle) {
            std::weak_ptr<SharedWaitState> weak_wait = wait_;
            services_.SetActiveLibraryAppletCompleter(
                [weak_wait](u32 res, std::vector<std::vector<u8>> out_bufs) {
                    auto w = weak_wait.lock();
                    if (!w) return;
                    std::lock_guard lock(w->mutex);
                    w->result = res;
                    for (auto& b : out_bufs) {
                        w->out_data.push_back(std::move(b));
                        w->out_data_ever_pushed = true;
                    }
                    w->completed = true;
                    if (!w->out_data.empty() && w->out_data_event.writable) {
                        w->out_data_event.writable->Signal();
                    }
                    if (w->state_event.writable) {
                        w->state_event.writable->Signal();
                    }
                });
            services_.SetActiveLibraryAppletInteractiveOutSink(
                [weak_wait](std::vector<u8> data) {
                    auto w = weak_wait.lock();
                    if (!w) return;
                    std::lock_guard lock(w->mutex);
                    w->interactive_out_data.push_back(std::move(data));
                    if (w->interactive_out_event.writable) {
                        w->interactive_out_event.writable->Signal();
                    }
                });
        }
    }

    Result HandleCommand(IpcContext& ctx) override {
        switch (ctx.req.command_id) {
            case 0:  // GetAppletStateChangedEvent
                return ctx.PushCopyHandle(wait_->state_event.readable);
            case 1: {  // IsCompleted -> bool
                std::lock_guard lock(wait_->mutex);
                ctx.resp.Push<u8>(wait_->completed ? 1 : 0);
                return svc_result::kSuccess;
            }
            case 10: {  // Start
                BeginWait();
                services_.EnqueuePendingLibraryAppletRequest(MakeRequest());
                return svc_result::kSuccess;
            }
            case 20:    // RequestExit
            case 25: {  // Terminate
                bool was_waiting = false;
                {
                    std::lock_guard lock(wait_->mutex);
                    was_waiting = wait_->started && !wait_->completed;
                    wait_->completed = true;
                    if (wait_->state_event.writable) wait_->state_event.writable->Signal();
                    if (wait_->exit_req_event.writable) wait_->exit_req_event.writable->Signal();
                }
                if (was_waiting) {
                    services_.PushHostWindowEvent(HostWindowEvent::TerminateLibraryApplet);
                }
                return svc_result::kSuccess;
            }
            case 30: {  // GetResult
                std::lock_guard lock(wait_->mutex);
                return Result{wait_->result};
            }
            case 50: {  // SetOutOfFocusApplicationSuspendingEnabled(bool enabled)
                suspend_caller_out_of_focus_ = ctx.req.ReadArgOr<u8>(0, 0) != 0;
                return svc_result::kSuccess;
            }
            case 60:  // PresetLibraryAppletGpuTimeSliceZero
            case 90:  // Cmd90 (20.0.0+)
            case 150: // RequestForAppletToGetForeground
                return svc_result::kSuccess;
            case 100: {  // PushInData(IStorage)
                if (auto bytes = ExtractStorageBytes(ctx, 0)) {
                    pushed_in_data_.push_back(*bytes);
                    if (!services_.LleLibraryAppletsAvailable()) {
                        services_.PushLibraryAppletInData(std::move(*bytes));
                    }
                }
                return svc_result::kSuccess;
            }
            case 101: {  // PopOutData -> IStorage
                {
                    std::lock_guard lock(wait_->mutex);
                    if (!wait_->out_data.empty()) {
                        auto data = std::move(wait_->out_data.front());
                        wait_->out_data.pop_front();
                        if (wait_->out_data.empty() && wait_->out_data_event.writable) {
                            wait_->out_data_event.writable->Clear();
                        }
                        return ctx.PushInterface(std::make_shared<AppletStorageService>(std::move(data)));
                    }
                    if (auto data = services_.PopLibraryAppletOutData()) {
                        wait_->out_data_ever_pushed = true;
                        return ctx.PushInterface(std::make_shared<AppletStorageService>(std::move(*data)));
                    }
                    // If the applet completed (e.g. unavailable, aborted, or dismissed via Home)
                    // without ever pushing an OutData storage, provide one zeroed fallback storage
                    // so callers like qlaunch do not abort on 0x480 (AM::NoStorage), then return
                    // kNoDataInChannel on any subsequent PopOutData call.
                    if (wait_->completed && !wait_->out_data_ever_pushed && !wait_->fallback_popped) {
                        wait_->fallback_popped = true;
                        if (applet_id_ == 0x10u) {
                            // Player Select UiReturnArg (0x18 bytes): ResultCancelledByUser = Result{124, 1} = 0x27C
                            std::vector<u8> cancel(0x18, 0);
                            const u32 cancelled_res = Result{result_module::kAccount, 1}.raw;
                            std::memcpy(cancel.data(), &cancelled_res, 4);
                            return ctx.PushInterface(
                                std::make_shared<AppletStorageService>(std::move(cancel)));
                        }
                        return ctx.PushInterface(
                            std::make_shared<AppletStorageService>(std::vector<u8>(0x100, 0)));
                    }
                }
                if (services_.LleLibraryAppletsAvailable()) {
                    return am_result::kNoDataInChannel;
                }
                // Retail game fallback: return zeroed storage so games without LLE applet active don't stall
                return ctx.PushInterface(std::make_shared<AppletStorageService>(std::vector<u8>(0x100, 0)));
            }
            case 103: {  // PushInteractiveInData(IStorage)
                if (auto bytes = ExtractStorageBytes(ctx, 0)) {
                    services_.PushLibraryAppletInteractiveInData(std::move(*bytes));
                }
                return svc_result::kSuccess;
            }
            case 104: {  // PopInteractiveOutData -> IStorage
                {
                    std::lock_guard lock(wait_->mutex);
                    if (!wait_->interactive_out_data.empty()) {
                        auto data = std::move(wait_->interactive_out_data.front());
                        wait_->interactive_out_data.pop_front();
                        if (wait_->interactive_out_data.empty() &&
                            wait_->interactive_out_event.writable) {
                            wait_->interactive_out_event.writable->Clear();
                        }
                        return ctx.PushInterface(
                            std::make_shared<AppletStorageService>(std::move(data)));
                    }
                }
                if (auto data = services_.PopLibraryAppletInteractiveOutData()) {
                    return ctx.PushInterface(std::make_shared<AppletStorageService>(std::move(*data)));
                }
                return am_result::kNoDataInChannel;
            }
            case 105:  // GetPopOutDataEvent
                return ctx.PushCopyHandle(wait_->out_data_event.readable);
            case 106:  // GetPopInteractiveOutDataEvent
                return ctx.PushCopyHandle(wait_->interactive_out_event.readable);
            case 110:  // NeedsToExitProcess -> bool
                ctx.resp.Push<u8>(0);
                return svc_result::kSuccess;
            case 160:  // GetIndirectLayerConsumerHandle -> u64
                ctx.resp.Push<u64>(1);
                return svc_result::kSuccess;
            case 170:  // GetExitRequestedEvent (22.0.0+)
                return ctx.PushCopyHandle(wait_->exit_req_event.readable);
            default:
                return svc_result::kSuccess;
        }
    }

private:
    HorizonServices& services_;
    u32 applet_id_ = 0;
    u32 mode_ = 0;
    bool suspend_caller_out_of_focus_ = false;
    std::vector<std::vector<u8>> pushed_in_data_;
    std::shared_ptr<SharedWaitState> wait_;
};

class LibraryAppletCreatorService final : public IService {
public:
    explicit LibraryAppletCreatorService(HorizonServices& services) : services_(services) {}
    const char* Name() const override { return "ILibraryAppletCreator"; }

    Result HandleCommand(IpcContext& ctx) override {
        switch (ctx.req.command_id) {
            case 0:    // CreateLibraryAppletOld(u32 applet_id, u32 mode)
            case 3: {  // CreateLibraryApplet(u32 applet_id, u32 mode, u64 thread_id) [20.0.0+]
                u32 applet_id = ctx.req.ReadArgOr<u32>(0, 0);
                u32 mode = ctx.req.ReadArgOr<u32>(4, 0);
                return ctx.PushInterface(std::make_shared<LibraryAppletAccessorService>(services_, applet_id, mode));
            }
            case 1: {  // TerminateAllLibraryApplets
                return svc_result::kSuccess;
            }
            case 2: {  // AreAnyLibraryAppletsLeft -> bool
                ctx.resp.Push<u8>(0);
                return svc_result::kSuccess;
            }
            case 10: {  // CreateStorage(i64 size)
                i64 sz = ctx.req.ReadArgOr<i64>(0, 0);
                if (sz < 0) return am_result::kInvalidParameters;
                std::size_t alloc = (sz > 0 && sz <= 16 * 1024 * 1024) ? static_cast<std::size_t>(sz) : 0;
                return ctx.PushInterface(std::make_shared<AppletStorageService>(std::vector<u8>(alloc, 0)));
            }
            case 11: {  // CreateTransferMemoryStorage(bool is_writable, i64 size, CopyHandle tmem)
                bool is_writable = ctx.req.ReadArgOr<u8>(0, 1) != 0;
                i64 sz = ctx.req.ReadArgOr<i64>(8, 0);
                if (sz <= 0 && ctx.req.raw_data.size() >= 12) {
                    // Fallback if caller tightly packed without 8-byte alignment
                    sz = ctx.req.ReadArgOr<i64>(4, 0);
                }
                return CreateTransferMemoryStorageImpl(ctx, sz, !is_writable);
            }
            case 12: {  // CreateHandleStorage(i64 size, CopyHandle tmem)
                i64 sz = ctx.req.ReadArgOr<i64>(0, 0);
                return CreateTransferMemoryStorageImpl(ctx, sz, false);
            }
            default:
                return svc_result::kSuccess;
        }
    }

private:
    Result CreateTransferMemoryStorageImpl(IpcContext& ctx, i64 size, bool read_only) {
        if (size < 0 || size > 32 * 1024 * 1024) {
            return am_result::kInvalidParameters;
        }
        std::vector<u8> bytes(static_cast<std::size_t>(size), 0);
        if (!ctx.req.copy_handles.empty() && size > 0) {
            auto tmem = ctx.kernel.Process().Handles().Get<KTransferMemory>(ctx.req.copy_handles[0]);
            if (tmem) {
                u64 copy_sz = std::min<u64>(static_cast<u64>(size), tmem->Size());
                if (!tmem->ReadHost(0, bytes.data(), copy_sz)) {
                    ctx.memory.ReadBytes(tmem->OwnerAddress(), bytes.data(), copy_sz);
                }
            }
        }
        return ctx.PushInterface(std::make_shared<AppletStorageService>(std::move(bytes), read_only));
    }

    HorizonServices& services_;
};

class ProcessWindingControllerService final : public IService {
public:
    explicit ProcessWindingControllerService(HorizonServices& services) : services_(services) {}
    const char* Name() const override { return "IProcessWindingController"; }

    Result HandleCommand(IpcContext& ctx) override {
        switch (ctx.req.command_id) {
            case 0: {  // GetLaunchReason -> AppletProcessLaunchReason (4 bytes)
                ctx.resp.Push<u32>(services_.UnwoundLibraryApplet() ? 1u : 0u);
                return svc_result::kSuccess;
            }
            case 11: {  // OpenCallingLibraryApplet -> ILibraryAppletAccessor
                if (auto applet = services_.UnwoundLibraryApplet()) {
                    return ctx.PushInterface(std::move(applet));
                }
                return ctx.PushInterface(std::make_shared<LibraryAppletAccessorService>(services_));
            }
            case 21: {  // PushContext(IStorage)
                auto bytes = ExtractStorageBytes(ctx, 0);
                if (!bytes) return am_result::kInvalidParameters;
                services_.PushWindingContext(std::move(*bytes));
                return svc_result::kSuccess;
            }
            case 22: {  // PopContext -> IStorage
                auto data = services_.PopWindingContext();
                if (!data) return am_result::kNoDataInChannel;
                return ctx.PushInterface(std::make_shared<AppletStorageService>(std::move(*data)));
            }
            case 23:  // CancelWindingReservation
                reserved_.reset();
                return svc_result::kSuccess;
            case 30: {  // WindAndDoReserved: the host closes this process and starts the reserved applet
                if (!reserved_) return svc_result::kSuccess;
                auto req = std::move(*reserved_);
                reserved_.reset();
                req.winds_caller = true;
                services_.EnqueuePendingLibraryAppletRequest(std::move(req));
                return svc_result::kSuccess;
            }
            case 40: {  // ReserveToStartAndWaitAndUnwindThis(ILibraryAppletAccessor)
                auto applet = std::dynamic_pointer_cast<LibraryAppletAccessorService>(ctx.PopInInterface(0));
                if (!applet) return am_result::kInvalidParameters;
                reserved_ = applet->MakeRequest();
                return svc_result::kSuccess;
            }
            case 41:  // ReserveToStartAndWait
                return svc_result::kSuccess;
            default:
                return svc_result::kSuccess;
        }
    }

private:
    HorizonServices& services_;
    std::optional<PendingLibraryAppletRequest> reserved_;
};

class HomeMenuFunctionsService final : public IService {
public:
    HomeMenuFunctionsService(HorizonServices& services, std::shared_ptr<AppletLifecycleState> state)
        : services_(services),
          state_(std::move(state)) {}

    const char* Name() const override { return "IHomeMenuFunctions"; }

    Result HandleCommand(IpcContext& ctx) override {
        switch (ctx.req.command_id) {
            case 10:  // RequestToGetForeground
                if (state_) state_->RequestForeground();
                services_.PushHostWindowEvent(HostWindowEvent::RequestHomeMenuForeground);
                return svc_result::kSuccess;
            case 11:  // LockForeground
                if (state_) state_->NotifyReturnedToForeground();
                services_.PushHostWindowEvent(HostWindowEvent::RequestHomeMenuForeground);
                return svc_result::kSuccess;
            case 12:  // UnlockForeground
                return svc_result::kSuccess;
            case 20: {  // PopFromGeneralChannel -> IStorage
                std::vector<u8> data;
                if (!state_->PopGeneralChannel(data)) {
                    return am_result::kNoDataInChannel;
                }
                return ctx.PushInterface(std::make_shared<AppletStorageService>(std::move(data)));
            }
            case 21: {  // GetPopFromGeneralChannelEvent -> CopyHandle
                return ctx.PushCopyHandle(state_->general_channel_event.readable);
            }
            case 30: {  // GetHomeButtonWriterLockAccessor
                return ctx.PushInterface(std::make_shared<LockAccessorService>(&services_, true));
            }
            case 31: {  // GetWriterLockAccessorEx
                return ctx.PushInterface(std::make_shared<LockAccessorService>(&services_, false));
            }
            case 40: {  // IsSleepEnabled -> bool (false)
                ctx.resp.Push<u8>(0);
                return svc_result::kSuccess;
            }
            case 41: {  // IsRebootEnabled -> bool (false)
                ctx.resp.Push<u8>(0);
                return svc_result::kSuccess;
            }
            case 50: {  // LaunchSystemApplet
                return svc_result::kSuccess;
            }
            case 51: {  // LaunchApplication(u64 title_id)
                u64 tid = ctx.req.ReadArgOr<u64>(0, 0);
                if (tid != 0) {
                    services_.SetRequestedLaunchTitleId(tid);
                }
                return svc_result::kSuccess;
            }
            case 60: {  // GetOperationModeSystemInfo -> u32
                ctx.resp.Push<u32>(0);
                return svc_result::kSuccess;
            }
            case 100: {  // PopRequestLaunchApplicationForDebug
                return am_result::kNoDataInChannel;
            }
            case 110: {  // IsForceTerminateApplicationDisabledForDebug -> bool
                ctx.resp.Push<u8>(0);
                return svc_result::kSuccess;
            }
            case 200: {  // LaunchDevMenu
                return svc_result::kSuccess;
            }
            case 300: {  // SetLastApplicationExitReason
                last_exit_reason_ = ctx.req.ReadArgOr<u32>(0, 0);
                return svc_result::kSuccess;
            }
            case 301: {  // GetLastApplicationExitReason
                ctx.resp.Push<u32>(last_exit_reason_);
                return svc_result::kSuccess;
            }
            default:
                return svc_result::kSuccess;
        }
    }

private:
    HorizonServices& services_;
    std::shared_ptr<AppletLifecycleState> state_;
    u32 last_exit_reason_ = 0;
};

class GlobalStateControllerService final : public IService {
public:
    GlobalStateControllerService()
        : hdcp_fail_event_(KEventPair::Create(false)),
          sleep_lock_event_(KEventPair::Create(true)) {}
    const char* Name() const override { return "IGlobalStateController"; }

    Result HandleCommand(IpcContext& ctx) override {
        switch (ctx.req.command_id) {
            case 0:   // RequestToEnterSleep
            case 1:   // EnterSleep
            case 2:   // StartSleepSequence
            case 3:   // StartShutdownSequence
            case 4:   // StartRebootSequence
            case 10:  // LoadAndApplyIdlePolicySettings
            case 11:  // NotifyCecSettingsChanged
            case 12:  // SetDefaultHomeButtonLongPressTime
            case 13:  // UpdateDefaultDisplayResolution
                return svc_result::kSuccess;
            case 9:   // IsAutoPowerDownRequested -> bool
            case 14:  // ShouldSleepOnBoot -> bool
                ctx.resp.Push<u8>(0);
                return svc_result::kSuccess;
            case 15:  // GetHdcpAuthenticationFailedEvent -> CopyHandle
                return ctx.PushCopyHandle(hdcp_fail_event_.readable);
            case 30:  // OpenCradleFirmwareUpdater
                return ctx.PushInterface(std::make_shared<LockAccessorService>());
            default:
                return svc_result::kSuccess;
        }
    }

private:
    KEventPair hdcp_fail_event_;
    KEventPair sleep_lock_event_;
};

class ApplicationAccessorService final : public IService {
public:
    struct SharedAppState {
        KEventPair state_event;
        std::atomic<bool> completed{false};
        SharedAppState() : state_event(KEventPair::Create(false)) {}
    };

    ApplicationAccessorService(HorizonServices& services, u64 title_id, bool from_floating = false)
        : services_(services),
          title_id_(title_id),
          from_floating_(from_floating),
          app_state_(std::make_shared<SharedAppState>()) {
        std::weak_ptr<SharedAppState> weak_state = app_state_;
        services_.RegisterApplicationExitSink([weak_state]() -> bool {
            auto st = weak_state.lock();
            if (!st) return false;
            st->completed.store(true, std::memory_order_release);
            if (st->state_event.writable) st->state_event.writable->Signal();
            return true;
        });
    }

    const char* Name() const override { return "IApplicationAccessor"; }

    Result HandleCommand(IpcContext& ctx) override {
        switch (ctx.req.command_id) {
            case 0:  // GetAppletStateChangedEvent -> CopyHandle
                return ctx.PushCopyHandle(app_state_->state_event.readable);
            case 1:  // IsCompleted -> bool
                ctx.resp.Push<u8>(app_state_->completed.load(std::memory_order_acquire) ? 1 : 0);
                return svc_result::kSuccess;
            case 10: {  // Start
                started_ = true;
                app_state_->completed.store(false, std::memory_order_release);
                if (app_state_->state_event.writable) app_state_->state_event.writable->Clear();
                if (title_id_ != 0 && !from_floating_) {
                    services_.SetRequestedLaunchTitleId(title_id_);
                }
                return svc_result::kSuccess;
            }
            case 20:    // RequestExit
            case 25: {  // Terminate
                app_state_->completed.store(true, std::memory_order_release);
                if (app_state_->state_event.writable) app_state_->state_event.writable->Signal();
                services_.PushHostWindowEvent(HostWindowEvent::TerminateApplication);
                return svc_result::kSuccess;
            }
            case 101:  // RequestForApplicationToGetForeground
                if (from_floating_ && !initial_floating_fg_handled_) {
                    // On initial attachment of a game already launched externally (Open File / VGC),
                    // qlaunch calls Start + RequestForApplicationToGetForeground during boot.
                    // Keep qlaunch in foreground (user pressed HOME to open it) by bouncing it
                    // through ChangeIntoBackground -> DetectShortPressingHomeButton so its internal
                    // state machine treats the floating app as paused in the background.
                    initial_floating_fg_handled_ = true;
                    services_.SetFloatingAttachPending(false);
                    services_.PushAppletMessage(0x02u);  // ChangeIntoBackground
                    services_.PushAppletMessage(20u);    // DetectShortPressingHomeButton
                    return svc_result::kSuccess;
                }
                services_.PushHostWindowEvent(HostWindowEvent::RequestApplicationForeground);
                return svc_result::kSuccess;
            case 30:   // GetResult
            case 110:  // TerminateAllLibraryApplets
            case 150:  // ReportApplicationExitTimeout
            case 160:  // SetApplicationAttribute
            case 180:  // PushApplicationParameter
            case 190:  // UnregisterApplication
                return svc_result::kSuccess;
            case 121: {  // PushLaunchParameter(u32 kind, IStorage)
                const u32 kind = ctx.req.ReadArgOr<u32>(0, 0);
                if (kind == 2) {  // LaunchParameterKind::PreselectedUser
                    if (auto bytes = ExtractStorageBytes(ctx, 0); bytes && bytes->size() >= 24) {
                        u32 magic = 0;
                        u32 selected = 0;
                        std::memcpy(&magic, bytes->data() + 0, 4);
                        std::memcpy(&selected, bytes->data() + 4, 4);
                        if (magic == 0xC79497CAu && selected != 0) {
                            std::array<u8, 16> uid{};
                            std::memcpy(uid.data(), bytes->data() + 8, 16);
                            services_.SetRequestedLaunchUserUid(uid);
                        }
                    }
                }
                return svc_result::kSuccess;
            }
            case 130: {  // SetUsers(bool, InArray<Uid>)
                const auto raw = ctx.ReadInAutoBuffer(0);
                if (raw.size() >= 16) {
                    std::array<u8, 16> uid{};
                    std::memcpy(uid.data(), raw.data(), 16);
                    if (!HorizonServices::IsZeroUid(uid)) {
                        services_.SetRequestedLaunchUserUid(uid);
                    }
                }
                return svc_result::kSuccess;
            }
            case 111:  // AreAnyLibraryAppletsLeft -> bool
                ctx.resp.Push<u8>(0);
                return svc_result::kSuccess;
            case 112:  // GetCurrentLibraryApplet -> Out<ILibraryAppletAccessor> (null when none active)
                return ctx.PushInterface(nullptr);
            case 120: {  // GetApplicationId -> u64
                ctx.resp.Push<u64>(title_id_);
                return svc_result::kSuccess;
            }
            case 122: {  // GetApplicationControlProperty -> OutAutoBuffer(0x4000)
                std::vector<u8> nacp;
                if (const auto* title = services_.FindTitle(title_id_); title && title->nacp_raw.size() == 0x4000) {
                    nacp = title->nacp_raw;
                } else {
                    nacp = HorizonServices::BuildDefaultNacp("WasmNX Title", "WasmNX", "1.0.0", title_id_);
                }
                if (from_floating_ && services_.ListCommittedUserIds().empty() && nacp.size() > 0x3025u) {
                    nacp[0x3025] = 0;  // Avoid PlayerSelect on floating attach when no profiles exist
                }
                ctx.WriteOutAutoBuffer(nacp.data(), nacp.size(), 0);
                return svc_result::kSuccess;
            }
            case 123:  // GetApplicationLaunchProperty -> 0x10 bytes
            case 124: {  // GetApplicationLaunchRequestInfo -> 0x10 bytes
                ctx.resp.Push<u64>(title_id_);
                ctx.resp.Push<u64>(0);
                return svc_result::kSuccess;
            }
            case 131:  // CheckRightsEnvironmentAvailable -> bool
            case 170:  // HasSaveDataAccessPermission -> bool
                ctx.resp.Push<u8>(1);
                return svc_result::kSuccess;
            case 132:  // GetNsRightsEnvironmentHandle -> u64
                ctx.resp.Push<u64>(1);
                return svc_result::kSuccess;
            case 140: {  // GetDesirableUids -> (u32 count, OutAutoBuffer Uid[])
                const auto uids = services_.ListCommittedUserIds();
                const u64 cap = ctx.OutAutoBufferSize(0);
                const std::size_t n = std::min<std::size_t>(uids.size(), static_cast<std::size_t>(cap / 16u));
                if (n > 0) {
                    ctx.WriteOutAutoBuffer(uids.data(), n * 16u, 0);
                }
                ctx.resp.Push<u32>(static_cast<u32>(n));
                return svc_result::kSuccess;
            }
            default:
                return svc_result::kSuccess;
        }
    }

private:
    HorizonServices& services_;
    u64 title_id_ = 0;
    bool from_floating_ = false;
    bool initial_floating_fg_handled_ = false;
    std::shared_ptr<SharedAppState> app_state_;
    bool started_ = false;
};

class ApplicationCreatorService final : public IService {
public:
    explicit ApplicationCreatorService(HorizonServices& services) : services_(services) {}
    const char* Name() const override { return "IApplicationCreator"; }

    Result HandleCommand(IpcContext& ctx) override {
        switch (ctx.req.command_id) {
            case 0: {  // CreateApplication(u64 title_id) -> IApplicationAccessor
                u64 tid = ctx.req.ReadArgOr<u64>(0, 0);
                if (tid != 0) {
                    services_.MarkApplicationAttached(tid);
                }
                return ctx.PushInterface(std::make_shared<ApplicationAccessorService>(services_, tid));
            }
            case 1: {  // PopLaunchRequestedApplication -> IApplicationAccessor
                return am_result::kNoDataInChannel;
            }
            case 10: {  // CreateSystemApplication(u64 title_id) -> IApplicationAccessor
                u64 tid = ctx.req.ReadArgOr<u64>(0, 0);
                if (tid != 0) {
                    services_.MarkApplicationAttached(tid);
                }
                return ctx.PushInterface(std::make_shared<ApplicationAccessorService>(services_, tid));
            }
            case 100: {  // PopFloatingApplicationForDevelopment -> IApplicationAccessor
                u64 tid = services_.ConsumeFloatingApplicationId();
                if (tid == 0) {
                    return am_result::kNoDataInChannel;
                }
                services_.MarkApplicationAttached(tid);
                services_.SetFloatingAttachPending(true);
                return ctx.PushInterface(std::make_shared<ApplicationAccessorService>(services_, tid, true));
            }
            default:
                return svc_result::kSuccess;
        }
    }

private:
    HorizonServices& services_;
};

class AppletCommonFunctionsService final : public IService {
public:
    explicit AppletCommonFunctionsService(HorizonServices& services) : services_(services) {}
    const char* Name() const override { return "IAppletCommonFunctions"; }

    Result HandleCommand(IpcContext& ctx) override {
        switch (ctx.req.command_id) {
            case 0: {  // SetTerminateResult
                const u32 term = ctx.req.ReadArgOr<u32>(0, 0);
                if (term != 0) ctx.kernel.SetLastTerminateResult(term);
                return svc_result::kSuccess;
            }
            case 11:  // WriteThemeStorage
            case 20:  // PushToAppletBoundChannel
            case 42:  // SetDisplayMagnification
            case 50: {  // SetHomeButtonDoubleClickEnabled(bool enabled)
                const bool enabled = ctx.req.ReadArgOr<u8>(0, 0) != 0;
                services_.SetHomeButtonDoubleClickEnabled(enabled);
                return svc_result::kSuccess;
            }
            case 70:  // SetCpuBoostRequestPriority
            case 80:  // SetHandlingCaptureButtonShortPressedMessageEnabledForApplet
            case 81:  // SetHandlingCaptureButtonLongPressedMessageEnabledForApplet
            case 90:  // OpenNamedPosterScreenshotFileId
            case 100: // SetApplicationCoreUsageMode
                return svc_result::kSuccess;
            case 10: {  // ReadThemeStorage
                u64 sz = ctx.OutAutoBufferSize(0);
                if (sz > 0) {
                    std::vector<u8> zeros(static_cast<std::size_t>(std::min<u64>(sz, 0x10000)), 0);
                    ctx.WriteOutAutoBuffer(zeros.data(), zeros.size(), 0);
                }
                return svc_result::kSuccess;
            }
            case 21:  // TryPopFromAppletBoundChannel
                return am_result::kNoDataInChannel;
            case 40: {  // GetDisplayLogicalResolution -> i32 w, i32 h
                ctx.resp.Push<i32>(1280);
                ctx.resp.Push<i32>(720);
                return svc_result::kSuccess;
            }
            case 51: {  // GetHomeButtonDoubleClickEnabled -> bool
                ctx.resp.Push<u8>(services_.IsHomeButtonDoubleClickEnabled() ? 1u : 0u);
                return svc_result::kSuccess;
            }
            case 52: {  // IsHomeButtonShortPressedBlocked -> bool
                ctx.resp.Push<u8>(services_.IsHomeButtonShortBlocked() ? 1u : 0u);
                return svc_result::kSuccess;
            }
            case 60:  // IsVrModeCurtainRequired -> bool
            case 61:  // IsSleepRequiredByHighTemperature -> bool
            case 62:  // IsSleepRequiredByLowBattery -> bool
                ctx.resp.Push<u8>(0);
                return svc_result::kSuccess;
            case 300: {  // GetCurrentApplicationId -> u64
                u64 app_id = services_.LogoApplicationId();
                if (app_id == 0) app_id = services_.RunningApplicationId();
                if (app_id == 0) app_id = services_.RequestedLaunchTitleId();
                ctx.resp.Push<u64>(app_id);
                return svc_result::kSuccess;
            }
            case 310: {  // IsSystemAppletHomeMenu (FW 19.0+) -> bool
                ctx.resp.Push<u8>(services_.EffectiveSystemAppletKind() == 0x03u ? 1 : 0);
                return svc_result::kSuccess;
            }
            case 350: {  // FW 20.0+ -> u16(0)
                ctx.resp.Push<u16>(0);
                return svc_result::kSuccess;
            }
            default:
                return svc_result::kSuccess;
        }
    }

private:
    HorizonServices& services_;
};

class LibraryAppletSelfAccessorService final : public IService {
public:
    explicit LibraryAppletSelfAccessorService(HorizonServices& services) : services_(services) {}
    const char* Name() const override { return "ILibraryAppletSelfAccessor"; }

    Result HandleCommand(IpcContext& ctx) override {
        switch (ctx.req.command_id) {
            case 0: {  // PopInData -> IStorage
                if (services_.CallerAppletId() == 0) {
                    services_.SeedDefaultStandaloneInDataIfNeeded(ctx.kernel.Process().ProgramId());
                }
                auto data = services_.PopLibraryAppletInData();
                if (!data) return am_result::kNoDataInChannel;
                return ctx.PushInterface(std::make_shared<AppletStorageService>(std::move(*data)));
            }
            case 1: {  // PushOutData(IStorage)
                auto bytes = ExtractStorageBytes(ctx, 0);
                if (!bytes) return am_result::kInvalidParameters;
                services_.PushLibraryAppletOutData(std::move(*bytes));
                return svc_result::kSuccess;
            }
            case 2: {  // PopInteractiveInData -> IStorage
                auto data = services_.PopLibraryAppletInteractiveInData();
                if (!data) return am_result::kNoDataInChannel;
                return ctx.PushInterface(std::make_shared<AppletStorageService>(std::move(*data)));
            }
            case 3: {  // PushInteractiveOutData(IStorage)
                auto bytes = ExtractStorageBytes(ctx, 0);
                if (!bytes) return am_result::kInvalidParameters;
                services_.PushLibraryAppletInteractiveOutData(std::move(*bytes));
                return svc_result::kSuccess;
            }
            case 5: {  // GetPopInDataEvent -> CopyHandle
                return ctx.PushCopyHandle(services_.LibraryAppletInDataEvent().readable);
            }
            case 6: {  // GetPopInteractiveInDataEvent -> CopyHandle
                return ctx.PushCopyHandle(services_.LibraryAppletInteractiveInDataEvent().readable);
            }
            case 10: {  // ExitProcessAndReturn
                services_.SetLibraryAppletExitRequested(true);
                services_.PushHostWindowEvent(HostWindowEvent::AppletExited);
                return svc_result::kSuccess;
            }
            case 11: {  // GetLibraryAppletInfo -> LibraryAppletInfo (8 bytes)
                LibraryAppletInfo info{};
                info.applet_id = services_.EffectiveSystemAppletKind();
                info.mode = 0;  // AllForeground
                ctx.resp.Push(info);
                return svc_result::kSuccess;
            }
            case 12: {  // GetMainAppletIdentityInfo -> AppletIdentityInfo (16 bytes)
                AppletIdentityInfo info{};
                info.applet_id = 1;  // Application
                info.application_id = ActiveMainApplicationId(services_, ctx.kernel);
                ctx.resp.Push(info);
                return svc_result::kSuccess;
            }
            case 13: {  // CanUseApplicationCore -> bool
                ctx.resp.Push<u8>(0);
                return svc_result::kSuccess;
            }
            case 14: {  // GetCallerAppletIdentityInfo -> AppletIdentityInfo (16 bytes)
                AppletIdentityInfo info{};
                info.applet_id = services_.CallerAppletId();
                info.application_id = services_.CallerProgramId();
                ctx.resp.Push(info);
                return svc_result::kSuccess;
            }
            case 15: {  // GetMainAppletApplicationControlProperty -> OutAutoBuffer(0x4000)
                u64 app_id = ActiveMainApplicationId(services_, ctx.kernel);
                if (const auto* title = services_.FindTitle(app_id); title && title->nacp_raw.size() == 0x4000) {
                    ctx.WriteOutAutoBuffer(title->nacp_raw.data(), title->nacp_raw.size(), 0);
                } else {
                    auto nacp = HorizonServices::BuildDefaultNacp("WasmNX", "WasmNX", "1.0.0", app_id);
                    ctx.WriteOutAutoBuffer(nacp.data(), nacp.size(), 0);
                }
                return svc_result::kSuccess;
            }
            case 16: {  // GetMainAppletStorageId -> u8 (3 = BuiltInSystem)
                ctx.resp.Push<u8>(3);
                return svc_result::kSuccess;
            }
            case 17: {  // GetCallerStackInfo -> (i32 count, OutAutoBuffer AppletIdentityInfo[])
                AppletIdentityInfo caller{};
                caller.applet_id = services_.CallerAppletId();
                caller.application_id = services_.CallerProgramId();
                ctx.WriteOutAutoBuffer(&caller, sizeof(caller), 0);
                ctx.resp.Push<i32>(1);
                return svc_result::kSuccess;
            }
            case 18: {  // GetNextReturnDestinationAppletId / AppletIdentityInfo (16B)
                AppletIdentityInfo dest{};
                dest.applet_id = services_.CallerAppletId();
                dest.application_id = services_.CallerProgramId();
                ctx.resp.Push(dest);
                return svc_result::kSuccess;
            }
            case 19: {  // GetDesirableKeyboardLayout -> u32
                ctx.resp.Push<u32>(0);
                return svc_result::kSuccess;
            }
            case 20: {  // PopExtraStorage -> IStorage
                auto data = services_.PopLibraryAppletExtraStorage();
                if (!data) return am_result::kNoDataInChannel;
                return ctx.PushInterface(std::make_shared<AppletStorageService>(std::move(*data)));
            }
            case 25: {  // GetPopExtraStorageEvent -> CopyHandle
                return ctx.PushCopyHandle(services_.LibraryAppletExtraStorageEvent().readable);
            }
            case 30: {  // UnpopInData(IStorage)
                if (auto bytes = ExtractStorageBytes(ctx, 0)) {
                    services_.UnpopLibraryAppletInData(std::move(*bytes));
                }
                return svc_result::kSuccess;
            }
            case 31: {  // UnpopExtraStorage(IStorage)
                if (auto bytes = ExtractStorageBytes(ctx, 0)) {
                    services_.UnpopLibraryAppletExtraStorage(std::move(*bytes));
                }
                return svc_result::kSuccess;
            }
            case 40: {  // GetIndirectLayerProducerHandle -> u64
                ctx.resp.Push<u64>(1);
                return svc_result::kSuccess;
            }
            case 50:  // ReportVisibleError
            case 51:  // ReportVisibleErrorWithErrorContext
                return svc_result::kSuccess;
            case 60: {  // GetMainAppletApplicationDesiredLanguage -> u64
                ctx.resp.Push<u64>(services_.LanguageCode());
                return svc_result::kSuccess;
            }
            case 70: {  // GetCurrentApplicationId -> u64
                ctx.resp.Push<u64>(ActiveMainApplicationId(services_, ctx.kernel));
                return svc_result::kSuccess;
            }
            case 80: {  // RequestExitToSelf
                services_.SetLibraryAppletExitRequested(true);
                services_.PushHostWindowEvent(HostWindowEvent::AppletExited);
                return svc_result::kSuccess;
            }
            case 110: {  // GetMainAppletAvailableUsers -> (u8 is_valid, i32 count, OutAutoBuffer Uid[])
                const auto uids = services_.ListCommittedUserIds();
                const u64 cap = ctx.OutAutoBufferSize(0);
                const std::size_t n = std::min<std::size_t>(uids.size(), static_cast<std::size_t>(cap / 16u));
                if (n > 0) {
                    ctx.WriteOutAutoBuffer(uids.data(), n * 16u, 0);
                }
                ctx.resp.Push<u8>(uids.empty() ? 0u : 1u);
                ctx.resp.PushZero(3);
                ctx.resp.Push<i32>(static_cast<i32>(n));
                return svc_result::kSuccess;
            }
            case 160: {  // FW 19+ 8-byte applet self info query
                ctx.resp.Push<u64>(0);
                return svc_result::kSuccess;
            }
            default:
                return svc_result::kSuccess;
        }
    }

private:
    HorizonServices& services_;
};

class ApplicationFunctionsService final : public IService {
public:
    explicit ApplicationFunctionsService(HorizonServices& services)
        : services_(services),
          gpu_err_event_(KEventPair::Create(false)),
          friend_inv_event_(KEventPair::Create(false)),
          notif_event_(KEventPair::Create(false)),
          health_warning_event_(KEventPair::Create(true)) {}

    const char* Name() const override { return "IApplicationFunctions"; }

    Result HandleCommand(IpcContext& ctx) override {
        switch (ctx.req.command_id) {
            case 1: {  // PopLaunchParameter(u32 kind) -> IStorage
                u32 kind = ctx.req.ReadArgOr<u32>(0, 0);
                if (kind == 2) {  // LaunchParameterKind::PreselectedUser
                    // Respect NACP StartupUserAccount (0x3025): 0 = None (game selects user later),
                    // 1/2 = Required (preselect active user), unless explicitly pushed by qlaunch.
                    if (services_.NacpStartupUserAccount() == 0u &&
                        !services_.HasExplicitPreselectedUser()) {
                        return am_result::kNoDataInChannel;
                    }
                    if (preselected_user_popped_) {
                        return am_result::kNoDataInChannel;
                    }
                    auto uid = services_.ActiveUserId();
                    if (HorizonServices::IsZeroUid(uid)) {
                        return am_result::kNoDataInChannel;
                    }
                    preselected_user_popped_ = true;
                    // AccountPreselectedUser (0x88 bytes)
                    std::vector<u8> buf(0x88, 0);
                    u32 magic = 0xC79497CAu;
                    u32 is_selected = 1u;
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
            case 22: {  // SetTerminateResult
                const u32 term = ctx.req.ReadArgOr<u32>(0, 0);
                if (term != 0) ctx.kernel.SetLastTerminateResult(term);
                return svc_result::kSuccess;
            }
            case 60:  // SetMediaPlaybackStateForApplication
            case 66:  // InitializeGamePlayRecording
            case 67:  // SetGamePlayRecordingState
            case 90:  // EnableApplicationCrashReport
                return svc_result::kSuccess;
            case 30:  // BeginBlockingHomeButtonShortAndLongPressed(s64)
                services_.SetHomeButtonShortBlocked(true);
                services_.SetHomeButtonLongBlocked(true);
                return svc_result::kSuccess;
            case 31:  // EndBlockingHomeButtonShortAndLongPressed()
                services_.SetHomeButtonShortBlocked(false);
                services_.SetHomeButtonLongBlocked(false);
                return svc_result::kSuccess;
            case 32:  // BeginBlockingHomeButton(s64 timeout_ns): blocks short press, keeps long press
                services_.SetHomeButtonShortBlocked(true);
                services_.SetHomeButtonDoubleClickEnabled(true);
                return svc_result::kSuccess;
            case 33:  // EndBlockingHomeButton()
                services_.SetHomeButtonShortBlocked(false);
                services_.SetHomeButtonDoubleClickEnabled(false);
                return svc_result::kSuccess;
            case 23: {  // GetDisplayVersion -> char[16]
                char ver[16]{};
                std::string dv;
                const u64 pid = ctx.kernel.Process().ProgramId();
                if (const auto* t = services_.FindTitle(pid); t && !t->display_version.empty()) {
                    dv = t->display_version;
                } else if (const auto* bt = services_.FindTitle(pid & ~0xFFFULL);
                           bt && !bt->display_version.empty()) {
                    dv = bt->display_version;
                } else {
                    dv = "1.0.0";
                }
                const std::size_t n = std::min<std::size_t>(dv.size(), sizeof(ver) - 1);
                std::memcpy(ver, dv.data(), n);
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
            case 40: {  // NotifyRunning -> bool became_running
                const bool first_notify = !notify_running_called_;
                notify_running_called_ = true;
                if (first_notify) {
                    services_.PushHostWindowEvent(HostWindowEvent::ApplicationNotifyRunning);
                }
                // Match stock Horizon am+0x6c920: returns true when LogoHandling == Manual (1)
                // on the first NotifyRunning call (and also return 1 on first call when auto if expected).
                const bool became = first_notify && (services_.NacpLogoHandling() != 0u);
                ctx.resp.Push<u8>(became ? 1u : (first_notify ? 1u : 0u));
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
            case 70: {  // GetCurrentApplicationId -> u64
                ctx.resp.Push<u64>(ctx.kernel.Process().ProgramId());
                return svc_result::kSuccess;
            }
            case 130:  // GetGpuErrorDetectedSystemEvent
                return ctx.PushCopyHandle(gpu_err_event_.readable);
            case 140:  // GetFriendInvitationStorageChannelEvent
                return ctx.PushCopyHandle(friend_inv_event_.readable);
            case 150:  // GetNotificationStorageChannelEvent
                return ctx.PushCopyHandle(notif_event_.readable);
            case 160:  // GetHealthWarningDisappearedSystemEvent
                return ctx.PushCopyHandle(health_warning_event_.readable);
            default:
                return svc_result::kSuccess;
        }
    }

private:
    HorizonServices& services_;
    KEventPair gpu_err_event_;
    KEventPair friend_inv_event_;
    KEventPair notif_event_;
    KEventPair health_warning_event_;
    bool preselected_user_popped_ = false;
    bool notify_running_called_ = false;
};

class DebugFunctionsService final : public IService {
public:
    const char* Name() const override { return "IDebugFunctions"; }
    Result HandleCommand(IpcContext&) override { return svc_result::kSuccess; }
};

class OverlayFunctionsService final : public IService {
public:
    explicit OverlayFunctionsService(HorizonServices& services) : services_(services) {}
    const char* Name() const override { return "IOverlayFunctions"; }

    Result HandleCommand(IpcContext& ctx) override {
        switch (ctx.req.command_id) {
            case 0:  // BeginToWatchShortHomeButtonMessage
                services_.SetOverlayWatchingShortHome(true);
                return svc_result::kSuccess;
            case 1:  // EndToWatchShortHomeButtonMessage
                services_.SetOverlayWatchingShortHome(false);
                return svc_result::kSuccess;
            case 2: {  // GetApplicationIdForLogo -> u64
                const u64 logo_id = services_.LogoApplicationId();
                ctx.resp.Push<u64>(logo_id != 0 ? logo_id : ActiveMainApplicationId(services_, ctx.kernel));
                return svc_result::kSuccess;
            }
            case 3: {  // SetGpuTimeSliceBoost(u64 ns): FW 23.x overlayDisp boosts GPU while showing logo
                const u64 ns = ctx.req.ReadArgOr<u64>(0, 0);
                services_.SetOverlayWindowVisible(ns > 0);
                return svc_result::kSuccess;
            }
            case 40: {  // GetApplicationNintendoLogo -> (s64 out_size, OutBuffer data)
                const auto png = services_.CopyLogoNintendoPng();
                if (png.empty()) {
                    return Result{128, 52};  // 0x6880: no active logo
                }
                const u64 cap = ctx.OutBufferSize(0) > 0 ? ctx.OutBufferSize(0) : ctx.OutAutoBufferSize(0);
                const std::size_t n = std::min<std::size_t>(png.size(), static_cast<std::size_t>(cap));
                if (n > 0) {
                    if (ctx.OutBufferSize(0) > 0) {
                        ctx.WriteOutBuffer(png.data(), n, 0);
                    } else {
                        ctx.WriteOutAutoBuffer(png.data(), n, 0);
                    }
                }
                ctx.resp.Push<i64>(static_cast<i64>(n));
                return svc_result::kSuccess;
            }
            case 41: {  // GetApplicationStartupMovie -> (s64 out_size, OutBuffer data)
                const auto gif = services_.CopyLogoStartupGif();
                if (gif.empty()) {
                    return Result{128, 52};  // 0x6880: no active logo
                }
                const u64 cap = ctx.OutBufferSize(0) > 0 ? ctx.OutBufferSize(0) : ctx.OutAutoBufferSize(0);
                const std::size_t n = std::min<std::size_t>(gif.size(), static_cast<std::size_t>(cap));
                if (n > 0) {
                    if (ctx.OutBufferSize(0) > 0) {
                        ctx.WriteOutBuffer(gif.data(), n, 0);
                    } else {
                        ctx.WriteOutAutoBuffer(gif.data(), n, 0);
                    }
                }
                ctx.resp.Push<i64>(static_cast<i64>(n));
                return svc_result::kSuccess;
            }
            case 71: {  // NotifyStartupLogoDisappeared (FW 21.0+)
                services_.SetOverlayWindowVisible(false);
                services_.PushHostWindowEvent(HostWindowEvent::StartupLogoDisappeared);
                return svc_result::kSuccess;
            }
            case 75: {  // GetApplicationLogoDisplayDuration (FW 20.0+) -> Result(128, 6) for default duration
                return Result{128, 6};  // 0xc80: use overlayDisp built-in default duration
            }
            case 90: {  // SetRequiresGpuResourceUse(bool)
                const bool req = ctx.req.ReadArgOr<u8>(0, 0) != 0;
                services_.SetOverlayRequiresGpu(req);
                return svc_result::kSuccess;
            }
            case 4:   // SetAutoSleepTimeAndDimmingTimeEnabled
            case 5:   // TerminateApplicationAndSetReason
            case 6:   // SetScreenShotPermissionGlobally
            case 10:  // StartShutdownSequenceForOverlay
            case 11:  // StartRebootSequenceForOverlay
            case 30:  // SetHealthWarningShowingState
            case 50:  // SetGpuTimeSliceBoostForApplication
            case 60:  // Unknown60
            case 70:  // EnableStartupLogoDisappearedNotification
                return svc_result::kSuccess;
            case 20: {  // SetHandlingHomeButtonShortPressedEnabled(bool enabled)
                const bool enabled = ctx.req.ReadArgOr<u8>(0, 0) != 0;
                services_.SetOverlayWatchingShortHome(enabled);
                return svc_result::kSuccess;
            }
            case 21: {  // SetHandlingTouchScreenInputEnabled(bool enabled)
                const bool enabled = ctx.req.ReadArgOr<u8>(0, 0) != 0;
                services_.SetOverlayHandlingTouch(enabled);
                return svc_result::kSuccess;
            }
            case 31: {  // IsHealthWarningRequired -> bool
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

void BindLifecycleToServices(HorizonServices& services, const std::shared_ptr<AppletLifecycleState>& state) {
    std::weak_ptr<AppletLifecycleState> weak_state = state;
    services.RegisterAppletMessageSink([weak_state](u32 msg) -> bool {
        auto st = weak_state.lock();
        if (!st) return false;
        st->PushMessage(msg);
        return true;
    });
}

class ApplicationProxyService final : public IService {
public:
    explicit ApplicationProxyService(HorizonServices& services)
        : services_(services),
          state_(std::make_shared<AppletLifecycleState>(services, true)) {
        BindLifecycleToServices(services_, state_);
    }
    const char* Name() const override { return "IApplicationProxy"; }

    Result HandleCommand(IpcContext& ctx) override {
        switch (ctx.req.command_id) {
            case 0:    return ctx.PushInterface(std::make_shared<CommonStateGetterService>(services_, state_));
            case 1:    return ctx.PushInterface(std::make_shared<SelfControllerService>(services_, state_));
            case 2:    return ctx.PushInterface(std::make_shared<WindowControllerService>(services_));
            case 3:    return ctx.PushInterface(std::make_shared<AudioControllerService>());
            case 4:    return ctx.PushInterface(std::make_shared<DisplayControllerService>(services_));
            case 10:   return ctx.PushInterface(std::make_shared<ProcessWindingControllerService>(services_));
            case 11:   return ctx.PushInterface(std::make_shared<LibraryAppletCreatorService>(services_));
            case 20:   return ctx.PushInterface(std::make_shared<ApplicationFunctionsService>(services_));
            case 1000: return ctx.PushInterface(std::make_shared<DebugFunctionsService>());
            default:   return sf_result::kUnknownCommandId;
        }
    }

private:
    HorizonServices& services_;
    std::shared_ptr<AppletLifecycleState> state_;
};

class SystemAppletProxyService final : public IService {
public:
    explicit SystemAppletProxyService(HorizonServices& services)
        : services_(services),
          state_(std::make_shared<AppletLifecycleState>(services, false)) {
        BindLifecycleToServices(services_, state_);
        if (services_.FloatingApplicationId() != 0ULL) {
            // Game was launched externally (Open File / VGC card) before Home Menu booted.
            state_->PushMessage(60u);  // AppletMessage::FloatingApplicationDetected
        }
    }
    const char* Name() const override { return "ISystemAppletProxy"; }

    Result HandleCommand(IpcContext& ctx) override {
        switch (ctx.req.command_id) {
            case 0:    return ctx.PushInterface(std::make_shared<CommonStateGetterService>(services_, state_));
            case 1:    return ctx.PushInterface(std::make_shared<SelfControllerService>(services_, state_));
            case 2:    return ctx.PushInterface(std::make_shared<WindowControllerService>(services_));
            case 3:    return ctx.PushInterface(std::make_shared<AudioControllerService>());
            case 4:    return ctx.PushInterface(std::make_shared<DisplayControllerService>(services_));
            case 10:   return ctx.PushInterface(std::make_shared<ProcessWindingControllerService>(services_));
            case 11:   return ctx.PushInterface(std::make_shared<LibraryAppletCreatorService>(services_));
            case 20:   return ctx.PushInterface(std::make_shared<HomeMenuFunctionsService>(services_, state_));
            case 21:   return ctx.PushInterface(std::make_shared<GlobalStateControllerService>());
            case 22:   return ctx.PushInterface(std::make_shared<ApplicationCreatorService>(services_));
            case 23:   return ctx.PushInterface(std::make_shared<AppletCommonFunctionsService>(services_));
            case 1000: return ctx.PushInterface(std::make_shared<DebugFunctionsService>());
            default:   return sf_result::kUnknownCommandId;
        }
    }

private:
    HorizonServices& services_;
    std::shared_ptr<AppletLifecycleState> state_;
};

class LibraryAppletProxyService final : public IService {
public:
    explicit LibraryAppletProxyService(HorizonServices& services)
        : services_(services),
          state_(std::make_shared<AppletLifecycleState>(services, false)) {
        BindLifecycleToServices(services_, state_);
    }
    const char* Name() const override { return "ILibraryAppletProxy"; }

    Result HandleCommand(IpcContext& ctx) override {
        switch (ctx.req.command_id) {
            case 0:    return ctx.PushInterface(std::make_shared<CommonStateGetterService>(services_, state_));
            case 1:    return ctx.PushInterface(std::make_shared<SelfControllerService>(services_, state_));
            case 2:    return ctx.PushInterface(std::make_shared<WindowControllerService>(services_));
            case 3:    return ctx.PushInterface(std::make_shared<AudioControllerService>());
            case 4:    return ctx.PushInterface(std::make_shared<DisplayControllerService>(services_));
            case 10:   return ctx.PushInterface(std::make_shared<ProcessWindingControllerService>(services_));
            case 11:   return ctx.PushInterface(std::make_shared<LibraryAppletCreatorService>(services_));
            case 20:   return ctx.PushInterface(std::make_shared<LibraryAppletSelfAccessorService>(services_));
            case 21:   return ctx.PushInterface(std::make_shared<AppletCommonFunctionsService>(services_));
            case 22:   return ctx.PushInterface(std::make_shared<HomeMenuFunctionsService>(services_, state_));
            case 23:   return ctx.PushInterface(std::make_shared<GlobalStateControllerService>());
            case 1000: return ctx.PushInterface(std::make_shared<DebugFunctionsService>());
            default:   return sf_result::kUnknownCommandId;
        }
    }

private:
    HorizonServices& services_;
    std::shared_ptr<AppletLifecycleState> state_;
};

class OverlayAppletProxyService final : public IService {
public:
    explicit OverlayAppletProxyService(HorizonServices& services)
        : services_(services),
          state_(std::make_shared<AppletLifecycleState>(services, false)) {
        BindLifecycleToServices(services_, state_);
    }
    const char* Name() const override { return "IOverlayAppletProxy"; }

    Result HandleCommand(IpcContext& ctx) override {
        switch (ctx.req.command_id) {
            case 0:    return ctx.PushInterface(std::make_shared<CommonStateGetterService>(services_, state_));
            case 1:    return ctx.PushInterface(std::make_shared<SelfControllerService>(services_, state_));
            case 2:    return ctx.PushInterface(std::make_shared<WindowControllerService>(services_));
            case 3:    return ctx.PushInterface(std::make_shared<AudioControllerService>());
            case 4:    return ctx.PushInterface(std::make_shared<DisplayControllerService>(services_));
            case 10:   return ctx.PushInterface(std::make_shared<ProcessWindingControllerService>(services_));
            case 11:   return ctx.PushInterface(std::make_shared<LibraryAppletCreatorService>(services_));
            case 20:   return ctx.PushInterface(std::make_shared<OverlayFunctionsService>(services_));
            case 21:   return ctx.PushInterface(std::make_shared<AppletCommonFunctionsService>(services_));
            case 23:   return ctx.PushInterface(std::make_shared<GlobalStateControllerService>());
            case 1000: return ctx.PushInterface(std::make_shared<DebugFunctionsService>());
            default:   return sf_result::kUnknownCommandId;
        }
    }

private:
    HorizonServices& services_;
    std::shared_ptr<AppletLifecycleState> state_;
};

class AppletOEService final : public IService {
public:
    explicit AppletOEService(HorizonServices& services) : services_(services) {}
    const char* Name() const override { return "appletOE"; }

    Result HandleCommand(IpcContext& ctx) override {
        switch (ctx.req.command_id) {
            case 0:  // OpenApplicationProxy
                return ctx.PushInterface(std::make_shared<ApplicationProxyService>(services_));
            default:
                return sf_result::kUnknownCommandId;
        }
    }

private:
    HorizonServices& services_;
};

class ApplicationObserverService final : public IService {
public:
    explicit ApplicationObserverService(HorizonServices& services)
        : services_(services),
          notify_event_(KEventPair::Create("IApplicationObserver::Notify")) {}
    const char* Name() const override { return "IApplicationObserver"; }

    Result HandleCommand(IpcContext& ctx) override {
        switch (ctx.req.command_id) {
            case 1:  // GetNotificationMessageEvent -> CopyHandle
                return ctx.PushCopyHandle(notify_event_.readable);
            case 2:  // PopMessage -> u32
                return am_result::kNoDataInChannel;
            case 10: {  // GetApplicationControlProperty -> OutAutoBuffer(0x4000)
                const u64 app_id = ActiveMainApplicationId(services_, ctx.kernel);
                if (const auto* title = services_.FindTitle(app_id); title && title->nacp_raw.size() == 0x4000) {
                    ctx.WriteOutAutoBuffer(title->nacp_raw.data(), title->nacp_raw.size(), 0);
                } else {
                    auto nacp = HorizonServices::BuildDefaultNacp("WasmNX Title", "WasmNX", "1.0.0", app_id);
                    ctx.WriteOutAutoBuffer(nacp.data(), nacp.size(), 0);
                }
                return svc_result::kSuccess;
            }
            case 20: {  // GetCurrentApplicationId -> u64
                ctx.resp.Push<u64>(ActiveMainApplicationId(services_, ctx.kernel));
                return svc_result::kSuccess;
            }
            case 30: {  // GetApplicationFocusState -> u32
                const u32 state = services_.IsApplicationRunning()
                    ? static_cast<u32>(services_.CurrentFocusState())
                    : 0u;
                ctx.resp.Push<u32>(state);
                return svc_result::kSuccess;
            }
            default:
                return svc_result::kSuccess;
        }
    }

private:
    HorizonServices& services_;
    KEventPair notify_event_;
};

class SystemProcessCommonFunctionsService final : public IService {
public:
    explicit SystemProcessCommonFunctionsService(HorizonServices& services) : services_(services) {}
    const char* Name() const override { return "ISystemProcessCommonFunctions"; }

    Result HandleCommand(IpcContext& ctx) override {
        switch (ctx.req.command_id) {
            case 1:  // GetApplicationObserver (19.0.0+) -> IApplicationObserver
                return ctx.PushInterface(std::make_shared<ApplicationObserverService>(services_));
            default:
                return svc_result::kSuccess;
        }
    }

private:
    HorizonServices& services_;
};

class AllSystemAppletProxiesService final : public IService {
public:
    explicit AllSystemAppletProxiesService(HorizonServices& services) : services_(services) {}
    const char* Name() const override { return "appletAE"; }

    Result HandleCommand(IpcContext& ctx) override {
        switch (ctx.req.command_id) {
            case 100:  // OpenSystemAppletProxyOld
            case 101:  // OpenSystemAppletProxy (with attribute)
            case 110:  // OpenSystemAppletProxy (20.0.0+, with AppletAttribute)
                return ctx.PushInterface(std::make_shared<SystemAppletProxyService>(services_));
            case 200:  // OpenLibraryAppletProxyOld
            case 201:  // OpenLibraryAppletProxy (3.0.0+)
            case 210:  // OpenLibraryAppletProxy (20.0.0+)
                return ctx.PushInterface(std::make_shared<LibraryAppletProxyService>(services_));
            case 300:  // OpenOverlayAppletProxy
            case 310:  // OpenOverlayAppletProxy (20.0.0+)
                return ctx.PushInterface(std::make_shared<OverlayAppletProxyService>(services_));
            case 350:  // OpenSystemApplicationProxy
            case 360:  // OpenSystemApplicationProxy (20.0.0+)
                return ctx.PushInterface(std::make_shared<ApplicationProxyService>(services_));
            case 400:  // OpenSelfLibraryAppletCreatorForDevelop
                return ctx.PushInterface(std::make_shared<LibraryAppletCreatorService>(services_));
            case 450:  // GetSystemProcessCommonFunctions
                return ctx.PushInterface(std::make_shared<SystemProcessCommonFunctionsService>(services_));
            case 410:  // GetSystemAppletControllerForDebug
            case 460:  // GetAppletAlternativeFunctions
                return ctx.PushInterface(std::make_shared<AppletCommonFunctionsService>(services_));
            default:
                return sf_result::kUnknownCommandId;
        }
    }

private:
    HorizonServices& services_;
};

}  // namespace

void HorizonServices::RestoreWoundApplet(WoundAppletState state) {
    auto applet = std::make_shared<LibraryAppletAccessorService>(*this, state.applet_id, state.mode);
    applet->BeginWait();
    ClearLibraryAppletInData();
    std::lock_guard lock(applet_mutex_);
    lib_applet_in_data_.assign(std::make_move_iterator(state.in_data.begin()),
                               std::make_move_iterator(state.in_data.end()));
    lib_applet_in_data_ever_seeded_ = true;
    if (!lib_applet_in_data_.empty() && lib_applet_in_data_event_.writable) {
        lib_applet_in_data_event_.writable->Signal();
    }
    winding_context_ = std::move(state.context);
    unwound_lib_applet_ = std::move(applet);
}

void RegisterAmServices(HorizonKernel& kernel, HorizonServices& services) {
    kernel.RegisterService("appletOE", [&services]() { return std::make_shared<AppletOEService>(services); });
    RegisterPrivilegedOrProfileService(kernel, services, "appletAE", [&services]() {
        return std::make_shared<AllSystemAppletProxiesService>(services);
    });
}

}  // namespace wasmnx::runtime
