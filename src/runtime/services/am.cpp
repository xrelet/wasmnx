#include "runtime/services/services.hpp"

#include <algorithm>
#include <cstring>
#include <deque>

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
    LockAccessorService() : event_(KEventPair::Create(true)) {}
    const char* Name() const override { return "ILockAccessor"; }

    Result HandleCommand(IpcContext& ctx) override {
        switch (ctx.req.command_id) {
            case 1: {  // TryLock(bool return_handle) -> (bool is_locked, CopyHandle event)
                bool return_handle = ctx.req.ReadArgOr<u8>(0, 0) != 0;
                locked_ = true;
                ctx.resp.Push<u8>(1);
                if (return_handle) {
                    return ctx.PushCopyHandle(event_.readable);
                }
                return svc_result::kSuccess;
            }
            case 2: {  // Unlock
                locked_ = false;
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
    KEventPair event_;
    bool locked_ = false;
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
            case 11:  // ReleaseSleepLock
            case 12:  // ReleaseSleepLockTransiently
            case 51:  // SetVrModeEnabled
            case 52:  // SetLcdBacklightOffEnabled
            case 53:  // BeginVrModeEx
            case 54:  // EndVrModeEx
            case 66:  // SetCpuBoostMode
            case 130: // EnableStartupLogoDisappearedMessage
            case 900: // SetRequestExitToLibraryAppletAtExecuteNextProgramEnabled
                return svc_result::kSuccess;
            case 13:  // GetAcquiredSleepLockEvent
                return ctx.PushCopyHandle(sleep_lock_event_.readable);
            case 31:  // GetReaderLockAccessorEx -> ILockAccessor
            case 32:  // GetWriterLockAccessorEx -> ILockAccessor
                return ctx.PushInterface(std::make_shared<LockAccessorService>());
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
            case 91:  // GetCurrentPerformanceConfiguration
                ctx.resp.Push<u32>(0x00020004u);
                return svc_result::kSuccess;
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
            case 50:  // SetHandlesRequestToDisplay
            case 62:  // SetIdleTimeDetectionExtension
            case 65:  // ReportUserIsActive
            case 68:  // SetAutoSleepDisabled
            case 80:  // SetWirelessPriorityMode
            case 100: // SetAlbumImageTakenNotificationEnabled
            case 120: // SaveCurrentScreenshot
            case 130: // SetRecordVolumeMuted
                return svc_result::kSuccess;
            case 9:   // GetLibraryAppletLaunchableEvent -> CopyHandle
                return ctx.PushCopyHandle(launchable_event_.readable);
            case 40: {  // CreateManagedDisplayLayer -> u64 layer_id
                ctx.resp.Push<u64>(1);
                return svc_result::kSuccess;
            }
            case 41:  // IsSystemBufferSharingEnabled -> return NotSupported so applets use standard ManagedDisplayLayer + NVN Window
                return am_result::kNotSupported;
            case 42: {  // GetSystemSharedLayerHandle -> (u64 buffer_id, u64 layer_id)
                ctx.resp.Push<u64>(1);
                ctx.resp.Push<u64>(1);
                return svc_result::kSuccess;
            }
            case 43: {  // GetSystemSharedBufferHandle -> u64 buffer_id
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
            case 230:  // FW 20.0+
            case 240:  // FW 20.0+
                return svc_result::kSuccess;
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
            case 12:  // RejectToChangeIntoBackground
                return svc_result::kSuccess;
            case 20:  // SetAppletWindowVisibility
            case 21:  // SetAppletGpuTimeSlice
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
    const char* Name() const override { return "IDisplayController"; }
    Result HandleCommand(IpcContext& ctx) override {
        switch (ctx.req.command_id) {
            case 0:   // GetLastForegroundCaptureImage
            case 2:   // GetLastApplicationCaptureImage
            case 3:   // GetCallerAppletCaptureImage
            case 10:  // AcquireLastApplicationCaptureBuffer
            case 12:  // AcquireLastForegroundCaptureBuffer
            case 14:  // AcquireCallerAppletCaptureBuffer
                return svc_result::kSuccess;
            case 8:   // TakeScreenShotOfOwnLayer
            case 11:  // ReleaseLastApplicationCaptureBuffer
            case 13:  // ReleaseLastForegroundCaptureBuffer
            case 15:  // ReleaseCallerAppletCaptureBuffer
                return svc_result::kSuccess;
            default:
                return svc_result::kSuccess;
        }
    }
};

class LibraryAppletAccessorService final : public IService {
public:
    LibraryAppletAccessorService(HorizonServices& services, u32 applet_id = 0, u32 mode = 0)
        : services_(services),
          applet_id_(applet_id),
          mode_(mode),
          state_event_(KEventPair::Create(true)),
          out_data_event_(KEventPair::Create(true)),
          interactive_out_event_(KEventPair::Create(false)),
          exit_req_event_(KEventPair::Create(false)) {}

    const char* Name() const override { return "ILibraryAppletAccessor"; }

    Result HandleCommand(IpcContext& ctx) override {
        switch (ctx.req.command_id) {
            case 0:  // GetAppletStateChangedEvent
                return ctx.PushCopyHandle(state_event_.readable);
            case 1:  // IsCompleted -> bool
                ctx.resp.Push<u8>(1);
                return svc_result::kSuccess;
            case 10: {  // Start
                PendingLibraryAppletRequest req{};
                req.applet_id = applet_id_;
                req.mode = mode_;
                req.in_data_buffers = pushed_in_data_;
                services_.EnqueuePendingLibraryAppletRequest(std::move(req));
                if (state_event_.writable) state_event_.writable->Signal();
                return svc_result::kSuccess;
            }
            case 20:  // RequestExit
            case 25:  // Terminate
                if (state_event_.writable) state_event_.writable->Signal();
                if (exit_req_event_.writable) exit_req_event_.writable->Signal();
                return svc_result::kSuccess;
            case 30:  // GetResult
            case 60:  // PresetLibraryAppletGpuTimeSliceZero
            case 90:  // Cmd90 (20.0.0+)
            case 150: // RequestForAppletToGetForeground
                return svc_result::kSuccess;
            case 100: {  // PushInData(IStorage)
                if (auto bytes = ExtractStorageBytes(ctx, 0)) {
                    pushed_in_data_.push_back(*bytes);
                    services_.PushLibraryAppletInData(std::move(*bytes));
                }
                return svc_result::kSuccess;
            }
            case 101: {  // PopOutData -> IStorage
                if (auto data = services_.PopLibraryAppletOutData()) {
                    return ctx.PushInterface(std::make_shared<AppletStorageService>(std::move(*data)));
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
                if (auto data = services_.PopLibraryAppletInteractiveOutData()) {
                    return ctx.PushInterface(std::make_shared<AppletStorageService>(std::move(*data)));
                }
                return am_result::kNoDataInChannel;
            }
            case 105:  // GetPopOutDataEvent
                return ctx.PushCopyHandle(out_data_event_.readable);
            case 106:  // GetPopInteractiveOutDataEvent
                return ctx.PushCopyHandle(interactive_out_event_.readable);
            case 110:  // NeedsToExitProcess -> bool
                ctx.resp.Push<u8>(0);
                return svc_result::kSuccess;
            case 160:  // GetIndirectLayerConsumerHandle -> u64
                ctx.resp.Push<u64>(1);
                return svc_result::kSuccess;
            case 170:  // GetExitRequestedEvent (22.0.0+)
                return ctx.PushCopyHandle(exit_req_event_.readable);
            default:
                return svc_result::kSuccess;
        }
    }

private:
    HorizonServices& services_;
    u32 applet_id_ = 0;
    u32 mode_ = 0;
    std::vector<std::vector<u8>> pushed_in_data_;
    KEventPair state_event_;
    KEventPair out_data_event_;
    KEventPair interactive_out_event_;
    KEventPair exit_req_event_;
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
                ctx.resp.Push<u32>(0);
                return svc_result::kSuccess;
            }
            case 11: {  // OpenCallingLibraryApplet -> ILibraryAppletAccessor
                return ctx.PushInterface(std::make_shared<LibraryAppletAccessorService>(services_));
            }
            case 21:  // PushContext
            case 23:  // CancelWindingReservation
            case 30:  // WindAndDoReserved
            case 40:  // ReserveToStartAndWaitAndUnwindThis
            case 41:  // ReserveToStartAndWait
                return svc_result::kSuccess;
            case 22:  // PopContext
                return am_result::kNoDataInChannel;
            default:
                return svc_result::kSuccess;
        }
    }

private:
    HorizonServices& services_;
};

class HomeMenuFunctionsService final : public IService {
public:
    explicit HomeMenuFunctionsService(HorizonServices& services)
        : services_(services),
          general_channel_event_(KEventPair::Create(false)) {}

    const char* Name() const override { return "IHomeMenuFunctions"; }

    Result HandleCommand(IpcContext& ctx) override {
        switch (ctx.req.command_id) {
            case 10:  // RequestToGetForeground
            case 11:  // LockForeground
            case 12:  // UnlockForeground
                return svc_result::kSuccess;
            case 20: {  // PopFromGeneralChannel -> IStorage
                if (general_channel_.empty()) {
                    return am_result::kNoDataInChannel;
                }
                auto data = std::move(general_channel_.front());
                general_channel_.pop_front();
                if (general_channel_.empty() && general_channel_event_.writable) {
                    general_channel_event_.writable->Clear();
                }
                return ctx.PushInterface(std::make_shared<AppletStorageService>(std::move(data)));
            }
            case 21: {  // GetPopFromGeneralChannelEvent -> CopyHandle
                return ctx.PushCopyHandle(general_channel_event_.readable);
            }
            case 30:    // GetHomeButtonWriterLockAccessor
            case 31: {  // GetWriterLockAccessorEx
                return ctx.PushInterface(std::make_shared<LockAccessorService>());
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
    KEventPair general_channel_event_;
    std::deque<std::vector<u8>> general_channel_;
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
    ApplicationAccessorService(HorizonServices& services, u64 title_id)
        : services_(services),
          title_id_(title_id),
          state_event_(KEventPair::Create(false)) {}

    const char* Name() const override { return "IApplicationAccessor"; }

    Result HandleCommand(IpcContext& ctx) override {
        switch (ctx.req.command_id) {
            case 0:  // GetAppletStateChangedEvent -> CopyHandle
                return ctx.PushCopyHandle(state_event_.readable);
            case 1:  // IsCompleted -> bool
                ctx.resp.Push<u8>(completed_ ? 1 : 0);
                return svc_result::kSuccess;
            case 10: {  // Start
                started_ = true;
                if (title_id_ != 0) {
                    services_.SetRequestedLaunchTitleId(title_id_);
                }
                return svc_result::kSuccess;
            }
            case 20:    // RequestExit
            case 25: {  // Terminate
                completed_ = true;
                if (state_event_.writable) state_event_.writable->Signal();
                return svc_result::kSuccess;
            }
            case 30:   // GetResult
            case 101:  // RequestForApplicationToGetForeground
            case 110:  // TerminateAllLibraryApplets
            case 121:  // PushLaunchParameter
            case 130:  // SetUsers
            case 150:  // ReportApplicationExitTimeout
            case 160:  // SetApplicationAttribute
            case 180:  // PushApplicationParameter
            case 190:  // UnregisterApplication
                return svc_result::kSuccess;
            case 111:  // AreAnyLibraryAppletsLeft -> bool
                ctx.resp.Push<u8>(0);
                return svc_result::kSuccess;
            case 112:  // GetCurrentLibraryApplet
                return am_result::kNoDataInChannel;
            case 120: {  // GetApplicationId -> u64
                ctx.resp.Push<u64>(title_id_);
                return svc_result::kSuccess;
            }
            case 122: {  // GetApplicationControlProperty -> OutAutoBuffer(0x4000)
                if (const auto* title = services_.FindTitle(title_id_); title && title->nacp_raw.size() == 0x4000) {
                    ctx.WriteOutAutoBuffer(title->nacp_raw.data(), title->nacp_raw.size(), 0);
                } else {
                    auto nacp = HorizonServices::BuildDefaultNacp("WasmNX Title", "WasmNX", "1.0.0", title_id_);
                    ctx.WriteOutAutoBuffer(nacp.data(), nacp.size(), 0);
                }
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
                auto uid = services_.DefaultUserId();
                ctx.WriteOutAutoBuffer(uid.data(), uid.size(), 0);
                ctx.resp.Push<u32>(1);
                return svc_result::kSuccess;
            }
            default:
                return svc_result::kSuccess;
        }
    }

private:
    HorizonServices& services_;
    u64 title_id_ = 0;
    KEventPair state_event_;
    bool started_ = false;
    bool completed_ = false;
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
                    services_.SetRequestedLaunchTitleId(tid);
                }
                return ctx.PushInterface(std::make_shared<ApplicationAccessorService>(services_, tid));
            }
            case 1: {  // PopLaunchRequestedApplication -> IApplicationAccessor
                return am_result::kNoDataInChannel;
            }
            case 10: {  // CreateSystemApplication(u64 title_id) -> IApplicationAccessor
                u64 tid = ctx.req.ReadArgOr<u64>(0, 0);
                return ctx.PushInterface(std::make_shared<ApplicationAccessorService>(services_, tid));
            }
            case 100: {  // PopFloatingApplicationForDevelopment -> IApplicationAccessor
                return am_result::kNoDataInChannel;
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
            case 0:   // SetTerminateResult
            case 11:  // WriteThemeStorage
            case 20:  // PushToAppletBoundChannel
            case 42:  // SetDisplayMagnification
            case 50:  // SetHomeButtonDoubleClickEnabled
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
            case 51:  // GetHomeButtonDoubleClickEnabled -> bool
            case 52:  // IsHomeButtonShortPressedBlocked -> bool
            case 60:  // IsVrModeCurtainRequired -> bool
            case 61:  // IsSleepRequiredByHighTemperature -> bool
            case 62:  // IsSleepRequiredByLowBattery -> bool
                ctx.resp.Push<u8>(0);
                return svc_result::kSuccess;
            case 300: {  // GetCurrentApplicationId -> u64
                ctx.resp.Push<u64>(services_.RequestedLaunchTitleId());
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
                info.applet_id = 3;  // SystemAppletMenu (qlaunch)
                info.application_id = 0x0100000000001000ULL;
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
                caller.applet_id = 3;
                caller.application_id = 0x0100000000001000ULL;
                ctx.WriteOutAutoBuffer(&caller, sizeof(caller), 0);
                ctx.resp.Push<i32>(1);
                return svc_result::kSuccess;
            }
            case 18: {  // GetNextReturnDestinationAppletId -> u32
                ctx.resp.Push<u32>(3);  // SystemAppletMenu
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
                return svc_result::kSuccess;
            }
            case 110: {  // GetMainAppletAvailableUsers -> (u8 is_valid, i32 count, OutAutoBuffer Uid[])
                auto uid = services_.DefaultUserId();
                ctx.WriteOutAutoBuffer(uid.data(), uid.size(), 0);
                ctx.resp.Push<u8>(1);
                ctx.resp.PushZero(3);
                ctx.resp.Push<i32>(1);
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
          notif_event_(KEventPair::Create(false)) {}

    const char* Name() const override { return "IApplicationFunctions"; }

    Result HandleCommand(IpcContext& ctx) override {
        switch (ctx.req.command_id) {
            case 1: {  // PopLaunchParameter(u32 kind) -> IStorage
                u32 kind = ctx.req.ReadArgOr<u32>(0, 0);
                if (kind == 2) {  // LaunchParameterKind::PreselectedUser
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
    KEventPair gpu_err_event_;
    KEventPair friend_inv_event_;
    KEventPair notif_event_;
};

class DebugFunctionsService final : public IService {
public:
    const char* Name() const override { return "IDebugFunctions"; }
    Result HandleCommand(IpcContext&) override { return svc_result::kSuccess; }
};

class OverlayFunctionsService final : public IService {
public:
    const char* Name() const override { return "IOverlayFunctions"; }
    Result HandleCommand(IpcContext&) override { return svc_result::kSuccess; }
};

class ApplicationProxyService final : public IService {
public:
    explicit ApplicationProxyService(HorizonServices& services) : services_(services) {}
    const char* Name() const override { return "IApplicationProxy"; }

    Result HandleCommand(IpcContext& ctx) override {
        switch (ctx.req.command_id) {
            case 0:    return ctx.PushInterface(std::make_shared<CommonStateGetterService>(services_));
            case 1:    return ctx.PushInterface(std::make_shared<SelfControllerService>());
            case 2:    return ctx.PushInterface(std::make_shared<WindowControllerService>());
            case 3:    return ctx.PushInterface(std::make_shared<AudioControllerService>());
            case 4:    return ctx.PushInterface(std::make_shared<DisplayControllerService>());
            case 11:   return ctx.PushInterface(std::make_shared<LibraryAppletCreatorService>(services_));
            case 20:   return ctx.PushInterface(std::make_shared<ApplicationFunctionsService>(services_));
            case 1000: return ctx.PushInterface(std::make_shared<DebugFunctionsService>());
            default:   return sf_result::kUnknownCommandId;
        }
    }

private:
    HorizonServices& services_;
};

class SystemAppletProxyService final : public IService {
public:
    explicit SystemAppletProxyService(HorizonServices& services) : services_(services) {}
    const char* Name() const override { return "ISystemAppletProxy"; }

    Result HandleCommand(IpcContext& ctx) override {
        switch (ctx.req.command_id) {
            case 0:    return ctx.PushInterface(std::make_shared<CommonStateGetterService>(services_));
            case 1:    return ctx.PushInterface(std::make_shared<SelfControllerService>());
            case 2:    return ctx.PushInterface(std::make_shared<WindowControllerService>());
            case 3:    return ctx.PushInterface(std::make_shared<AudioControllerService>());
            case 4:    return ctx.PushInterface(std::make_shared<DisplayControllerService>());
            case 10:   return ctx.PushInterface(std::make_shared<ProcessWindingControllerService>(services_));
            case 11:   return ctx.PushInterface(std::make_shared<LibraryAppletCreatorService>(services_));
            case 20:   return ctx.PushInterface(std::make_shared<HomeMenuFunctionsService>(services_));
            case 21:   return ctx.PushInterface(std::make_shared<GlobalStateControllerService>());
            case 22:   return ctx.PushInterface(std::make_shared<ApplicationCreatorService>(services_));
            case 23:   return ctx.PushInterface(std::make_shared<AppletCommonFunctionsService>(services_));
            case 1000: return ctx.PushInterface(std::make_shared<DebugFunctionsService>());
            default:   return sf_result::kUnknownCommandId;
        }
    }

private:
    HorizonServices& services_;
};

class LibraryAppletProxyService final : public IService {
public:
    explicit LibraryAppletProxyService(HorizonServices& services) : services_(services) {}
    const char* Name() const override { return "ILibraryAppletProxy"; }

    Result HandleCommand(IpcContext& ctx) override {
        switch (ctx.req.command_id) {
            case 0:    return ctx.PushInterface(std::make_shared<CommonStateGetterService>(services_));
            case 1:    return ctx.PushInterface(std::make_shared<SelfControllerService>());
            case 2:    return ctx.PushInterface(std::make_shared<WindowControllerService>());
            case 3:    return ctx.PushInterface(std::make_shared<AudioControllerService>());
            case 4:    return ctx.PushInterface(std::make_shared<DisplayControllerService>());
            case 10:   return ctx.PushInterface(std::make_shared<ProcessWindingControllerService>(services_));
            case 11:   return ctx.PushInterface(std::make_shared<LibraryAppletCreatorService>(services_));
            case 20:   return ctx.PushInterface(std::make_shared<LibraryAppletSelfAccessorService>(services_));
            case 21:
            case 22:
            case 23:   return ctx.PushInterface(std::make_shared<AppletCommonFunctionsService>(services_));
            case 1000: return ctx.PushInterface(std::make_shared<DebugFunctionsService>());
            default:   return sf_result::kUnknownCommandId;
        }
    }

private:
    HorizonServices& services_;
};

class OverlayAppletProxyService final : public IService {
public:
    explicit OverlayAppletProxyService(HorizonServices& services) : services_(services) {}
    const char* Name() const override { return "IOverlayAppletProxy"; }

    Result HandleCommand(IpcContext& ctx) override {
        switch (ctx.req.command_id) {
            case 0:    return ctx.PushInterface(std::make_shared<CommonStateGetterService>(services_));
            case 1:    return ctx.PushInterface(std::make_shared<SelfControllerService>());
            case 2:    return ctx.PushInterface(std::make_shared<WindowControllerService>());
            case 3:    return ctx.PushInterface(std::make_shared<AudioControllerService>());
            case 4:    return ctx.PushInterface(std::make_shared<DisplayControllerService>());
            case 10:   return ctx.PushInterface(std::make_shared<ProcessWindingControllerService>(services_));
            case 11:   return ctx.PushInterface(std::make_shared<LibraryAppletCreatorService>(services_));
            case 20:   return ctx.PushInterface(std::make_shared<OverlayFunctionsService>());
            case 21:
            case 23:   return ctx.PushInterface(std::make_shared<AppletCommonFunctionsService>(services_));
            case 1000: return ctx.PushInterface(std::make_shared<DebugFunctionsService>());
            default:   return sf_result::kUnknownCommandId;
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
            case 0:  // OpenApplicationProxy
                return ctx.PushInterface(std::make_shared<ApplicationProxyService>(services_));
            default:
                return sf_result::kUnknownCommandId;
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
            case 410:  // GetSystemAppletControllerForDebug
            case 450:  // GetSystemProcessCommonFunctions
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

void RegisterAmServices(HorizonKernel& kernel, HorizonServices& services) {
    kernel.RegisterService("appletOE", [&services]() { return std::make_shared<AppletOEService>(services); });
    if (services.AllowSystemAppletServices()) {
        kernel.RegisterService("appletAE", [&services]() { return std::make_shared<AllSystemAppletProxiesService>(services); });
    }
}

}  // namespace wasmnx::runtime
