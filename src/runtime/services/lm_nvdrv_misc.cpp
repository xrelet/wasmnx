#include "runtime/services/services.hpp"

#include <cstring>
#include <string>
#include <unordered_map>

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
// pctl:a (Parental Controls stub)
// ============================================================================
class PctlSessionService final : public IService {
public:
    PctlSessionService()
        : play_timer_event_(KEventPair::Create(false)),
          unlinked_event_(KEventPair::Create(false)) {}
    const char* Name() const override { return "IParentalControlService"; }

    Result HandleCommand(IpcContext& ctx) override {
        switch (ctx.req.command_id) {
            case 1:     // Initialize
            case 1001:  // CheckFreeCommunicationPermission
            case 1002:  // ConfirmLaunchApplicationPermission
            case 1003:  // ConfirmResumeApplicationPermission
            case 1004:  // ConfirmSnsPostPermission
            case 1005:  // ConfirmSystemSettingsPermission
            case 1064:  // NotifyWrongPinCodeInputManyTimes
            case 1065:  // CancelNetworkRequest
            case 1067:  // ClearUnlinkedEvent
            case 1452:  // SetPlayTimerSettings
                return svc_result::kSuccess;
            case 1006:  // IsRestrictionTemporaryUnlocked
            case 1018:  // IsFreeCommunicationDefaultOnFeatureSupported
            case 1063:  // IsPlayTimerAlarmDisabled
            case 1454:  // IsPlayTimerAlarmDisabled (v2)
                ctx.resp.Push<u8>(1);
                return svc_result::kSuccess;
            case 1007:  // RevertRestrictionTemporaryUnlocked
            case 1031:  // IsRestrictionEnabled -> false
            case 1032:  // GetSafetyLevel -> 0
            case 1471:  // IsPlayTimerEnabled -> false
                ctx.resp.Push<u32>(0);
                return svc_result::kSuccess;
            case 1061:  // GetPlayTimerSettings -> PlayTimerSettings (0x44 bytes)
            case 1451: {  // GetPlayTimerSettings (FW 18+/20+ -> 0x44 bytes)
                std::array<u8, 0x44> settings{};
                if (ctx.OutAutoBufferSize(0) >= settings.size()) {
                    ctx.WriteOutAutoBuffer(settings.data(), settings.size(), 0);
                } else {
                    ctx.resp.PushZero(settings.size());
                }
                return svc_result::kSuccess;
            }
            case 1062:  // GetPlayTimerEventToRequestSuspension -> CopyHandle
            case 1453:  // GetPlayTimerEventToRequestSuspension (v2)
            case 1457:  // GetPlayTimerEventToRequestSuspension (FW 18+/20+)
                return ctx.PushCopyHandle(play_timer_event_.readable);
            case 1066:  // GetUnlinkedEvent -> CopyHandle
                return ctx.PushCopyHandle(unlinked_event_.readable);
            case 1403: {  // GetRestrictionSettings -> 0x34 bytes
                std::array<u8, 0x34> restr{};
                if (ctx.OutAutoBufferSize(0) >= restr.size()) {
                    ctx.WriteOutAutoBuffer(restr.data(), restr.size(), 0);
                } else {
                    ctx.resp.PushZero(restr.size());
                }
                return svc_result::kSuccess;
            }
            default:
                return svc_result::kSuccess;
        }
    }

private:
    KEventPair play_timer_event_;
    KEventPair unlinked_event_;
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
// friend:u (Friend service stub)
// ============================================================================
class FriendSessionService final : public IService {
public:
    FriendSessionService() : event_(KEventPair::Create(false)) {}
    const char* Name() const override { return "IFriendService"; }

    Result HandleCommand(IpcContext& ctx) override {
        switch (ctx.req.command_id) {
            case 0:  // GetCompletionEvent
                return ctx.PushCopyHandle(event_.readable);
            case 10100:  // GetFriendListIds -> out i32 count = 0
            case 10101:  // GetFriendList -> out i32 count = 0
            case 10400:  // GetBlockedUserListIds -> out i32 count = 0
            case 20108:  // FW 20.0+ friend query -> i32(0)
                ctx.resp.Push<i32>(0);
                return svc_result::kSuccess;
            default:
                return svc_result::kSuccess;
        }
    }

private:
    KEventPair event_;
};

class FriendNotificationService final : public IService {
public:
    FriendNotificationService() : event_(KEventPair::Create(false)) {}
    const char* Name() const override { return "INotificationService"; }

    Result HandleCommand(IpcContext& ctx) override {
        switch (ctx.req.command_id) {
            case 0:  // GetEvent -> CopyHandle
                return ctx.PushCopyHandle(event_.readable);
            case 1:  // Clear
                return svc_result::kSuccess;
            case 2:  // Pop -> 0x10 zero bytes
                ctx.resp.PushZero(0x10);
                return svc_result::kSuccess;
            default:
                return svc_result::kSuccess;
        }
    }

private:
    KEventPair event_;
};

class FriendFactoryService final : public IService {
public:
    explicit FriendFactoryService(const char* name = "friend:u") : name_(name) {}
    const char* Name() const override { return name_; }

    Result HandleCommand(IpcContext& ctx) override {
        switch (ctx.req.command_id) {
            case 0:  // CreateFriendService
                return ctx.PushInterface(std::make_shared<FriendSessionService>());
            case 1:  // CreateNotificationService
                return ctx.PushInterface(std::make_shared<FriendNotificationService>());
            case 2:  // CreateDaemonSuspendSessionService
                return ctx.PushInterface(std::make_shared<FriendSessionService>());
            default:
                return svc_result::kSuccess;
        }
    }

private:
    const char* name_;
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

class NifmGeneralService final : public IService {
public:
    const char* Name() const override { return "nifm::IGeneralService"; }

    Result HandleCommand(IpcContext& ctx) override {
        switch (ctx.req.command_id) {
            case 4:  // CreateRequest
                return ctx.PushInterface(std::make_shared<GenericStubService>("nifm::IRequest"));
            case 12: // GetCurrentIpAddress -> 127.0.0.1
                ctx.resp.Push<u32>(0x0100007Fu);
                return svc_result::kSuccess;
            case 21: // IsAnyInternetRequestAccepted -> false
                ctx.resp.Push<u8>(0);
                return svc_result::kSuccess;
            default:
                return svc_result::kSuccess;
        }
    }
};

class NifmStaticService final : public IService {
public:
    const char* Name() const override { return "nifm:u"; }

    Result HandleCommand(IpcContext& ctx) override {
        switch (ctx.req.command_id) {
            case 4:  // CreateGeneralServiceOld
            case 5:  // CreateGeneralService
                return ctx.PushInterface(std::make_shared<NifmGeneralService>());
            default:
                return svc_result::kSuccess;
        }
    }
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
                const u32 sz = (type < 6) ? services_.SharedFontEntries()[type].size : 0;
                ctx.resp.Push<u32>(sz);
                return svc_result::kSuccess;
            }
            case 3: {  // GetSharedMemoryAddressOffset(font_type) -> u32
                const u32 type = ctx.req.ReadArgOr<u32>(0, 0);
                const u32 off = (type < 6) ? services_.SharedFontEntries()[type].offset : 0;
                ctx.resp.Push<u32>(off);
                return svc_result::kSuccess;
            }
            case 4: {  // GetSharedMemoryNativeHandle -> CopyHandle
                auto shmem = services_.EnsureSharedFontMemory();
                return ctx.PushCopyHandle(std::move(shmem));
            }
            case 5: {  // GetSharedFontInOrderOfPriority(language_code)
                const auto& entries = services_.SharedFontEntries();
                // Priority order: NintendoExtension (5) first, then Standard (0), then CJK fallbacks.
                static constexpr u32 kOrder[6] = {5, 0, 2, 1, 3, 4};
                u32 types[6]{};
                u32 offsets[6]{};
                u32 sizes[6]{};
                u32 count = 0;
                for (u32 idx : kOrder) {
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

                // Select only the shared fonts needed for the active system language so system
                // applets (qlaunch's fixed 47.58 MiB BSS heap) do not waste ~1 MiB of FontHeap
                // on unused CJK FreeType work buffers when running in Latin/Japanese locales.
                std::vector<u32> order;
                if (lang == "zh-Hans" || lang == "zh-CN") {
                    order = {5, 2, 1, 0};
                } else if (lang == "zh-Hant" || lang == "zh-TW") {
                    order = {5, 3, 0};
                } else if (lang == "ko") {
                    order = {5, 4, 0};
                } else {
                    order = {5, 0};
                }
                u32 types[6]{};
                u32 offsets[6]{};
                u32 sizes[6]{};
                u32 count = 0;
                for (u32 idx : order) {
                    if (idx < 6 && entries[idx].loaded && entries[idx].size > 0) {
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

}  // namespace

void RegisterLmNvdrvMiscServices(HorizonKernel& kernel, HorizonServices& services) {
    // Application SAC services (lean retail surface)
    kernel.RegisterService("lm",       []() { return std::make_shared<LmService>(); });
    kernel.RegisterService("nvdrv",    [&services]() { return std::make_shared<NvDrvService>("nvdrv", services); });
    kernel.RegisterService("aoc:u",    []() { return std::make_shared<AocService>(); });
    kernel.RegisterService("pctl",     []() { return std::make_shared<PctlFactoryService>(); });
    kernel.RegisterService("friend:u", []() { return std::make_shared<FriendFactoryService>(); });
    kernel.RegisterService("prepo:u",  []() { return std::make_shared<GenericStubService>("prepo:u"); });
    kernel.RegisterService("nifm:u",   []() { return std::make_shared<NifmStaticService>(); });
    kernel.RegisterService("ssl",      []() { return std::make_shared<GenericStubService>("ssl"); });
    kernel.RegisterService("bsd:u",    []() { return std::make_shared<GenericStubService>("bsd:u"); });
    kernel.RegisterService("pl:u",     [&services]() { return std::make_shared<SharedFontService>(services); });
    kernel.RegisterService("bcat:u",   []() { return std::make_shared<BcatUserCreatorService>(); });
    kernel.RegisterService("caps:su",  []() { return std::make_shared<GenericStubService>("caps:su"); });
    kernel.RegisterService("csrng",    []() { return std::make_shared<GenericStubService>("csrng"); });
    kernel.RegisterService("hwopus",   []() { return std::make_shared<GenericStubService>("hwopus"); });
    kernel.RegisterService("ectx:aw",  []() { return std::make_shared<EctxWriterService>("ectx:aw"); });

    if (services.AllowSystemAppletServices()) {
        kernel.RegisterService("nvdrv:a",  [&services]() { return std::make_shared<NvDrvService>("nvdrv:a", services); });
        kernel.RegisterService("nvdrv:s",  [&services]() { return std::make_shared<NvDrvService>("nvdrv:s", services); });
        kernel.RegisterService("nvdrv:t",  [&services]() { return std::make_shared<NvDrvService>("nvdrv:t", services); });
        kernel.RegisterService("pctl:a",   []() { return std::make_shared<PctlFactoryService>(); });
        kernel.RegisterService("pctl:s",   []() { return std::make_shared<PctlFactoryService>(); });
        kernel.RegisterService("pctl:r",   []() { return std::make_shared<PctlFactoryService>(); });
        kernel.RegisterService("friend:a", []() { return std::make_shared<FriendFactoryService>("friend:a"); });
        kernel.RegisterService("friend:m", []() { return std::make_shared<FriendFactoryService>("friend:m"); });
        kernel.RegisterService("friend:s", []() { return std::make_shared<FriendFactoryService>("friend:s"); });
        kernel.RegisterService("prepo:a",  []() { return std::make_shared<GenericStubService>("prepo:a"); });
        kernel.RegisterService("prepo:m",  []() { return std::make_shared<GenericStubService>("prepo:m"); });
        kernel.RegisterService("prepo:s",  []() { return std::make_shared<GenericStubService>("prepo:s"); });
        kernel.RegisterService("nifm:s",   []() { return std::make_shared<NifmStaticService>(); });
        kernel.RegisterService("bsd:a",    []() { return std::make_shared<GenericStubService>("bsd:a"); });
        kernel.RegisterService("bsdcfg",   []() { return std::make_shared<GenericStubService>("bsdcfg"); });
        kernel.RegisterService("pcv",      []() { return std::make_shared<GenericStubService>("pcv"); });
        kernel.RegisterService("ectx:w",   []() { return std::make_shared<EctxWriterService>("ectx:w"); });
        kernel.RegisterService("ectx:r",   []() { return std::make_shared<GenericStubService>("ectx:r"); });
    }
}

}  // namespace wasmnx::runtime
