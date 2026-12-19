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
    const char* Name() const override { return "IParentalControlService"; }

    Result HandleCommand(IpcContext& ctx) override {
        switch (ctx.req.command_id) {
            case 1:     // Initialize
            case 1001:  // CheckFreeCommunicationPermission
            case 1002:  // ConfirmLaunchApplicationPermission
            case 1003:  // ConfirmResumeApplicationPermission
            case 1004:  // ConfirmSnsPostPermission
            case 1005:  // ConfirmSystemSettingsPermission
                return svc_result::kSuccess;
            case 1006:  // IsRestrictionTemporaryUnlocked
            case 1018:  // IsFreeCommunicationDefaultOnFeatureSupported
                ctx.resp.Push<u8>(1);
                return svc_result::kSuccess;
            case 1007:  // RevertRestrictionTemporaryUnlocked
            case 1031:  // IsRestrictionEnabled -> false
            case 1032:  // GetSafetyLevel -> 0
                ctx.resp.Push<u32>(0);
                return svc_result::kSuccess;
            default:
                return svc_result::kSuccess;
        }
    }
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
            case 5: {  // GetSharedFontInOrderOfPriority(language_code) -> (u8 loaded, u32 count, buffers: types/offsets/sizes)
                const auto& entries = services_.SharedFontEntries();
                u32 types[6] = {0, 1, 2, 3, 4, 5};
                u32 offsets[6]{};
                u32 sizes[6]{};
                u32 count = 0;
                for (u32 i = 0; i < 6; ++i) {
                    if (entries[i].loaded && entries[i].size > 0) {
                        types[count] = i;
                        offsets[count] = entries[i].offset;
                        sizes[count] = entries[i].size;
                        ++count;
                    }
                }
                ctx.WriteOutBuffer(types, sizeof(u32) * 6, 0);
                ctx.WriteOutBuffer(offsets, sizeof(u32) * 6, 1);
                ctx.WriteOutBuffer(sizes, sizeof(u32) * 6, 2);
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
    kernel.RegisterService("bcat:u",   []() { return std::make_shared<GenericStubService>("bcat:u"); });
    kernel.RegisterService("caps:su",  []() { return std::make_shared<GenericStubService>("caps:su"); });
    kernel.RegisterService("csrng",    []() { return std::make_shared<GenericStubService>("csrng"); });
    kernel.RegisterService("hwopus",   []() { return std::make_shared<GenericStubService>("hwopus"); });

    if (services.AllowSystemAppletServices()) {
        kernel.RegisterService("nvdrv:a",  [&services]() { return std::make_shared<NvDrvService>("nvdrv:a", services); });
        kernel.RegisterService("nvdrv:s",  [&services]() { return std::make_shared<NvDrvService>("nvdrv:s", services); });
        kernel.RegisterService("nvdrv:t",  [&services]() { return std::make_shared<NvDrvService>("nvdrv:t", services); });
        kernel.RegisterService("pctl:a",   []() { return std::make_shared<PctlFactoryService>(); });
        kernel.RegisterService("pctl:s",   []() { return std::make_shared<PctlFactoryService>(); });
        kernel.RegisterService("pctl:r",   []() { return std::make_shared<PctlFactoryService>(); });
        kernel.RegisterService("friend:a", []() { return std::make_shared<FriendFactoryService>("friend:a"); });
        kernel.RegisterService("friend:m", []() { return std::make_shared<FriendFactoryService>("friend:m"); });
        kernel.RegisterService("prepo:a",  []() { return std::make_shared<GenericStubService>("prepo:a"); });
        kernel.RegisterService("prepo:m",  []() { return std::make_shared<GenericStubService>("prepo:m"); });
        kernel.RegisterService("prepo:s",  []() { return std::make_shared<GenericStubService>("prepo:s"); });
        kernel.RegisterService("nifm:s",   []() { return std::make_shared<NifmStaticService>(); });
        kernel.RegisterService("bsd:a",    []() { return std::make_shared<GenericStubService>("bsd:a"); });
        kernel.RegisterService("bsdcfg",   []() { return std::make_shared<GenericStubService>("bsdcfg"); });
        kernel.RegisterService("pcv",      []() { return std::make_shared<GenericStubService>("pcv"); });
    }
}

}  // namespace wasmnx::runtime
