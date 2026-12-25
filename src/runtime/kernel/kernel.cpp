#include "runtime/kernel/kernel.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <thread>

#include "runtime/fs/storage.hpp"
#include "runtime/host_helpers.hpp"

namespace wasmnx::runtime {

namespace {

std::atomic_ref<u32> ThreadFlag(abi::CpuContext* ctx, u32 offset) {
    return std::atomic_ref<u32>(*reinterpret_cast<u32*>(reinterpret_cast<u8*>(ctx) + offset));
}

u64 NsToTicks(i64 timeout_ns) {
    if (timeout_ns <= 0) return 0;
    u64 uns = static_cast<u64>(timeout_ns);
    constexpr u64 kMaxNs = 100ULL * 365 * 24 * 3600 * 1000000000ULL;
    if (uns > kMaxNs) uns = kMaxNs;
    const u64 ticks = (uns / 1000000000ULL) * 19200000ULL +
                      ((uns % 1000000000ULL) * 192ULL) / 10000ULL;
    return std::max<u64>(ticks, 1ULL);
}

}  // namespace

// ============================================================================
// IpcContext helpers
// ============================================================================
Result IpcContext::PushInterface(std::shared_ptr<IService> sub_svc) {
    if (!sub_svc) {
        if (session.IsDomain()) {
            resp.out_object_ids.push_back(0);
        } else {
            resp.move_handles.push_back(kInvalidHandle);
        }
        return svc_result::kSuccess;
    }
    if (session.IsDomain()) {
        u32 oid = session.AddDomainObject(std::move(sub_svc));
        resp.out_object_ids.push_back(oid);
        return svc_result::kSuccess;
    }
    auto sub_session = std::make_shared<KClientSession>(std::move(sub_svc));
    return PushMoveHandle(std::move(sub_session));
}

std::shared_ptr<IService> IpcContext::PopInInterface(std::size_t idx) const {
    if (req.is_domain) {
        if (idx >= req.in_object_ids.size()) return nullptr;
        return session.GetDomainObject(req.in_object_ids[idx]);
    }
    Handle h = kInvalidHandle;
    bool from_move = false;
    if (idx < req.move_handles.size()) {
        h = req.move_handles[idx];
        from_move = true;
    } else if (idx < req.copy_handles.size()) {
        h = req.copy_handles[idx];
    } else {
        return nullptr;
    }
    auto client_sess = kernel.Process().Handles().Get<KClientSession>(h);
    auto svc = client_sess ? client_sess->RootService() : nullptr;
    if (from_move && client_sess) {
        kernel.Process().Handles().Close(h);
    }
    return svc;
}

Result IpcContext::PushCopyHandle(std::shared_ptr<KAutoObject> obj) {
    Handle h = kInvalidHandle;
    Result r = kernel.Process().Handles().Add(std::move(obj), h);
    if (r.IsFailure()) return r;
    resp.copy_handles.push_back(h);
    return svc_result::kSuccess;
}

Result IpcContext::PushMoveHandle(std::shared_ptr<KAutoObject> obj) {
    Handle h = kInvalidHandle;
    Result r = kernel.Process().Handles().Add(std::move(obj), h);
    if (r.IsFailure()) return r;
    resp.move_handles.push_back(h);
    return svc_result::kSuccess;
}

std::vector<u8> IpcContext::ReadInBuffer(std::size_t idx) const {
    if (idx >= req.send_buffers.size()) return {};
    const auto& d = req.send_buffers[idx];
    if (d.address == 0 || d.size == 0) return {};
    std::vector<u8> buf(static_cast<std::size_t>(d.size));
    if (!memory.ReadBytes(d.address, buf.data(), d.size)) return {};
    return buf;
}

std::vector<u8> IpcContext::ReadInPointer(std::size_t idx) const {
    if (idx >= req.send_statics.size()) return {};
    const auto& d = req.send_statics[idx];
    if (d.address == 0 || d.size == 0) return {};
    std::vector<u8> buf(static_cast<std::size_t>(d.size));
    if (!memory.ReadBytes(d.address, buf.data(), d.size)) return {};
    return buf;
}

std::vector<u8> IpcContext::ReadInAutoBuffer(std::size_t idx) const {
    if (idx < req.send_buffers.size() && req.send_buffers[idx].address != 0 && req.send_buffers[idx].size != 0) {
        return ReadInBuffer(idx);
    }
    if (idx < req.send_statics.size() && req.send_statics[idx].address != 0 && req.send_statics[idx].size != 0) {
        return ReadInPointer(idx);
    }
    // Fallback: search any non-empty A or X descriptor
    for (std::size_t i = 0; i < req.send_buffers.size(); ++i) {
        if (req.send_buffers[i].address != 0 && req.send_buffers[i].size != 0) return ReadInBuffer(i);
    }
    for (std::size_t i = 0; i < req.send_statics.size(); ++i) {
        if (req.send_statics[i].address != 0 && req.send_statics[i].size != 0) return ReadInPointer(i);
    }
    return {};
}

bool IpcContext::WriteOutBuffer(const void* data, std::size_t size, std::size_t idx) const {
    if (idx >= req.recv_buffers.size()) return false;
    const auto& d = req.recv_buffers[idx];
    if (d.address == 0 || d.size == 0) return false;
    std::size_t n = static_cast<std::size_t>(std::min<u64>(size, d.size));
    return memory.WriteBytes(d.address, data, n);
}

bool IpcContext::WriteOutPointer(const void* data, std::size_t size, std::size_t idx) const {
    if (idx >= req.recv_statics.size()) return false;
    const auto& d = req.recv_statics[idx];
    if (d.address == 0 || d.size == 0) return false;
    std::size_t n = static_cast<std::size_t>(std::min<u64>(size, d.size));
    return memory.WriteBytes(d.address, data, n);
}

bool IpcContext::WriteOutAutoBuffer(const void* data, std::size_t size, std::size_t idx) const {
    auto d = GetOutAutoDesc(idx);
    if (d.address == 0 || d.size == 0) return false;
    std::size_t n = static_cast<std::size_t>(std::min<u64>(size, d.size));
    return memory.WriteBytes(d.address, data, n);
}

u64 IpcContext::OutBufferSize(std::size_t idx) const {
    return idx < req.recv_buffers.size() ? req.recv_buffers[idx].size : 0;
}

u64 IpcContext::OutPointerSize(std::size_t idx) const {
    return idx < req.recv_statics.size() ? req.recv_statics[idx].size : 0;
}

IpcBufferDesc IpcContext::GetOutAutoDesc(std::size_t idx) const {
    if (idx < req.recv_buffers.size() && req.recv_buffers[idx].address != 0 && req.recv_buffers[idx].size != 0) {
        return req.recv_buffers[idx];
    }
    if (idx < req.recv_statics.size() && req.recv_statics[idx].address != 0 && req.recv_statics[idx].size != 0) {
        return req.recv_statics[idx];
    }
    return {};
}

u64 IpcContext::OutAutoBufferSize(std::size_t idx) const {
    return GetOutAutoDesc(idx).size;
}

std::string IpcContext::ReadInPath(std::size_t idx) const {
    auto bytes = ReadInAutoBuffer(idx);
    if (bytes.empty()) return {};
    std::size_t len = 0;
    while (len < bytes.size() && bytes[len] != 0) ++len;
    return std::string(reinterpret_cast<const char*>(bytes.data()), len);
}

namespace {

thread_local u32 g_tls_worker_core_id = 0;
thread_local bool g_tls_has_worker_core_id = false;
thread_local u64 g_tls_pending_read_progress = 0;

}  // namespace

void HorizonKernel::SetCurrentWorkerCoreId(u32 core_id) {
    g_tls_worker_core_id = core_id;
    g_tls_has_worker_core_id = true;
}

u32 HorizonKernel::CurrentWorkerCoreId() {
    return g_tls_worker_core_id;
}

bool HorizonKernel::HasCurrentWorkerCoreId() {
    return g_tls_has_worker_core_id;
}

u64 HorizonKernel::CurrentPendingReadProgress() const {
    return g_tls_pending_read_progress;
}

void HorizonKernel::SetCurrentPendingReadProgress(u64 bytes_done) {
    g_tls_pending_read_progress = bytes_done;
}

// ============================================================================
// HorizonKernel
// ============================================================================
HorizonKernel::HorizonKernel(GuestMemory& memory, u64 program_id)
    : memory_(memory), process_(std::make_shared<KProcess>(0x80, program_id)) {}

HorizonKernel::~HorizonKernel() = default;

void HorizonKernel::AppendLog(std::string_view msg) {
    std::lock_guard lock(mutex_);
    if (logs_.size() < 50000) {
        logs_.emplace_back(msg);
    }
    if (log_callback_) {
        log_callback_(msg);
    }
}

void HorizonKernel::RegisterNamedPort(const std::string& name, ServiceFactory factory) {
    std::lock_guard lock(mutex_);
    named_ports_[name] = std::make_shared<KClientPort>(name, std::move(factory));
}

void HorizonKernel::RegisterService(const std::string& name, ServiceFactory factory) {
    std::lock_guard lock(mutex_);
    services_[name] = std::move(factory);
}

void HorizonKernel::RegisterPrivilegedService(const std::string& name, ServiceFactory factory) {
    std::lock_guard lock(mutex_);
    privileged_services_[name] = std::move(factory);
}

std::shared_ptr<IService> HorizonKernel::CreateServiceByName(std::string_view name) const {
    std::lock_guard lock(mutex_);
    auto it = services_.find(std::string(name));
    if (it == services_.end() || !it->second) return nullptr;
    return it->second();
}

std::shared_ptr<IService> HorizonKernel::CreatePrivilegedServiceByName(std::string_view name) const {
    std::lock_guard lock(mutex_);
    auto it = privileged_services_.find(std::string(name));
    if (it == privileged_services_.end() || !it->second) return nullptr;
    return it->second();
}

bool HorizonKernel::HasService(std::string_view name) const {
    std::lock_guard lock(mutex_);
    return services_.find(std::string(name)) != services_.end();
}

std::shared_ptr<KSharedMemory> HorizonKernel::CreateSharedMemory(u64 size,
                                                                 MemoryPermission owner_perm,
                                                                 MemoryPermission remote_perm) {
    u64 aligned = (size + abi::kPageMask) & ~abi::kPageMask;
    if (aligned == 0) aligned = abi::kPageSize;
    std::vector<PAddr> pages;
    if (memory_.AllocatePhysicalPages(aligned >> abi::kPageShift, pages).IsFailure()) {
        return nullptr;
    }
    return std::make_shared<KSharedMemory>(memory_, std::move(pages), owner_perm, remote_perm);
}

Result HorizonKernel::CreateThread(VAddr entry, u64 arg, VAddr stack_top, i32 priority, i32 core_id,
                                   Handle& out_handle, std::shared_ptr<KThread>* out_thread) {
    std::lock_guard lock(mutex_);
    if (priority < 0 || priority > 63) return svc_result::kInvalidPriority;
    if (core_id == -2) {
        core_id = 0;  // IdealCoreUseProcessValue
    } else if (core_id < -1 || core_id > 3) {
        return svc_result::kInvalidCoreId;
    }

    u32 slot = abi::kMaxThreads;
    for (u32 i = 0; i < abi::kMaxThreads; ++i) {
        if (!thread_slots_[i]) {
            slot = i;
            break;
        }
    }
    if (slot >= abi::kMaxThreads) return svc_result::kOutOfResource;

    // Map per-thread 4 KiB TLS page in kTlsRegionBase
    VAddr tls_va = abi::kTlsRegionBase + static_cast<u64>(slot) * abi::kPageSize;
    Result r = memory_.MapPages(tls_va, abi::kPageSize, MemoryState::ThreadLocal, MemoryPermission::ReadWrite);
    if (r.IsFailure()) return r;

    u64 tid = next_thread_id_++;
    auto thread = std::make_shared<KThread>(slot, tid, entry, arg, stack_top, tls_va,
                                            priority, core_id, process_->CoreMask());
    r = process_->Handles().Add(thread, out_handle);
    if (r.IsFailure()) {
        memory_.UnmapPages(tls_va, abi::kPageSize);
        return r;
    }
    thread->SetSelfHandle(out_handle);
    thread_slots_[slot] = true;
    process_->AddThreadLocked(thread);

    // Initialize CpuContext in Memory 0
    if (auto* ctx = memory_.GetCpuContext(slot)) {
        std::memset(ctx, 0, sizeof(abi::CpuContext));
        ThreadFlag(ctx, abi::kOffExecuting).store(0);
        ThreadFlag(ctx, abi::kOffPaused).store(0);
        ctx->x[0] = arg;
        ctx->x[1] = out_handle;  // Main thread convention: X1 = main thread handle
        ctx->sp = stack_top;
        ctx->pc = entry;
        ctx->tpidrro_el0 = tls_va;
        ctx->thread_id = slot;
        ctx->dczid_el0 = 4;  // 64-byte DC ZVA block size
    }

    // Store thread handle at TLS + 0x110 (Horizon ThreadLocalRegion convention)
    memory_.Write<u32>(tls_va + 0x110, out_handle);

    if (out_thread) *out_thread = thread;
    return svc_result::kSuccess;
}

std::shared_ptr<KThread> HorizonKernel::FindThreadBySlot(u32 slot) const {
    auto threads = process_->ThreadsSnapshot();
    for (const auto& t : threads) {
        if (t && t->Slot() == slot) return t;
    }
    return nullptr;
}

std::shared_ptr<KThread> HorizonKernel::CurrentThread(const abi::CpuContext* ctx) const {
    if (!ctx) return nullptr;
    return FindThreadBySlot(ctx->thread_id);
}

std::shared_ptr<KAutoObject> HorizonKernel::ResolveHandle(const abi::CpuContext* ctx, Handle handle) const {
    if (handle == kCurrentProcessHandle) {
        return process_;
    }
    if (handle == kCurrentThreadHandle) {
        return CurrentThread(ctx);
    }
    return process_->Handles().GetRaw(handle);
}

void HorizonKernel::ClearCallerRegs(abi::CpuContext* ctx, u32 start_reg) {
    for (u32 i = start_reg; i < 8; ++i) {
        ctx->x[i] = 0;
    }
}

const char* SvcShortName(u32 id) {
    switch (id) {
        case 0x01: return "SetHeapSize";
        case 0x02: return "SetMemoryPermission";
        case 0x03: return "SetMemoryAttribute";
        case 0x04: return "MapMemory";
        case 0x05: return "UnmapMemory";
        case 0x06: return "QueryMemory";
        case 0x08: return "CreateThread";
        case 0x09: return "StartThread";
        case 0x0C: return "GetThreadPriority";
        case 0x0D: return "SetThreadPriority";
        case 0x0E: return "GetThreadCoreMask";
        case 0x0F: return "SetThreadCoreMask";
        case 0x11: return "SignalEvent";
        case 0x12: return "ClearEvent";
        case 0x13: return "MapSharedMemory";
        case 0x14: return "UnmapSharedMemory";
        case 0x15: return "CreateTransferMemory";
        case 0x16: return "CloseHandle";
        case 0x17: return "ResetSignal";
        case 0x18: return "WaitSynchronization";
        case 0x19: return "CancelSynchronization";
        case 0x1A: return "ArbitrateLock";
        case 0x1B: return "ArbitrateUnlock";
        case 0x1C: return "WaitProcessWideKeyAtomic";
        case 0x1D: return "SignalProcessWideKey";
        case 0x1F: return "ConnectToNamedPort";
        case 0x21: return "SendSyncRequest";
        case 0x22: return "SendSyncRequestWithUserBuffer";
        case 0x24: return "GetProcessId";
        case 0x25: return "GetThreadId";
        case 0x29: return "GetInfo";
        case 0x2C: return "MapPhysicalMemory";
        case 0x2D: return "UnmapPhysicalMemory";
        case 0x32: return "SetThreadActivity";
        case 0x33: return "GetThreadContext3";
        case 0x34: return "WaitForAddress";
        case 0x35: return "SignalToAddress";
        default:   return "Unknown";
    }
}

const char* KernelResultName(u32 raw) {
    const u32 mod = raw & 0x1FFu;
    const u32 desc = (raw >> 9) & 0x1FFFu;
    if (mod == result_module::kKernel) {
        switch (desc) {
            case 7:   return "Kernel::OutOfSessions";
            case 14:  return "Kernel::InvalidArgument";
            case 33:  return "Kernel::NotImplemented";
            case 101: return "Kernel::InvalidSize";
            case 102: return "Kernel::InvalidAddress";
            case 103: return "Kernel::OutOfResource";
            case 104: return "Kernel::OutOfMemory";
            case 105: return "Kernel::OutOfHandles";
            case 106: return "Kernel::InvalidCurrentMemory";
            case 108: return "Kernel::InvalidNewMemoryPermission";
            case 110: return "Kernel::InvalidMemoryRegion";
            case 112: return "Kernel::InvalidPriority";
            case 113: return "Kernel::InvalidCoreId";
            case 114: return "Kernel::InvalidHandle";
            case 115: return "Kernel::InvalidPointer";
            case 116: return "Kernel::InvalidCombination";
            case 117: return "Kernel::TimedOut";
            case 118: return "Kernel::Cancelled";
            case 119: return "Kernel::OutOfRange";
            case 120: return "Kernel::InvalidEnumValue";
            case 121: return "Kernel::NotFound";
            case 122: return "Kernel::Busy";
            case 123: return "Kernel::SessionClosed";
            case 125: return "Kernel::InvalidState";
            default:  return "Kernel::Error";
        }
    }
    if (mod == result_module::kFs) return "FS::Error";
    if (mod == result_module::kSm) {
        switch (desc) {
            case 6: return "SM::InvalidServiceName";
            case 7: return "SM::NotRegistered";
            case 8: return "SM::NotAllowed";
            default: return "SM::Error";
        }
    }
    if (mod == result_module::kHipc) return "HIPC::Error";
    if (mod == result_module::kAm) return "AM::Error";
    if (mod == result_module::kVi) return "VI::Error";
    if (mod == result_module::kAudio) return "Audio::Error";
    return nullptr;
}

void HorizonKernel::DispatchSvc(abi::CpuContext* ctx, u32 svc_id) {
    if (!ctx) return;

    const u64 pre_x0 = ctx->x[0];
    const u64 pre_x1 = ctx->x[1];
    const u64 pre_x2 = ctx->x[2];
    const u64 pre_x3 = ctx->x[3];
    const VAddr pre_pc = ctx->pc;
    last_sync_was_close_ = false;

    switch (svc_id) {
        case 0x01: SvcSetHeapSize(ctx); break;
        case 0x02: SvcSetMemoryPermission(ctx); break;
        case 0x03: SvcSetMemoryAttribute(ctx); break;
        case 0x04: SvcMapMemory(ctx); break;
        case 0x05: SvcUnmapMemory(ctx); break;
        case 0x06: SvcQueryMemory(ctx); break;
        case 0x07: SvcExitProcess(ctx); break;
        case 0x08: SvcCreateThread(ctx); break;
        case 0x09: SvcStartThread(ctx); break;
        case 0x0A: SvcExitThread(ctx); break;
        case 0x0B: SvcSleepThread(ctx); break;
        case 0x0C: SvcGetThreadPriority(ctx); break;
        case 0x0D: SvcSetThreadPriority(ctx); break;
        case 0x0E: SvcGetThreadCoreMask(ctx); break;
        case 0x0F: SvcSetThreadCoreMask(ctx); break;
        case 0x10: SvcGetCurrentProcessorNumber(ctx); break;
        case 0x11: SvcSignalEvent(ctx); break;
        case 0x12: SvcClearEvent(ctx); break;
        case 0x13: SvcMapSharedMemory(ctx); break;
        case 0x14: SvcUnmapSharedMemory(ctx); break;
        case 0x15: SvcCreateTransferMemory(ctx); break;
        case 0x16: SvcCloseHandle(ctx); break;
        case 0x17: SvcResetSignal(ctx); break;
        case 0x18: SvcWaitSynchronization(ctx); break;
        case 0x19: SvcCancelSynchronization(ctx); break;
        case 0x1A: SvcArbitrateLock(ctx); break;
        case 0x1B: SvcArbitrateUnlock(ctx); break;
        case 0x1C: SvcWaitProcessWideKeyAtomic(ctx); break;
        case 0x1D: SvcSignalProcessWideKey(ctx); break;
        case 0x1E: SvcGetSystemTick(ctx); break;
        case 0x1F: SvcConnectToNamedPort(ctx); break;
        case 0x21: SvcSendSyncRequest(ctx); break;
        case 0x22: SvcSendSyncRequestWithUserBuffer(ctx); break;
        case 0x24: SvcGetProcessId(ctx); break;
        case 0x25: SvcGetThreadId(ctx); break;
        case 0x26: SvcBreak(ctx); break;
        case 0x27: SvcOutputDebugString(ctx); break;
        case 0x29: SvcGetInfo(ctx); break;
        case 0x2A:  // FlushEntireDataCache
            ClearCallerRegs(ctx, 0);
            break;
        case 0x2B:  // FlushDataCache
            ctx->x[0] = svc_result::kSuccess.raw;
            ClearCallerRegs(ctx, 1);
            break;
        case 0x2C: SvcMapPhysicalMemory(ctx); break;
        case 0x2D: SvcUnmapPhysicalMemory(ctx); break;
        case 0x32: SvcSetThreadActivity(ctx); break;
        case 0x33: SvcGetThreadContext3(ctx); break;
        case 0x34: SvcWaitForAddress(ctx); break;
        case 0x35: SvcSignalToAddress(ctx); break;
        case 0x36:  // SynchronizePreemptionState
            ClearCallerRegs(ctx, 0);
            break;
        default:
            ctx->x[0] = svc_result::kNotImplemented.raw;
            ClearCallerRegs(ctx, 1);
            break;
    }

    // Track last non-timeout failing SVC so SvcBreak logs show the root cause immediately
    const bool returns_result =
        svc_id != 0x07 && svc_id != 0x0A && svc_id != 0x0B &&
        svc_id != 0x10 && svc_id != 0x1E && svc_id != 0x26 &&
        svc_id != 0x27 && svc_id != 0x2A && svc_id != 0x36;
    if (returns_result && ctx->halt_reason != static_cast<u32>(abi::HaltReason::Yield) &&
        !HasPendingBlobRead() && !last_sync_was_close_) {
        const u32 res = static_cast<u32>(ctx->x[0]);
        if (res != 0 && res != svc_result::kTimedOut.raw && res != svc_result::kCancelled.raw) {
            last_failed_svc_ = LastFailedSvc{true, svc_id, res, pre_x0, pre_x1, pre_pc};
            if (res == svc_result::kInvalidMemoryRegion.raw) {
                char buf[220];
                std::snprintf(buf, sizeof(buf),
                              "[svc 0x%02x] -> 0xdc01 (InvalidMemoryRegion) x0=0x%llx x1=0x%llx x2=0x%llx x3=0x%llx pc=0x%llx",
                              svc_id, static_cast<unsigned long long>(pre_x0),
                              static_cast<unsigned long long>(pre_x1),
                              static_cast<unsigned long long>(pre_x2),
                              static_cast<unsigned long long>(pre_x3),
                              static_cast<unsigned long long>(pre_pc));
                AppendLog(buf);
            }
        }
    }
}

void HorizonKernel::SvcSetHeapSize(abi::CpuContext* ctx) {
    u64 size = ctx->x[1];
    VAddr out_addr = 0;
    Result r = memory_.SetHeapSize(size, out_addr);
    ctx->x[0] = r.raw;
    ctx->x[1] = out_addr;
    ClearCallerRegs(ctx, 2);
}

void HorizonKernel::SvcSetMemoryPermission(abi::CpuContext* ctx) {
    VAddr addr = ctx->x[0];
    u64 size = ctx->x[1];
    auto perm = static_cast<MemoryPermission>(static_cast<u32>(ctx->x[2]));
    Result r = memory_.SetPermission(addr, size, perm);
    ctx->x[0] = r.raw;
    ClearCallerRegs(ctx, 1);
}

void HorizonKernel::SvcSetMemoryAttribute(abi::CpuContext* ctx) {
    VAddr addr = ctx->x[0];
    u64 size = ctx->x[1];
    u32 mask = static_cast<u32>(ctx->x[2]);
    u32 attr = static_cast<u32>(ctx->x[3]);
    Result r = memory_.SetAttribute(addr, size, mask, attr);
    ctx->x[0] = r.raw;
    ClearCallerRegs(ctx, 1);
}

void HorizonKernel::SvcMapMemory(abi::CpuContext* ctx) {
    VAddr dst = ctx->x[0];
    VAddr src = ctx->x[1];
    u64 size = ctx->x[2];
    Result r = memory_.MapMemory(dst, src, size);
    ctx->x[0] = r.raw;
    ClearCallerRegs(ctx, 1);
}

void HorizonKernel::SvcUnmapMemory(abi::CpuContext* ctx) {
    VAddr dst = ctx->x[0];
    VAddr src = ctx->x[1];
    u64 size = ctx->x[2];
    Result r = memory_.UnmapMemory(dst, src, size);
    ctx->x[0] = r.raw;
    ClearCallerRegs(ctx, 1);
}

void HorizonKernel::SvcQueryMemory(abi::CpuContext* ctx) {
    VAddr out_ptr = ctx->x[0];
    VAddr addr = ctx->x[2];
    MemoryInfo info{};
    u32 page_info = 0;
    Result r = memory_.QueryMemory(addr, info, page_info);
    if (r.IsSuccess()) {
        if (!memory_.Write(out_ptr, info)) {
            r = svc_result::kInvalidPointer;
        }
    }
    ctx->x[0] = r.raw;
    ctx->x[1] = page_info;
    ClearCallerRegs(ctx, 2);
}

void HorizonKernel::SvcExitProcess(abi::CpuContext* ctx) {
    process_->MarkExited();
    ctx->halt_reason = static_cast<u32>(abi::HaltReason::Exit);
    ClearCallerRegs(ctx, 0);
}

void HorizonKernel::SvcCreateThread(abi::CpuContext* ctx) {
    VAddr func = ctx->x[1];
    u64 arg = ctx->x[2];
    VAddr stack_bottom = ctx->x[3];
    i32 priority = static_cast<i32>(ctx->x[4]);
    i32 core_id = static_cast<i32>(ctx->x[5]);
    Handle out_h = kInvalidHandle;
    Result r = CreateThread(func, arg, stack_bottom, priority, core_id, out_h);
    ctx->x[0] = r.raw;
    ctx->x[1] = out_h;
    ClearCallerRegs(ctx, 2);
}

void HorizonKernel::SvcStartThread(abi::CpuContext* ctx) {
    Handle h = static_cast<Handle>(ctx->x[0]);
    auto t = std::dynamic_pointer_cast<KThread>(ResolveHandle(ctx, h));
    Result r = svc_result::kInvalidHandle;
    if (t) {
        if (t->State() == ThreadState::Initialized) {
            t->SetState(ThreadState::Running);
            r = svc_result::kSuccess;
        } else {
            r = svc_result::kInvalidState;
        }
    }
    ctx->x[0] = r.raw;
    ClearCallerRegs(ctx, 1);
}

void HorizonKernel::SvcExitThread(abi::CpuContext* ctx) {
    if (auto t = CurrentThread(ctx)) {
        t->SetState(ThreadState::Terminated);
    }
    ctx->halt_reason = static_cast<u32>(abi::HaltReason::Exit);
    ClearCallerRegs(ctx, 0);
}

void HorizonKernel::SvcSleepThread(abi::CpuContext* ctx) {
    const i64 ns = static_cast<i64>(ctx->x[0]);
    if (ns > 0) {
        if (auto cur = CurrentThread(ctx)) {
            std::lock_guard lock(mutex_);
            cur->SetSleeping(true);
            cur->SetWaitDeadlineTick(GetCntpct() + NsToTicks(ns));
            cur->SetHasWaitDeadline(true);
            cur->SetState(ThreadState::Waiting);
        }
    }
    // Positive ns puts thread in Waiting until deadline; ns <= 0 (0 / -1 / -2) cooperatively yields while Running.
    ctx->halt_reason = static_cast<u32>(abi::HaltReason::Yield);
    ClearCallerRegs(ctx, 0);
}

void HorizonKernel::SvcGetThreadPriority(abi::CpuContext* ctx) {
    Handle h = static_cast<Handle>(ctx->x[1]);
    auto t = std::dynamic_pointer_cast<KThread>(ResolveHandle(ctx, h));
    if (!t) {
        ctx->x[0] = svc_result::kInvalidHandle.raw;
        ClearCallerRegs(ctx, 1);
        return;
    }
    ctx->x[0] = svc_result::kSuccess.raw;
    ctx->x[1] = static_cast<u64>(static_cast<u32>(t->Priority()));
    ClearCallerRegs(ctx, 2);
}

void HorizonKernel::SvcSetThreadPriority(abi::CpuContext* ctx) {
    Handle h = static_cast<Handle>(ctx->x[0]);
    i32 prio = static_cast<i32>(ctx->x[1]);
    auto t = std::dynamic_pointer_cast<KThread>(ResolveHandle(ctx, h));
    if (!t) {
        ctx->x[0] = svc_result::kInvalidHandle.raw;
    } else if (prio < 0 || prio > 63) {
        ctx->x[0] = svc_result::kInvalidPriority.raw;
    } else {
        t->SetPriority(prio);
        ctx->x[0] = svc_result::kSuccess.raw;
    }
    ClearCallerRegs(ctx, 1);
}

void HorizonKernel::SvcGetThreadCoreMask(abi::CpuContext* ctx) {
    Handle h = static_cast<Handle>(ctx->x[2]);
    auto t = std::dynamic_pointer_cast<KThread>(ResolveHandle(ctx, h));
    if (!t) {
        ctx->x[0] = svc_result::kInvalidHandle.raw;
        ClearCallerRegs(ctx, 1);
        return;
    }
    ctx->x[0] = svc_result::kSuccess.raw;
    ctx->x[1] = static_cast<u64>(static_cast<u32>(t->IdealCore()));
    ctx->x[2] = t->AffinityMask();
    ClearCallerRegs(ctx, 3);
}

void HorizonKernel::SvcSetThreadCoreMask(abi::CpuContext* ctx) {
    Handle h = static_cast<Handle>(ctx->x[0]);
    i32 core_id = static_cast<i32>(ctx->x[1]);
    u64 mask = ctx->x[2];
    auto t = std::dynamic_pointer_cast<KThread>(ResolveHandle(ctx, h));
    if (!t) {
        ctx->x[0] = svc_result::kInvalidHandle.raw;
    } else {
        if (core_id == -2) core_id = 0;
        if (core_id != -3) t->SetIdealCore(core_id);
        if (mask != 0) t->SetAffinityMask(mask & process_->CoreMask());
        ctx->x[0] = svc_result::kSuccess.raw;
    }
    ClearCallerRegs(ctx, 1);
}

void HorizonKernel::SvcGetCurrentProcessorNumber(abi::CpuContext* ctx) {
    // The guest core, even when fewer host workers run it: titles index per-core pools with this.
    auto t = CurrentThread(ctx);
    ctx->x[0] = t ? static_cast<u64>(static_cast<u32>(t->HostCore())) : 0ULL;
    ClearCallerRegs(ctx, 1);
}

void HorizonKernel::SvcSignalEvent(abi::CpuContext* ctx) {
    Handle h = static_cast<Handle>(ctx->x[0]);
    auto obj = ResolveHandle(ctx, h);
    Result r = svc_result::kInvalidHandle;
    if (auto wev = std::dynamic_pointer_cast<KWritableEvent>(obj)) {
        wev->Signal();
        r = svc_result::kSuccess;
    } else if (auto rev = std::dynamic_pointer_cast<KReadableEvent>(obj)) {
        rev->Signal();
        r = svc_result::kSuccess;
    }
    // Horizon OS svcClearEvent behavior for system applets (01000000000010xx):
    // ignore invalid handle on svcSignalEvent instead of aborting applet startup.
    if (r.IsFailure() && (process_->ProgramId() & ~0xFFULL) == 0x0100000000001000ULL) {
        r = svc_result::kSuccess;
    }
    ctx->x[0] = r.raw;
    ClearCallerRegs(ctx, 1);
}

void HorizonKernel::SvcClearEvent(abi::CpuContext* ctx) {
    Handle h = static_cast<Handle>(ctx->x[0]);
    auto obj = ResolveHandle(ctx, h);
    Result r = svc_result::kInvalidHandle;
    if (auto wev = std::dynamic_pointer_cast<KWritableEvent>(obj)) {
        wev->Clear();
        r = svc_result::kSuccess;
    } else if (auto rev = std::dynamic_pointer_cast<KReadableEvent>(obj)) {
        rev->Clear();
        r = svc_result::kSuccess;
    }
    ctx->x[0] = r.raw;
    ClearCallerRegs(ctx, 1);
}

void HorizonKernel::SvcMapSharedMemory(abi::CpuContext* ctx) {
    Handle h = static_cast<Handle>(ctx->x[0]);
    VAddr addr = ctx->x[1];
    u64 size = ctx->x[2];
    auto perm = static_cast<MemoryPermission>(static_cast<u32>(ctx->x[3]));
    auto shm = process_->Handles().Get<KSharedMemory>(h);
    Result r = svc_result::kInvalidHandle;
    if (shm) {
        if (size != shm->Size()) {
            r = svc_result::kInvalidSize;
        } else {
            r = memory_.MapSharedMemory(addr, shm->PhysicalPages(), perm);
        }
    }
    ctx->x[0] = r.raw;
    ClearCallerRegs(ctx, 1);
}

void HorizonKernel::SvcUnmapSharedMemory(abi::CpuContext* ctx) {
    Handle h = static_cast<Handle>(ctx->x[0]);
    VAddr addr = ctx->x[1];
    u64 size = ctx->x[2];
    auto shm = process_->Handles().Get<KSharedMemory>(h);
    Result r = svc_result::kInvalidHandle;
    if (shm) {
        if (size != shm->Size()) {
            r = svc_result::kInvalidSize;
        } else {
            r = memory_.UnmapSharedMemory(addr, shm->PhysicalPages());
        }
    }
    ctx->x[0] = r.raw;
    ClearCallerRegs(ctx, 1);
}

void HorizonKernel::SvcCreateTransferMemory(abi::CpuContext* ctx) {
    VAddr addr = ctx->x[1];
    u64 size = ctx->x[2];
    auto perm = static_cast<MemoryPermission>(static_cast<u32>(ctx->x[3]));

    std::vector<PAddr> pages;
    Result r = memory_.LockTransferMemory(addr, size, perm, pages);
    Handle out_h = kInvalidHandle;
    if (r.IsSuccess()) {
        auto tmem = std::make_shared<KTransferMemory>(memory_, addr, size, perm, std::move(pages));
        r = process_->Handles().Add(std::move(tmem), out_h);
        if (r.IsFailure()) {
            memory_.UnlockTransferMemory(addr, size);
        }
    }
    ctx->x[0] = r.raw;
    ctx->x[1] = out_h;
    ClearCallerRegs(ctx, 2);
}

void HorizonKernel::SvcCloseHandle(abi::CpuContext* ctx) {
    Handle h = static_cast<Handle>(ctx->x[0]);
    Result r = process_->Handles().Close(h);
    ctx->x[0] = r.raw;
    ClearCallerRegs(ctx, 1);
}

void HorizonKernel::SvcResetSignal(abi::CpuContext* ctx) {
    Handle h = static_cast<Handle>(ctx->x[0]);
    auto obj = ResolveHandle(ctx, h);
    Result r = svc_result::kInvalidHandle;
    if (auto sync = std::dynamic_pointer_cast<KSynchronizationObject>(obj)) {
        if (!sync->IsSignaled()) {
            r = svc_result::kInvalidState;
        } else {
            sync->Clear();
            r = svc_result::kSuccess;
        }
    }
    ctx->x[0] = r.raw;
    ClearCallerRegs(ctx, 1);
}

void HorizonKernel::SvcWaitSynchronization(abi::CpuContext* ctx) {
    VAddr handles_ptr = ctx->x[1];
    i32 num_handles = static_cast<i32>(ctx->x[2]);
    i64 timeout_ns = static_cast<i64>(ctx->x[3]);

    if (num_handles < 0 || num_handles > 0x40) {
        ctx->x[0] = svc_result::kOutOfRange.raw;
        ctx->x[1] = 0;
        ClearCallerRegs(ctx, 2);
        return;
    }

    auto cur_thread = CurrentThread(ctx);
    if (cur_thread && cur_thread->SyncCancelled()) {
        cur_thread->SetSyncCancelled(false);
        ctx->x[0] = svc_result::kCancelled.raw;
        ctx->x[1] = 0;
        ClearCallerRegs(ctx, 2);
        return;
    }

    std::vector<std::shared_ptr<KSynchronizationObject>> objs;
    objs.reserve(static_cast<std::size_t>(num_handles));
    for (i32 i = 0; i < num_handles; ++i) {
        Handle h = kInvalidHandle;
        if (!memory_.Read<Handle>(handles_ptr + static_cast<u64>(i) * 4, h)) {
            ctx->x[0] = svc_result::kInvalidPointer.raw;
            ctx->x[1] = 0;
            ClearCallerRegs(ctx, 2);
            return;
        }
        auto obj = std::dynamic_pointer_cast<KSynchronizationObject>(ResolveHandle(ctx, h));
        if (!obj) {
            ctx->x[0] = svc_result::kInvalidHandle.raw;
            ctx->x[1] = 0;
            ClearCallerRegs(ctx, 2);
            return;
        }
        objs.push_back(std::move(obj));
    }

    // Check if any handle is already signaled
    for (i32 i = 0; i < num_handles; ++i) {
        if (objs[static_cast<std::size_t>(i)]->IsSignaled()) {
            ctx->x[0] = svc_result::kSuccess.raw;
            ctx->x[1] = static_cast<u64>(static_cast<u32>(i));
            ClearCallerRegs(ctx, 2);
            return;
        }
    }

    // None signaled: return TimedOut if timeout == 0, else block until signaled or deadline expires
    if (timeout_ns == 0) {
        ctx->x[0] = svc_result::kTimedOut.raw;
        ctx->x[1] = 0;
        ClearCallerRegs(ctx, 2);
        return;
    }

    if (cur_thread) {
        std::lock_guard lock(mutex_);
        cur_thread->WaitingSyncObjects() = std::move(objs);
        cur_thread->SetWaitingSync(true);
        if (timeout_ns > 0) {
            cur_thread->SetWaitDeadlineTick(GetCntpct() + NsToTicks(timeout_ns));
            cur_thread->SetHasWaitDeadline(true);
        } else {
            cur_thread->SetHasWaitDeadline(false);
        }
        cur_thread->SetState(ThreadState::Waiting);
    }
    ctx->x[0] = svc_result::kTimedOut.raw;
    ctx->x[1] = 0;
    ctx->halt_reason = static_cast<u32>(abi::HaltReason::Yield);
    ClearCallerRegs(ctx, 2);
}

void HorizonKernel::SvcCancelSynchronization(abi::CpuContext* ctx) {
    Handle h = static_cast<Handle>(ctx->x[0]);
    auto t = std::dynamic_pointer_cast<KThread>(ResolveHandle(ctx, h));
    Result r = svc_result::kInvalidHandle;
    if (t) {
        std::lock_guard lock(mutex_);
        if (t->State() == ThreadState::Waiting && t->IsWaitingSync()) {
            t->SetWaitingSync(false);
            t->SetSyncCancelled(false);
            t->WaitingSyncObjects().clear();
            t->SetHasWaitDeadline(false);
            if (auto* tctx = memory_.GetCpuContext(t->Slot())) {
                tctx->x[0] = svc_result::kCancelled.raw;
                tctx->x[1] = 0;
            }
            t->SetState(ThreadState::Running);
        } else {
            t->SetSyncCancelled(true);
        }
        r = svc_result::kSuccess;
    }
    ctx->x[0] = r.raw;
    ClearCallerRegs(ctx, 1);
}

void HorizonKernel::AcquireOrQueueMutexLocked(VAddr maddr, const std::shared_ptr<KThread>& t, u32 tag) {
    u32 cur = 0;
    if (!memory_.AtomicLoadU32(maddr, cur)) {
        t->SetWaitingMutexAddr(0);
        t->SetState(ThreadState::Running);
        return;
    }
    for (;;) {
        if (cur == 0u) {
            if (memory_.AtomicCasU32(maddr, cur, tag)) {
                t->SetWaitingMutexAddr(0);
                t->SetState(ThreadState::Running);
                return;
            }
        } else {
            const u32 with_wait = cur | kHandleWaitMask;
            if (cur == with_wait || memory_.AtomicCasU32(maddr, cur, with_wait)) {
                t->SetWaitingMutexAddr(maddr);
                t->SetState(ThreadState::Waiting);
                mutex_waiters_[maddr].push_back(t);
                return;
            }
        }
    }
}

void HorizonKernel::SvcArbitrateLock(abi::CpuContext* ctx) {
    Handle owner_handle = static_cast<Handle>(ctx->x[0]);
    VAddr addr = ctx->x[1];
    u32 tag = static_cast<u32>(ctx->x[2]);

    if ((addr & 3ULL) != 0) {
        ctx->x[0] = svc_result::kInvalidAddress.raw;
        ClearCallerRegs(ctx, 1);
        return;
    }

    std::lock_guard lock(mutex_);
    u32 cur_val = 0;
    if (!memory_.AtomicLoadU32(addr, cur_val)) {
        ctx->x[0] = svc_result::kInvalidPointer.raw;
        ClearCallerRegs(ctx, 1);
        return;
    }

    // Horizon ArbitrateLock: if current mutex word != (owner_handle | kHandleWaitMask),
    // ownership already changed, return Success immediately so guest retries CAS!
    if (cur_val != (owner_handle | kHandleWaitMask)) {
        ctx->x[0] = svc_result::kSuccess.raw;
        ClearCallerRegs(ctx, 1);
        return;
    }

    // If the owner is self, gone, or terminated, never deadlock on self
    auto self = CurrentThread(ctx);
    auto owner = process_->Handles().Get<KThread>(owner_handle);
    if (owner && self && owner.get() == self.get()) {
        ctx->x[0] = svc_result::kSuccess.raw;
        ClearCallerRegs(ctx, 1);
        return;
    }
    if (!owner || owner->State() == ThreadState::Terminated) {
        memory_.AtomicCasU32(addr, cur_val, tag);
        ctx->x[0] = svc_result::kSuccess.raw;
        ClearCallerRegs(ctx, 1);
        return;
    }

    if (self) {
        self->SetWaitingMutexAddr(addr);
        self->SetState(ThreadState::Waiting);
        mutex_waiters_[addr].push_back(self);
    }
    ctx->x[0] = svc_result::kSuccess.raw;
    ctx->halt_reason = static_cast<u32>(abi::HaltReason::Yield);
    ClearCallerRegs(ctx, 1);
}

void HorizonKernel::SvcArbitrateUnlock(abi::CpuContext* ctx) {
    VAddr addr = ctx->x[0];
    if ((addr & 3ULL) != 0) {
        ctx->x[0] = svc_result::kInvalidAddress.raw;
        ClearCallerRegs(ctx, 1);
        return;
    }

    std::lock_guard lock(mutex_);
    auto it = mutex_waiters_.find(addr);
    if (it != mutex_waiters_.end() && !it->second.empty()) {
        auto next = it->second.front();
        it->second.erase(it->second.begin());
        bool has_more = !it->second.empty();
        if (!has_more) mutex_waiters_.erase(it);

        u32 next_val = next->SelfHandle() | (has_more ? kHandleWaitMask : 0u);
        memory_.AtomicStoreU32(addr, next_val);
        next->SetWaitingMutexAddr(0);
        next->SetState(ThreadState::Running);
    } else {
        memory_.AtomicStoreU32(addr, 0u);
    }

    ctx->x[0] = svc_result::kSuccess.raw;
    ClearCallerRegs(ctx, 1);
}

void HorizonKernel::SvcWaitProcessWideKeyAtomic(abi::CpuContext* ctx) {
    VAddr mutex_addr = ctx->x[0];
    VAddr cv_key = ctx->x[1];
    i64 timeout_ns = static_cast<i64>(ctx->x[3]);

    if ((mutex_addr & 3ULL) != 0 || (cv_key & 3ULL) != 0) {
        ctx->x[0] = svc_result::kInvalidAddress.raw;
        ClearCallerRegs(ctx, 1);
        return;
    }

    std::lock_guard lock(mutex_);
    // Mark the condition variable as waited on before the mutex becomes free: a thread on another core
    // may take it without a kernel call and skips the signal while *cv_key is still 0.
    if (timeout_ns != 0) memory_.AtomicStoreU32(cv_key, 1u);

    // Step 1: Atomically release mutex_addr
    auto mit = mutex_waiters_.find(mutex_addr);
    if (mit != mutex_waiters_.end() && !mit->second.empty()) {
        auto next = mit->second.front();
        mit->second.erase(mit->second.begin());
        bool has_more = !mit->second.empty();
        if (!has_more) mutex_waiters_.erase(mit);
        memory_.AtomicStoreU32(mutex_addr, next->SelfHandle() | (has_more ? kHandleWaitMask : 0u));
        next->SetWaitingMutexAddr(0);
        next->SetState(ThreadState::Running);
    } else {
        memory_.AtomicStoreU32(mutex_addr, 0u);
    }

    // Step 2: a timed out wait returns without the mutex; userspace locks it again itself.
    if (timeout_ns == 0) {
        ctx->x[0] = svc_result::kTimedOut.raw;
        ClearCallerRegs(ctx, 1);
        return;
    }

    // Queue waiter on cv_key and yield.
    // Horizon KConditionVariable sets *cv_key = 1 while waiters exist so userspace
    // nn::os::InternalConditionVariable::Signal/Broadcast fastpath knows to invoke svcSignalProcessWideKey!
    if (auto self = CurrentThread(ctx)) {
        self->SetWaitingMutexAddr(mutex_addr);
        self->SetWaitingCondVarAddr(cv_key);
        if (timeout_ns > 0) {
            self->SetWaitDeadlineTick(GetCntpct() + NsToTicks(timeout_ns));
            self->SetHasWaitDeadline(true);
        } else {
            self->SetHasWaitDeadline(false);
        }
        self->SetState(ThreadState::Waiting);
        cv_waiters_[cv_key].push_back(self);
    }
    ctx->x[0] = svc_result::kSuccess.raw;
    ctx->halt_reason = static_cast<u32>(abi::HaltReason::Yield);
    ClearCallerRegs(ctx, 1);
}

u32 HorizonKernel::PollWaitingThreads(bool expire_earliest_timeout_if_stalled) {
    std::lock_guard lock(mutex_);
    const u64 now = GetCntpct();
    auto threads = process_->ThreadsSnapshot();

    auto wake_cv_timeout = [&](const std::shared_ptr<KThread>& t) {
        const VAddr cv_key = t->WaitingCondVarAddr();
        if (auto it = cv_waiters_.find(cv_key); it != cv_waiters_.end()) {
            auto& q = it->second;
            q.erase(std::remove(q.begin(), q.end(), t), q.end());
            const bool empty = q.empty();
            if (empty) cv_waiters_.erase(it);
            memory_.AtomicStoreU32(cv_key, empty ? 0u : 1u);
        }
        t->SetWaitingCondVarAddr(0);
        t->SetHasWaitDeadline(false);
        if (auto* tctx = memory_.GetCpuContext(t->Slot())) {
            tctx->x[0] = svc_result::kTimedOut.raw;
        }
        // Only a signal hands over the mutex. After a timeout userspace locks it itself and aborts if
        // it already owns it.
        t->SetWaitingMutexAddr(0);
        t->SetState(ThreadState::Running);
    };

    auto pass = [&](u64 effective_now) {
        u32 running = 0;
        for (const auto& t : threads) {
            if (!t) continue;
            if (t->State() == ThreadState::Running) {
                ++running;
                continue;
            }
            if (t->State() != ThreadState::Waiting) continue;

            if (!parked_ipc_.empty()) {
                auto pit = parked_ipc_.find(t->Slot());
                if (pit != parked_ipc_.end()) {
                    if (pit->second.thread_id == t->ThreadId()) {
                        if (RetryParkedIpcLocked(t, effective_now)) ++running;
                        continue;
                    }
                    parked_ipc_.erase(pit);
                }
            }

            // Check timed svcSleepThread sleepers
            if (t->IsSleeping() && t->HasWaitDeadline()) {
                if (effective_now >= t->WaitDeadlineTick()) {
                    t->SetSleeping(false);
                    t->SetHasWaitDeadline(false);
                    t->SetState(ThreadState::Running);
                    ++running;
                }
                continue;
            }

            // Check WaitSynchronization waiters (including num_handles == 0 waiting on svcCancelSynchronization/timeout)
            auto& objs = t->WaitingSyncObjects();
            if (t->IsWaitingSync() || !objs.empty()) {
                if (t->SyncCancelled()) {
                    t->SetWaitingSync(false);
                    t->SetSyncCancelled(false);
                    objs.clear();
                    t->SetHasWaitDeadline(false);
                    if (auto* tctx = memory_.GetCpuContext(t->Slot())) {
                        tctx->x[0] = svc_result::kCancelled.raw;
                        tctx->x[1] = 0;
                    }
                    t->SetState(ThreadState::Running);
                    ++running;
                    continue;
                }
                bool woken = false;
                for (std::size_t i = 0; i < objs.size(); ++i) {
                    if (objs[i] && objs[i]->IsSignaled()) {
                        t->SetWaitingSync(false);
                        objs.clear();
                        t->SetHasWaitDeadline(false);
                        if (auto* tctx = memory_.GetCpuContext(t->Slot())) {
                            tctx->x[0] = svc_result::kSuccess.raw;
                            tctx->x[1] = static_cast<u64>(i);
                        }
                        t->SetState(ThreadState::Running);
                        ++running;
                        woken = true;
                        break;
                    }
                }
                if (!woken && t->HasWaitDeadline() && effective_now >= t->WaitDeadlineTick()) {
                    t->SetWaitingSync(false);
                    objs.clear();
                    t->SetHasWaitDeadline(false);
                    if (auto* tctx = memory_.GetCpuContext(t->Slot())) {
                        tctx->x[0] = svc_result::kTimedOut.raw;
                        tctx->x[1] = 0;
                    }
                    t->SetState(ThreadState::Running);
                    ++running;
                }
                continue;
            }

            // Check CondVar finite timeout waiters
            if (t->WaitingCondVarAddr() != 0 && t->HasWaitDeadline() &&
                effective_now >= t->WaitDeadlineTick()) {
                wake_cv_timeout(t);
                if (t->State() == ThreadState::Running) ++running;
                continue;
            }

            // Check AddressArbiter (svcWaitForAddress) finite timeout waiters
            if (t->WaitingAddress() != 0 && t->HasWaitDeadline() &&
                effective_now >= t->WaitDeadlineTick()) {
                const VAddr addr = t->WaitingAddress();
                if (auto it = addr_waiters_.find(addr); it != addr_waiters_.end()) {
                    auto& q = it->second;
                    q.erase(std::remove(q.begin(), q.end(), t), q.end());
                    if (q.empty()) addr_waiters_.erase(it);
                }
                t->SetWaitingAddress(0);
                t->SetHasWaitDeadline(false);
                if (auto* tctx = memory_.GetCpuContext(t->Slot())) {
                    tctx->x[0] = svc_result::kTimedOut.raw;
                }
                t->SetState(ThreadState::Running);
                ++running;
            }
        }
        return running;
    };

    u32 running = pass(now);
    if (running == 0 && expire_earliest_timeout_if_stalled) {
        u64 earliest = ~0ULL;
        for (const auto& t : threads) {
            if (t && t->State() == ThreadState::Waiting && t->HasWaitDeadline()) {
                earliest = std::min(earliest, t->WaitDeadlineTick());
            }
        }
        if (earliest != ~0ULL) {
            running = pass(std::max(now, earliest));
        }
    }

    u64 next_deadline = kNoDeadline;
    for (const auto& t : threads) {
        if (t && t->State() == ThreadState::Waiting && t->HasWaitDeadline()) {
            next_deadline = std::min(next_deadline, t->WaitDeadlineTick());
        }
    }
    for (const auto& [slot, parked] : parked_ipc_) {
        if (parked.has_deadline) next_deadline = std::min(next_deadline, parked.deadline_tick);
    }
    next_deadline_tick_.store(next_deadline, std::memory_order_relaxed);
    return running;
}

std::string HorizonKernel::DescribeThreads() const {
    std::lock_guard lock(mutex_);
    std::string out;
    char buf[192];
    const auto append = [&](const char* format, auto... args) {
        std::snprintf(buf, sizeof(buf), format, args...);
        out += buf;
    };
    const auto hex = [](u64 value) { return static_cast<unsigned long long>(value); };
    const u64 now = GetCntpct();

    for (const auto& t : process_->ThreadsSnapshot()) {
        if (t->State() == ThreadState::Terminated) continue;
        append("#%u state=%u prio=%d core=%d entry=0x%llx", t->Slot(), static_cast<u32>(t->State()),
               t->Priority(), t->HostCore(), hex(t->Entry()));
        if (IsThreadPaused(t->Slot())) out += " paused";
        if (t->IsSleeping()) out += " sleep";
        if (t->WaitingMutexAddr() != 0) append(" mutex=0x%llx", hex(t->WaitingMutexAddr()));
        if (t->WaitingCondVarAddr() != 0) append(" condvar=0x%llx", hex(t->WaitingCondVarAddr()));
        if (t->WaitingAddress() != 0) append(" address=0x%llx", hex(t->WaitingAddress()));
        if (t->IsWaitingSync()) {
            for (const auto& object : t->WaitingSyncObjects()) {
                if (!object) continue;
                append(" sync=%u:%llx%s", static_cast<u32>(object->Type()),
                       hex(reinterpret_cast<uintptr_t>(object.get())), object->IsSignaled() ? "!" : "");
            }
        }
        if (t->HasWaitDeadline()) {
            const double ms = (static_cast<double>(t->WaitDeadlineTick()) - static_cast<double>(now)) / 19200.0;
            append(" timeout=%.1fms", ms);
        }
        if (const auto it = parked_ipc_.find(t->Slot()); it != parked_ipc_.end()) {
            const auto session = process_->Handles().Get<KClientSession>(it->second.session_handle);
            const char* name = session && session->RootService() ? session->RootService()->Name() : nullptr;
            append(" ipc=%s", name ? name : "?");
        }
        if (blob_coord_ && blob_coord_->HasPendingReadForThread(t->Slot())) {
            const auto read = blob_coord_->PendingForThread(t->Slot());
            append(" read=%u:0x%llx", read.blob_id, hex(read.offset));
        }
        if (pending_svc_by_slot_.contains(t->Slot())) out += " retry";
        if (const auto* ctx = memory_.GetCpuContext(t->Slot())) {
            append(" lr=0x%llx bt=", hex(ctx->x[30]));
            VAddr fp = ctx->x[29];
            for (int depth = 0; depth < 8 && fp != 0 && (fp & 7) == 0; ++depth) {
                u64 frame[2] = {0, 0};
                if (!memory_.ReadBytes(fp, frame, sizeof(frame)) || frame[1] == 0) break;
                append("%s0x%llx", depth != 0 ? "," : "", hex(frame[1]));
                if (frame[0] <= fp) break;
                fp = frame[0];
            }
        }
        out += '\n';
    }
    return out;
}

double HorizonKernel::MsUntilNextDeadline() const {
    constexpr double kTicksPerMs = 19200.0;  // 19.2 MHz
    const u64 deadline = next_deadline_tick_.load(std::memory_order_relaxed);
    if (deadline == kNoDeadline) return -1.0;
    const u64 now = GetCntpct();
    return deadline <= now ? 0.0 : static_cast<double>(deadline - now) / kTicksPerMs;
}

void HorizonKernel::SvcSignalProcessWideKey(abi::CpuContext* ctx) {
    VAddr cv_key = ctx->x[0];
    i32 count = static_cast<i32>(ctx->x[1]);

    std::lock_guard lock(mutex_);
    auto it = cv_waiters_.find(cv_key);
    if (it != cv_waiters_.end()) {
        auto& q = it->second;
        while (!q.empty() && (count < 0 || count > 0)) {
            // Highest priority waiter first; equal priorities keep their arrival order.
            auto best = std::min_element(q.begin(), q.end(), [](const auto& a, const auto& b) {
                return a->Priority() < b->Priority();
            });
            auto t = *best;
            q.erase(best);
            VAddr maddr = t->WaitingMutexAddr();
            t->SetWaitingCondVarAddr(0);
            t->SetHasWaitDeadline(false);

            // Atomically hand mutex to woken thread or enqueue on mutex_waiters_
            AcquireOrQueueMutexLocked(maddr, t, t->SelfHandle());
            if (count > 0) --count;
        }
        const bool empty = q.empty();
        if (empty) cv_waiters_.erase(it);
        memory_.AtomicStoreU32(cv_key, empty ? 0u : 1u);
    } else {
        memory_.AtomicStoreU32(cv_key, 0u);
    }
    ClearCallerRegs(ctx, 0);
}

void HorizonKernel::SvcGetSystemTick(abi::CpuContext* ctx) {
    ctx->x[0] = GetCntpct();
    ClearCallerRegs(ctx, 1);
}

void HorizonKernel::SvcConnectToNamedPort(abi::CpuContext* ctx) {
    VAddr name_ptr = ctx->x[1];
    std::string name;
    if (!memory_.ReadCString(name_ptr, name, 12)) {
        ctx->x[0] = svc_result::kInvalidPointer.raw;
        ctx->x[1] = 0;
        ClearCallerRegs(ctx, 2);
        return;
    }

    std::shared_ptr<KClientPort> port;
    {
        std::lock_guard lock(mutex_);
        auto it = named_ports_.find(name);
        if (it != named_ports_.end()) port = it->second;
    }
    if (!port) {
        ctx->x[0] = svc_result::kNotFound.raw;
        ctx->x[1] = 0;
        ClearCallerRegs(ctx, 2);
        return;
    }

    auto session = port->Connect();
    Handle out_h = kInvalidHandle;
    Result r = session ? process_->Handles().Add(std::move(session), out_h) : svc_result::kOutOfSessions;
    ctx->x[0] = r.raw;
    ctx->x[1] = out_h;
    ClearCallerRegs(ctx, 2);
}

Result HorizonKernel::HandleControlCommand(KClientSession& session, const ParsedIpcRequest& req, BuiltIpcResponse& resp) {
    switch (req.command_id) {
        case 0: {  // ConvertCurrentObjectToDomain
            u32 root_id = session.ConvertToDomain();
            resp.Push<u32>(root_id);
            return svc_result::kSuccess;
        }
        case 1: {  // CopyFromCurrentDomain
            if (!session.IsDomain()) return sf_result::kTargetIsNotDomain;
            u32 obj_id = req.ReadArgOr<u32>(0);
            auto obj = session.GetDomainObject(obj_id);
            if (!obj) return sf_result::kDomainObjectNotFound;
            auto cloned_session = std::make_shared<KClientSession>(std::move(obj));
            Handle out_h = kInvalidHandle;
            Result r = process_->Handles().Add(std::move(cloned_session), out_h);
            if (r.IsFailure()) return r;
            resp.move_handles.push_back(out_h);
            return svc_result::kSuccess;
        }
        case 2:    // CloneCurrentObject
        case 4: {  // CloneCurrentObjectEx
            auto cloned = session.Clone();
            Handle out_h = kInvalidHandle;
            Result r = process_->Handles().Add(std::move(cloned), out_h);
            if (r.IsFailure()) return r;
            resp.move_handles.push_back(out_h);
            return svc_result::kSuccess;
        }
        case 3: {  // QueryPointerBufferSize
            const auto service = session.RootService();
            resp.Push<u16>(service ? service->PointerBufferSize() : 0x500);
            resp.Push<u16>(0);
            return svc_result::kSuccess;
        }
        default:
            return sf_result::kUnknownCommandId;
    }
}

bool HorizonKernel::HasPendingBlobRead() const {
    return blob_coord_ && blob_coord_->HasPendingReadForCurrentThread();
}

Result HorizonKernel::HandleSyncRequest(Handle session_handle, VAddr msg_buf_va, u64 msg_buf_size,
                                        const abi::CpuContext* caller_ctx, IpcDeferral* deferral) {
    fs::BlobReadCoordinator::ScopedRequestThread blob_scope(
        caller_ctx ? caller_ctx->thread_id : fs::BlobReadCoordinator::kGlobalThreadOwner);
    if (blob_coord_) {
        blob_coord_->ClearPending();
    }
    if (msg_buf_size < 0x20 || msg_buf_size > 0x10000) {
        return svc_result::kInvalidSize;
    }

    auto session = process_->Handles().Get<KClientSession>(session_handle);
    if (!session || session->IsClosed()) {
        return svc_result::kInvalidHandle;
    }

    std::vector<u8> buf(static_cast<std::size_t>(msg_buf_size));
    if (!memory_.ReadBytes(msg_buf_va, buf.data(), msg_buf_size)) {
        return svc_result::kInvalidPointer;
    }

    ParsedIpcRequest req{};
    Result parse_res = ParsedIpcRequest::Parse(buf.data(), buf.size(), session->IsDomain(), process_->Pid(), req);
    if (parse_res.IsFailure()) {
        if (trace_ipc_) {
            u32 w0 = 0, w1 = 0, w2 = 0, w3 = 0;
            std::memcpy(&w0, buf.data() + 0, 4);
            std::memcpy(&w1, buf.data() + 4, 4);
            std::memcpy(&w2, buf.data() + 8, 4);
            std::memcpy(&w3, buf.data() + 12, 4);
            char b[192];
            std::snprintf(b, sizeof(b), "[ipc] PARSE FAIL h=0x%x root=%s dom=%d res=0x%x hdr=%08x %08x %08x %08x",
                          session_handle, session->RootService() ? session->RootService()->Name() : "?",
                          session->IsDomain() ? 1 : 0, parse_res.raw, w0, w1, w2, w3);
            AppendLog(b);
        }
        BuiltIpcResponse err_resp{};
        err_resp.result = parse_res;
        err_resp.Serialize(buf.data(), buf.size(), session->IsDomain(), req.is_tipc, req.is_control);
        memory_.WriteBytes(msg_buf_va, buf.data(), msg_buf_size);
        return svc_result::kSuccess;
    }

    if (req.is_close) {
        if (trace_ipc_) {
            char b[96];
            std::snprintf(b, sizeof(b), "[ipc] CLOSE h=0x%x root=%s",
                          session_handle, session->RootService() ? session->RootService()->Name() : "?");
            AppendLog(b);
        }
        session->Close();
        last_sync_was_close_ = true;
        return svc_result::kSessionClosed;
    }

    BuiltIpcResponse resp{};
    if (req.is_control) {
        // Note: ConvertCurrentObjectToDomain changes session->IsDomain() to true,
        // but its own reply is ALWAYS non-domain (is_control = true).
        resp.result = HandleControlCommand(*session, req, resp);
        if (trace_ipc_) {
            char b[128];
            std::snprintf(b, sizeof(b), "[ipc] CTRL h=0x%x root=%s cmd=%u -> 0x%x",
                          session_handle, session->RootService() ? session->RootService()->Name() : "?",
                          req.command_id, resp.result.raw);
            AppendLog(b);
        }
        resp.Serialize(buf.data(), buf.size(), false, false, true);
        memory_.WriteBytes(msg_buf_va, buf.data(), msg_buf_size);
        return svc_result::kSuccess;
    }

    if (req.is_domain && req.domain_type == CmifDomainRequestType::Close) {
        session->RemoveDomainObject(req.domain_object_id);
        resp.result = svc_result::kSuccess;
        resp.Serialize(buf.data(), buf.size(), true, false, false);
        memory_.WriteBytes(msg_buf_va, buf.data(), msg_buf_size);
        return svc_result::kSuccess;
    }

    std::shared_ptr<IService> target = req.is_domain
        ? session->GetDomainObject(req.domain_object_id)
        : session->RootService();

    if (!target) {
        resp.result = sf_result::kDomainObjectNotFound;
        if (trace_ipc_) {
            char b[128];
            std::snprintf(b, sizeof(b), "[ipc] h=0x%x oid=%u cmd=%u -> DomainObjectNotFound",
                          session_handle, req.domain_object_id, req.command_id);
            AppendLog(b);
        }
    } else {
        IpcContext ipc_ctx{*this, memory_, *session, req, resp, caller_ctx, deferral};
        resp.result = target->HandleCommand(ipc_ctx);
        if (deferral && deferral->requested) {
            // Leave the request in the guest buffer; it is re-run when the parked thread wakes.
            return svc_result::kSuccess;
        }
        if (HasPendingBlobRead()) {
            // Abort without writing IPC response so guest TLS/user buffer remains
            // intact for RetryPendingSvc after the host feeds the missing chunk.
            return svc_result::kSuccess;
        }
        // Programs probe for privileged services and expect to be refused.
        if (resp.result.IsFailure() && resp.result != am_result::kNoMessages &&
            resp.result != sm_result::kNotAllowed) {
            LastFailedIpc entry{true, target->Name(), req.command_id, resp.result.raw, {}};
            if (target->Name() && std::strcmp(target->Name(), "sm:") == 0 &&
                req.command_id == 1 && req.raw_data.size() >= 8) {
                char svc_buf[9]{};
                std::memcpy(svc_buf, req.raw_data.data(), 8);
                std::snprintf(entry.detail, sizeof(entry.detail), "%s", svc_buf);
            }
            last_failed_ipc_ = entry;
        }
        if (trace_ipc_) {
            u64 arg0 = req.raw_data.size() >= 8 ? req.ReadArgOr<u64>(0, 0)
                                                : static_cast<u64>(req.ReadArgOr<u32>(0, 0));
            char b[192];
            std::snprintf(b, sizeof(b), "[ipc] h=0x%x %s%s cmd=%u arg0=0x%llx -> 0x%x (h=%zu/%zu obj=%zu)",
                          session_handle, target->Name(),
                          req.is_domain ? "[dom]" : "",
                          req.command_id, static_cast<unsigned long long>(arg0), resp.result.raw,
                          resp.copy_handles.size(), resp.move_handles.size(),
                          resp.out_object_ids.size());
            AppendLog(b);
        }
    }

    resp.Serialize(buf.data(), buf.size(), session->IsDomain(), req.is_tipc, false);
    memory_.WriteBytes(msg_buf_va, buf.data(), msg_buf_size);
    return svc_result::kSuccess;
}

void HorizonKernel::SvcSendSyncRequest(abi::CpuContext* ctx) {
    fs::BlobReadCoordinator::ScopedRequestThread blob_scope(ctx->thread_id);
    Handle session_handle = static_cast<Handle>(ctx->x[0]);
    VAddr tls_va = ctx->tpidrro_el0;
    SetCurrentPendingReadProgress(0);
    IpcDeferral deferral{};
    const bool can_park = CurrentThread(ctx) != nullptr;
    Result r = HandleSyncRequest(session_handle, tls_va, 0x100, ctx, can_park ? &deferral : nullptr);
    if (HasPendingBlobRead()) {
        std::lock_guard lock(mutex_);
        pending_svc_by_slot_[ctx->thread_id] = PendingBlobSvc{
            session_handle, tls_va, 0x100, false, CurrentPendingReadProgress()};
        return;
    }
    if (deferral.requested && ParkIpcRequest(ctx, session_handle, tls_va, 0x100, deferral)) {
        return;
    }
    ctx->x[0] = r.raw;
    ClearCallerRegs(ctx, 1);
}

void HorizonKernel::SvcSendSyncRequestWithUserBuffer(abi::CpuContext* ctx) {
    fs::BlobReadCoordinator::ScopedRequestThread blob_scope(ctx->thread_id);
    VAddr buf_addr = ctx->x[0];
    u64 buf_size = ctx->x[1];
    Handle session_handle = static_cast<Handle>(ctx->x[2]);
    SetCurrentPendingReadProgress(0);
    IpcDeferral deferral{};
    const bool can_park = CurrentThread(ctx) != nullptr;
    Result r = HandleSyncRequest(session_handle, buf_addr, buf_size, ctx, can_park ? &deferral : nullptr);
    if (HasPendingBlobRead()) {
        std::lock_guard lock(mutex_);
        pending_svc_by_slot_[ctx->thread_id] = PendingBlobSvc{
            session_handle, buf_addr, buf_size, true, CurrentPendingReadProgress()};
        return;
    }
    if (deferral.requested && ParkIpcRequest(ctx, session_handle, buf_addr, buf_size, deferral)) {
        return;
    }
    ctx->x[0] = r.raw;
    ClearCallerRegs(ctx, 1);
}

bool HorizonKernel::ParkIpcRequest(abi::CpuContext* ctx, Handle session_handle, VAddr msg_buf_va,
                                   u64 msg_buf_size, const IpcDeferral& deferral) {
    auto cur = CurrentThread(ctx);
    if (!cur || !deferral.wait_object) return false;
    std::lock_guard lock(mutex_);
    ParkedIpcRequest parked{};
    parked.thread_id = cur->ThreadId();
    parked.session_handle = session_handle;
    parked.msg_buf_va = msg_buf_va;
    parked.msg_buf_size = msg_buf_size;
    parked.wait_object = deferral.wait_object;
    if (deferral.timeout_ns >= 0) {
        parked.has_deadline = true;
        parked.deadline_tick = GetCntpct() + NsToTicks(deferral.timeout_ns);
    }
    parked_ipc_[cur->Slot()] = std::move(parked);
    cur->SetState(ThreadState::Waiting);
    ctx->halt_reason = static_cast<u32>(abi::HaltReason::Yield);
    return true;
}

bool HorizonKernel::RetryParkedIpcLocked(const std::shared_ptr<KThread>& t, u64 now) {
    auto it = parked_ipc_.find(t->Slot());
    if (it == parked_ipc_.end()) return false;
    const ParkedIpcRequest parked = it->second;
    const bool signaled = parked.wait_object && parked.wait_object->IsSignaled();
    const bool expired = parked.has_deadline && now >= parked.deadline_tick;
    if (!signaled && !expired) return false;

    abi::CpuContext* tctx = memory_.GetCpuContext(t->Slot());
    if (!tctx) {
        parked_ipc_.erase(t->Slot());
        t->SetState(ThreadState::Running);
        return true;
    }
    IpcDeferral deferral{};
    deferral.is_retry = true;
    deferral.timed_out = expired && !signaled;
    Result r = HandleSyncRequest(parked.session_handle, parked.msg_buf_va, parked.msg_buf_size, tctx, &deferral);
    if (deferral.requested && deferral.wait_object) {
        // Still not ready (e.g. the signal belonged to another socket): keep the original deadline.
        auto& again = parked_ipc_[t->Slot()];
        again.wait_object = deferral.wait_object;
        if (!parked.has_deadline && deferral.timeout_ns >= 0) {
            again.has_deadline = true;
            again.deadline_tick = now + NsToTicks(deferral.timeout_ns);
        }
        return false;
    }
    parked_ipc_.erase(t->Slot());
    tctx->x[0] = r.raw;
    ClearCallerRegs(tctx, 1);
    t->SetState(ThreadState::Running);
    return true;
}

bool HorizonKernel::RetryPendingSvc(abi::CpuContext* ctx) {
    if (!ctx) return false;
    fs::BlobReadCoordinator::ScopedRequestThread blob_scope(ctx->thread_id);
    if (blob_coord_) {
        blob_coord_->ClearPendingForThread(ctx->thread_id);
    }
    PendingBlobSvc pending{};
    {
        std::lock_guard lock(mutex_);
        auto it = pending_svc_by_slot_.find(ctx->thread_id);
        if (it == pending_svc_by_slot_.end()) {
            return false;
        }
        pending = it->second;
    }
    SetCurrentPendingReadProgress(pending.read_progress);
    Result r = HandleSyncRequest(pending.session_handle, pending.msg_buf_va, pending.msg_buf_size, ctx);
    if (HasPendingBlobRead()) {
        std::lock_guard lock(mutex_);
        pending_svc_by_slot_[ctx->thread_id].read_progress = CurrentPendingReadProgress();
        return true;
    }
    {
        std::lock_guard lock(mutex_);
        pending_svc_by_slot_.erase(ctx->thread_id);
    }
    SetCurrentPendingReadProgress(0);
    ctx->x[0] = r.raw;
    ClearCallerRegs(ctx, 1);
    return true;
}

void HorizonKernel::SvcGetProcessId(abi::CpuContext* ctx) {
    Handle h = static_cast<Handle>(ctx->x[1]);
    auto obj = ResolveHandle(ctx, h);
    if (auto proc = std::dynamic_pointer_cast<KProcess>(obj)) {
        ctx->x[0] = svc_result::kSuccess.raw;
        ctx->x[1] = proc->Pid();
    } else if (std::dynamic_pointer_cast<KThread>(obj)) {
        ctx->x[0] = svc_result::kSuccess.raw;
        ctx->x[1] = process_->Pid();
    } else {
        ctx->x[0] = svc_result::kInvalidHandle.raw;
        ctx->x[1] = 0;
    }
    ClearCallerRegs(ctx, 2);
}

void HorizonKernel::SvcGetThreadId(abi::CpuContext* ctx) {
    Handle h = static_cast<Handle>(ctx->x[1]);
    auto t = std::dynamic_pointer_cast<KThread>(ResolveHandle(ctx, h));
    if (!t) {
        ctx->x[0] = svc_result::kInvalidHandle.raw;
        ctx->x[1] = 0;
    } else {
        ctx->x[0] = svc_result::kSuccess.raw;
        ctx->x[1] = t->ThreadId();
    }
    ClearCallerRegs(ctx, 2);
}

void HorizonKernel::SvcBreak(abi::CpuContext* ctx) {
    u32 reason = static_cast<u32>(ctx->x[0]);
    constexpr u32 kNotificationOnly = 0x80000000u;
    if ((reason & kNotificationOnly) == 0) {
        u32 result_code = 0;
        if (ctx->x[1] != 0 && ctx->x[2] >= 4) {
            memory_.ReadBytes(ctx->x[1], &result_code, sizeof(result_code));
        }
        const char* res_name = result_code != 0 ? KernelResultName(result_code) : nullptr;
        char buf[640];
        int n = std::snprintf(buf, sizeof(buf),
                              "[svcBreak] reason=0x%x pc=0x%llx lr=0x%llx result=0x%x%s%s%s",
                              reason,
                              static_cast<unsigned long long>(ctx->pc),
                              static_cast<unsigned long long>(ctx->x[30]),
                              result_code,
                              res_name ? " (" : "",
                              res_name ? res_name : "",
                              res_name ? ")" : "");
        if (ctx->x[29] != 0 && (ctx->x[29] & 7ULL) == 0 && n > 0 &&
            static_cast<std::size_t>(n) + 24 < sizeof(buf)) {
            VAddr fp = ctx->x[29];
            bool wrote_bt = false;
            for (int depth = 0; depth < 6 && fp != 0 && (fp & 7ULL) == 0; ++depth) {
                u64 frame[2] = {0, 0};
                if (!memory_.ReadBytes(fp, frame, sizeof(frame))) break;
                const u64 next_fp = frame[0];
                const u64 ret_lr = frame[1];
                if (ret_lr == 0) break;
                int m = std::snprintf(buf + n, sizeof(buf) - static_cast<std::size_t>(n),
                                      "%s0x%llx",
                                      wrote_bt ? "," : " | bt=",
                                      static_cast<unsigned long long>(ret_lr));
                if (m <= 0) break;
                wrote_bt = true;
                n += std::min<int>(m, static_cast<int>(sizeof(buf) - static_cast<std::size_t>(n) - 1));
                if (next_fp <= fp || next_fp - fp > 0x100000ULL) break;
                fp = next_fp;
            }
        }
        if (last_terminate_result_ != 0 && n > 0 && static_cast<std::size_t>(n) + 16 < sizeof(buf)) {
            const u32 term_mod = last_terminate_result_ & 0x1FFu;
            const u32 term_desc = (last_terminate_result_ >> 9) & 0x1FFFu;
            int m = std::snprintf(buf + n, sizeof(buf) - static_cast<std::size_t>(n),
                                  " | terminate=0x%x (mod=%u desc=%u)",
                                  last_terminate_result_, term_mod, term_desc);
            if (m > 0) {
                n += std::min<int>(m, static_cast<int>(sizeof(buf) - static_cast<std::size_t>(n) - 1));
            }
        }
        if (last_failed_ipc_.valid && n > 0 && static_cast<std::size_t>(n) + 16 < sizeof(buf)) {
            const char* ipc_name = KernelResultName(last_failed_ipc_.result);
            const bool has_detail = last_failed_ipc_.detail[0] != '\0';
            int m = std::snprintf(buf + n, sizeof(buf) - static_cast<std::size_t>(n),
                                  " | last_ipc: %s cmd=%u%s%s%s -> 0x%x%s%s%s",
                                  last_failed_ipc_.service ? last_failed_ipc_.service : "?",
                                  last_failed_ipc_.command_id,
                                  has_detail ? " (" : "",
                                  has_detail ? last_failed_ipc_.detail : "",
                                  has_detail ? ")" : "",
                                  last_failed_ipc_.result,
                                  ipc_name ? " (" : "",
                                  ipc_name ? ipc_name : "",
                                  ipc_name ? ")" : "");
            if (m > 0) {
                n += std::min<int>(m, static_cast<int>(sizeof(buf) - static_cast<std::size_t>(n) - 1));
            }
        }
        if (last_failed_svc_.valid && n > 0 && static_cast<std::size_t>(n) + 16 < sizeof(buf)) {
            const char* last_name = KernelResultName(last_failed_svc_.result);
            std::snprintf(buf + n, sizeof(buf) - static_cast<std::size_t>(n),
                          " | last_err: svc 0x%02x %s -> 0x%x%s%s%s (x0=0x%llx x1=0x%llx)",
                          last_failed_svc_.svc_id,
                          SvcShortName(last_failed_svc_.svc_id),
                          last_failed_svc_.result,
                          last_name ? " (" : "",
                          last_name ? last_name : "",
                          last_name ? ")" : "",
                          static_cast<unsigned long long>(last_failed_svc_.arg0),
                          static_cast<unsigned long long>(last_failed_svc_.arg1));
        }
        AppendLog(buf);
        ctx->halt_reason = static_cast<u32>(abi::HaltReason::Break);
    }
    ClearCallerRegs(ctx, 0);
}

void HorizonKernel::SvcOutputDebugString(abi::CpuContext* ctx) {
    VAddr ptr = ctx->x[0];
    u64 len = ctx->x[1];
    if (len > 0 && len <= 0x10000) {
        std::string s(static_cast<std::size_t>(len), '\0');
        if (memory_.ReadBytes(ptr, s.data(), len)) {
            AppendLog(s);
        }
    }
    ctx->x[0] = svc_result::kSuccess.raw;
    ClearCallerRegs(ctx, 1);
}

void HorizonKernel::SvcGetInfo(abi::CpuContext* ctx) {
    u32 info_type = static_cast<u32>(ctx->x[1]);
    Handle handle = static_cast<Handle>(ctx->x[2]);
    u64 sub_type = ctx->x[3];
    (void)handle;

    u64 out = 0;
    Result r = svc_result::kSuccess;

    switch (info_type) {
        case 0:  // CoreMask
            out = process_->CoreMask();
            break;
        case 1:  // PriorityMask
            out = process_->PriorityMask();
            break;
        case 2:  // AliasRegionAddress
            out = abi::kAliasRegionBase;
            break;
        case 3:  // AliasRegionSize
            out = abi::kAliasRegionSize;
            break;
        case 4:  // HeapRegionAddress
            out = abi::kHeapRegionBase;
            break;
        case 5:  // HeapRegionSize
            out = abi::kHeapRegionSize;
            break;
        case 6:  // TotalMemorySize
            out = memory_.ProcessMemoryLimit();
            break;
        case 7:  // UsedMemorySize
            out = memory_.UsedProcessMemoryBytes();
            break;
        case 8:  // DebuggerAttached
            out = 0;
            break;
        case 9:  // ResourceLimit
            out = 0;
            break;
        case 10:  // IdleTickCount
            out = 0;
            break;
        case 11:  // RandomEntropy (sub_type 0..3)
            if (sub_type < 4) {
                out = random_entropy_[static_cast<std::size_t>(sub_type)];
            } else {
                r = svc_result::kInvalidCombination;
            }
            break;
        case 12:  // AslrRegionAddress
            out = abi::kCodeRegionBase;
            break;
        case 13:  // AslrRegionSize
            out = abi::kCodeRegionSize;
            break;
        case 14:  // StackRegionAddress
            out = abi::kStackRegionBase;
            break;
        case 15:  // StackRegionSize
            out = abi::kStackRegionSize;
            break;
        case 16:  // SystemResourceSizeTotal
            out = system_resource_size_;
            break;
        case 17:  // SystemResourceSizeUsed
            out = 0;
            break;
        case 18:  // ProgramId
            out = process_->ProgramId();
            break;
        case 20: {  // UserExceptionContextAddress
            std::lock_guard lock(mutex_);
            if (user_exception_ctx_va_ == 0) {
                const VAddr va = abi::kTlsRegionBase + static_cast<u64>(abi::kMaxThreads) * abi::kPageSize;
                if (memory_.MapPages(va, abi::kPageSize, MemoryState::ThreadLocal, MemoryPermission::ReadWrite).IsSuccess()) {
                    user_exception_ctx_va_ = va;
                }
            }
            out = user_exception_ctx_va_;
            break;
        }
        case 21:  // TotalNonSystemMemorySize
            out = memory_.ProcessMemoryLimit();
            break;
        case 22:  // UsedNonSystemMemorySize
            out = memory_.UsedProcessMemoryBytes();
            break;
        case 23: {  // IsApplication
            const u64 pid = process_->ProgramId();
            const bool is_sys_applet = (pid >= 0x0100000000001000ULL && pid <= 0x0100000000001FFFULL);
            out = is_sys_applet ? 0 : 1;
            break;
        }
        case 24:  // FreeThreadCount
            out = abi::kMaxThreads - process_->Threads().size();
            break;
        case 25:  // ThreadTickCount
            out = GetCntpct();
            break;
        case 26:  // IsSvcPermitted
            out = 1;
            break;
        case 27:  // IoRegionHint
            out = 0;
            break;
        case 28:  // AliasRegionExtraSize
            out = 0;
            break;
        case 29:  // RemoteRegionAddress
        case 30:  // RemoteRegionSize
        case 31:  // RemoteMemorySize
        case 32:  // RemoteMemoryUsageMax
        case 33:  // AllocateAlignment
        case 34:  // TransferMemoryHint
            out = 0;
            break;
        case 36:  // AddressSpaceSize
            out = abi::kVaSize;
            break;
        case 37:  // ShadowStackRegionAddress (FW 20.0+)
        case 38:  // ShadowStackRegionSize (FW 20.0+)
            out = 0;
            break;
        default:
            r = svc_result::kInvalidEnumValue;
            break;
    }

    ctx->x[0] = r.raw;
    ctx->x[1] = out;
    ClearCallerRegs(ctx, 2);
}

namespace {

// Guest layout written by svcGetThreadContext3
struct GuestThreadContext {
    u64 r[29];
    u64 fp;
    u64 lr;
    u64 sp;
    u64 pc;
    u32 pstate;
    u32 padding;
    u8 v[32][16];
    u32 fpcr;
    u32 fpsr;
    u64 tpidr;
};
static_assert(sizeof(GuestThreadContext) == 0x320);

}  // namespace

bool HorizonKernel::IsThreadPaused(u32 slot) const {
    auto* tctx = memory_.GetCpuContext(slot);
    return tctx && ThreadFlag(tctx, abi::kOffPaused).load() != 0;
}

void HorizonKernel::SvcSetThreadActivity(abi::CpuContext* ctx) {
    const auto t = std::dynamic_pointer_cast<KThread>(ResolveHandle(ctx, static_cast<Handle>(ctx->x[0])));
    const u32 activity = static_cast<u32>(ctx->x[1]);
    auto* tctx = t ? memory_.GetCpuContext(t->Slot()) : nullptr;

    Result r = svc_result::kSuccess;
    if (!tctx) {
        r = svc_result::kInvalidHandle;
    } else if (activity > 1) {
        r = svc_result::kInvalidEnumValue;
    } else if (tctx == ctx) {
        r = svc_result::kBusy;
    } else if (t->State() == ThreadState::Terminated ||
               ThreadFlag(tctx, abi::kOffPaused).exchange(activity) == activity) {
        r = svc_result::kInvalidState;
    } else if (activity == 1) {
        pausing_ctx_ = tctx;
    }
    ctx->x[0] = r.raw;
    ClearCallerRegs(ctx, 1);
}

void HorizonKernel::WaitUntilStopped(abi::CpuContext* ctx) {
    while (ThreadFlag(ctx, abi::kOffExecuting).load() != 0) {
        std::this_thread::sleep_for(std::chrono::microseconds(20));
    }
}

void HorizonKernel::SvcGetThreadContext3(abi::CpuContext* ctx) {
    const VAddr out = ctx->x[0];
    const auto t = std::dynamic_pointer_cast<KThread>(ResolveHandle(ctx, static_cast<Handle>(ctx->x[1])));
    auto* tctx = t ? memory_.GetCpuContext(t->Slot()) : nullptr;

    Result r = svc_result::kSuccess;
    if (!tctx) {
        r = svc_result::kInvalidHandle;
    } else if (tctx == ctx) {
        r = svc_result::kBusy;
    } else if (!IsThreadPaused(t->Slot())) {
        r = svc_result::kInvalidState;
    } else {
        GuestThreadContext gc{};
        std::memcpy(gc.r, tctx->x, sizeof(gc.r));
        gc.fp = tctx->x[29];
        gc.lr = tctx->x[30];
        gc.sp = tctx->sp;
        gc.pc = tctx->pc;
        gc.pstate = tctx->nzcv;
        std::memcpy(gc.v, tctx->v, sizeof(gc.v));
        gc.fpcr = tctx->fpcr;
        gc.fpsr = tctx->fpsr;
        gc.tpidr = tctx->tpidr_el0;
        if (!memory_.WriteBytes(out, &gc, sizeof(gc))) r = svc_result::kInvalidPointer;
    }
    ctx->x[0] = r.raw;
    ClearCallerRegs(ctx, 1);
}

void HorizonKernel::SvcMapPhysicalMemory(abi::CpuContext* ctx) {
    VAddr addr = ctx->x[0];
    u64 size = ctx->x[1];
    Result r = memory_.MapPhysicalMemory(addr, size);
    ctx->x[0] = r.raw;
    ClearCallerRegs(ctx, 1);
}

void HorizonKernel::SvcUnmapPhysicalMemory(abi::CpuContext* ctx) {
    VAddr addr = ctx->x[0];
    u64 size = ctx->x[1];
    Result r = memory_.UnmapPages(addr, size);
    ctx->x[0] = r.raw;
    ClearCallerRegs(ctx, 1);
}

void HorizonKernel::SvcWaitForAddress(abi::CpuContext* ctx) {
    const VAddr addr = ctx->x[0];
    const u32 arb_type = static_cast<u32>(ctx->x[1]);
    const i32 val = static_cast<i32>(ctx->x[2]);
    const i64 timeout_ns = static_cast<i64>(ctx->x[3]);

    if ((addr & 3ULL) != 0) {
        ctx->x[0] = svc_result::kInvalidAddress.raw;
        ClearCallerRegs(ctx, 1);
        return;
    }
    if (arb_type > 2u) {
        ctx->x[0] = svc_result::kInvalidEnumValue.raw;
        ClearCallerRegs(ctx, 1);
        return;
    }

    auto self = CurrentThread(ctx);
    std::lock_guard lock(mutex_);

    u32 raw_cur = 0;
    if (!memory_.AtomicLoadU32(addr, raw_cur)) {
        ctx->x[0] = svc_result::kInvalidPointer.raw;
        ClearCallerRegs(ctx, 1);
        return;
    }

    if (arb_type == 1u) {  // DecrementAndWaitIfLessThan (atomic CAS loop)
        for (;;) {
            const i32 cur = static_cast<i32>(raw_cur);
            if (!(cur < val)) {
                ctx->x[0] = svc_result::kInvalidState.raw;
                ClearCallerRegs(ctx, 1);
                return;
            }
            if (timeout_ns == 0) {
                ctx->x[0] = svc_result::kTimedOut.raw;
                ClearCallerRegs(ctx, 1);
                return;
            }
            const u32 dec_raw = static_cast<u32>(cur - 1);
            if (memory_.AtomicCasU32(addr, raw_cur, dec_raw)) {
                break;
            }
        }
    } else {
        const i32 cur = static_cast<i32>(raw_cur);
        const bool should_wait = (arb_type == 0u) ? (cur < val) : (cur == val);
        if (!should_wait) {
            ctx->x[0] = svc_result::kInvalidState.raw;
            ClearCallerRegs(ctx, 1);
            return;
        }
        if (timeout_ns == 0) {
            ctx->x[0] = svc_result::kTimedOut.raw;
            ClearCallerRegs(ctx, 1);
            return;
        }
    }

    if (self) {
        self->SetWaitingAddress(addr);
        if (timeout_ns > 0) {
            self->SetWaitDeadlineTick(GetCntpct() + NsToTicks(static_cast<u64>(timeout_ns)));
            self->SetHasWaitDeadline(true);
        } else {
            self->SetHasWaitDeadline(false);
        }
        self->SetState(ThreadState::Waiting);
        auto& q = addr_waiters_[addr];
        if (std::find(q.begin(), q.end(), self) == q.end()) {
            q.push_back(self);
        }
    }
    ctx->x[0] = svc_result::kSuccess.raw;
    ctx->halt_reason = static_cast<u32>(abi::HaltReason::Yield);
    ClearCallerRegs(ctx, 1);
}

void HorizonKernel::SvcSignalToAddress(abi::CpuContext* ctx) {
    const VAddr addr = ctx->x[0];
    const u32 sig_type = static_cast<u32>(ctx->x[1]);
    const i32 val = static_cast<i32>(ctx->x[2]);
    const i32 count = static_cast<i32>(ctx->x[3]);

    if ((addr & 3ULL) != 0) {
        ctx->x[0] = svc_result::kInvalidAddress.raw;
        ClearCallerRegs(ctx, 1);
        return;
    }
    if (sig_type > 2u) {
        ctx->x[0] = svc_result::kInvalidEnumValue.raw;
        ClearCallerRegs(ctx, 1);
        return;
    }

    std::lock_guard lock(mutex_);

    auto wake_waiters = [&](i32 wake_count) {
        auto it = addr_waiters_.find(addr);
        if (it == addr_waiters_.end()) return;
        auto& q = it->second;
        i32 woken = 0;
        while (!q.empty() && (wake_count <= 0 || woken < wake_count)) {
            auto t = q.front();
            q.erase(q.begin());
            if (!t) continue;
            t->SetWaitingAddress(0);
            t->SetHasWaitDeadline(false);
            if (auto* tctx = memory_.GetCpuContext(t->Slot())) {
                tctx->x[0] = svc_result::kSuccess.raw;
            }
            t->SetState(ThreadState::Running);
            ++woken;
        }
        if (q.empty()) {
            addr_waiters_.erase(it);
        }
    };

    if (sig_type == 0u) {  // Signal
        wake_waiters(count);
        ctx->x[0] = svc_result::kSuccess.raw;
        ClearCallerRegs(ctx, 1);
        return;
    }

    u32 raw_cur = 0;
    if (!memory_.AtomicLoadU32(addr, raw_cur)) {
        ctx->x[0] = svc_result::kInvalidPointer.raw;
        ClearCallerRegs(ctx, 1);
        return;
    }
    const u32 expected_raw = static_cast<u32>(val);
    if (raw_cur != expected_raw) {
        ctx->x[0] = svc_result::kInvalidState.raw;
        ClearCallerRegs(ctx, 1);
        return;
    }

    if (sig_type == 1u) {  // SignalAndIncrementIfEqual
        u32 exp = expected_raw;
        if (!memory_.AtomicCasU32(addr, exp, static_cast<u32>(val + 1))) {
            ctx->x[0] = svc_result::kInvalidState.raw;
            ClearCallerRegs(ctx, 1);
            return;
        }
        wake_waiters(count);
    } else {  // SignalAndModifyByWaitingCountIfEqual (2)
        auto it = addr_waiters_.find(addr);
        const std::size_t num_waiters = (it != addr_waiters_.end()) ? it->second.size() : 0u;
        i32 new_val = val;
        if (num_waiters == 0u) {
            new_val = val + 1;
        } else if (count <= 0) {
            new_val = val - 2;
        } else if (num_waiters <= static_cast<std::size_t>(count)) {
            new_val = val - 1;
        } else {
            new_val = val;
        }
        u32 exp = expected_raw;
        if (!memory_.AtomicCasU32(addr, exp, static_cast<u32>(new_val))) {
            ctx->x[0] = svc_result::kInvalidState.raw;
            ClearCallerRegs(ctx, 1);
            return;
        }
        wake_waiters(count);
    }
    ctx->x[0] = svc_result::kSuccess.raw;
    ClearCallerRegs(ctx, 1);
}

}  // namespace wasmnx::runtime
