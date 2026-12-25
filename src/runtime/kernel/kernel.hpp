#pragma once

#include <atomic>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#include "common/abi.hpp"
#include "common/types.hpp"
#include "runtime/ipc/service.hpp"
#include "runtime/kernel/k_object.hpp"
#include "runtime/kernel/results.hpp"
#include "runtime/memory.hpp"

namespace wasmnx::runtime {

namespace fs {
class BlobReadCoordinator;
}  // namespace fs

// Horizon OS HLE Kernel + SVC Dispatcher
class HorizonKernel {
public:
    using ServiceFactory = std::function<std::shared_ptr<IService>()>;
    using LogCallback = std::function<void(std::string_view)>;

    explicit HorizonKernel(GuestMemory& memory, u64 program_id = 0x0100000000000000ULL);
    ~HorizonKernel();

    GuestMemory& Memory() { return memory_; }
    const GuestMemory& Memory() const { return memory_; }

    KProcess& Process() { return *process_; }
    const KProcess& Process() const { return *process_; }
    std::shared_ptr<KProcess> ProcessPtr() const { return process_; }

    // Create the initial main thread (slot 0) or additional guest threads
    Result CreateThread(VAddr entry, u64 arg, VAddr stack_top, i32 priority, i32 core_id,
                        Handle& out_handle, std::shared_ptr<KThread>* out_thread = nullptr);
    std::shared_ptr<KThread> FindThreadBySlot(u32 slot) const;
    std::shared_ptr<KThread> CurrentThread(const abi::CpuContext* ctx) const;

    // Shared memory allocation helper (used by HID, Time, Audio, etc.)
    std::shared_ptr<KSharedMemory> CreateSharedMemory(u64 size,
                                                      MemoryPermission owner_perm = MemoryPermission::ReadWrite,
                                                      MemoryPermission remote_perm = MemoryPermission::Read);

    // Named port & SM service registration
    void RegisterNamedPort(const std::string& name, ServiceFactory factory);
    void RegisterService(const std::string& name, ServiceFactory factory);
    void RegisterPrivilegedService(const std::string& name, ServiceFactory factory);
    std::shared_ptr<IService> CreateServiceByName(std::string_view name) const;
    std::shared_ptr<IService> CreatePrivilegedServiceByName(std::string_view name) const;
    bool HasService(std::string_view name) const;
    void SetLastTerminateResult(u32 res) { last_terminate_result_ = res; }

    // Host logging hook (captures svcOutputDebugString and lm::Log packets)
    void SetLogCallback(LogCallback cb) {
        std::lock_guard lock(mutex_);
        log_callback_ = std::move(cb);
    }
    void SetTraceIpc(bool enabled) { trace_ipc_.store(enabled, std::memory_order_relaxed); }
    bool TraceIpcEnabled() const { return trace_ipc_.load(std::memory_order_relaxed); }
    void AppendLog(std::string_view msg);
    const std::vector<std::string>& Logs() const { return logs_; }
    u32 LogCountSafe() const {
        std::lock_guard lock(mutex_);
        return static_cast<u32>(logs_.size());
    }
    std::string CopyLogSafe(u32 idx) const {
        std::lock_guard lock(mutex_);
        return idx < logs_.size() ? logs_[idx] : std::string{};
    }

    // Per-worker CPU core ID (0..2 on Switch application cores, stored in thread_local)
    static void SetCurrentWorkerCoreId(u32 core_id);
    static u32 CurrentWorkerCoreId();
    static bool HasCurrentWorkerCoreId();

    // Main AArch64 SVC entry point (HostImport::Svc)
    void DispatchSvc(abi::CpuContext* ctx, u32 svc_id);

    // Cooperative multi-thread scheduler poll: wakes threads whose sync handles
    // signaled or whose finite wait deadlines expired. Returns count of Running threads.
    u32 PollWaitingThreads(bool expire_earliest_timeout_if_stalled = false);

    // One line per live thread with what it is doing and waiting for, to diagnose a stuck game.
    std::string DescribeThreads() const;

    // Milliseconds until the earliest deadline the last poll found, or a negative number for none.
    double MsUntilNextDeadline() const;

    // Direct IPC request dispatcher (used by svcSendSyncRequest / svcSendSyncRequestWithUserBuffer)
    Result HandleSyncRequest(Handle session_handle, VAddr msg_buf_va, u64 msg_buf_size,
                             const abi::CpuContext* caller_ctx = nullptr,
                             IpcDeferral* deferral = nullptr);

    // On-demand streaming blob read coordinator (owned by WasmNxEmulator)
    void SetBlobCoordinator(fs::BlobReadCoordinator* coord) { blob_coord_ = coord; }
    fs::BlobReadCoordinator* BlobCoordinator() const { return blob_coord_; }
    bool HasPendingBlobRead() const;

    // Resumable chunked read progress for the currently executing HandleSyncRequest
    u64 CurrentPendingReadProgress() const;
    void SetCurrentPendingReadProgress(u64 bytes_done);

    // Re-execute a suspended svcSendSyncRequest / svcSendSyncRequestWithUserBuffer after host feeds a blob chunk
    bool RetryPendingSvc(abi::CpuContext* ctx);

    // Pseudo-handle aware object lookup
    std::shared_ptr<KAutoObject> ResolveHandle(const abi::CpuContext* ctx, Handle handle) const;

    // SystemResourceSize from main.npdm META[+0x14] (exposed via SvcGetInfo(16))
    // True while svcSetThreadActivity keeps the thread in this slot from running
    bool IsThreadPaused(u32 slot) const;
    // Context of the thread the last svcSetThreadActivity paused, once; null if it paused none
    abi::CpuContext* TakePausingThread() { return std::exchange(pausing_ctx_, nullptr); }
    static void WaitUntilStopped(abi::CpuContext* ctx);

    void SetSystemResourceSize(u64 size) { system_resource_size_ = size; }
    u64 SystemResourceSize() const { return system_resource_size_; }

private:
    Result HandleControlCommand(KClientSession& session, const ParsedIpcRequest& req, BuiltIpcResponse& resp);

    // Individual SVC handlers
    void SvcSetHeapSize(abi::CpuContext* ctx);
    void SvcSetMemoryPermission(abi::CpuContext* ctx);
    void SvcSetMemoryAttribute(abi::CpuContext* ctx);
    void SvcMapMemory(abi::CpuContext* ctx);
    void SvcUnmapMemory(abi::CpuContext* ctx);
    void SvcQueryMemory(abi::CpuContext* ctx);
    void SvcExitProcess(abi::CpuContext* ctx);
    void SvcCreateThread(abi::CpuContext* ctx);
    void SvcStartThread(abi::CpuContext* ctx);
    void SvcExitThread(abi::CpuContext* ctx);
    void SvcSleepThread(abi::CpuContext* ctx);
    void SvcGetThreadPriority(abi::CpuContext* ctx);
    void SvcSetThreadPriority(abi::CpuContext* ctx);
    void SvcGetThreadCoreMask(abi::CpuContext* ctx);
    void SvcSetThreadCoreMask(abi::CpuContext* ctx);
    void SvcGetCurrentProcessorNumber(abi::CpuContext* ctx);
    void SvcSignalEvent(abi::CpuContext* ctx);
    void SvcClearEvent(abi::CpuContext* ctx);
    void SvcMapSharedMemory(abi::CpuContext* ctx);
    void SvcUnmapSharedMemory(abi::CpuContext* ctx);
    void SvcCreateTransferMemory(abi::CpuContext* ctx);
    void SvcCloseHandle(abi::CpuContext* ctx);
    void SvcResetSignal(abi::CpuContext* ctx);
    void SvcWaitSynchronization(abi::CpuContext* ctx);
    void SvcCancelSynchronization(abi::CpuContext* ctx);
    void SvcArbitrateLock(abi::CpuContext* ctx);
    void SvcArbitrateUnlock(abi::CpuContext* ctx);
    void SvcWaitProcessWideKeyAtomic(abi::CpuContext* ctx);
    void SvcSignalProcessWideKey(abi::CpuContext* ctx);
    void SvcGetSystemTick(abi::CpuContext* ctx);
    void SvcConnectToNamedPort(abi::CpuContext* ctx);
    void SvcSendSyncRequest(abi::CpuContext* ctx);
    void SvcSendSyncRequestWithUserBuffer(abi::CpuContext* ctx);
    void SvcGetProcessId(abi::CpuContext* ctx);
    void SvcGetThreadId(abi::CpuContext* ctx);
    void SvcBreak(abi::CpuContext* ctx);
    void SvcOutputDebugString(abi::CpuContext* ctx);
    void SvcGetInfo(abi::CpuContext* ctx);
    void SvcMapPhysicalMemory(abi::CpuContext* ctx);
    void SvcSetThreadActivity(abi::CpuContext* ctx);
    void SvcGetThreadContext3(abi::CpuContext* ctx);
    void SvcUnmapPhysicalMemory(abi::CpuContext* ctx);
    void SvcWaitForAddress(abi::CpuContext* ctx);
    void SvcSignalToAddress(abi::CpuContext* ctx);

    static void ClearCallerRegs(abi::CpuContext* ctx, u32 start_reg);
    void AcquireOrQueueMutexLocked(VAddr maddr, const std::shared_ptr<KThread>& t, u32 tag);

    GuestMemory& memory_;
    std::shared_ptr<KProcess> process_;

    std::array<bool, abi::kMaxThreads> thread_slots_{};
    u64 next_thread_id_ = 1;
    VAddr user_exception_ctx_va_ = 0;

    std::unordered_map<std::string, std::shared_ptr<KClientPort>> named_ports_;
    std::unordered_map<std::string, ServiceFactory> services_;
    std::unordered_map<std::string, ServiceFactory> privileged_services_;
    u32 last_terminate_result_ = 0;

    // Mutex, CondVar & AddressArbiter wait queues (keyed by guest VA)
    std::unordered_map<VAddr, std::vector<std::shared_ptr<KThread>>> mutex_waiters_;
    std::unordered_map<VAddr, std::vector<std::shared_ptr<KThread>>> cv_waiters_;
    std::unordered_map<VAddr, std::vector<std::shared_ptr<KThread>>> addr_waiters_;
    u64 system_resource_size_ = 0;

    // Deterministic-yet-varied entropy for InfoType::RandomEntropy
    std::array<u64, 4> random_entropy_{
        0x4B7F9A31C2D8E605ULL,
        0x91E4B0726F3C8A19ULL,
        0xD3528F0A14E79B6CULL,
        0x68A1C54E20B9F37DULL
    };

    std::vector<std::string> logs_;
    LogCallback log_callback_;
    std::atomic<bool> trace_ipc_{false};

    struct LastFailedSvc {
        bool valid = false;
        u32 svc_id = 0;
        u32 result = 0;
        u64 arg0 = 0;
        u64 arg1 = 0;
        VAddr pc = 0;
    };
    LastFailedSvc last_failed_svc_{};

    struct LastFailedIpc {
        bool valid = false;
        const char* service = nullptr;
        u32 command_id = 0;
        u32 result = 0;
        char detail[24]{};
    };
    LastFailedIpc last_failed_ipc_{};
    bool last_sync_was_close_ = false;
    abi::CpuContext* pausing_ctx_ = nullptr;

    struct PendingBlobSvc {
        Handle session_handle = kInvalidHandle;
        VAddr msg_buf_va = 0;
        u64 msg_buf_size = 0;
        bool is_user_buf = false;
        u64 read_progress = 0;
    };
    fs::BlobReadCoordinator* blob_coord_ = nullptr;
    std::unordered_map<u32, PendingBlobSvc> pending_svc_by_slot_;

    // Guest threads parked by a service via IpcContext::Defer, keyed by thread slot.
    struct ParkedIpcRequest {
        u64 thread_id = 0;
        Handle session_handle = kInvalidHandle;
        VAddr msg_buf_va = 0;
        u64 msg_buf_size = 0;
        std::shared_ptr<KSynchronizationObject> wait_object;
        bool has_deadline = false;
        u64 deadline_tick = 0;
    };
    std::unordered_map<u32, ParkedIpcRequest> parked_ipc_;
    static constexpr u64 kNoDeadline = ~0ULL;
    std::atomic<u64> next_deadline_tick_{kNoDeadline};
    bool ParkIpcRequest(abi::CpuContext* ctx, Handle session_handle, VAddr msg_buf_va,
                        u64 msg_buf_size, const IpcDeferral& deferral);
    // Re-runs a parked request whose wait object signaled or deadline passed. Returns true when
    // the thread was woken with a final IPC result.
    bool RetryParkedIpcLocked(const std::shared_ptr<KThread>& t, u64 now);

    mutable std::recursive_mutex mutex_;
};

}  // namespace wasmnx::runtime
