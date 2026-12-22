#pragma once

#include <cstring>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "common/types.hpp"
#include "runtime/ipc/ipc_message.hpp"
#include "runtime/kernel/k_object.hpp"
#include "runtime/memory.hpp"

namespace wasmnx::runtime {

class HorizonKernel;

// Lets a service park the calling guest thread instead of answering right away. The kernel
// re-runs the same request once wait_object signals or the timeout elapses; the handler sees
// is_retry / timed_out on that run and must not write any output before deferring.
struct IpcDeferral {
    std::shared_ptr<KSynchronizationObject> wait_object;
    i64 timeout_ns = -1;  // negative: no deadline
    bool requested = false;
    bool is_retry = false;
    bool timed_out = false;
};

struct IpcContext {
    HorizonKernel& kernel;
    GuestMemory& memory;
    KClientSession& session;
    const ParsedIpcRequest& req;
    BuiltIpcResponse& resp;
    const abi::CpuContext* cpu = nullptr;
    IpcDeferral* deferral = nullptr;  // null when the caller cannot be parked

    bool CanDefer() const { return deferral != nullptr; }
    bool IsRetry() const { return deferral && deferral->is_retry; }
    bool RetryTimedOut() const { return deferral && deferral->timed_out; }
    // Returns false when deferral is unavailable; the handler must then answer immediately.
    bool Defer(std::shared_ptr<KSynchronizationObject> wait_object, i64 timeout_ns) {
        if (!deferral || !wait_object) return false;
        deferral->wait_object = std::move(wait_object);
        deferral->timeout_ns = timeout_ns;
        deferral->requested = true;
        return true;
    }

    // Add a sub-interface return value: automatically adds a domain object ID if session is in
    // Domain mode, or creates a new KClientSession move handle if session is in standard mode!
    Result PushInterface(std::shared_ptr<IService> sub_svc);

    // Resolve an incoming sub-interface passed via Domain in_object_ids or a client session move/copy handle
    std::shared_ptr<IService> PopInInterface(std::size_t idx = 0) const;

    // Add a kernel object handle (KReadableEvent, KSharedMemory, etc.) as a copy handle
    Result PushCopyHandle(std::shared_ptr<KAutoObject> obj);

    // Add a kernel object handle as a move handle (e.g., sm: GetServiceHandle returns a move handle)
    Result PushMoveHandle(std::shared_ptr<KAutoObject> obj);

    // Buffer helpers (handle A/X/B/C/AutoSelect seamlessly!)
    std::vector<u8> ReadInBuffer(std::size_t idx = 0) const;       // A (send_buffers)
    std::vector<u8> ReadInPointer(std::size_t idx = 0) const;      // X (send_statics)
    std::vector<u8> ReadInAutoBuffer(std::size_t idx = 0) const;   // A if non-empty, else X

    bool WriteOutBuffer(const void* data, std::size_t size, std::size_t idx = 0) const;     // B
    bool WriteOutPointer(const void* data, std::size_t size, std::size_t idx = 0) const;    // C
    bool WriteOutAutoBuffer(const void* data, std::size_t size, std::size_t idx = 0) const; // B if non-empty, else C

    u64 OutBufferSize(std::size_t idx = 0) const;
    u64 OutPointerSize(std::size_t idx = 0) const;
    u64 OutAutoBufferSize(std::size_t idx = 0) const;
    IpcBufferDesc GetOutAutoDesc(std::size_t idx = 0) const;

    std::string ReadInPath(std::size_t idx = 0) const;  // reads NUL-terminated path from X or A buffer
};

class IService {
public:
    virtual ~IService() = default;
    virtual const char* Name() const = 0;
    virtual Result HandleCommand(IpcContext& ctx) = 0;
    // Largest out pointer payload a client may request; bigger ones fail on the client side.
    virtual u16 PointerBufferSize() const { return 0x500; }
};

}  // namespace wasmnx::runtime
