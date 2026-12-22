#pragma once

#include <array>
#include <atomic>
#include <bit>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

#include "common/abi.hpp"
#include "common/types.hpp"
#include "runtime/kernel/results.hpp"
#include "runtime/memory.hpp"

namespace wasmnx::runtime {

class IService;

using Handle = u32;
inline constexpr Handle kInvalidHandle        = 0u;
inline constexpr Handle kCurrentThreadHandle  = 0xFFFF8000u;
inline constexpr Handle kCurrentProcessHandle = 0xFFFF8001u;
inline constexpr u32    kHandleWaitMask       = 1u << 30;

enum class KObjectType : u32 {
    Process,
    Thread,
    ReadableEvent,
    WritableEvent,
    SharedMemory,
    TransferMemory,
    ClientPort,
    ClientSession,
};

class KAutoObject {
public:
    explicit KAutoObject(KObjectType type) : type_(type) {}
    virtual ~KAutoObject() = default;

    KObjectType Type() const { return type_; }
    virtual bool IsSynchronizationObject() const { return false; }

private:
    KObjectType type_;
};

class KSynchronizationObject : public KAutoObject {
public:
    using KAutoObject::KAutoObject;

    bool IsSynchronizationObject() const override { return true; }
    virtual bool IsSignaled() const { return signaled_.load(std::memory_order_acquire); }
    virtual void Signal() { signaled_.store(true, std::memory_order_release); }
    virtual void Clear() { signaled_.store(false, std::memory_order_release); }

protected:
    std::atomic<bool> signaled_{false};
};

class KReadableEvent final : public KSynchronizationObject {
public:
    explicit KReadableEvent(bool initially_signaled = false)
        : KSynchronizationObject(KObjectType::ReadableEvent) {
        signaled_.store(initially_signaled, std::memory_order_release);
    }
};

class KWritableEvent final : public KAutoObject {
public:
    explicit KWritableEvent(std::shared_ptr<KReadableEvent> readable)
        : KAutoObject(KObjectType::WritableEvent), readable_(std::move(readable)) {}

    std::shared_ptr<KReadableEvent> Readable() const { return readable_; }
    void Signal() { if (readable_) readable_->Signal(); }
    void Clear() { if (readable_) readable_->Clear(); }

private:
    std::shared_ptr<KReadableEvent> readable_;
};

struct KEventPair {
    std::shared_ptr<KReadableEvent> readable;
    std::shared_ptr<KWritableEvent> writable;

    static KEventPair Create(bool initially_signaled = false) {
        auto r = std::make_shared<KReadableEvent>(initially_signaled);
        auto w = std::make_shared<KWritableEvent>(r);
        return KEventPair{std::move(r), std::move(w)};
    }
};

class KSharedMemory final : public KAutoObject {
public:
    KSharedMemory(GuestMemory& mem, std::vector<PAddr> phys_pages,
                  MemoryPermission owner_perm, MemoryPermission remote_perm)
        : KAutoObject(KObjectType::SharedMemory),
          mem_(&mem),
          phys_pages_(std::move(phys_pages)),
          owner_perm_(owner_perm),
          remote_perm_(remote_perm) {}

    ~KSharedMemory() override {
        if (mem_ && !phys_pages_.empty()) {
            mem_->ReleasePhysicalPages(phys_pages_);
        }
    }

    u64 Size() const { return static_cast<u64>(phys_pages_.size()) << abi::kPageShift; }
    const std::vector<PAddr>& PhysicalPages() const { return phys_pages_; }
    MemoryPermission OwnerPermission() const { return owner_perm_; }
    MemoryPermission RemotePermission() const { return remote_perm_; }

    // Direct host read/write into backing physical pages (e.g. HID / Time shared memory)
    bool WriteHost(u64 offset, const void* src, u64 size) {
        if (!mem_ || offset + size > Size()) return false;
        const u8* in = static_cast<const u8*>(src);
        u64 cur = offset;
        u64 rem = size;
        while (rem > 0) {
            std::size_t p_idx = static_cast<std::size_t>(cur >> abi::kPageShift);
            u64 p_off = cur & abi::kPageMask;
            u64 chunk = std::min(rem, abi::kPageSize - p_off);
            std::memcpy(mem_->RamData() + phys_pages_[p_idx] + p_off, in, static_cast<std::size_t>(chunk));
            in += chunk;
            cur += chunk;
            rem -= chunk;
        }
        return true;
    }

    // One aligned 64-bit store, for fields guest threads read while the host updates them.
    bool StoreHost64(u64 offset, u64 value, std::memory_order order) {
        if (!mem_ || (offset & 7) != 0 || offset + sizeof(u64) > Size()) return false;
        u8* page = mem_->RamData() + phys_pages_[static_cast<std::size_t>(offset >> abi::kPageShift)];
        std::atomic_ref<u64>(*reinterpret_cast<u64*>(page + (offset & abi::kPageMask))).store(value, order);
        return true;
    }

    bool ReadHost(u64 offset, void* dst, u64 size) const {
        if (!mem_ || offset + size > Size()) return false;
        u8* out = static_cast<u8*>(dst);
        u64 cur = offset;
        u64 rem = size;
        while (rem > 0) {
            std::size_t p_idx = static_cast<std::size_t>(cur >> abi::kPageShift);
            u64 p_off = cur & abi::kPageMask;
            u64 chunk = std::min(rem, abi::kPageSize - p_off);
            std::memcpy(out, mem_->RamData() + phys_pages_[p_idx] + p_off, static_cast<std::size_t>(chunk));
            out += chunk;
            cur += chunk;
            rem -= chunk;
        }
        return true;
    }

private:
    GuestMemory* mem_ = nullptr;
    std::vector<PAddr> phys_pages_;
    MemoryPermission owner_perm_ = MemoryPermission::ReadWrite;
    MemoryPermission remote_perm_ = MemoryPermission::Read;
};

class KTransferMemory final : public KAutoObject {
public:
    KTransferMemory(GuestMemory& mem, VAddr owner_va, u64 size,
                    MemoryPermission owner_perm, std::vector<PAddr> phys_pages)
        : KAutoObject(KObjectType::TransferMemory),
          mem_(&mem),
          owner_va_(owner_va),
          size_(size),
          owner_perm_(owner_perm),
          phys_pages_(std::move(phys_pages)) {}

    ~KTransferMemory() override {
        if (mem_ && size_ > 0) {
            mem_->UnlockTransferMemory(owner_va_, size_);
        }
    }

    VAddr OwnerAddress() const { return owner_va_; }
    u64 Size() const { return size_; }
    MemoryPermission OwnerPermission() const { return owner_perm_; }
    const std::vector<PAddr>& PhysicalPages() const { return phys_pages_; }

    // Direct host read from backing physical pages (works even when owner permission is None)
    bool ReadHost(u64 offset, void* dst, u64 size) const {
        if (!mem_ || offset + size > size_) return false;
        u8* out = static_cast<u8*>(dst);
        u64 cur = offset;
        u64 rem = size;
        while (rem > 0) {
            std::size_t p_idx = static_cast<std::size_t>(cur >> abi::kPageShift);
            if (p_idx >= phys_pages_.size()) return false;
            u64 p_off = cur & abi::kPageMask;
            u64 chunk = std::min(rem, abi::kPageSize - p_off);
            std::memcpy(out, mem_->RamData() + phys_pages_[p_idx] + p_off, static_cast<std::size_t>(chunk));
            out += chunk;
            cur += chunk;
            rem -= chunk;
        }
        return true;
    }

    // Direct host write into backing physical pages (works even when owner permission is None/Read)
    bool WriteHost(u64 offset, const void* src, u64 size) {
        if (!mem_ || offset + size > size_) return false;
        const u8* in = static_cast<const u8*>(src);
        u64 cur = offset;
        u64 rem = size;
        while (rem > 0) {
            std::size_t p_idx = static_cast<std::size_t>(cur >> abi::kPageShift);
            if (p_idx >= phys_pages_.size()) return false;
            u64 p_off = cur & abi::kPageMask;
            u64 chunk = std::min(rem, abi::kPageSize - p_off);
            std::memcpy(mem_->RamData() + phys_pages_[p_idx] + p_off, in, static_cast<std::size_t>(chunk));
            in += chunk;
            cur += chunk;
            rem -= chunk;
        }
        return true;
    }

private:
    GuestMemory* mem_ = nullptr;
    VAddr owner_va_ = 0;
    u64 size_ = 0;
    MemoryPermission owner_perm_ = MemoryPermission::None;
    std::vector<PAddr> phys_pages_;
};

class KClientSession final : public KAutoObject {
public:
    struct DomainState {
        mutable std::mutex mutex;
        bool is_domain = false;
        u32 next_domain_id = 2;
        std::unordered_map<u32, std::shared_ptr<IService>> objects;
    };

    explicit KClientSession(std::shared_ptr<IService> root_service)
        : KAutoObject(KObjectType::ClientSession),
          root_service_(std::move(root_service)),
          domain_(std::make_shared<DomainState>()) {}

    KClientSession(std::shared_ptr<IService> root_service, std::shared_ptr<DomainState> domain)
        : KAutoObject(KObjectType::ClientSession),
          root_service_(std::move(root_service)),
          domain_(std::move(domain)) {}

    std::shared_ptr<KClientSession> Clone() const {
        return std::make_shared<KClientSession>(root_service_, domain_);
    }

    std::shared_ptr<IService> RootService() const { return root_service_; }
    bool IsDomain() const {
        if (!domain_) return false;
        std::lock_guard lock(domain_->mutex);
        return domain_->is_domain;
    }

    // Control cmd 0: ConvertCurrentObjectToDomain -> returns root domain object ID (1)
    u32 ConvertToDomain() {
        std::lock_guard lock(domain_->mutex);
        if (!domain_->is_domain) {
            domain_->is_domain = true;
            domain_->next_domain_id = 2;
            domain_->objects[1] = root_service_;
        }
        return 1;
    }

    u32 AddDomainObject(std::shared_ptr<IService> obj) {
        std::lock_guard lock(domain_->mutex);
        u32 id = domain_->next_domain_id++;
        domain_->objects[id] = std::move(obj);
        return id;
    }

    std::shared_ptr<IService> GetDomainObject(u32 id) const {
        if (!domain_) return nullptr;
        std::lock_guard lock(domain_->mutex);
        auto it = domain_->objects.find(id);
        return (it != domain_->objects.end()) ? it->second : nullptr;
    }

    bool RemoveDomainObject(u32 id) {
        if (!domain_) return false;
        std::lock_guard lock(domain_->mutex);
        return domain_->objects.erase(id) > 0;
    }

    bool IsClosed() const { return closed_.load(std::memory_order_acquire); }
    void Close() {
        closed_.store(true, std::memory_order_release);
        root_service_.reset();
    }

private:
    std::shared_ptr<IService> root_service_;
    std::shared_ptr<DomainState> domain_;
    std::atomic<bool> closed_{false};
};

class KClientPort final : public KAutoObject {
public:
    using SessionFactory = std::function<std::shared_ptr<IService>()>;

    KClientPort(std::string name, SessionFactory factory)
        : KAutoObject(KObjectType::ClientPort), name_(std::move(name)), factory_(std::move(factory)) {}

    const std::string& Name() const { return name_; }

    std::shared_ptr<KClientSession> Connect() const {
        if (!factory_) return nullptr;
        auto svc = factory_();
        if (!svc) return nullptr;
        return std::make_shared<KClientSession>(std::move(svc));
    }

private:
    std::string name_;
    SessionFactory factory_;
};

enum class ThreadState : u32 {
    Initialized = 0,
    Running     = 1,
    Waiting     = 2,
    Terminated  = 3,
};

class KThread final : public KSynchronizationObject {
public:
    KThread(u32 slot, u64 tid, VAddr entry, u64 arg, VAddr stack_top, VAddr tls_va,
            i32 priority, i32 ideal_core, u64 affinity_mask)
        : KSynchronizationObject(KObjectType::Thread),
          slot_(slot),
          thread_id_(tid),
          entry_(entry),
          arg_(arg),
          stack_top_(stack_top),
          tls_va_(tls_va),
          priority_(priority),
          ideal_core_(ideal_core),
          affinity_mask_(affinity_mask) {}

    u32 Slot() const { return slot_; }
    u64 ThreadId() const { return thread_id_; }
    VAddr Entry() const { return entry_; }
    u64 Arg() const { return arg_; }
    VAddr StackTop() const { return stack_top_; }
    VAddr TlsAddress() const { return tls_va_; }

    Handle SelfHandle() const { return self_handle_; }
    void SetSelfHandle(Handle h) { self_handle_ = h; }

    i32 Priority() const { return priority_.load(std::memory_order_relaxed); }
    void SetPriority(i32 p) { priority_.store(p, std::memory_order_relaxed); }

    i32 IdealCore() const { return ideal_core_.load(std::memory_order_relaxed); }
    void SetIdealCore(i32 c) { ideal_core_.store(c, std::memory_order_relaxed); }

    // Core the thread is scheduled on. Threads pinned with an affinity mask alone have no ideal core.
    i32 HostCore() const {
        const i32 ideal = IdealCore();
        const u64 mask = AffinityMask();
        if (ideal >= 0 && ideal < 64 && (mask == 0 || ((mask >> ideal) & 1) != 0)) return ideal;
        return mask != 0 ? static_cast<i32>(std::countr_zero(mask)) : 0;
    }

    u64 AffinityMask() const { return affinity_mask_.load(std::memory_order_relaxed); }
    void SetAffinityMask(u64 m) { affinity_mask_.store(m, std::memory_order_relaxed); }

    ThreadState State() const { return state_.load(std::memory_order_acquire); }
    void SetState(ThreadState s) {
        state_.store(s, std::memory_order_release);
        if (s == ThreadState::Terminated) {
            Signal();  // Horizon signals thread synchronization object on exit
        }
    }

    bool SyncCancelled() const { return sync_cancelled_.load(std::memory_order_acquire); }
    void SetSyncCancelled(bool c) { sync_cancelled_.store(c, std::memory_order_release); }

    // Wait state for cooperative scheduler / mutex / condvar / sync arbitration
    VAddr WaitingMutexAddr() const { return wait_mutex_addr_; }
    void SetWaitingMutexAddr(VAddr a) { wait_mutex_addr_ = a; }

    VAddr WaitingCondVarAddr() const { return wait_cv_addr_; }
    void SetWaitingCondVarAddr(VAddr a) { wait_cv_addr_ = a; }

    VAddr WaitingAddress() const { return wait_addr_; }
    void SetWaitingAddress(VAddr a) { wait_addr_ = a; }

    std::vector<std::shared_ptr<KSynchronizationObject>>& WaitingSyncObjects() { return wait_sync_objs_; }
    const std::vector<std::shared_ptr<KSynchronizationObject>>& WaitingSyncObjects() const { return wait_sync_objs_; }
    u64 WaitDeadlineTick() const { return wait_deadline_tick_; }
    void SetWaitDeadlineTick(u64 t) { wait_deadline_tick_ = t; }
    bool HasWaitDeadline() const { return has_wait_deadline_; }
    void SetHasWaitDeadline(bool b) { has_wait_deadline_ = b; }
    bool IsSleeping() const { return is_sleeping_; }
    void SetSleeping(bool s) { is_sleeping_ = s; }
    bool IsWaitingSync() const { return is_waiting_sync_; }
    void SetWaitingSync(bool w) { is_waiting_sync_ = w; }

private:
    u32 slot_ = 0;
    u64 thread_id_ = 0;
    VAddr entry_ = 0;
    u64 arg_ = 0;
    VAddr stack_top_ = 0;
    VAddr tls_va_ = 0;
    Handle self_handle_ = kInvalidHandle;
    std::atomic<i32> priority_{44};
    std::atomic<i32> ideal_core_{0};
    std::atomic<u64> affinity_mask_{0x7};
    std::atomic<ThreadState> state_{ThreadState::Initialized};
    std::atomic<bool> sync_cancelled_{false};
    VAddr wait_mutex_addr_ = 0;
    VAddr wait_cv_addr_ = 0;
    VAddr wait_addr_ = 0;
    std::vector<std::shared_ptr<KSynchronizationObject>> wait_sync_objs_;
    u64 wait_deadline_tick_ = 0;
    bool has_wait_deadline_ = false;
    bool is_sleeping_ = false;
    bool is_waiting_sync_ = false;
};

// Horizon process handle table (up to 1024 concurrent live handles)
class HandleTable {
public:
    static constexpr u32 kMaxHandles = 1024;

    Result Add(std::shared_ptr<KAutoObject> obj, Handle& out_handle) {
        std::lock_guard lock(mutex_);
        if (!obj) return svc_result::kInvalidArgument;
        for (u32 slot = 0; slot < kMaxHandles; ++slot) {
            if (!entries_[slot].obj) {
                u32 ctr = next_counter_++;
                if (next_counter_ >= 0x7FFF) next_counter_ = 1;
                Handle h = (ctr << 15) | (slot & 0x7FFFu);
                entries_[slot] = Entry{h, std::move(obj)};
                out_handle = h;
                return svc_result::kSuccess;
            }
        }
        return svc_result::kOutOfHandles;
    }

    std::shared_ptr<KAutoObject> GetRaw(Handle handle) const {
        std::lock_guard lock(mutex_);
        if (handle == kInvalidHandle) return nullptr;
        u32 slot = handle & 0x7FFFu;
        if (slot >= kMaxHandles) return nullptr;
        if (entries_[slot].handle != handle) return nullptr;
        return entries_[slot].obj;
    }

    template <typename T>
    std::shared_ptr<T> Get(Handle handle) const {
        auto obj = GetRaw(handle);
        if (!obj) return nullptr;
        return std::dynamic_pointer_cast<T>(obj);
    }

    Result Close(Handle handle) {
        std::lock_guard lock(mutex_);
        if (handle == kInvalidHandle) return svc_result::kInvalidHandle;
        u32 slot = handle & 0x7FFFu;
        if (slot >= kMaxHandles || entries_[slot].handle != handle || !entries_[slot].obj) {
            return svc_result::kInvalidHandle;
        }
        entries_[slot] = {};
        return svc_result::kSuccess;
    }

    u32 Count() const {
        std::lock_guard lock(mutex_);
        u32 n = 0;
        for (const auto& e : entries_) {
            if (e.obj) ++n;
        }
        return n;
    }

private:
    struct Entry {
        Handle handle = kInvalidHandle;
        std::shared_ptr<KAutoObject> obj;
    };

    mutable std::recursive_mutex mutex_;
    std::array<Entry, kMaxHandles> entries_{};
    u32 next_counter_ = 1;
};

class KProcess final : public KSynchronizationObject {
public:
    explicit KProcess(u64 pid = 0x80, u64 program_id = 0x0100000000000000ULL)
        : KSynchronizationObject(KObjectType::Process),
          pid_(pid),
          program_id_(program_id) {}

    u64 Pid() const { return pid_; }
    u64 ProgramId() const { return program_id_; }
    void SetProgramId(u64 id) { program_id_ = id; }

    u64 CoreMask() const { return core_mask_; }
    u64 PriorityMask() const { return priority_mask_; }

    HandleTable& Handles() { return handles_; }
    const HandleTable& Handles() const { return handles_; }

    bool IsExited() const { return exited_.load(std::memory_order_acquire); }
    void MarkExited() {
        exited_.store(true, std::memory_order_release);
        Signal();
    }

    std::vector<std::shared_ptr<KThread>>& Threads() { return threads_; }
    const std::vector<std::shared_ptr<KThread>>& Threads() const { return threads_; }

    // Thread-safe accessors for cross-worker / main-thread inspection
    void AddThreadLocked(std::shared_ptr<KThread> t) {
        std::lock_guard lock(threads_mutex_);
        threads_.push_back(std::move(t));
    }
    u32 ThreadCountSafe() const {
        std::lock_guard lock(threads_mutex_);
        return static_cast<u32>(threads_.size());
    }
    std::shared_ptr<KThread> ThreadAtSafe(u32 idx) const {
        std::lock_guard lock(threads_mutex_);
        return idx < threads_.size() ? threads_[idx] : nullptr;
    }
    std::vector<std::shared_ptr<KThread>> ThreadsSnapshot() const {
        std::lock_guard lock(threads_mutex_);
        return threads_;
    }

private:
    u64 pid_ = 0x80;
    u64 program_id_ = 0x0100000000000000ULL;
    u64 core_mask_ = 0x7ULL;                 // Cores 0, 1, 2 (Application cores on Switch)
    u64 priority_mask_ = 0xFFFFFFFFFFFF0000ULL;  // Priorities 16..63 allowed for apps
    HandleTable handles_;
    mutable std::mutex threads_mutex_;
    std::vector<std::shared_ptr<KThread>> threads_;
    std::atomic<bool> exited_{false};
};

}  // namespace wasmnx::runtime
