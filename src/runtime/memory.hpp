#pragma once

#include <array>
#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "common/abi.hpp"
#include "common/types.hpp"
#include "runtime/kernel/results.hpp"

namespace wasmnx::runtime {

// Horizon MemoryState (matches ams::svc::MemoryState)
enum class MemoryState : u32 {
    Free             = 0x00,
    Io               = 0x01,
    Static           = 0x02,
    Code             = 0x03,
    CodeData         = 0x04,
    Normal           = 0x05,
    Shared           = 0x06,
    Alias            = 0x07,
    AliasCode        = 0x08,
    AliasCodeData    = 0x09,
    Ipc              = 0x0A,
    Stack            = 0x0B,
    ThreadLocal      = 0x0C,
    Transfered       = 0x0D,
    SharedTransfered = 0x0E,
    SharedCode       = 0x0F,
    Inaccessible     = 0x10,
    NonSecureIpc     = 0x11,
    NonDeviceIpc     = 0x12,
    Kernel           = 0x13,
    GeneratedCode    = 0x14,
    CodeOut          = 0x15,
    Coverage         = 0x16,
    Insecure         = 0x17,
};

// Horizon MemoryPermission (matches ams::svc::MemoryPermission)
enum class MemoryPermission : u32 {
    None        = 0,
    Read        = 1u << 0,
    Write       = 1u << 1,
    Execute     = 1u << 2,
    ReadWrite   = Read | Write,
    ReadExecute = Read | Execute,
    DontCare    = 1u << 28,
};

constexpr MemoryPermission operator|(MemoryPermission a, MemoryPermission b) {
    return static_cast<MemoryPermission>(static_cast<u32>(a) | static_cast<u32>(b));
}
constexpr MemoryPermission operator&(MemoryPermission a, MemoryPermission b) {
    return static_cast<MemoryPermission>(static_cast<u32>(a) & static_cast<u32>(b));
}
constexpr bool HasPerm(MemoryPermission p, MemoryPermission bit) {
    return (static_cast<u32>(p) & static_cast<u32>(bit)) != 0;
}

// Horizon MemoryAttribute (matches ams::svc::MemoryAttribute)
enum class MemoryAttribute : u32 {
    None             = 0,
    Locked           = 1u << 0,
    IpcLocked        = 1u << 1,
    DeviceShared     = 1u << 2,
    Uncached         = 1u << 3,
    PermissionLocked = 1u << 4,
};

constexpr MemoryAttribute operator|(MemoryAttribute a, MemoryAttribute b) {
    return static_cast<MemoryAttribute>(static_cast<u32>(a) | static_cast<u32>(b));
}
constexpr MemoryAttribute operator&(MemoryAttribute a, MemoryAttribute b) {
    return static_cast<MemoryAttribute>(static_cast<u32>(a) & static_cast<u32>(b));
}
constexpr MemoryAttribute operator~(MemoryAttribute a) {
    return static_cast<MemoryAttribute>(~static_cast<u32>(a));
}

// Exact Switch AArch64 svc::MemoryInfo (0x28 bytes)
struct MemoryInfo {
    u64 base_address = 0;
    u64 size = 0;
    u32 state = 0;
    u32 attribute = 0;
    u32 permission = 0;
    u32 ipc_count = 0;
    u32 device_count = 0;
    u32 padding = 0;
};
static_assert(sizeof(MemoryInfo) == 0x28);

// 128-bit value for NEON / 128-bit memory ops
struct alignas(16) U128 {
    u64 lo = 0;
    u64 hi = 0;
};

struct MappedRegion {
    VAddr base = 0;
    u64 size = 0;
    MemoryState state = MemoryState::Free;
    MemoryPermission permission = MemoryPermission::None;
    MemoryAttribute attribute = MemoryAttribute::None;
    u32 ipc_count = 0;
    u32 device_count = 0;
    bool is_alias = false;
};

// Manages WASM64 Memory 0 ("ram") and Memory 1 ("pt", 64 MiB flat 1-level page table),
// physical page refcounts, Horizon MemoryInfo regions, aliasing, and exclusive monitor.
class GuestMemory {
public:
    static constexpr u64 kDefaultRamSize = 256ULL * 1024 * 1024;  // 256 MiB default

    struct HostFree {
        void operator()(void* ptr) const { std::free(ptr); }
    };
    using HostBuffer = std::unique_ptr<void, HostFree>;

    explicit GuestMemory(u64 ram_bytes = kDefaultRamSize);
    GuestMemory(u8* external_ram, u64 ram_bytes, u64* external_pt, u64 pt_entries);
    ~GuestMemory();

    GuestMemory(const GuestMemory&) = delete;
    GuestMemory& operator=(const GuestMemory&) = delete;

    // Raw backing accessors (for WASM64 bridge / recompiler / GPU command reader)
    u8* RamData() { return ram_; }
    const u8* RamData() const { return ram_; }
    u64 RamSize() const { return ram_size_; }    // Lets the guest use up to `max_bytes` by adding memory whenever the free pages run out
    void SetMaxRam(u64 max_bytes) { max_ram_bytes_ = max_bytes; }
    // Bound for physical addresses that stays valid when memory is added
    u64 PhysAddressLimit() const { return max_ram_bytes_ != 0 ? ~0ULL : ram_size_.load(); }

    u64* PageTableData() { return pt_; }
    const u64* PageTableData() const { return pt_; }
    u64 PageTableEntries() const { return pt_entries_; }

    // Optional PTE mirror callback for zero-copy WASM64 multi-memory sharing:
    // Every SetPte/ClearPte mirrors ((ram_base_bias + pa) & ~0xFFF) | flags to an external env.pt memory.
    using PteMirrorFn = void (*)(void* user, u64 page_index, u64 biased_pte);
    void SetPteMirror(PteMirrorFn fn, void* user, u64 ram_base_bias);
    u64 PteRamBaseBias() const { return pte_ram_bias_; }

    // Per-thread CpuContext stored inside Memory 0 ("ram")
    abi::CpuContext* GetCpuContext(u32 slot);
    PAddr GetCpuContextOffset(u32 slot) const;

    // Physical page allocation (4 KiB pages from [kGuestPhysAllocBase, ram_size_))
    Result AllocatePhysicalPages(u64 page_count, std::vector<PAddr>& out_pages);
    void RetainPhysicalPages(const std::vector<PAddr>& pages);
    void ReleasePhysicalPages(const std::vector<PAddr>& pages);
    u64 TotalPhysicalBytes() const;
    u64 UsedPhysicalBytes() const;
    u64 UsedProcessMemoryBytes() const;
    // What a retail Switch gives an application (3.25 GiB), or more if the guest has it.
    u64 ProcessMemoryLimit() const { return std::max<u64>(TotalPhysicalBytes(), 0xCD500000ULL); }

    // Virtual mapping operations
    Result MapPages(VAddr va, u64 size, MemoryState state, MemoryPermission perm,
                    MemoryAttribute attr = MemoryAttribute::None);
    // svcMapPhysicalMemory: backs the unmapped parts of the range, keeping pages it mapped before.
    Result MapPhysicalMemory(VAddr va, u64 size);
    Result MapDemandZeroPages(VAddr va, u64 size, MemoryState state, MemoryPermission perm,
                              MemoryAttribute attr = MemoryAttribute::None);
    Result MapPhysicalPages(VAddr va, const std::vector<PAddr>& phys_pages,
                            MemoryState state, MemoryPermission perm,
                            MemoryAttribute attr = MemoryAttribute::None,
                            bool is_alias = false);
    Result UnmapPages(VAddr va, u64 size);

    Result SetPermission(VAddr va, u64 size, MemoryPermission perm);
    Result SetAttribute(VAddr va, u64 size, u32 mask, u32 attr);

    // Horizon heap management (svcSetHeapSize)
    Result SetHeapSize(u64 size, VAddr& out_heap_base);
    VAddr HeapBase() const { return abi::kHeapRegionBase; }
    u64 HeapSize() const { return current_heap_size_; }

    // True physical aliasing (svcMapMemory / svcUnmapMemory)
    Result MapMemory(VAddr dst, VAddr src, u64 size);
    Result UnmapMemory(VAddr dst, VAddr src, u64 size);

    // Dynamic code aliasing for ldr:ro / ro:1 (MapCodeMemory / SetCodeMemoryPermission / UnmapCodeMemory)
    Result MapCodeMemory(VAddr dst, VAddr src, u64 size);
    Result SetCodeMemoryPermission(VAddr va, u64 size, MemoryPermission perm);
    Result UnmapCodeMemory(VAddr dst, VAddr src, u64 size);

    // Shared memory / Transfer memory helpers
    Result MapSharedMemory(VAddr va, const std::vector<PAddr>& phys_pages, MemoryPermission perm);
    Result UnmapSharedMemory(VAddr va, const std::vector<PAddr>& phys_pages);
    Result LockTransferMemory(VAddr va, u64 size, MemoryPermission owner_perm, std::vector<PAddr>& out_pages);
    Result UnlockTransferMemory(VAddr va, u64 size);

    // Horizon MemoryInfo query (svcQueryMemory)
    Result QueryMemory(VAddr va, MemoryInfo& out_info, u32& out_page_info) const;

    // VA -> PA translation via Memory 1 ("pt")
    bool Translate(VAddr va, PAddr& out_pa, u64 required_pte_bits = abi::kPteValid) const;
    u64 ReadPte(VAddr va) const;

    // Find a free VA range inside [region_base, region_base + region_size)
    Result FindFreeRange(VAddr region_base, u64 region_size, u64 size, u64 align, VAddr& out_va) const;

    // Safe guest memory access across page boundaries
    bool ReadBytes(VAddr va, void* dst, u64 size) const;
    bool HashBytes(VAddr va, u64 size, u64& out) const;
    bool WriteBytes(VAddr va, const void* src, u64 size);
    bool ZeroBytes(VAddr va, u64 size);
    bool ReadCString(VAddr va, std::string& out, u64 max_len = 512) const;

    // Atomic aligned 32-bit guest memory operations for multi-core kernel futexes / arbiters
    bool AtomicLoadU32(VAddr va, u32& out) const;
    bool AtomicStoreU32(VAddr va, u32 val);
    bool AtomicCasU32(VAddr va, u32& expected, u32 desired);

    template <typename T>
    bool Read(VAddr va, T& out) const {
        return ReadBytes(va, &out, sizeof(T));
    }

    template <typename T>
    T ReadOr(VAddr va, T fallback = {}) const {
        T val = fallback;
        ReadBytes(va, &val, sizeof(T));
        return val;
    }

    template <typename T>
    bool Write(VAddr va, const T& val) {
        return WriteBytes(va, &val, sizeof(T));
    }

    // HostImport memory & exclusive monitor operations
    u64 MemReadSlow(abi::CpuContext* ctx, VAddr va, u32 size);
    void MemWriteSlow(abi::CpuContext* ctx, VAddr va, u64 val, u32 size);
    U128 MemRead128(abi::CpuContext* ctx, VAddr va);
    void MemWrite128(abi::CpuContext* ctx, VAddr va, U128 val);

    u64 ExclRead(abi::CpuContext* ctx, VAddr va, u32 size);
    u32 ExclWrite(abi::CpuContext* ctx, VAddr va, u64 val, u32 size);
    U128 ExclRead128(abi::CpuContext* ctx, VAddr va);
    u32 ExclWrite128(abi::CpuContext* ctx, VAddr va, u64 lo, u64 hi);
    void ExclClear(abi::CpuContext* ctx);

private:
    // Private PTE flag (bit 4, ignored by WASM64 fast-path which only checks bits 0..3):
    // marks a demand-zero copy-on-write page backed by zero_page_pa_ (read-only in PT until first write).
    static constexpr u64 kPteDemandZero = abi::kPteDemandZero;

    static u64 PermToPteBits(MemoryPermission perm);
    static bool IsPageAligned(u64 v) { return (v & abi::kPageMask) == 0; }
    static bool IsValidVaRange(VAddr va, u64 size);

    void InitAllocator();
    void SetPte(VAddr page_va, PAddr pa, MemoryPermission perm, bool valid);
    void SetDemandZeroPte(VAddr page_va, MemoryPermission logical_perm);
    void ClearPte(VAddr page_va);
    bool MaterializeDemandZeroLocked(VAddr page_va);
    bool TranslateWritable(VAddr va, PAddr& out_pa);
    // Games clear whole heaps they never use. Zeros written to a page that is not backed yet change
    // nothing, so they don't have to give it memory.
    bool CanSkipZeroWrite(VAddr va, const u8* src, u64 size);
    Result MapDemandZeroPagesLocked(VAddr va, u64 size, MemoryState state, MemoryPermission perm,
                                    MemoryAttribute attr = MemoryAttribute::None);

    // VMA region map manipulation (caller holds mutex_)
    bool IsRangeFreeLocked(VAddr va, u64 size) const;
    bool EnsureFreePagesLocked(u64 page_count);
    void InsertRegionLocked(const MappedRegion& reg);
    void RemoveRegionLocked(VAddr va, u64 size);
    void UpdateRegionRangeLocked(VAddr va, u64 size,
                                 const MappedRegion* new_attrs,
                                 bool update_state, bool update_perm, bool update_attr);
    void CoalesceAroundLocked(VAddr va);
    const MappedRegion* FindRegionLocked(VAddr va) const;

    // Backing buffers
    u8* owned_ram_raw_ = nullptr;
    std::vector<u8*> added_ram_raw_;
    HostBuffer owned_pt_;
    u8* ram_ = nullptr;
    std::atomic<u64> ram_size_{0};  // End of the last RAM block; blocks can have gaps between them
    u64 max_ram_bytes_ = 0;         // 0 = fixed size
    u64* pt_ = nullptr;
    u64 pt_entries_ = 0;

    // Physical page pool (page index 0 corresponds to kGuestPhysAllocBase)
    u64 total_phys_pages_ = 0;
    u64 backed_phys_pages_ = 0;
    u64 used_phys_pages_ = 0;

    // Skipped zero writes per page (page number << 16 | count). Skipping is slower than writing, so
    // a page that keeps getting zeros is backed after all. The limit covers clearing it twice in
    // 16-byte steps.
    static constexpr u64 kMaxSkippedZeroWrites = 512;
    std::array<std::atomic<u64>, 1024> zero_writes_{};
    PAddr zero_page_pa_ = 0;
    std::vector<u32> page_refcounts_;
    std::vector<u64> free_page_stack_;

    // Horizon VMA tracking (disjoint mapped intervals, Free gaps implicit)
    std::map<VAddr, MappedRegion> regions_;

    // Backing physical pages saved for locked-out regions (e.g. Stack alias source or TransferMemory)
    std::map<VAddr, std::vector<PAddr>> hidden_backing_;

    // Heap state
    u64 current_heap_size_ = 0;

    // Global exclusive-store generation counter for LL/SC validation
    std::atomic<u64> global_write_epoch_{0};

    // Striped leaf locks for 128-bit and unaligned LL/SC atomicity across worker threads
    static constexpr std::size_t kExclStripeCount = 64;
    static constexpr std::size_t kExclStripeMask = kExclStripeCount - 1;
    mutable std::array<std::mutex, kExclStripeCount> excl_stripes_;

    // Optional external page-table mirror (for WASM64 Memory 1 "pt")
    PteMirrorFn pte_mirror_fn_ = nullptr;
    void* pte_mirror_user_ = nullptr;
    u64 pte_ram_bias_ = 0;

    mutable std::recursive_mutex mutex_;
};

}  // namespace wasmnx::runtime
