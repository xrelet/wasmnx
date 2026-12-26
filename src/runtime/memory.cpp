#include "runtime/memory.hpp"

#include "common/content_hash.hpp"

#include <algorithm>
#include <cassert>
#include <cstdlib>
#include <cstring>
#include <new>

#ifdef __EMSCRIPTEN__
#include <unistd.h>
#endif

namespace wasmnx::runtime {

namespace {

constexpr u64 kHeapAlignment = 0x200000ULL;  // 2 MiB Horizon heap granularity

inline bool InRange(VAddr va, u64 size, VAddr reg_base, u64 reg_size) {
    return va >= reg_base && size <= reg_size && (va - reg_base) <= (reg_size - size);
}

// Large, sparsely used tables: pages nobody has written to should not take up host memory.
GuestMemory::HostBuffer AllocateZeroed(std::size_t size) {
#ifdef __EMSCRIPTEN__
    // Memory above the current break has never been used and is zero already
    const auto fresh = reinterpret_cast<std::uintptr_t>(sbrk(0));
    GuestMemory::HostBuffer buffer(std::malloc(size));
    if (!buffer) throw std::bad_alloc();
    const auto begin = reinterpret_cast<std::uintptr_t>(buffer.get());
    if (begin < fresh) std::memset(buffer.get(), 0, std::min<std::size_t>(size, fresh - begin));
#else
    GuestMemory::HostBuffer buffer(std::calloc(1, size));
    if (!buffer) throw std::bad_alloc();
#endif
    return buffer;
}

}  // namespace

GuestMemory::GuestMemory(u64 ram_bytes) {
    // Ensure at least 2 MiB so reserved metadata + guest pages fit
    ram_size_ = std::max<u64>(ram_bytes, abi::kGuestPhysAllocBase + abi::kPageSize * 256);
    ram_size_ = (ram_size_ + abi::kPageMask) & ~abi::kPageMask;
    // Allocate without eagerly touching all 2 GiB so untouched virtual pages stay zero-RSS
    // in WASM64/OS memory. Zero the 1 MiB reserved prefix; every guest physical page handed
    // out by AllocatePhysicalPages / MaterializeDemandZeroLocked is explicitly zeroed on demand.
    const std::size_t alloc_bytes = static_cast<std::size_t>(ram_size_ + abi::kPageSize);
    owned_ram_raw_ = static_cast<u8*>(std::malloc(alloc_bytes));
    if (!owned_ram_raw_) {
        throw std::bad_alloc();
    }
    const std::uintptr_t raw_addr = reinterpret_cast<std::uintptr_t>(owned_ram_raw_);
    const std::uintptr_t aligned_addr = (raw_addr + abi::kPageMask) & ~static_cast<std::uintptr_t>(abi::kPageMask);
    ram_ = reinterpret_cast<u8*>(aligned_addr);
    std::memset(ram_, 0, abi::kGuestPhysAllocBase);

    pt_entries_ = abi::kPageTableEntries;
    owned_pt_ = AllocateZeroed(static_cast<std::size_t>(abi::kPageTableBytes));
    pt_ = static_cast<u64*>(owned_pt_.get());

    InitAllocator();
}

GuestMemory::GuestMemory(u8* external_ram, u64 ram_bytes, u64* external_pt, u64 pt_entries)
    : ram_(external_ram), ram_size_(ram_bytes), pt_(external_pt), pt_entries_(pt_entries) {
    assert(ram_ != nullptr && pt_ != nullptr);
    assert(ram_size_ > abi::kGuestPhysAllocBase);
    assert(pt_entries_ == abi::kPageTableEntries);
    InitAllocator();
}

GuestMemory::~GuestMemory() {
    if (owned_ram_raw_) {
        std::free(owned_ram_raw_);
        owned_ram_raw_ = nullptr;
    }
    for (u8* raw : added_ram_raw_) std::free(raw);
}

void GuestMemory::InitAllocator() {
    if (ram_size_ <= abi::kGuestPhysAllocBase) {
        total_phys_pages_ = 0;
        return;
    }
    total_phys_pages_ = (ram_size_ - abi::kGuestPhysAllocBase) >> abi::kPageShift;
    backed_phys_pages_ = total_phys_pages_;
    used_phys_pages_ = 0;
    page_refcounts_.assign(static_cast<std::size_t>(total_phys_pages_), 0);
    free_page_stack_.resize(static_cast<std::size_t>(total_phys_pages_));
    // Pop from back allocates low physical addresses first
    for (u64 i = 0; i < total_phys_pages_; ++i) {
        free_page_stack_[static_cast<std::size_t>(i)] = total_phys_pages_ - 1 - i;
    }
    // Reserve 1 permanently-zeroed physical page for demand-zero COW mappings (svcSetHeapSize)
    if (!free_page_stack_.empty()) {
        u64 zidx = free_page_stack_.back();
        free_page_stack_.pop_back();
        page_refcounts_[static_cast<std::size_t>(zidx)] = 0x7FFFFFFFu;
        zero_page_pa_ = abi::kGuestPhysAllocBase + (zidx << abi::kPageShift);
        std::memset(ram_ + zero_page_pa_, 0, abi::kPageSize);
    }
}

bool GuestMemory::EnsureFreePagesLocked(u64 page_count) {
    if (free_page_stack_.size() >= page_count) return true;
    constexpr u64 kBlockPages = (256ULL << 20) >> abi::kPageShift;
    constexpr u64 kSmallBlockPages = (32ULL << 20) >> abi::kPageShift;

    const u64 max_pages = max_ram_bytes_ >> abi::kPageShift;
    const u64 growable = max_pages > backed_phys_pages_ ? max_pages - backed_phys_pages_ : 0;
    if (!owned_ram_raw_ || growable < page_count) return false;

    // The host may be short of memory, so fall back to smaller blocks
    for (u64 block : {std::max(kBlockPages, page_count), std::max(kSmallBlockPages, page_count), page_count}) {
        block = std::min(block, growable);
        const u64 bytes = block << abi::kPageShift;
        u8* raw = static_cast<u8*>(std::malloc(static_cast<std::size_t>(bytes + abi::kPageSize)));
        if (!raw) continue;
        const auto addr = (reinterpret_cast<std::uintptr_t>(raw) + abi::kPageMask) &
                          ~static_cast<std::uintptr_t>(abi::kPageMask);
        const auto base = reinterpret_cast<std::uintptr_t>(ram_);
        if (addr < base) {  // Physical addresses are offsets from the first block
            std::free(raw);
            return false;
        }
        added_ram_raw_.push_back(raw);
        const u64 first = (static_cast<u64>(addr - base) - abi::kGuestPhysAllocBase) >> abi::kPageShift;
        if (first + block > total_phys_pages_) {
            total_phys_pages_ = first + block;
            page_refcounts_.resize(static_cast<std::size_t>(total_phys_pages_), 0);
            ram_size_ = abi::kGuestPhysAllocBase + (total_phys_pages_ << abi::kPageShift);
        }
        backed_phys_pages_ += block;
        free_page_stack_.reserve(free_page_stack_.size() + static_cast<std::size_t>(block));
        for (u64 i = block; i-- > 0;) free_page_stack_.push_back(first + i);
        return true;
    }
    return false;
}

abi::CpuContext* GuestMemory::GetCpuContext(u32 slot) {
    if (slot >= abi::kMaxThreads) {
        return nullptr;
    }
    PAddr off = GetCpuContextOffset(slot);
    if (off + sizeof(abi::CpuContext) > ram_size_) {
        return nullptr;
    }
    return reinterpret_cast<abi::CpuContext*>(ram_ + off);
}

PAddr GuestMemory::GetCpuContextOffset(u32 slot) const {
    return abi::kCpuContextPoolBase + static_cast<u64>(slot) * abi::kCpuContextStride;
}

u64 GuestMemory::PermToPteBits(MemoryPermission perm) {
    u64 bits = 0;
    if (HasPerm(perm, MemoryPermission::Read)) bits |= abi::kPteRead;
    if (HasPerm(perm, MemoryPermission::Write)) bits |= abi::kPteWrite;
    if (HasPerm(perm, MemoryPermission::Execute)) bits |= abi::kPteExec;
    return bits;
}

bool GuestMemory::IsValidVaRange(VAddr va, u64 size) {
    if (size == 0) return false;
    if (va >= abi::kVaSize) return false;
    if (size > abi::kVaSize - va) return false;
    return true;
}

void GuestMemory::SetPteMirror(PteMirrorFn fn, void* user, u64 ram_base_bias) {
    std::lock_guard lock(mutex_);
    pte_mirror_fn_ = fn;
    pte_mirror_user_ = user;
    pte_ram_bias_ = ram_base_bias & abi::kPteAddrMask;
    if (pte_mirror_fn_) {
        for (const auto& [base, reg] : regions_) {
            const u64 pages = reg.size >> abi::kPageShift;
            for (u64 i = 0; i < pages; ++i) {
                const u64 idx = (base >> abi::kPageShift) + i;
                if (idx >= pt_entries_) break;
                const u64 e = __atomic_load_n(&pt_[idx], __ATOMIC_ACQUIRE);
                if (e != 0) {
                    const u64 biased = ((pte_ram_bias_ + (e & abi::kPteAddrMask)) & abi::kPteAddrMask) |
                                       (e & abi::kPageMask);
                    pte_mirror_fn_(pte_mirror_user_, idx, biased);
                }
            }
        }
    }
}

void GuestMemory::SetPte(VAddr page_va, PAddr pa, MemoryPermission perm, bool valid) {
    u64 idx = page_va >> abi::kPageShift;
    if (idx >= pt_entries_) return;
    u64 entry = (pa & abi::kPteAddrMask) | PermToPteBits(perm) | (valid ? abi::kPteValid : 0ULL);
    __atomic_store_n(&pt_[idx], entry, __ATOMIC_RELEASE);
    if (pte_mirror_fn_) {
        const u64 biased = ((pte_ram_bias_ + (pa & abi::kPteAddrMask)) & abi::kPteAddrMask) |
                           (entry & abi::kPageMask);
        pte_mirror_fn_(pte_mirror_user_, idx, biased);
    }
}

void GuestMemory::SetDemandZeroPte(VAddr page_va, MemoryPermission logical_perm) {
    u64 idx = page_va >> abi::kPageShift;
    if (idx >= pt_entries_) return;
    // Expose Read/Exec as requested, NEVER Write (writes trap to MemWriteSlow -> MaterializeDemandZeroLocked)
    const MemoryPermission hw_perm = logical_perm & static_cast<MemoryPermission>(~static_cast<u32>(MemoryPermission::Write));
    const bool valid = (logical_perm != MemoryPermission::None);
    u64 entry = (zero_page_pa_ & abi::kPteAddrMask) | PermToPteBits(hw_perm) |
                (valid ? abi::kPteValid : 0ULL) | kPteDemandZero;
    __atomic_store_n(&pt_[idx], entry, __ATOMIC_RELEASE);
    if (pte_mirror_fn_) {
        const u64 biased = ((pte_ram_bias_ + (zero_page_pa_ & abi::kPteAddrMask)) & abi::kPteAddrMask) |
                           (entry & abi::kPageMask);
        pte_mirror_fn_(pte_mirror_user_, idx, biased);
    }
}

bool GuestMemory::MaterializeDemandZeroLocked(VAddr page_va) {
    page_va &= ~abi::kPageMask;
    const u64 idx = page_va >> abi::kPageShift;
    if (idx >= pt_entries_) return false;
    const u64 pte = __atomic_load_n(&pt_[idx], __ATOMIC_ACQUIRE);
    if ((pte & kPteDemandZero) == 0) {
        return true;
    }
    const MappedRegion* reg = FindRegionLocked(page_va);
    if (!reg || !HasPerm(reg->permission, MemoryPermission::Write)) {
        return false;
    }
    if (!EnsureFreePagesLocked(1)) {
        return false;
    }
    const u64 page_idx = free_page_stack_.back();
    free_page_stack_.pop_back();
    page_refcounts_[static_cast<std::size_t>(page_idx)] = 1;
    ++used_phys_pages_;
    const PAddr pa = abi::kGuestPhysAllocBase + (page_idx << abi::kPageShift);
    std::memset(ram_ + pa, 0, abi::kPageSize);
    SetPte(page_va, pa, reg->permission, reg->permission != MemoryPermission::None);
    return true;
}

Result GuestMemory::MapDemandZeroPages(VAddr va, u64 size, MemoryState state,
                                       MemoryPermission perm, MemoryAttribute attr) {
    std::lock_guard lock(mutex_);
    return MapDemandZeroPagesLocked(va, size, state, perm, attr);
}

Result GuestMemory::MapDemandZeroPagesLocked(VAddr va, u64 size, MemoryState state,
                                             MemoryPermission perm, MemoryAttribute attr) {
    if (!IsPageAligned(va)) return svc_result::kInvalidAddress;
    if (size == 0 || !IsPageAligned(size)) return svc_result::kInvalidSize;
    if (!IsValidVaRange(va, size)) return svc_result::kInvalidMemoryRegion;
    if (!IsRangeFreeLocked(va, size)) return svc_result::kInvalidMemoryRegion;
    if (zero_page_pa_ == 0) return svc_result::kOutOfMemory;

    const u64 num_pages = size >> abi::kPageShift;
    for (u64 i = 0; i < num_pages; ++i) {
        SetDemandZeroPte(va + (i << abi::kPageShift), perm);
    }
    InsertRegionLocked(MappedRegion{va, size, state, perm, attr, 0, 0});
    return svc_result::kSuccess;
}

void GuestMemory::ClearPte(VAddr page_va) {
    u64 idx = page_va >> abi::kPageShift;
    if (idx < pt_entries_) {
        __atomic_store_n(&pt_[idx], u64{0}, __ATOMIC_RELEASE);
        if (pte_mirror_fn_) {
            pte_mirror_fn_(pte_mirror_user_, idx, 0);
        }
    }
}

u64 GuestMemory::ReadPte(VAddr va) const {
    u64 idx = va >> abi::kPageShift;
    if (idx >= pt_entries_) return 0;
    return __atomic_load_n(&pt_[idx], __ATOMIC_ACQUIRE);
}

Result GuestMemory::AllocatePhysicalPages(u64 page_count, std::vector<PAddr>& out_pages) {
    std::lock_guard lock(mutex_);
    if (page_count == 0) {
        out_pages.clear();
        return svc_result::kSuccess;
    }
    if (!EnsureFreePagesLocked(page_count)) {
        return svc_result::kOutOfMemory;
    }
    out_pages.resize(static_cast<std::size_t>(page_count));
    for (u64 i = 0; i < page_count; ++i) {
        u64 page_idx = free_page_stack_.back();
        free_page_stack_.pop_back();
        page_refcounts_[static_cast<std::size_t>(page_idx)] = 1;
        PAddr pa = abi::kGuestPhysAllocBase + (page_idx << abi::kPageShift);
        std::memset(ram_ + pa, 0, abi::kPageSize);
        out_pages[static_cast<std::size_t>(i)] = pa;
    }
    used_phys_pages_ += page_count;
    return svc_result::kSuccess;
}

void GuestMemory::RetainPhysicalPages(const std::vector<PAddr>& pages) {
    std::lock_guard lock(mutex_);
    for (PAddr pa : pages) {
        if (pa == zero_page_pa_ || pa < abi::kGuestPhysAllocBase || pa >= ram_size_) continue;
        u64 page_idx = (pa - abi::kGuestPhysAllocBase) >> abi::kPageShift;
        if (page_idx < total_phys_pages_) {
            page_refcounts_[static_cast<std::size_t>(page_idx)]++;
        }
    }
}

void GuestMemory::ReleasePhysicalPages(const std::vector<PAddr>& pages) {
    std::lock_guard lock(mutex_);
    for (PAddr pa : pages) {
        if (pa == zero_page_pa_ || pa < abi::kGuestPhysAllocBase || pa >= ram_size_) continue;
        u64 page_idx = (pa - abi::kGuestPhysAllocBase) >> abi::kPageShift;
        if (page_idx < total_phys_pages_ && page_refcounts_[static_cast<std::size_t>(page_idx)] > 0) {
            if (--page_refcounts_[static_cast<std::size_t>(page_idx)] == 0) {
                free_page_stack_.push_back(page_idx);
                if (used_phys_pages_ > 0) {
                    used_phys_pages_--;
                }
            }
        }
    }
}

u64 GuestMemory::TotalPhysicalBytes() const {
    std::lock_guard lock(mutex_);
    return backed_phys_pages_ << abi::kPageShift;
}

u64 GuestMemory::UsedPhysicalBytes() const {
    std::lock_guard lock(mutex_);
    return used_phys_pages_ << abi::kPageShift;
}

u64 GuestMemory::UsedProcessMemoryBytes() const {
    std::lock_guard lock(mutex_);
    u64 total = 0;
    for (const auto& [base, reg] : regions_) {
        (void)base;
        if (reg.is_alias) continue;
        switch (reg.state) {
            case MemoryState::Code:
            case MemoryState::CodeData:
            case MemoryState::Normal:
            case MemoryState::Stack:
            case MemoryState::ThreadLocal:
            case MemoryState::Transfered:
            case MemoryState::SharedTransfered:
            case MemoryState::GeneratedCode:
            case MemoryState::CodeOut:
                total += reg.size;
                break;
            default:
                break;
        }
    }
    return total;
}

bool GuestMemory::IsRangeFreeLocked(VAddr va, u64 size) const {
    VAddr end = va + size;
    auto it = regions_.lower_bound(va);
    if (it != regions_.end() && it->first < end) {
        return false;
    }
    if (it != regions_.begin()) {
        auto prev = std::prev(it);
        if (prev->second.base + prev->second.size > va) {
            return false;
        }
    }
    return true;
}

const MappedRegion* GuestMemory::FindRegionLocked(VAddr va) const {
    auto it = regions_.upper_bound(va);
    if (it == regions_.begin()) return nullptr;
    --it;
    if (va >= it->second.base && va < it->second.base + it->second.size) {
        return &it->second;
    }
    return nullptr;
}

void GuestMemory::CoalesceAroundLocked(VAddr va) {
    auto it = regions_.lower_bound(va);
    if (it != regions_.begin()) {
        --it;
    }
    while (it != regions_.end()) {
        auto next = std::next(it);
        if (next == regions_.end()) break;
        const auto& a = it->second;
        const auto& b = next->second;
        if (a.base + a.size == b.base &&
            a.state == b.state &&
            a.permission == b.permission &&
            a.attribute == b.attribute &&
            a.ipc_count == b.ipc_count &&
            a.device_count == b.device_count &&
            a.is_alias == b.is_alias) {
            it->second.size += b.size;
            regions_.erase(next);
            continue;
        }
        if (next->first > va + abi::kPageSize) {
            // Check one past range end then stop
            ++it;
            if (it == regions_.end() || it->first > va + abi::kPageSize) break;
        } else {
            ++it;
        }
    }
}

void GuestMemory::InsertRegionLocked(const MappedRegion& reg) {
    regions_[reg.base] = reg;
    CoalesceAroundLocked(reg.base);
}

void GuestMemory::RemoveRegionLocked(VAddr va, u64 size) {
    VAddr end = va + size;
    auto it = regions_.upper_bound(va);
    if (it != regions_.begin()) --it;

    while (it != regions_.end() && it->first < end) {
        MappedRegion r = it->second;
        VAddr r_end = r.base + r.size;
        if (r_end <= va) {
            ++it;
            continue;
        }
        auto next = std::next(it);
        regions_.erase(it);

        if (r.base < va) {
            MappedRegion left = r;
            left.size = va - r.base;
            regions_[left.base] = left;
        }
        if (r_end > end) {
            MappedRegion right = r;
            right.base = end;
            right.size = r_end - end;
            regions_[right.base] = right;
        }
        it = next;
    }
}

void GuestMemory::UpdateRegionRangeLocked(VAddr va, u64 size,
                                          const MappedRegion* new_attrs,
                                          bool update_state, bool update_perm, bool update_attr) {
    VAddr end = va + size;
    auto it = regions_.upper_bound(va);
    if (it != regions_.begin()) --it;

    std::vector<MappedRegion> replacements;
    while (it != regions_.end() && it->first < end) {
        MappedRegion r = it->second;
        VAddr r_end = r.base + r.size;
        if (r_end <= va) {
            ++it;
            continue;
        }
        auto next = std::next(it);
        regions_.erase(it);

        if (r.base < va) {
            MappedRegion left = r;
            left.size = va - r.base;
            replacements.push_back(left);
        }
        MappedRegion mid = r;
        mid.base = std::max(r.base, va);
        VAddr mid_end = std::min(r_end, end);
        mid.size = mid_end - mid.base;
        if (update_state) mid.state = new_attrs->state;
        if (update_perm) mid.permission = new_attrs->permission;
        if (update_attr) mid.attribute = new_attrs->attribute;
        replacements.push_back(mid);

        if (r_end > end) {
            MappedRegion right = r;
            right.base = end;
            right.size = r_end - end;
            replacements.push_back(right);
        }
        it = next;
    }
    for (const auto& reg : replacements) {
        regions_[reg.base] = reg;
    }
    CoalesceAroundLocked(va);
    CoalesceAroundLocked(end);
}

Result GuestMemory::MapPages(VAddr va, u64 size, MemoryState state, MemoryPermission perm, MemoryAttribute attr) {
    std::lock_guard lock(mutex_);
    if (!IsPageAligned(va)) return svc_result::kInvalidAddress;
    if (size == 0 || !IsPageAligned(size)) return svc_result::kInvalidSize;
    if (!IsValidVaRange(va, size)) return svc_result::kInvalidMemoryRegion;
    if (!IsRangeFreeLocked(va, size)) return svc_result::kInvalidMemoryRegion;

    u64 num_pages = size >> abi::kPageShift;
    std::vector<PAddr> pages;
    Result r = AllocatePhysicalPages(num_pages, pages);
    if (r.IsFailure()) return r;

    bool valid = (perm != MemoryPermission::None);
    for (u64 i = 0; i < num_pages; ++i) {
        SetPte(va + (i << abi::kPageShift), pages[static_cast<std::size_t>(i)], perm, valid);
    }

    InsertRegionLocked(MappedRegion{va, size, state, perm, attr, 0, 0});
    return svc_result::kSuccess;
}

Result GuestMemory::MapPhysicalMemory(VAddr va, u64 size) {
    std::lock_guard lock(mutex_);
    if (!IsPageAligned(va)) return svc_result::kInvalidAddress;
    if (size == 0 || !IsPageAligned(size)) return svc_result::kInvalidSize;
    if (!IsValidVaRange(va, size)) return svc_result::kInvalidMemoryRegion;

    if (!InRange(va, size, abi::kAliasRegionBase, abi::kAliasRegionSize)) return svc_result::kInvalidMemoryRegion;

    struct Gap {
        VAddr begin;
        VAddr end;
    };
    std::vector<Gap> gaps;
    const VAddr end = va + size;
    for (VAddr cur = va; cur < end;) {
        if (const MappedRegion* reg = FindRegionLocked(cur)) {
            if (reg->state != MemoryState::Normal) return svc_result::kInvalidCurrentMemory;
            cur = reg->base + reg->size;
            continue;
        }
        const VAddr begin = cur;
        while (cur < end && !FindRegionLocked(cur)) cur += abi::kPageSize;
        gaps.push_back({begin, cur});
    }

    u64 added = 0;
    for (const Gap& gap : gaps) added += gap.end - gap.begin;
    if (UsedProcessMemoryBytes() + added > ProcessMemoryLimit()) return svc_result::kOutOfMemory;

    for (std::size_t i = 0; i < gaps.size(); ++i) {
        // Games map gigabytes at once and touch a part of it, so pages get their memory on first use.
        const Result r = MapDemandZeroPagesLocked(gaps[i].begin, gaps[i].end - gaps[i].begin, MemoryState::Normal,
                                                  MemoryPermission::ReadWrite);
        if (r.IsFailure()) {
            for (std::size_t k = 0; k < i; ++k) UnmapPages(gaps[k].begin, gaps[k].end - gaps[k].begin);
            return r;
        }
    }
    return svc_result::kSuccess;
}

Result GuestMemory::MapPhysicalPages(VAddr va, const std::vector<PAddr>& phys_pages,
                                     MemoryState state, MemoryPermission perm, MemoryAttribute attr,
                                     bool is_alias) {
    std::lock_guard lock(mutex_);
    u64 size = static_cast<u64>(phys_pages.size()) << abi::kPageShift;
    if (!IsPageAligned(va)) return svc_result::kInvalidAddress;
    if (size == 0) return svc_result::kInvalidSize;
    if (!IsValidVaRange(va, size)) return svc_result::kInvalidMemoryRegion;
    if (!IsRangeFreeLocked(va, size)) return svc_result::kInvalidMemoryRegion;

    RetainPhysicalPages(phys_pages);
    bool valid = (perm != MemoryPermission::None);
    for (std::size_t i = 0; i < phys_pages.size(); ++i) {
        SetPte(va + (static_cast<u64>(i) << abi::kPageShift), phys_pages[i], perm, valid);
    }

    InsertRegionLocked(MappedRegion{va, size, state, perm, attr, 0, 0, is_alias});
    return svc_result::kSuccess;
}

Result GuestMemory::UnmapPages(VAddr va, u64 size) {
    std::lock_guard lock(mutex_);
    if (!IsPageAligned(va)) return svc_result::kInvalidAddress;
    if (size == 0 || !IsPageAligned(size)) return svc_result::kInvalidSize;
    if (!IsValidVaRange(va, size)) return svc_result::kInvalidMemoryRegion;

    u64 num_pages = size >> abi::kPageShift;
    std::vector<PAddr> to_release;
    to_release.reserve(static_cast<std::size_t>(num_pages));

    for (u64 i = 0; i < num_pages; ++i) {
        VAddr page_va = va + (i << abi::kPageShift);
        u64 pte = ReadPte(page_va);
        PAddr pa = pte & abi::kPteAddrMask;
        if ((pte & kPteDemandZero) == 0 && pa != zero_page_pa_ && pa >= abi::kGuestPhysAllocBase) {
            to_release.push_back(pa);
        }
        ClearPte(page_va);
    }

    RemoveRegionLocked(va, size);
    ReleasePhysicalPages(to_release);
    return svc_result::kSuccess;
}

Result GuestMemory::SetPermission(VAddr va, u64 size, MemoryPermission perm) {
    std::lock_guard lock(mutex_);
    if (!IsPageAligned(va)) return svc_result::kInvalidAddress;
    if (size == 0 || !IsPageAligned(size)) return svc_result::kInvalidSize;
    if (!IsValidVaRange(va, size)) return svc_result::kInvalidMemoryRegion;

    // Disallow Write+Execute on Horizon (W^X), unless None/R/RW/RX
    if (HasPerm(perm, MemoryPermission::Write) && HasPerm(perm, MemoryPermission::Execute)) {
        return svc_result::kInvalidNewMemoryPerm;
    }

    // Verify entire range is mapped
    VAddr cur = va;
    VAddr end = va + size;
    while (cur < end) {
        const MappedRegion* reg = FindRegionLocked(cur);
        if (!reg) return svc_result::kInvalidCurrentMemory;
        if ((reg->attribute & (MemoryAttribute::Locked | MemoryAttribute::PermissionLocked)) !=
            MemoryAttribute::None) {
            return svc_result::kInvalidCurrentMemory;
        }
        cur = std::min(end, reg->base + reg->size);
    }

    u64 num_pages = size >> abi::kPageShift;
    bool valid = (perm != MemoryPermission::None);
    for (u64 i = 0; i < num_pages; ++i) {
        VAddr page_va = va + (i << abi::kPageShift);
        u64 pte = ReadPte(page_va);
        if ((pte & kPteDemandZero) != 0) {
            SetDemandZeroPte(page_va, perm);
            continue;
        }
        PAddr pa = pte & abi::kPteAddrMask;
        if (pa != 0) {
            SetPte(page_va, pa, perm, valid);
        }
    }

    MappedRegion upd{};
    upd.permission = perm;
    UpdateRegionRangeLocked(va, size, &upd, false, true, false);
    return svc_result::kSuccess;
}

Result GuestMemory::SetAttribute(VAddr va, u64 size, u32 mask, u32 attr) {
    std::lock_guard lock(mutex_);
    if (!IsPageAligned(va)) return svc_result::kInvalidAddress;
    if (size == 0 || !IsPageAligned(size)) return svc_result::kInvalidSize;
    if (!IsValidVaRange(va, size)) return svc_result::kInvalidMemoryRegion;

    // Uncached (bit 3) and PermissionLocked (bit 4, FW 17+) are valid userland SetMemoryAttribute masks
    constexpr u32 kAllowedMask =
        static_cast<u32>(MemoryAttribute::Uncached) |
        static_cast<u32>(MemoryAttribute::PermissionLocked);
    if ((mask & ~kAllowedMask) != 0 || (attr & ~mask) != 0) {
        return svc_result::kInvalidCombination;
    }
    constexpr u32 kPermLock = static_cast<u32>(MemoryAttribute::PermissionLocked);
    if ((mask & kPermLock) != (attr & kPermLock)) {
        return svc_result::kInvalidCombination;
    }

    VAddr cur = va;
    VAddr end = va + size;
    while (cur < end) {
        const MappedRegion* reg = FindRegionLocked(cur);
        if (!reg) return svc_result::kInvalidCurrentMemory;
        u32 cur_attr = static_cast<u32>(reg->attribute);
        u32 next_attr = (cur_attr & ~mask) | (attr & mask);
        VAddr chunk_end = std::min(end, reg->base + reg->size);
        MappedRegion upd{};
        upd.attribute = static_cast<MemoryAttribute>(next_attr);
        UpdateRegionRangeLocked(cur, chunk_end - cur, &upd, false, false, true);
        cur = chunk_end;
    }
    return svc_result::kSuccess;
}

Result GuestMemory::SetHeapSize(u64 size, VAddr& out_heap_base) {
    std::lock_guard lock(mutex_);
    if ((size % kHeapAlignment) != 0 || size > abi::kHeapSpareBase - abi::kHeapRegionBase) {
        return svc_result::kInvalidSize;
    }

    if (size > current_heap_size_) {
        VAddr map_va = abi::kHeapRegionBase + current_heap_size_;
        u64 delta = size - current_heap_size_;
        // Use demand-zero COW pages so retail games can reserve multi-GiB Horizon heaps
        // (e.g. 1.75-3.25 GiB) without exhausting browser/WASM64 physical RAM!
        Result r = MapDemandZeroPagesLocked(map_va, delta, MemoryState::Normal, MemoryPermission::ReadWrite);
        if (r.IsFailure()) return r;
        current_heap_size_ = size;
    } else if (size < current_heap_size_) {
        VAddr unmap_va = abi::kHeapRegionBase + size;
        u64 delta = current_heap_size_ - size;
        // Verify tail isn't locked
        VAddr cur = unmap_va;
        VAddr end = unmap_va + delta;
        while (cur < end) {
            const MappedRegion* reg = FindRegionLocked(cur);
            if (!reg || (reg->attribute & MemoryAttribute::Locked) != MemoryAttribute::None) {
                return svc_result::kInvalidCurrentMemory;
            }
            cur = std::min(end, reg->base + reg->size);
        }
        Result r = UnmapPages(unmap_va, delta);
        if (r.IsFailure()) return r;
        current_heap_size_ = size;
    }

    out_heap_base = abi::kHeapRegionBase;
    return svc_result::kSuccess;
}

Result GuestMemory::MapMemory(VAddr dst, VAddr src, u64 size) {
    std::lock_guard lock(mutex_);
    if (!IsPageAligned(dst) || !IsPageAligned(src)) return svc_result::kInvalidAddress;
    if (size == 0 || !IsPageAligned(size)) return svc_result::kInvalidSize;
    if (!IsValidVaRange(dst, size) || !IsValidVaRange(src, size)) {
        return svc_result::kInvalidCurrentMemory;
    }

    const bool in_stack = InRange(dst, size, abi::kStackRegionBase, abi::kStackRegionSize);
    const bool in_alias = InRange(dst, size, abi::kAliasRegionBase, abi::kAliasRegionSize);
    // Horizon 36-bit AddressSpace64BitOld (SDK 1.x-3.x titles such as Cave Story+) maps thread stacks
    // into free gaps inside the ASLR/AliasCode region [kCodeRegionBase, kCodeRegionBase + kCodeRegionSize).
    const bool in_aslr = InRange(dst, size, abi::kCodeRegionBase, abi::kCodeRegionSize);
    if (!in_stack && !in_alias && !in_aslr) {
        return svc_result::kInvalidMemoryRegion;
    }
    if (!IsRangeFreeLocked(dst, size)) {
        return svc_result::kInvalidMemoryRegion;
    }

    // Validate source is mapped RW and unlocked
    VAddr cur = src;
    VAddr src_end = src + size;
    while (cur < src_end) {
        const MappedRegion* reg = FindRegionLocked(cur);
        if (!reg) return svc_result::kInvalidCurrentMemory;
        if (reg->state != MemoryState::Normal && reg->state != MemoryState::CodeData &&
            reg->state != MemoryState::AliasCodeData) {
            return svc_result::kInvalidCurrentMemory;
        }
        if (reg->permission != MemoryPermission::ReadWrite) {
            return svc_result::kInvalidCurrentMemory;
        }
        if ((reg->attribute & MemoryAttribute::Locked) != MemoryAttribute::None) {
            return svc_result::kInvalidCurrentMemory;
        }
        cur = std::min(src_end, reg->base + reg->size);
    }

    u64 num_pages = size >> abi::kPageShift;
    std::vector<PAddr> src_pages(static_cast<std::size_t>(num_pages));
    for (u64 i = 0; i < num_pages; ++i) {
        VAddr page_va = src + (i << abi::kPageShift);
        if ((ReadPte(page_va) & kPteDemandZero) != 0) {
            if (!MaterializeDemandZeroLocked(page_va)) {
                return svc_result::kOutOfMemory;
            }
        }
        PAddr pa = ReadPte(page_va) & abi::kPteAddrMask;
        if (pa < abi::kGuestPhysAllocBase) {
            return svc_result::kInvalidCurrentMemory;
        }
        src_pages[static_cast<std::size_t>(i)] = pa;
    }

    // Map identical physical pages into dst (true physical aliasing!)
    const bool is_stack_map = in_stack || in_aslr;
    MemoryState dst_state = is_stack_map ? MemoryState::Stack : MemoryState::Alias;
    Result r = MapPhysicalPages(dst, src_pages, dst_state, MemoryPermission::ReadWrite,
                                MemoryAttribute::None, /*is_alias*/ true);
    if (r.IsFailure()) return r;

    // Update source metadata:
    // - For Stack/ASLR region (standard Horizon svcMapMemory for thread stacks): lock source and unmap user perms.
    // - For Alias region: mark source Locked while preserving live RW mapping so both VAs observe writes.
    MappedRegion src_upd{};
    src_upd.attribute = MemoryAttribute::Locked;
    if (is_stack_map) {
        src_upd.permission = MemoryPermission::None;
        for (u64 i = 0; i < num_pages; ++i) {
            // Keep physical address in PTE bits [63:12] while clearing valid/R/W/X
            SetPte(src + (i << abi::kPageShift), src_pages[static_cast<std::size_t>(i)],
                   MemoryPermission::None, false);
        }
        UpdateRegionRangeLocked(src, size, &src_upd, false, true, true);
    } else {
        UpdateRegionRangeLocked(src, size, &src_upd, false, false, true);
    }

    return svc_result::kSuccess;
}

Result GuestMemory::UnmapMemory(VAddr dst, VAddr src, u64 size) {
    std::lock_guard lock(mutex_);
    if (!IsPageAligned(dst) || !IsPageAligned(src)) return svc_result::kInvalidAddress;
    if (size == 0 || !IsPageAligned(size)) return svc_result::kInvalidSize;
    if (!IsValidVaRange(dst, size) || !IsValidVaRange(src, size)) {
        return svc_result::kInvalidCurrentMemory;
    }

    // Verify dst is Stack or Alias and maps the exact same physical pages as src
    VAddr cur = dst;
    VAddr dst_end = dst + size;
    while (cur < dst_end) {
        const MappedRegion* reg = FindRegionLocked(cur);
        if (!reg || (reg->state != MemoryState::Stack && reg->state != MemoryState::Alias)) {
            return svc_result::kInvalidCurrentMemory;
        }
        cur = std::min(dst_end, reg->base + reg->size);
    }

    u64 num_pages = size >> abi::kPageShift;
    for (u64 i = 0; i < num_pages; ++i) {
        PAddr dst_pa = ReadPte(dst + (i << abi::kPageShift)) & abi::kPteAddrMask;
        PAddr src_pa = ReadPte(src + (i << abi::kPageShift)) & abi::kPteAddrMask;
        if (dst_pa == 0 || dst_pa != src_pa) {
            return svc_result::kInvalidMemoryRegion;
        }
    }

    // Unmap dst (decrements physical page refcount back to 1; physical pages remain owned by src)
    Result r = UnmapPages(dst, size);
    if (r.IsFailure()) return r;

    // Restore src permissions and unlock
    for (u64 i = 0; i < num_pages; ++i) {
        VAddr page_va = src + (i << abi::kPageShift);
        PAddr src_pa = ReadPte(page_va) & abi::kPteAddrMask;
        SetPte(page_va, src_pa, MemoryPermission::ReadWrite, true);
    }
    MappedRegion src_upd{};
    src_upd.permission = MemoryPermission::ReadWrite;
    src_upd.attribute = MemoryAttribute::None;
    UpdateRegionRangeLocked(src, size, &src_upd, false, true, true);
    return svc_result::kSuccess;
}

Result GuestMemory::MapCodeMemory(VAddr dst, VAddr src, u64 size) {
    std::lock_guard lock(mutex_);
    if (!IsPageAligned(dst) || !IsPageAligned(src)) return svc_result::kInvalidAddress;
    if (size == 0 || !IsPageAligned(size)) return svc_result::kInvalidSize;
    if (!IsValidVaRange(dst, size) || !IsValidVaRange(src, size)) {
        return svc_result::kInvalidCurrentMemory;
    }
    if (!InRange(dst, size, abi::kCodeRegionBase, abi::kCodeRegionSize)) {
        return svc_result::kInvalidMemoryRegion;
    }
    if (!IsRangeFreeLocked(dst, size)) {
        return svc_result::kInvalidMemoryRegion;
    }

    VAddr cur = src;
    const VAddr src_end = src + size;
    while (cur < src_end) {
        const MappedRegion* reg = FindRegionLocked(cur);
        if (!reg) return svc_result::kInvalidCurrentMemory;
        if (reg->state != MemoryState::Normal && reg->state != MemoryState::CodeData &&
            reg->state != MemoryState::AliasCodeData) {
            return svc_result::kInvalidCurrentMemory;
        }
        if (reg->permission != MemoryPermission::ReadWrite) {
            return svc_result::kInvalidCurrentMemory;
        }
        if ((reg->attribute & MemoryAttribute::Locked) != MemoryAttribute::None) {
            return svc_result::kInvalidCurrentMemory;
        }
        cur = std::min(src_end, reg->base + reg->size);
    }

    const u64 num_pages = size >> abi::kPageShift;
    std::vector<PAddr> src_pages(static_cast<std::size_t>(num_pages));
    for (u64 i = 0; i < num_pages; ++i) {
        const VAddr page_va = src + (i << abi::kPageShift);
        if ((ReadPte(page_va) & kPteDemandZero) != 0) {
            if (!MaterializeDemandZeroLocked(page_va)) {
                return svc_result::kOutOfMemory;
            }
        }
        const PAddr pa = ReadPte(page_va) & abi::kPteAddrMask;
        if (pa < abi::kGuestPhysAllocBase) {
            return svc_result::kInvalidCurrentMemory;
        }
        src_pages[static_cast<std::size_t>(i)] = pa;
    }

    // Map temporarily RW as AliasCode so RO can decompress/zero .bss before setting final segment perms.
    Result r = MapPhysicalPages(dst, src_pages, MemoryState::AliasCode,
                                MemoryPermission::ReadWrite, MemoryAttribute::None,
                                /*is_alias*/ true);
    if (r.IsFailure()) return r;

    for (u64 i = 0; i < num_pages; ++i) {
        SetPte(src + (i << abi::kPageShift), src_pages[static_cast<std::size_t>(i)],
               MemoryPermission::None, false);
    }
    MappedRegion src_upd{};
    src_upd.permission = MemoryPermission::None;
    src_upd.attribute = MemoryAttribute::Locked;
    UpdateRegionRangeLocked(src, size, &src_upd, false, true, true);
    return svc_result::kSuccess;
}

Result GuestMemory::SetCodeMemoryPermission(VAddr va, u64 size, MemoryPermission perm) {
    std::lock_guard lock(mutex_);
    if (!IsPageAligned(va)) return svc_result::kInvalidAddress;
    if (size == 0 || !IsPageAligned(size)) return svc_result::kInvalidSize;
    if (!IsValidVaRange(va, size)) return svc_result::kInvalidMemoryRegion;
    if (HasPerm(perm, MemoryPermission::Write) && HasPerm(perm, MemoryPermission::Execute)) {
        return svc_result::kInvalidNewMemoryPerm;
    }

    VAddr cur = va;
    const VAddr end = va + size;
    while (cur < end) {
        const MappedRegion* reg = FindRegionLocked(cur);
        if (!reg || (reg->state != MemoryState::AliasCode && reg->state != MemoryState::AliasCodeData)) {
            return svc_result::kInvalidCurrentMemory;
        }
        cur = std::min(end, reg->base + reg->size);
    }

    const u64 num_pages = size >> abi::kPageShift;
    const bool valid = (perm != MemoryPermission::None);
    for (u64 i = 0; i < num_pages; ++i) {
        const VAddr page_va = va + (i << abi::kPageShift);
        const PAddr pa = ReadPte(page_va) & abi::kPteAddrMask;
        if (pa != 0) {
            SetPte(page_va, pa, perm, valid);
        }
    }

    MappedRegion upd{};
    upd.state = HasPerm(perm, MemoryPermission::Write)
        ? MemoryState::AliasCodeData
        : MemoryState::AliasCode;
    upd.permission = perm;
    UpdateRegionRangeLocked(va, size, &upd, true, true, false);
    return svc_result::kSuccess;
}

Result GuestMemory::UnmapCodeMemory(VAddr dst, VAddr src, u64 size) {
    std::lock_guard lock(mutex_);
    if (!IsPageAligned(dst) || !IsPageAligned(src)) return svc_result::kInvalidAddress;
    if (size == 0 || !IsPageAligned(size)) return svc_result::kInvalidSize;
    if (!IsValidVaRange(dst, size) || !IsValidVaRange(src, size)) {
        return svc_result::kInvalidCurrentMemory;
    }

    VAddr cur = dst;
    const VAddr dst_end = dst + size;
    while (cur < dst_end) {
        const MappedRegion* reg = FindRegionLocked(cur);
        if (!reg || (reg->state != MemoryState::AliasCode && reg->state != MemoryState::AliasCodeData)) {
            return svc_result::kInvalidCurrentMemory;
        }
        cur = std::min(dst_end, reg->base + reg->size);
    }

    const u64 num_pages = size >> abi::kPageShift;
    for (u64 i = 0; i < num_pages; ++i) {
        const PAddr dst_pa = ReadPte(dst + (i << abi::kPageShift)) & abi::kPteAddrMask;
        const PAddr src_pa = ReadPte(src + (i << abi::kPageShift)) & abi::kPteAddrMask;
        if (dst_pa == 0 || dst_pa != src_pa) {
            return svc_result::kInvalidMemoryRegion;
        }
    }

    Result r = UnmapPages(dst, size);
    if (r.IsFailure()) return r;

    for (u64 i = 0; i < num_pages; ++i) {
        const VAddr page_va = src + (i << abi::kPageShift);
        const PAddr src_pa = ReadPte(page_va) & abi::kPteAddrMask;
        SetPte(page_va, src_pa, MemoryPermission::ReadWrite, true);
    }
    MappedRegion src_upd{};
    src_upd.permission = MemoryPermission::ReadWrite;
    src_upd.attribute = MemoryAttribute::None;
    UpdateRegionRangeLocked(src, size, &src_upd, false, true, true);
    return svc_result::kSuccess;
}

Result GuestMemory::MapSharedMemory(VAddr va, const std::vector<PAddr>& phys_pages, MemoryPermission perm) {
    if (perm == MemoryPermission::DontCare) {
        perm = MemoryPermission::ReadWrite;
    }
    if (HasPerm(perm, MemoryPermission::Execute)) {
        return svc_result::kInvalidNewMemoryPerm;
    }
    return MapPhysicalPages(va, phys_pages, MemoryState::Shared, perm, MemoryAttribute::None);
}

Result GuestMemory::UnmapSharedMemory(VAddr va, const std::vector<PAddr>& phys_pages) {
    std::lock_guard lock(mutex_);
    u64 size = static_cast<u64>(phys_pages.size()) << abi::kPageShift;
    if (!IsPageAligned(va)) return svc_result::kInvalidAddress;
    if (size == 0) return svc_result::kInvalidSize;

    for (std::size_t i = 0; i < phys_pages.size(); ++i) {
        PAddr mapped_pa = ReadPte(va + (static_cast<u64>(i) << abi::kPageShift)) & abi::kPteAddrMask;
        if (mapped_pa != phys_pages[i]) {
            return svc_result::kInvalidMemoryRegion;
        }
    }
    return UnmapPages(va, size);
}

Result GuestMemory::LockTransferMemory(VAddr va, u64 size, MemoryPermission owner_perm, std::vector<PAddr>& out_pages) {
    std::lock_guard lock(mutex_);
    if (!IsPageAligned(va)) return svc_result::kInvalidAddress;
    if (size == 0 || !IsPageAligned(size)) return svc_result::kInvalidSize;
    if (!IsValidVaRange(va, size)) return svc_result::kInvalidCurrentMemory;
    if (HasPerm(owner_perm, MemoryPermission::Execute)) {
        return svc_result::kInvalidNewMemoryPerm;
    }

    VAddr cur = va;
    VAddr end = va + size;
    while (cur < end) {
        const MappedRegion* reg = FindRegionLocked(cur);
        if (!reg) return svc_result::kInvalidCurrentMemory;
        if ((reg->attribute & MemoryAttribute::Locked) != MemoryAttribute::None) {
            return svc_result::kInvalidCurrentMemory;
        }
        cur = std::min(end, reg->base + reg->size);
    }

    u64 num_pages = size >> abi::kPageShift;
    out_pages.resize(static_cast<std::size_t>(num_pages));
    bool valid = (owner_perm != MemoryPermission::None);
    for (u64 i = 0; i < num_pages; ++i) {
        VAddr page_va = va + (i << abi::kPageShift);
        if ((ReadPte(page_va) & kPteDemandZero) != 0) {
            if (!MaterializeDemandZeroLocked(page_va)) {
                return svc_result::kOutOfMemory;
            }
        }
        PAddr pa = ReadPte(page_va) & abi::kPteAddrMask;
        if (pa < abi::kGuestPhysAllocBase) return svc_result::kInvalidCurrentMemory;
        out_pages[static_cast<std::size_t>(i)] = pa;
        SetPte(page_va, pa, owner_perm, valid);
    }
    RetainPhysicalPages(out_pages);

    MappedRegion upd{};
    upd.state = MemoryState::Transfered;
    upd.permission = owner_perm;
    upd.attribute = MemoryAttribute::Locked;
    UpdateRegionRangeLocked(va, size, &upd, true, true, true);
    return svc_result::kSuccess;
}

Result GuestMemory::UnlockTransferMemory(VAddr va, u64 size) {
    std::lock_guard lock(mutex_);
    if (!IsPageAligned(va) || size == 0 || !IsPageAligned(size)) {
        return svc_result::kInvalidArgument;
    }
    u64 num_pages = size >> abi::kPageShift;
    std::vector<PAddr> pages;
    pages.reserve(static_cast<std::size_t>(num_pages));
    for (u64 i = 0; i < num_pages; ++i) {
        VAddr page_va = va + (i << abi::kPageShift);
        PAddr pa = ReadPte(page_va) & abi::kPteAddrMask;
        if (pa >= abi::kGuestPhysAllocBase) {
            pages.push_back(pa);
            SetPte(page_va, pa, MemoryPermission::ReadWrite, true);
        }
    }
    MappedRegion upd{};
    upd.state = MemoryState::Normal;
    upd.permission = MemoryPermission::ReadWrite;
    upd.attribute = MemoryAttribute::None;
    UpdateRegionRangeLocked(va, size, &upd, true, true, true);
    ReleasePhysicalPages(pages);
    return svc_result::kSuccess;
}

Result GuestMemory::QueryMemory(VAddr va, MemoryInfo& out_info, u32& out_page_info) const {
    std::lock_guard lock(mutex_);
    out_page_info = 0;
    out_info = {};

    if (va >= abi::kVaSize) {
        out_info.base_address = abi::kVaSize;
        out_info.size = static_cast<u64>(0) - abi::kVaSize;
        out_info.state = static_cast<u32>(MemoryState::Inaccessible);
        out_info.attribute = 0;
        out_info.permission = static_cast<u32>(MemoryPermission::None);
        return svc_result::kSuccess;
    }

    auto it = regions_.upper_bound(va);
    if (it != regions_.begin()) {
        auto prev = std::prev(it);
        const MappedRegion& r = prev->second;
        if (va >= r.base && va < r.base + r.size) {
            out_info.base_address = r.base;
            out_info.size = r.size;
            out_info.state = static_cast<u32>(r.state);
            out_info.attribute = static_cast<u32>(r.attribute);
            out_info.permission = static_cast<u32>(r.permission);
            out_info.ipc_count = r.ipc_count;
            out_info.device_count = r.device_count;
            return svc_result::kSuccess;
        }
        // Free gap between prev and it
        VAddr gap_start = r.base + r.size;
        VAddr gap_end = (it != regions_.end()) ? it->first : abi::kVaSize;
        out_info.base_address = gap_start;
        out_info.size = gap_end - gap_start;
        out_info.state = static_cast<u32>(MemoryState::Free);
        return svc_result::kSuccess;
    }

    // Free gap from 0 to first mapped region (or kVaSize)
    VAddr gap_end = (it != regions_.end()) ? it->first : abi::kVaSize;
    out_info.base_address = 0;
    out_info.size = gap_end;
    out_info.state = static_cast<u32>(MemoryState::Free);
    return svc_result::kSuccess;
}

Result GuestMemory::FindFreeRange(VAddr region_base, u64 region_size, u64 size, u64 align, VAddr& out_va) const {
    std::lock_guard lock(mutex_);
    if (size == 0 || !IsPageAligned(size)) return svc_result::kInvalidSize;
    if (align < abi::kPageSize) align = abi::kPageSize;

    auto align_up = [align](VAddr v) {
        return (v + align - 1) & ~(align - 1);
    };

    VAddr reg_end = region_base + region_size;
    VAddr cand = align_up(region_base);

    auto it = regions_.lower_bound(region_base);
    if (it != regions_.begin()) {
        auto prev = std::prev(it);
        if (prev->second.base + prev->second.size > cand) {
            cand = align_up(prev->second.base + prev->second.size);
        }
    }

    while (cand + size <= reg_end) {
        if (it == regions_.end() || cand + size <= it->first) {
            out_va = cand;
            return svc_result::kSuccess;
        }
        VAddr r_end = it->second.base + it->second.size;
        if (r_end > cand) {
            cand = align_up(r_end);
        }
        ++it;
    }

    return svc_result::kOutOfAddressSpace;
}

bool GuestMemory::Translate(VAddr va, PAddr& out_pa, u64 required_pte_bits) const {
    if (va >= abi::kVaSize) return false;
    u64 pte = __atomic_load_n(&pt_[va >> abi::kPageShift], __ATOMIC_ACQUIRE);
    if ((pte & required_pte_bits) != required_pte_bits) return false;
    PAddr pa = (pte & abi::kPteAddrMask) | (va & abi::kPageMask);
    if (pa >= ram_size_) return false;
    out_pa = pa;
    return true;
}

bool GuestMemory::TranslateWritable(VAddr va, PAddr& out_pa) {
    if (Translate(va, out_pa, abi::kPteValid | abi::kPteWrite)) {
        return true;
    }
    if (va < abi::kVaSize && (ReadPte(va) & kPteDemandZero) != 0) {
        std::lock_guard lock(mutex_);
        if (MaterializeDemandZeroLocked(va) &&
            Translate(va, out_pa, abi::kPteValid | abi::kPteWrite)) {
            return true;
        }
    }
    return false;
}

bool GuestMemory::AtomicLoadU32(VAddr va, u32& out) const {
    if ((va & 3ULL) != 0) {
        return ReadBytes(va, &out, sizeof(u32));
    }
    PAddr pa = 0;
    if (!Translate(va, pa, abi::kPteValid | abi::kPteRead)) {
        return false;
    }
    if (pa + sizeof(u32) > ram_size_) return false;
    out = __atomic_load_n(reinterpret_cast<const u32*>(ram_ + pa), __ATOMIC_ACQUIRE);
    return true;
}

bool GuestMemory::AtomicStoreU32(VAddr va, u32 val) {
    if ((va & 3ULL) != 0) {
        return WriteBytes(va, &val, sizeof(u32));
    }
    PAddr pa = 0;
    if (!TranslateWritable(va, pa) || pa + sizeof(u32) > ram_size_) {
        return false;
    }
    __atomic_store_n(reinterpret_cast<u32*>(ram_ + pa), val, __ATOMIC_RELEASE);
    global_write_epoch_.fetch_add(1, std::memory_order_release);
    return true;
}

bool GuestMemory::AtomicCasU32(VAddr va, u32& expected, u32 desired) {
    if ((va & 3ULL) != 0) {
        std::lock_guard lock(excl_stripes_[(va >> 6) & kExclStripeMask]);
        u32 cur = 0;
        if (!ReadBytes(va, &cur, sizeof(u32))) return false;
        if (cur != expected) {
            expected = cur;
            return false;
        }
        return WriteBytes(va, &desired, sizeof(u32));
    }
    PAddr pa = 0;
    if (!TranslateWritable(va, pa) || pa + sizeof(u32) > ram_size_) {
        return false;
    }
    const bool ok = __atomic_compare_exchange_n(
        reinterpret_cast<u32*>(ram_ + pa),
        &expected,
        desired,
        /*weak=*/false,
        __ATOMIC_ACQ_REL,
        __ATOMIC_ACQUIRE);
    if (ok) {
        global_write_epoch_.fetch_add(1, std::memory_order_release);
    }
    return ok;
}

bool GuestMemory::ReadBytes(VAddr va, void* dst, u64 size) const {
    if (size == 0) return true;
    u8* out = static_cast<u8*>(dst);
    u64 remaining = size;
    VAddr cur = va;
    while (remaining > 0) {
        PAddr pa = 0;
        if (!Translate(cur, pa, abi::kPteValid | abi::kPteRead)) {
            return false;
        }
        u64 page_rem = abi::kPageSize - (cur & abi::kPageMask);
        u64 chunk = std::min(remaining, page_rem);
        std::memcpy(out, ram_ + pa, static_cast<std::size_t>(chunk));
        out += chunk;
        cur += chunk;
        remaining -= chunk;
    }
    return true;
}

bool GuestMemory::HashBytes(VAddr va, u64 size, u64& out) const {
    ContentHash hash;
    for (u64 pos = 0; pos < size;) {
        const VAddr cur = va + pos;
        PAddr pa = 0;
        if (!Translate(cur, pa, abi::kPteValid | abi::kPteRead)) return false;
        const u64 chunk = std::min(size - pos, abi::kPageSize - (cur & abi::kPageMask));
        hash.Add(ram_ + pa, static_cast<std::size_t>(chunk));
        pos += chunk;
    }
    out = hash.Value();
    return true;
}

bool GuestMemory::CanSkipZeroWrite(VAddr va, const u8* src, u64 size) {
    if (src[0] != 0 || std::memcmp(src, src + 1, static_cast<std::size_t>(size - 1)) != 0) return false;
    const u64 page = va >> abi::kPageShift;
    std::atomic<u64>& entry = zero_writes_[page % zero_writes_.size()];
    u64 seen = entry.load(std::memory_order_relaxed);
    if ((seen >> 16) != page) {
        // The first write to a page checks that writing is allowed at all
        std::lock_guard lock(mutex_);
        const MappedRegion* reg = FindRegionLocked(va);
        if (!reg || !HasPerm(reg->permission, MemoryPermission::Write)) return false;
        seen = page << 16;
    }
    if ((seen & 0xFFFF) >= kMaxSkippedZeroWrites) return false;
    entry.store(seen + 1, std::memory_order_relaxed);
    return true;
}

bool GuestMemory::WriteBytes(VAddr va, const void* src, u64 size) {
    if (size == 0) return true;
    const u8* in = static_cast<const u8*>(src);
    u64 remaining = size;
    VAddr cur = va;
    while (remaining > 0) {
        PAddr pa = 0;
        if (!Translate(cur, pa, abi::kPteValid | abi::kPteWrite)) {
            if (cur < abi::kVaSize && (ReadPte(cur) & kPteDemandZero) != 0) {
                const u64 chunk = std::min(remaining, abi::kPageSize - (cur & abi::kPageMask));
                if (CanSkipZeroWrite(cur, in, chunk)) {
                    in += chunk;
                    cur += chunk;
                    remaining -= chunk;
                    continue;
                }
                std::lock_guard lock(mutex_);
                if (!MaterializeDemandZeroLocked(cur) ||
                    !Translate(cur, pa, abi::kPteValid | abi::kPteWrite)) {
                    return false;
                }
            } else {
                return false;
            }
        }
        u64 page_rem = abi::kPageSize - (cur & abi::kPageMask);
        u64 chunk = std::min(remaining, page_rem);
        std::memcpy(ram_ + pa, in, static_cast<std::size_t>(chunk));
        in += chunk;
        cur += chunk;
        remaining -= chunk;
    }
    global_write_epoch_.fetch_add(1, std::memory_order_release);
    return true;
}

bool GuestMemory::ZeroBytes(VAddr va, u64 size) {
    if (size == 0) return true;
    u64 remaining = size;
    VAddr cur = va;
    while (remaining > 0) {
        u64 page_rem = abi::kPageSize - (cur & abi::kPageMask);
        u64 chunk = std::min(remaining, page_rem);
        PAddr pa = 0;
        if (!Translate(cur, pa, abi::kPteValid | abi::kPteWrite)) {
            if (cur < abi::kVaSize && (ReadPte(cur) & kPteDemandZero) != 0) {
                // Already zeroed — skip materializing!
                cur += chunk;
                remaining -= chunk;
                continue;
            }
            return false;
        }
        std::memset(ram_ + pa, 0, static_cast<std::size_t>(chunk));
        cur += chunk;
        remaining -= chunk;
    }
    global_write_epoch_.fetch_add(1, std::memory_order_release);
    return true;
}

bool GuestMemory::ReadCString(VAddr va, std::string& out, u64 max_len) const {
    out.clear();
    for (u64 i = 0; i < max_len; ++i) {
        u8 ch = 0;
        if (!ReadBytes(va + i, &ch, 1)) {
            return false;
        }
        if (ch == 0) {
            return true;
        }
        out.push_back(static_cast<char>(ch));
    }
    return true;
}

u64 GuestMemory::MemReadSlow(abi::CpuContext* ctx, VAddr va, u32 size) {
    if (size == 0 || size > 8) {
        if (ctx) ctx->halt_reason = static_cast<u32>(abi::HaltReason::MemFault);
        return 0;
    }
    u64 val = 0;
    if (!ReadBytes(va, &val, size)) {
        if (ctx) ctx->halt_reason = static_cast<u32>(abi::HaltReason::MemFault);
        return 0;
    }
    return val;
}

void GuestMemory::MemWriteSlow(abi::CpuContext* ctx, VAddr va, u64 val, u32 size) {
    if (size == 0 || size > 8) {
        if (ctx) ctx->halt_reason = static_cast<u32>(abi::HaltReason::MemFault);
        return;
    }
    if (!WriteBytes(va, &val, size)) {
        if (ctx) ctx->halt_reason = static_cast<u32>(abi::HaltReason::MemFault);
    }
}

U128 GuestMemory::MemRead128(abi::CpuContext* ctx, VAddr va) {
    U128 val{};
    if (!ReadBytes(va, &val, sizeof(val))) {
        if (ctx) ctx->halt_reason = static_cast<u32>(abi::HaltReason::MemFault);
        return {};
    }
    return val;
}

void GuestMemory::MemWrite128(abi::CpuContext* ctx, VAddr va, U128 val) {
    if (!WriteBytes(va, &val, sizeof(val))) {
        if (ctx) ctx->halt_reason = static_cast<u32>(abi::HaltReason::MemFault);
    }
}

u64 GuestMemory::ExclRead(abi::CpuContext* ctx, VAddr va, u32 size) {
    if (size == 0 || size > 8) {
        if (ctx) ctx->halt_reason = static_cast<u32>(abi::HaltReason::MemFault);
        return 0;
    }
    const bool aligned_atomic =
        (size == 1 || size == 2 || size == 4 || size == 8) &&
        ((va & static_cast<VAddr>(size - 1u)) == 0);

    u64 val = 0;
    if (aligned_atomic) {
        PAddr pa = 0;
        if (!Translate(va, pa, abi::kPteValid | abi::kPteRead) || pa + size > ram_size_) {
            if (ctx) ctx->halt_reason = static_cast<u32>(abi::HaltReason::MemFault);
            return 0;
        }
        switch (size) {
            case 1: val = __atomic_load_n(reinterpret_cast<const u8*>(ram_ + pa), __ATOMIC_ACQUIRE); break;
            case 2: val = __atomic_load_n(reinterpret_cast<const u16*>(ram_ + pa), __ATOMIC_ACQUIRE); break;
            case 4: val = __atomic_load_n(reinterpret_cast<const u32*>(ram_ + pa), __ATOMIC_ACQUIRE); break;
            case 8: val = __atomic_load_n(reinterpret_cast<const u64*>(ram_ + pa), __ATOMIC_ACQUIRE); break;
        }
    } else {
        std::lock_guard lock(excl_stripes_[(va >> 6) & kExclStripeMask]);
        if (!ReadBytes(va, &val, size)) {
            if (ctx) ctx->halt_reason = static_cast<u32>(abi::HaltReason::MemFault);
            return 0;
        }
    }
    if (ctx) {
        ctx->exclusive_addr = va;
        ctx->exclusive_val_lo = val;
        ctx->exclusive_val_hi = 0;
        ctx->exclusive_state = 1;
    }
    return val;
}

u32 GuestMemory::ExclWrite(abi::CpuContext* ctx, VAddr va, u64 val, u32 size) {
    if (!ctx || ctx->exclusive_state == 0 || ctx->exclusive_addr != va) {
        if (ctx) ctx->exclusive_state = 0;
        return 1;  // fail
    }
    const u64 expected_val = ctx->exclusive_val_lo;
    ctx->exclusive_state = 0;

    if (size == 0 || size > 8) {
        ctx->halt_reason = static_cast<u32>(abi::HaltReason::MemFault);
        return 1;
    }

    const bool aligned_atomic =
        (size == 1 || size == 2 || size == 4 || size == 8) &&
        ((va & static_cast<VAddr>(size - 1u)) == 0);

    if (aligned_atomic) {
        PAddr pa = 0;
        if (!TranslateWritable(va, pa) || pa + size > ram_size_) {
            ctx->halt_reason = static_cast<u32>(abi::HaltReason::MemFault);
            return 1;
        }
        bool ok = false;
        switch (size) {
            case 1: {
                u8 exp = static_cast<u8>(expected_val);
                ok = __atomic_compare_exchange_n(
                    reinterpret_cast<u8*>(ram_ + pa), &exp, static_cast<u8>(val),
                    false, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE);
                break;
            }
            case 2: {
                u16 exp = static_cast<u16>(expected_val);
                ok = __atomic_compare_exchange_n(
                    reinterpret_cast<u16*>(ram_ + pa), &exp, static_cast<u16>(val),
                    false, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE);
                break;
            }
            case 4: {
                u32 exp = static_cast<u32>(expected_val);
                ok = __atomic_compare_exchange_n(
                    reinterpret_cast<u32*>(ram_ + pa), &exp, static_cast<u32>(val),
                    false, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE);
                break;
            }
            case 8: {
                u64 exp = expected_val;
                ok = __atomic_compare_exchange_n(
                    reinterpret_cast<u64*>(ram_ + pa), &exp, val,
                    false, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE);
                break;
            }
        }
        if (ok) {
            global_write_epoch_.fetch_add(1, std::memory_order_release);
            return 0;  // success (ARM STXR convention: 0 = succeeded)
        }
        return 1;  // contended
    }

    // Unaligned fallback: materialize any demand-zero page(s) before acquiring stripe leaf lock
    PAddr pa_first = 0;
    PAddr pa_last = 0;
    if (!TranslateWritable(va, pa_first) || !TranslateWritable(va + size - 1, pa_last)) {
        ctx->halt_reason = static_cast<u32>(abi::HaltReason::MemFault);
        return 1;
    }
    std::lock_guard lock(excl_stripes_[(va >> 6) & kExclStripeMask]);
    u64 current = 0;
    if (!ReadBytes(va, &current, size)) {
        ctx->halt_reason = static_cast<u32>(abi::HaltReason::MemFault);
        return 1;
    }
    if (current != expected_val) {
        return 1;  // contended
    }
    if (!WriteBytes(va, &val, size)) {
        ctx->halt_reason = static_cast<u32>(abi::HaltReason::MemFault);
        return 1;
    }
    return 0;
}

U128 GuestMemory::ExclRead128(abi::CpuContext* ctx, VAddr va) {
    std::lock_guard lock(excl_stripes_[(va >> 6) & kExclStripeMask]);
    U128 val{};
    if (!ReadBytes(va, &val, sizeof(val))) {
        if (ctx) ctx->halt_reason = static_cast<u32>(abi::HaltReason::MemFault);
        return {};
    }
    if (ctx) {
        ctx->exclusive_addr = va;
        ctx->exclusive_val_lo = val.lo;
        ctx->exclusive_val_hi = val.hi;
        ctx->exclusive_state = 1;
    }
    return val;
}

u32 GuestMemory::ExclWrite128(abi::CpuContext* ctx, VAddr va, u64 lo, u64 hi) {
    if (!ctx || ctx->exclusive_state == 0 || ctx->exclusive_addr != va) {
        if (ctx) ctx->exclusive_state = 0;
        return 1;
    }
    const u64 exp_lo = ctx->exclusive_val_lo;
    const u64 exp_hi = ctx->exclusive_val_hi;
    ctx->exclusive_state = 0;

    // Materialize any demand-zero page(s) before taking stripe leaf lock
    PAddr pa_first = 0;
    PAddr pa_last = 0;
    if (!TranslateWritable(va, pa_first) || !TranslateWritable(va + sizeof(U128) - 1, pa_last)) {
        ctx->halt_reason = static_cast<u32>(abi::HaltReason::MemFault);
        return 1;
    }
    std::lock_guard lock(excl_stripes_[(va >> 6) & kExclStripeMask]);
    U128 current{};
    if (!ReadBytes(va, &current, sizeof(current))) {
        ctx->halt_reason = static_cast<u32>(abi::HaltReason::MemFault);
        return 1;
    }
    if (current.lo != exp_lo || current.hi != exp_hi) {
        return 1;
    }
    U128 next{lo, hi};
    if (!WriteBytes(va, &next, sizeof(next))) {
        ctx->halt_reason = static_cast<u32>(abi::HaltReason::MemFault);
        return 1;
    }
    return 0;
}

void GuestMemory::ExclClear(abi::CpuContext* ctx) {
    if (ctx) {
        ctx->exclusive_state = 0;
    }
}

}  // namespace wasmnx::runtime
