#include "video/nvmap.hpp"

#include <algorithm>
#include <cstring>

namespace wasmnx::video {

namespace {

constexpr u32 kPageSize = 0x1000u;

u32 AlignUpU32(u32 value, u32 align) {
    return (value + (align - 1u)) & ~(align - 1u);
}

}  // namespace

// ============================================================================
// DeviceMemoryMapper
// ============================================================================
DeviceMemoryMapper::DeviceMemoryMapper(GuestReadFn read_fn, GuestWriteFn write_fn)
    : read_fn_(std::move(read_fn)), write_fn_(std::move(write_fn)) {}

void DeviceMemoryMapper::SetGuestCallbacks(GuestReadFn read_fn, GuestWriteFn write_fn) {
    std::lock_guard lock(mutex_);
    read_fn_ = std::move(read_fn);
    write_fn_ = std::move(write_fn);
}

u32 DeviceMemoryMapper::MapIova(VAddr guest_va, u32 size) {
    if (guest_va == 0 || size == 0) return 0;
    std::lock_guard lock(mutex_);
    const u32 aligned_size = AlignUpU32(size, kPageSize);
    for (const auto& m : mappings_) {
        if (m.guest_va == guest_va && m.size >= aligned_size && m.iova_base <= 0xFFFFFFFFULL) {
            return static_cast<u32>(m.iova_base);
        }
    }
    if (static_cast<u64>(next_iova_) + aligned_size > kIovaLimit) {
        return 0;
    }
    const u32 assigned = next_iova_;
    next_iova_ += aligned_size;
    mappings_.push_back(IovaRange{assigned, aligned_size, guest_va});
    return assigned;
}

void DeviceMemoryMapper::MapFixedIova(u64 iova, VAddr guest_va, u64 size) {
    if (size == 0) return;
    std::lock_guard lock(mutex_);
    for (auto& m : mappings_) {
        if (m.iova_base == iova) {
            m.guest_va = guest_va;
            m.size = size;
            return;
        }
    }
    mappings_.push_back(IovaRange{iova, size, guest_va});
}

void DeviceMemoryMapper::UnmapIova(u64 iova) {
    std::lock_guard lock(mutex_);
    mappings_.erase(
        std::remove_if(mappings_.begin(), mappings_.end(),
                       [iova](const IovaRange& r) { return r.iova_base == iova; }),
        mappings_.end());
}

VAddr DeviceMemoryMapper::ResolveIovaToGuestVa(u64 device_addr) const {
    if (device_addr == 0) return 0;
    std::lock_guard lock(mutex_);
    for (auto it = mappings_.rbegin(); it != mappings_.rend(); ++it) {
        if (device_addr >= it->iova_base && device_addr < it->iova_base + it->size) {
            return it->guest_va + (device_addr - it->iova_base);
        }
    }
    // Direct guest VA passthrough
    return device_addr;
}

bool DeviceMemoryMapper::ReadDeviceBytes(u64 device_addr, void* dst, std::size_t size) const {
    if (!dst || size == 0) return size == 0;
    GuestReadFn fn;
    const VAddr guest_va = ResolveIovaToGuestVa(device_addr);
    {
        std::lock_guard lock(mutex_);
        fn = read_fn_;
    }
    if (!fn || guest_va == 0) return false;
    return fn(guest_va, dst, size);
}

bool DeviceMemoryMapper::WriteDeviceBytes(u64 device_addr, const void* src, std::size_t size) const {
    if (!src || size == 0) return size == 0;
    GuestWriteFn fn;
    const VAddr guest_va = ResolveIovaToGuestVa(device_addr);
    {
        std::lock_guard lock(mutex_);
        fn = write_fn_;
    }
    if (!fn || guest_va == 0) return false;
    return fn(guest_va, src, size);
}

// ============================================================================
// NvMapManager
// ============================================================================
NvMapManager::NvMapManager(DeviceMemoryMapper& mapper) : mapper_(mapper) {}

i32 NvMapManager::RegisterPreallocatedBuffer(VAddr guest_va, u32 size, u32 align) {
    if (guest_va == 0 || size == 0) return 0;
    std::lock_guard lock(mutex_);
    const u32 aligned = AlignUpU32(size, kPageSize);
    const i32 handle = next_handle_++;
    NvMapEntry entry{};
    entry.handle = handle;
    entry.id = handle;
    entry.guest_va = guest_va;
    entry.size = aligned;
    entry.align = std::max(align, kPageSize);
    entry.kind = 0xFEu;  // Generic_16BX2 (Tegra block-linear)
    entry.refcount = 2;  // System-pinned so guest Free() never removes the shared buffer
    entry.allocated = true;
    entries_[handle] = entry;
    return handle;
}

u32 NvMapManager::Create(u32 size, i32& out_handle) {
    if (size == 0) {
        out_handle = 0;
        return kNvResultInvalidValue;
    }
    std::lock_guard lock(mutex_);
    const u32 aligned = AlignUpU32(size, kPageSize);
    const i32 handle = next_handle_++;
    NvMapEntry entry{};
    entry.handle = handle;
    entry.id = handle;
    entry.size = aligned;
    entry.align = kPageSize;
    entry.refcount = 1;
    entries_[handle] = entry;
    out_handle = handle;
    return kNvResultSuccess;
}

u32 NvMapManager::FromId(i32 id, i32& out_handle) {
    std::lock_guard lock(mutex_);
    auto it = entries_.find(id);
    if (it == entries_.end()) {
        out_handle = 0;
        return kNvResultInvalidValue;
    }
    it->second.refcount += 1;
    out_handle = it->second.handle;
    return kNvResultSuccess;
}

u32 NvMapManager::Alloc(i32 handle, i32 /*heap_mask*/, i32 flags, i32 align, i64 kind, VAddr address) {
    std::lock_guard lock(mutex_);
    auto it = entries_.find(handle);
    if (it == entries_.end()) {
        return kNvResultInvalidValue;
    }
    u32 ualign = static_cast<u32>(align);
    if (ualign != 0 && (ualign & (ualign - 1u)) != 0) {
        return kNvResultInvalidValue;
    }
    if (ualign < kPageSize) {
        ualign = kPageSize;
    }
    if (!it->second.allocated) {
        if (address == 0) {
            return kNvResultInsufficientMem;
        }
        it->second.allocated = true;
        it->second.guest_va = address;
        it->second.align = ualign;
        it->second.flags = flags;
        it->second.kind = static_cast<u8>(kind & 0xFF);
        it->second.size = AlignUpU32(it->second.size, kPageSize);
    }
    return kNvResultSuccess;
}

u32 NvMapManager::Free(i32 handle, VAddr& out_addr, u32& out_size, i32& out_flags) {
    std::lock_guard lock(mutex_);
    auto it = entries_.find(handle);
    if (it == entries_.end()) {
        return kNvResultInvalidValue;
    }
    out_size = it->second.size;
    if (it->second.refcount > 1) {
        it->second.refcount -= 1;
        out_addr = 0;
        out_flags = 1;  // FlagNotFreedYet
    } else {
        out_addr = it->second.guest_va;
        out_flags = 0;
        if (it->second.dma_iova != 0) {
            mapper_.UnmapIova(it->second.dma_iova);
        }
        entries_.erase(it);
    }
    return kNvResultSuccess;
}

u32 NvMapManager::Param(i32 handle, NvMapHandleParam param, i32& out_result) const {
    std::lock_guard lock(mutex_);
    auto it = entries_.find(handle);
    if (it == entries_.end()) {
        return kNvResultInvalidValue;
    }
    switch (param) {
        case NvMapHandleParam::Size:
            out_result = static_cast<i32>(it->second.size);
            return kNvResultSuccess;
        case NvMapHandleParam::Align:
            out_result = static_cast<i32>(it->second.align);
            return kNvResultSuccess;
        case NvMapHandleParam::Heap:
            out_result = 0x40000000;
            return kNvResultSuccess;
        case NvMapHandleParam::Kind:
            out_result = static_cast<i32>(it->second.kind);
            return kNvResultSuccess;
        case NvMapHandleParam::Compr:
            out_result = 0;
            return kNvResultSuccess;
        default:
            return kNvResultInvalidValue;
    }
}

u32 NvMapManager::GetId(i32 handle, i32& out_id) const {
    std::lock_guard lock(mutex_);
    auto it = entries_.find(handle);
    if (it == entries_.end()) {
        out_id = 0;
        return kNvResultInvalidValue;
    }
    out_id = it->second.id;
    return kNvResultSuccess;
}

bool NvMapManager::GetEntry(i32 handle_or_id, NvMapEntry& out) const {
    std::lock_guard lock(mutex_);
    auto it = entries_.find(handle_or_id);
    if (it == entries_.end()) return false;
    out = it->second;
    return true;
}

u32 NvMapManager::EnsureMappedIova(i32 handle_or_id) {
    VAddr va = 0;
    u32 size = 0;
    {
        std::lock_guard lock(mutex_);
        auto it = entries_.find(handle_or_id);
        if (it == entries_.end()) return 0;
        if (it->second.dma_iova != 0) return it->second.dma_iova;
        if (it->second.guest_va == 0 || it->second.size == 0) return 0;
        va = it->second.guest_va;
        size = it->second.size;
    }
    const u32 iova = mapper_.MapIova(va, size);
    if (iova != 0) {
        std::lock_guard lock(mutex_);
        if (auto it = entries_.find(handle_or_id); it != entries_.end()) {
            it->second.dma_iova = iova;
        }
    }
    return iova;
}

bool NvMapManager::ResolveHandleOffset(i32 handle_or_id, u64 offset, VAddr& out_guest_va) const {
    std::lock_guard lock(mutex_);
    auto it = entries_.find(handle_or_id);
    if (it == entries_.end() || it->second.guest_va == 0) return false;
    out_guest_va = it->second.guest_va + offset;
    return true;
}

u32 NvMapManager::HandleIoctl(u32 ioctl_cmd, u8* args, std::size_t args_size) {
    const u32 type = (ioctl_cmd >> 8) & 0xFFu;
    const u32 nr = ioctl_cmd & 0xFFu;
    if (type != kNvMapIocMagic) {
        return kNvResultNotSupported;
    }

    switch (nr) {
        case 0x01: {  // Create
            if (args_size < sizeof(NvMapCreateArgs)) return kNvResultInvalidSize;
            NvMapCreateArgs a{};
            std::memcpy(&a, args, sizeof(a));
            const u32 res = Create(a.size, a.handle);
            std::memcpy(args, &a, sizeof(a));
            return res;
        }
        case 0x03: {  // FromId
            if (args_size < sizeof(NvMapFromIdArgs)) return kNvResultInvalidSize;
            NvMapFromIdArgs a{};
            std::memcpy(&a, args, sizeof(a));
            const u32 res = FromId(a.id, a.handle);
            std::memcpy(args, &a, sizeof(a));
            return res;
        }
        case 0x04: {  // Alloc
            if (args_size < sizeof(NvMapAllocArgs)) return kNvResultInvalidSize;
            NvMapAllocArgs a{};
            std::memcpy(&a, args, sizeof(a));
            const u32 res = Alloc(a.handle, a.heap_mask, a.flags, a.align, a.kind, a.address);
            if (static_cast<u32>(a.align) < kPageSize) a.align = static_cast<i32>(kPageSize);
            std::memcpy(args, &a, sizeof(a));
            return res;
        }
        case 0x05: {  // Free
            if (args_size < sizeof(NvMapFreeArgs)) return kNvResultInvalidSize;
            NvMapFreeArgs a{};
            std::memcpy(&a, args, sizeof(a));
            const u32 res = Free(a.handle, a.address, a.size, a.flags);
            std::memcpy(args, &a, sizeof(a));
            return res;
        }
        case 0x09: {  // Param
            if (args_size < sizeof(NvMapParamArgs)) return kNvResultInvalidSize;
            NvMapParamArgs a{};
            std::memcpy(&a, args, sizeof(a));
            const u32 res = Param(a.handle, static_cast<NvMapHandleParam>(a.param), a.result);
            std::memcpy(args, &a, sizeof(a));
            return res;
        }
        case 0x0A: {  // Duplicate (treat like FromId refcount bump)
            if (args_size < sizeof(NvMapFromIdArgs)) return kNvResultInvalidSize;
            NvMapFromIdArgs a{};
            std::memcpy(&a, args, sizeof(a));
            const u32 res = FromId(a.id != 0 ? a.id : a.handle, a.handle);
            std::memcpy(args, &a, sizeof(a));
            return res;
        }
        case 0x0E: {  // GetId
            if (args_size < sizeof(NvMapGetIdArgs)) return kNvResultInvalidSize;
            NvMapGetIdArgs a{};
            std::memcpy(&a, args, sizeof(a));
            const u32 res = GetId(a.handle, a.id);
            std::memcpy(args, &a, sizeof(a));
            return res;
        }
        default:
            return kNvResultNotSupported;
    }
}

}  // namespace wasmnx::video
