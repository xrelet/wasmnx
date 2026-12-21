#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <mutex>
#include <unordered_map>
#include <vector>

#include "common/types.hpp"

namespace wasmnx::video {

// Standard Switch /dev/nvmap ioctl codes (type = 0x01)
inline constexpr u32 kNvMapIocMagic     = 0x01u;
inline constexpr u32 kNvMapIocCreate    = 0xC0080101u;
inline constexpr u32 kNvMapIocFromId    = 0xC0080103u;
inline constexpr u32 kNvMapIocAlloc     = 0xC0200104u;
inline constexpr u32 kNvMapIocFree      = 0xC0180105u;
inline constexpr u32 kNvMapIocParam     = 0xC00C0109u;
inline constexpr u32 kNvMapIocDuplicate = 0xC008010Au;
inline constexpr u32 kNvMapIocGetId     = 0xC008010Eu;

// NvResult error codes returned by nvdrv ioctls
inline constexpr u32 kNvResultSuccess        = 0x00000000u;
inline constexpr u32 kNvResultNotImplemented = 0x00000001u;
inline constexpr u32 kNvResultNotSupported   = 0x00000002u;
inline constexpr u32 kNvResultNotInitialized = 0x00000003u;
inline constexpr u32 kNvResultInvalidParam   = 0x00000004u;
inline constexpr u32 kNvResultTimeout        = 0x00000005u;
inline constexpr u32 kNvResultInsufficientMem = 0x00000006u;
inline constexpr u32 kNvResultInvalidSize    = 0x00030006u;
inline constexpr u32 kNvResultInvalidValue   = 0x0003000Bu;

enum class NvMapHandleParam : u32 {
    Size  = 1,
    Align = 2,
    Base  = 3,
    Heap  = 4,
    Kind  = 5,
    Compr = 6,
};

struct NvMapCreateArgs {
    u32 size = 0;
    i32 handle = 0;
};
static_assert(sizeof(NvMapCreateArgs) == 0x08);

struct NvMapFromIdArgs {
    i32 id = 0;
    i32 handle = 0;
};
static_assert(sizeof(NvMapFromIdArgs) == 0x08);

struct NvMapAllocArgs {
    i32 handle = 0;
    i32 heap_mask = 0;
    i32 flags = 0;
    i32 align = 0;
    i64 kind = 0;
    u64 address = 0;
};
static_assert(sizeof(NvMapAllocArgs) == 0x20);

struct NvMapFreeArgs {
    i32 handle = 0;
    i32 padding = 0;
    u64 address = 0;
    u32 size = 0;
    i32 flags = 0;
};
static_assert(sizeof(NvMapFreeArgs) == 0x18);

struct NvMapParamArgs {
    i32 handle = 0;
    u32 param = 0;
    i32 result = 0;
};
static_assert(sizeof(NvMapParamArgs) == 0x0C);

struct NvMapGetIdArgs {
    i32 id = 0;
    i32 handle = 0;
};
static_assert(sizeof(NvMapGetIdArgs) == 0x08);

struct NvMapEntry {
    i32 handle = 0;
    i32 id = 0;
    VAddr guest_va = 0;
    u32 size = 0;
    u32 align = 0x1000u;
    i32 flags = 0;
    u8 kind = 0;
    u32 refcount = 1;
    bool allocated = false;
    u32 dma_iova = 0;  // 32-bit Host1x/SMMU IOVA assigned by MapCommandBuffer
};

// Lightweight Host1x/NVDEC/VIC SMMU / IOVA -> Guest VA mapper with direct VA passthrough
class DeviceMemoryMapper {
public:
    using GuestReadFn = std::function<bool(VAddr guest_va, void* dst, std::size_t size)>;
    using GuestWriteFn = std::function<bool(VAddr guest_va, const void* src, std::size_t size)>;

    // Host1x 32-bit SMMU IOVA range (disjoint from Switch code/alias/heap/stack/tls regions)
    static constexpr u32 kIovaBase  = 0x20000000u;
    static constexpr u32 kIovaLimit = 0xF0000000u;

    DeviceMemoryMapper() = default;
    explicit DeviceMemoryMapper(GuestReadFn read_fn, GuestWriteFn write_fn = {});

    void SetGuestCallbacks(GuestReadFn read_fn, GuestWriteFn write_fn = {});

    // Map a guest VA range into 32-bit Host1x IOVA space; returns assigned IOVA (0 on failure).
    u32 MapIova(VAddr guest_va, u32 size);
    // Explicitly map a specific device IOVA -> guest VA range (useful for tests & custom relocs).
    void MapFixedIova(u64 iova, VAddr guest_va, u64 size);
    void UnmapIova(u64 iova);

    // Resolve a 64-bit Host1x device address (e.g., reg_offset << 8) to a guest VA.
    // Falls back to direct VA passthrough if no IOVA mapping matches.
    VAddr ResolveIovaToGuestVa(u64 device_addr) const;

    // Convenience helper for Tegra NVDEC/VIC 32-bit shifted offsets (offset << 8)
    VAddr ResolveShiftedOffset(u32 reg_offset) const {
        return ResolveIovaToGuestVa(static_cast<u64>(reg_offset) << 8);
    }

    bool ReadDeviceBytes(u64 device_addr, void* dst, std::size_t size) const;
    bool WriteDeviceBytes(u64 device_addr, const void* src, std::size_t size) const;

    template <typename T>
    bool ReadDeviceStruct(u64 device_addr, T& out) const {
        return ReadDeviceBytes(device_addr, &out, sizeof(T));
    }

    template <typename T>
    bool ReadShiftedStruct(u32 reg_offset, T& out) const {
        return ReadDeviceStruct(static_cast<u64>(reg_offset) << 8, out);
    }

private:
    struct IovaRange {
        u64 iova_base = 0;
        u64 size = 0;
        VAddr guest_va = 0;
    };

    GuestReadFn read_fn_;
    GuestWriteFn write_fn_;
    u32 next_iova_ = kIovaBase;
    std::vector<IovaRange> mappings_;
    mutable std::mutex mutex_;
};

// /dev/nvmap handle manager
class NvMapManager {
public:
    explicit NvMapManager(DeviceMemoryMapper& mapper);

    u32 HandleIoctl(u32 ioctl_cmd, u8* args, std::size_t args_size);

    // Direct C++ helpers (also used by Host1x channel MapCommandBuffer / Submit & unit tests)
    i32 RegisterPreallocatedBuffer(VAddr guest_va, u32 size, u32 align = 0x10000u);
    u32 Create(u32 size, i32& out_handle);
    u32 FromId(i32 id, i32& out_handle);
    u32 Alloc(i32 handle, i32 heap_mask, i32 flags, i32 align, i64 kind, VAddr address);
    u32 Free(i32 handle, VAddr& out_addr, u32& out_size, i32& out_flags);
    u32 Param(i32 handle, NvMapHandleParam param, i32& out_result) const;
    u32 GetId(i32 handle, i32& out_id) const;

    bool GetEntry(i32 handle_or_id, NvMapEntry& out) const;
    u32 EnsureMappedIova(i32 handle_or_id);
    bool ResolveHandleOffset(i32 handle_or_id, u64 offset, VAddr& out_guest_va) const;

private:
    DeviceMemoryMapper& mapper_;
    i32 next_handle_ = 1;
    std::unordered_map<i32, NvMapEntry> entries_;
    mutable std::mutex mutex_;
};

}  // namespace wasmnx::video
