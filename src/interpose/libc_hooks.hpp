#pragma once

#include <cstddef>
#include <type_traits>

#include "common/abi.hpp"
#include "common/types.hpp"

namespace wasmnx::interpose {

// Canonical libc / libm interposition hook IDs (within abi::kHookLibcBase range).
inline constexpr u32 kHookLibcMemcpy  = abi::kHookLibcBase + 0;
inline constexpr u32 kHookLibcMemmove = abi::kHookLibcBase + 1;
inline constexpr u32 kHookLibcMemset  = abi::kHookLibcBase + 2;
inline constexpr u32 kHookLibcMemcmp  = abi::kHookLibcBase + 3;
inline constexpr u32 kHookLibcStrlen  = abi::kHookLibcBase + 4;
inline constexpr u32 kHookLibcStrnlen = abi::kHookLibcBase + 5;
inline constexpr u32 kHookLibcStrcmp  = abi::kHookLibcBase + 6;
inline constexpr u32 kHookLibcStrncmp = abi::kHookLibcBase + 7;
inline constexpr u32 kHookLibcMemchr  = abi::kHookLibcBase + 8;
inline constexpr u32 kHookLibcStrcpy  = abi::kHookLibcBase + 9;
inline constexpr u32 kHookLibcStrncpy = abi::kHookLibcBase + 10;

inline constexpr u32 kHookLibmSinf    = abi::kHookLibcBase + 16;
inline constexpr u32 kHookLibmCosf    = abi::kHookLibcBase + 17;
inline constexpr u32 kHookLibmTanf    = abi::kHookLibcBase + 18;
inline constexpr u32 kHookLibmSqrtf   = abi::kHookLibcBase + 19;
inline constexpr u32 kHookLibmPowf    = abi::kHookLibcBase + 20;
inline constexpr u32 kHookLibmExpf    = abi::kHookLibcBase + 21;
inline constexpr u32 kHookLibmLogf    = abi::kHookLibcBase + 22;
inline constexpr u32 kHookLibmAtan2f  = abi::kHookLibcBase + 23;

struct PageSlice {
    u8* data = nullptr;
    u64 size = 0;
    PAddr phys_addr = 0;
};

// Flat POD-style direct guest memory accessor.
// Zero virtual dispatch, zero heap allocations, zero exceptions on hot paths.
// Binds directly to runtime::GuestMemory's Memory 0 ("ram") and Memory 1 ("pt"),
// or to a flat linear buffer for direct-mode standalone tests.
struct MemoryAccessor {
    u8* ram = nullptr;
    u64 ram_size = 0;
    const u64* pt = nullptr;
    u64 pt_entries = 0;
    VAddr flat_base = 0;

    static constexpr MemoryAccessor FromPageTable(u8* ram_ptr, u64 ram_bytes,
                                                  const u64* pt_ptr, u64 num_pt_entries) noexcept {
        return MemoryAccessor{ram_ptr, ram_bytes, pt_ptr, num_pt_entries, 0};
    }

    static constexpr MemoryAccessor FromFlatBuffer(u8* buf, u64 bytes, VAddr base_va = 0) noexcept {
        return MemoryAccessor{buf, bytes, nullptr, 0, base_va};
    }

    // Compatible with wasmnx::runtime::GuestMemory without introducing a link dependency.
    template <typename GuestMemT>
    static MemoryAccessor FromGuestMemory(GuestMemT& mem) noexcept {
        return FromPageTable(mem.RamData(), mem.PhysAddressLimit(),
                             mem.PageTableData(), mem.PageTableEntries());
    }

    constexpr bool IsFlatMode() const noexcept {
        return pt == nullptr;
    }

    // Translates `va` into a single contiguous slice capped at the 4 KiB page boundary
    // (or end of buffer in flat mode). Never crosses an unverified next page.
    inline bool TranslatePage(VAddr va, u64 required_pte_bits, PageSlice& out) const noexcept {
        if (pt == nullptr) [[unlikely]] {
            if (ram == nullptr || va < flat_base) [[unlikely]] {
                return false;
            }
            const u64 off = va - flat_base;
            if (off >= ram_size) [[unlikely]] {
                return false;
            }
            out.data = ram + off;
            out.size = ram_size - off;
            out.phys_addr = off;
            return true;
        }

        if (va >= abi::kVaSize) [[unlikely]] {
            return false;
        }
        const u64 idx = va >> abi::kPageShift;
        if (idx >= pt_entries) [[unlikely]] {
            return false;
        }
        const u64 pte = pt[idx];
        if ((pte & required_pte_bits) != required_pte_bits) [[unlikely]] {
            return false;
        }
        const u64 page_off = va & abi::kPageMask;
        const PAddr pa = (pte & abi::kPteAddrMask) | page_off;
        if (pa >= ram_size) [[unlikely]] {
            return false;
        }
        const u64 page_rem = abi::kPageSize - page_off;
        const u64 ram_rem = ram_size - pa;
        out.data = ram + pa;
        out.size = page_rem < ram_rem ? page_rem : ram_rem;
        out.phys_addr = pa;
        return true;
    }

    // Translates `va` and coalesces subsequent contiguous physical pages with matching
    // permissions up to `max_bytes`, enabling single bulk memory.copy / memory.fill ops.
    inline bool TranslateSpan(VAddr va, u64 max_bytes, u64 required_pte_bits,
                              PageSlice& out) const noexcept {
        if (!TranslatePage(va, required_pte_bits, out)) [[unlikely]] {
            return false;
        }
        if (out.size >= max_bytes || pt == nullptr) {
            if (out.size > max_bytes) {
                out.size = max_bytes;
            }
            return true;
        }

        u64 total = out.size;
        u64 next_va = va + total;
        PAddr expected_pa = out.phys_addr + total;

        while (total < max_bytes && next_va < abi::kVaSize) {
            const u64 idx = next_va >> abi::kPageShift;
            if (idx >= pt_entries) {
                break;
            }
            const u64 pte = pt[idx];
            if ((pte & required_pte_bits) != required_pte_bits) {
                break;
            }
            const PAddr page_pa = pte & abi::kPteAddrMask;
            if (page_pa != expected_pa) {
                break;
            }
            if (page_pa >= ram_size) {
                break;
            }
            const u64 ram_rem = ram_size - page_pa;
            const u64 page_avail = abi::kPageSize < ram_rem ? abi::kPageSize : ram_rem;
            const u64 need = max_bytes - total;
            const u64 add = page_avail < need ? page_avail : need;
            total += add;
            if (page_avail < abi::kPageSize) {
                break;
            }
            next_va += abi::kPageSize;
            expected_pa += abi::kPageSize;
        }

        out.size = total;
        return true;
    }
};

static_assert(std::is_trivially_copyable_v<MemoryAccessor>);

// Direct libc / libm hook entry points operating on AAPCS64 CpuContext.
// Memory hooks return true on completion, or false after setting ctx.halt_reason = MemFault.
bool HookMemcpy(abi::CpuContext& ctx, MemoryAccessor& mem) noexcept;
bool HookMemmove(abi::CpuContext& ctx, MemoryAccessor& mem) noexcept;
bool HookMemset(abi::CpuContext& ctx, MemoryAccessor& mem) noexcept;
bool HookMemcmp(abi::CpuContext& ctx, const MemoryAccessor& mem) noexcept;
bool HookStrlen(abi::CpuContext& ctx, const MemoryAccessor& mem) noexcept;
bool HookStrnlen(abi::CpuContext& ctx, const MemoryAccessor& mem) noexcept;
bool HookStrcmp(abi::CpuContext& ctx, const MemoryAccessor& mem) noexcept;
bool HookStrncmp(abi::CpuContext& ctx, const MemoryAccessor& mem) noexcept;
bool HookMemchr(abi::CpuContext& ctx, const MemoryAccessor& mem) noexcept;
bool HookStrcpy(abi::CpuContext& ctx, MemoryAccessor& mem) noexcept;
bool HookStrncpy(abi::CpuContext& ctx, MemoryAccessor& mem) noexcept;

void HookSinf(abi::CpuContext& ctx) noexcept;
void HookCosf(abi::CpuContext& ctx) noexcept;
void HookTanf(abi::CpuContext& ctx) noexcept;
void HookSqrtf(abi::CpuContext& ctx) noexcept;
void HookPowf(abi::CpuContext& ctx) noexcept;
void HookExpf(abi::CpuContext& ctx) noexcept;
void HookLogf(abi::CpuContext& ctx) noexcept;
void HookAtan2f(abi::CpuContext& ctx) noexcept;

// Dispatches any recognized libc/libm hook ID.
// Returns true if `hook_id` was handled (check ctx.halt_reason for guest MemFault),
// or false if `hook_id` does not belong to the libc/libm hook set.
bool DispatchLibc(u32 hook_id, abi::CpuContext& ctx, MemoryAccessor& mem) noexcept;

}  // namespace wasmnx::interpose
