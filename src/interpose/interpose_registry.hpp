#pragma once

#include <cstddef>
#include <span>
#include <string_view>
#include <vector>

#include "common/abi.hpp"
#include "common/types.hpp"
#include "interpose/libc_hooks.hpp"
#include "interpose/nvn_exports_table.hpp"

namespace wasmnx::interpose {

// Reserved hook ID base for EGL / OpenGL ES shim detection catalog.
inline constexpr u32 kHookEglGlesBase = 0x3000;

// Deterministic synthetic guest PC sub-ranges inside abi::kInterposeRegionBase.
inline constexpr VAddr kInterposeNvnPcBase     = abi::kInterposeRegionBase;               // +0x00000
inline constexpr VAddr kInterposeLibcPcBase    = abi::kInterposeRegionBase + 0x10000ULL;  // +0x10000
inline constexpr VAddr kInterposeEglGlesPcBase = abi::kInterposeRegionBase + 0x20000ULL;  // +0x20000
inline constexpr u64   kInterposeStubStride    = 4;

enum class HookCategory : u8 {
    NvnBootstrap = 0,
    NvnProc      = 1,
    LibcMemory   = 2,
    LibcString   = 3,
    LibmMath     = 4,
    EglGlesShim  = 5,
};

struct HookDescriptor {
    u32 hook_id = 0;
    HookCategory category = HookCategory::NvnProc;
    std::string_view name;
    bool enabled_by_default = true;
    VAddr synthetic_pc = 0;
};

// Stateless global catalog lookups (zero allocations, O(log N) by name, O(1) by ID or PC).
const HookDescriptor* LookupSymbol(std::string_view name) noexcept;
const HookDescriptor* LookupByHookId(u32 hook_id) noexcept;
const HookDescriptor* LookupBySyntheticPc(VAddr synthetic_pc) noexcept;

// Returns true if `name` looks like an EGL/GLES API symbol (exact catalog match or standard prefix).
bool IsLikelyEglGlesSymbol(std::string_view name) noexcept;

// Catalog inspection helpers.
std::span<const HookDescriptor> NvnHookDescriptors() noexcept;
std::span<const HookDescriptor> LibcHookDescriptors() noexcept;
std::span<const HookDescriptor> EglGlesHookDescriptors() noexcept;
std::size_t TotalRegisteredHookCount() noexcept;
std::string_view HookCategoryName(HookCategory category) noexcept;

// Configurable policy layer over the static catalog for AOT recompilation & runtime execution.
// Default configuration enables NvnBootstrap, NvnProc, LibcMemory, LibcString, LibmMath,
// and keeps EglGlesShim disabled (detection-only) until explicitly enabled.
class InterposeRegistry {
public:
    InterposeRegistry() noexcept;

    void SetCategoryEnabled(HookCategory category, bool enabled) noexcept;
    bool IsCategoryEnabled(HookCategory category) const noexcept;

    void SetHookEnabled(u32 hook_id, bool enabled);
    void ClearHookOverride(u32 hook_id);

    bool IsHookEnabled(const HookDescriptor& desc) const noexcept;

    // Resolves a symbol / hook ID / synthetic PC only if currently enabled by this registry.
    const HookDescriptor* ResolveSymbol(std::string_view name) const noexcept;
    const HookDescriptor* ResolveHookId(u32 hook_id) const noexcept;
    const HookDescriptor* ResolveSyntheticPc(VAddr synthetic_pc) const noexcept;

    // Executes a libc/libm hook if recognized and enabled in this registry.
    bool DispatchLibc(u32 hook_id, abi::CpuContext& ctx, MemoryAccessor& mem) const noexcept;

private:
    static constexpr u32 CategoryBit(HookCategory category) noexcept {
        return 1u << static_cast<u32>(category);
    }

    u32 category_mask_ = 0;
    std::vector<u32> enabled_overrides_;
    std::vector<u32> disabled_overrides_;
};

}  // namespace wasmnx::interpose
