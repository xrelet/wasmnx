#include "interpose/interpose_registry.hpp"

#include <algorithm>
#include <array>

namespace wasmnx::interpose {

namespace {

constexpr std::size_t kLibcHookSlotCount = 24;

constexpr VAddr LibcSyntheticPc(u32 hook_id) noexcept {
    return kInterposeLibcPcBase +
           static_cast<u64>(hook_id - abi::kHookLibcBase) * kInterposeStubStride;
}

constexpr std::array<HookDescriptor, kNvnExportCount> BuildNvnDescriptors() noexcept {
    std::array<HookDescriptor, kNvnExportCount> out{};
    for (std::size_t i = 0; i < kNvnExportCount; ++i) {
        const auto& e = kNvnExports[i];
        out[i] = HookDescriptor{
            e.hook_id,
            (i == kNvnBootstrapLoaderIndex) ? HookCategory::NvnBootstrap : HookCategory::NvnProc,
            e.name,
            true,
            e.synthetic_pc,
        };
    }
    return out;
}

inline constexpr auto kNvnDescriptors = BuildNvnDescriptors();

// Strictly ASCII-sorted libc + libm hook catalog.
inline constexpr std::array<HookDescriptor, 19> kLibcDescriptors = {{
    {kHookLibmAtan2f,  HookCategory::LibmMath,   "atan2f",  true, LibcSyntheticPc(kHookLibmAtan2f)},
    {kHookLibmCosf,    HookCategory::LibmMath,   "cosf",    true, LibcSyntheticPc(kHookLibmCosf)},
    {kHookLibmExpf,    HookCategory::LibmMath,   "expf",    true, LibcSyntheticPc(kHookLibmExpf)},
    {kHookLibmLogf,    HookCategory::LibmMath,   "logf",    true, LibcSyntheticPc(kHookLibmLogf)},
    {kHookLibcMemchr,  HookCategory::LibcMemory, "memchr",  true, LibcSyntheticPc(kHookLibcMemchr)},
    {kHookLibcMemcmp,  HookCategory::LibcMemory, "memcmp",  true, LibcSyntheticPc(kHookLibcMemcmp)},
    {kHookLibcMemcpy,  HookCategory::LibcMemory, "memcpy",  true, LibcSyntheticPc(kHookLibcMemcpy)},
    {kHookLibcMemmove, HookCategory::LibcMemory, "memmove", true, LibcSyntheticPc(kHookLibcMemmove)},
    {kHookLibcMemset,  HookCategory::LibcMemory, "memset",  true, LibcSyntheticPc(kHookLibcMemset)},
    {kHookLibmPowf,    HookCategory::LibmMath,   "powf",    true, LibcSyntheticPc(kHookLibmPowf)},
    {kHookLibmSinf,    HookCategory::LibmMath,   "sinf",    true, LibcSyntheticPc(kHookLibmSinf)},
    {kHookLibmSqrtf,   HookCategory::LibmMath,   "sqrtf",   true, LibcSyntheticPc(kHookLibmSqrtf)},
    {kHookLibcStrcmp,  HookCategory::LibcString, "strcmp",  true, LibcSyntheticPc(kHookLibcStrcmp)},
    {kHookLibcStrcpy,  HookCategory::LibcString, "strcpy",  true, LibcSyntheticPc(kHookLibcStrcpy)},
    {kHookLibcStrlen,  HookCategory::LibcString, "strlen",  true, LibcSyntheticPc(kHookLibcStrlen)},
    {kHookLibcStrncmp, HookCategory::LibcString, "strncmp", true, LibcSyntheticPc(kHookLibcStrncmp)},
    {kHookLibcStrncpy, HookCategory::LibcString, "strncpy", true, LibcSyntheticPc(kHookLibcStrncpy)},
    {kHookLibcStrnlen, HookCategory::LibcString, "strnlen", true, LibcSyntheticPc(kHookLibcStrnlen)},
    {kHookLibmTanf,    HookCategory::LibmMath,   "tanf",    true, LibcSyntheticPc(kHookLibmTanf)},
}};

constexpr std::array<i8, kLibcHookSlotCount> BuildLibcSlotIndex() noexcept {
    std::array<i8, kLibcHookSlotCount> map{};
    for (auto& v : map) {
        v = -1;
    }
    for (std::size_t i = 0; i < kLibcDescriptors.size(); ++i) {
        const u32 slot = kLibcDescriptors[i].hook_id - abi::kHookLibcBase;
        map[slot] = static_cast<i8>(i);
    }
    return map;
}

inline constexpr auto kLibcSlotToIndex = BuildLibcSlotIndex();

constexpr std::array<HookDescriptor, kEglGlesSymbolNames.size()> BuildEglGlesDescriptors() noexcept {
    std::array<HookDescriptor, kEglGlesSymbolNames.size()> out{};
    for (std::size_t i = 0; i < kEglGlesSymbolNames.size(); ++i) {
        out[i] = HookDescriptor{
            kHookEglGlesBase + static_cast<u32>(i),
            HookCategory::EglGlesShim,
            kEglGlesSymbolNames[i],
            false,
            kInterposeEglGlesPcBase + static_cast<u64>(i) * kInterposeStubStride,
        };
    }
    return out;
}

inline constexpr auto kEglGlesDescriptors = BuildEglGlesDescriptors();

constexpr std::array<HookDescriptor, kVulkanSymbolNames.size()> BuildVulkanDescriptors() noexcept {
    std::array<HookDescriptor, kVulkanSymbolNames.size()> out{};
    for (std::size_t i = 0; i < kVulkanSymbolNames.size(); ++i) {
        out[i] = HookDescriptor{
            kHookVulkanBase + static_cast<u32>(i),
            HookCategory::VulkanShim,
            kVulkanSymbolNames[i],
            false,
            kInterposeVulkanPcBase + static_cast<u64>(i) * kInterposeStubStride,
        };
    }
    return out;
}

inline constexpr auto kVulkanDescriptors = BuildVulkanDescriptors();

template <std::size_t N>
constexpr bool IsStrictlySortedByName(const std::array<HookDescriptor, N>& arr) noexcept {
    for (std::size_t i = 1; i < N; ++i) {
        if (!(arr[i - 1].name < arr[i].name)) {
            return false;
        }
    }
    return true;
}

static_assert(IsStrictlySortedByName(kNvnDescriptors), "NVN hook descriptors must be strictly sorted");
static_assert(IsStrictlySortedByName(kLibcDescriptors), "Libc hook descriptors must be strictly sorted");
static_assert(IsStrictlySortedByName(kEglGlesDescriptors), "EGL/GLES descriptors must be strictly sorted");
static_assert(IsStrictlySortedByName(kVulkanDescriptors), "Vulkan descriptors must be strictly sorted");

template <std::size_t N>
inline const HookDescriptor* BinarySearchByName(const std::array<HookDescriptor, N>& table,
                                                std::string_view name) noexcept {
    std::size_t lo = 0;
    std::size_t hi = table.size();
    while (lo < hi) {
        const std::size_t mid = lo + ((hi - lo) >> 1);
        const std::string_view mid_name = table[mid].name;
        if (mid_name == name) {
            return &table[mid];
        }
        if (mid_name < name) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    return nullptr;
}

inline bool ContainsId(const std::vector<u32>& vec, u32 id) noexcept {
    return std::find(vec.begin(), vec.end(), id) != vec.end();
}

inline void EraseId(std::vector<u32>& vec, u32 id) {
    vec.erase(std::remove(vec.begin(), vec.end(), id), vec.end());
}

}  // namespace

const HookDescriptor* LookupSymbol(std::string_view name) noexcept {
    if (name.empty()) {
        return nullptr;
    }
    if (name.starts_with("nvn")) {
        return BinarySearchByName(kNvnDescriptors, name);
    }
    if (name.starts_with("egl") || name.starts_with("gl")) {
        return BinarySearchByName(kEglGlesDescriptors, name);
    }
    if (name.starts_with("vk")) {
        return BinarySearchByName(kVulkanDescriptors, name);
    }
    return BinarySearchByName(kLibcDescriptors, name);
}

const HookDescriptor* LookupByHookId(u32 hook_id) noexcept {
    if (hook_id == abi::kHookNvnBootstrapLoader) {
        return &kNvnDescriptors[kNvnBootstrapLoaderIndex];
    }
    if (hook_id >= abi::kHookNvnBase && hook_id < abi::kHookNvnBase + kNvnDescriptors.size()) {
        const u32 idx = hook_id - abi::kHookNvnBase;
        if (idx != kNvnBootstrapLoaderIndex) {
            return &kNvnDescriptors[idx];
        }
        return nullptr;
    }
    if (hook_id >= abi::kHookLibcBase && hook_id < abi::kHookLibcBase + kLibcHookSlotCount) {
        const i8 idx = kLibcSlotToIndex[hook_id - abi::kHookLibcBase];
        if (idx >= 0) {
            return &kLibcDescriptors[static_cast<std::size_t>(idx)];
        }
        return nullptr;
    }
    if (hook_id >= kHookEglGlesBase && hook_id < kHookEglGlesBase + kEglGlesDescriptors.size()) {
        return &kEglGlesDescriptors[hook_id - kHookEglGlesBase];
    }
    if (hook_id >= kHookVulkanBase && hook_id < kHookVulkanBase + kVulkanDescriptors.size()) {
        return &kVulkanDescriptors[hook_id - kHookVulkanBase];
    }
    return nullptr;
}

const HookDescriptor* LookupBySyntheticPc(VAddr synthetic_pc) noexcept {
    if (synthetic_pc < abi::kInterposeRegionBase) {
        return nullptr;
    }
    if (synthetic_pc < kInterposeLibcPcBase) {
        const u64 delta = synthetic_pc - kInterposeNvnPcBase;
        if ((delta % kInterposeStubStride) != 0) {
            return nullptr;
        }
        const u64 idx = delta / kInterposeStubStride;
        if (idx < kNvnDescriptors.size()) {
            return &kNvnDescriptors[static_cast<std::size_t>(idx)];
        }
        return nullptr;
    }
    if (synthetic_pc < kInterposeEglGlesPcBase) {
        const u64 delta = synthetic_pc - kInterposeLibcPcBase;
        if ((delta % kInterposeStubStride) != 0) {
            return nullptr;
        }
        const u64 slot = delta / kInterposeStubStride;
        if (slot < kLibcHookSlotCount) {
            const i8 idx = kLibcSlotToIndex[static_cast<std::size_t>(slot)];
            if (idx >= 0) {
                return &kLibcDescriptors[static_cast<std::size_t>(idx)];
            }
        }
        return nullptr;
    }
    if (synthetic_pc < kInterposeVulkanPcBase) {
        const u64 delta = synthetic_pc - kInterposeEglGlesPcBase;
        if ((delta % kInterposeStubStride) != 0) {
            return nullptr;
        }
        const u64 idx = delta / kInterposeStubStride;
        if (idx < kEglGlesDescriptors.size()) {
            return &kEglGlesDescriptors[static_cast<std::size_t>(idx)];
        }
        return nullptr;
    }
    const u64 delta = synthetic_pc - kInterposeVulkanPcBase;
    if ((delta % kInterposeStubStride) != 0) {
        return nullptr;
    }
    const u64 idx = delta / kInterposeStubStride;
    if (idx < kVulkanDescriptors.size()) {
        return &kVulkanDescriptors[static_cast<std::size_t>(idx)];
    }
    return nullptr;
}

bool IsLikelyEglGlesSymbol(std::string_view name) noexcept {
    if (BinarySearchByName(kEglGlesDescriptors, name) != nullptr) {
        return true;
    }
    if (name.size() > 3 && name.starts_with("egl") && name[3] >= 'A' && name[3] <= 'Z') {
        return true;
    }
    if (name.size() > 2 && name.starts_with("gl") && name[2] >= 'A' && name[2] <= 'Z') {
        return true;
    }
    return false;
}

bool IsLikelyVulkanSymbol(std::string_view name) noexcept {
    if (BinarySearchByName(kVulkanDescriptors, name) != nullptr) {
        return true;
    }
    if (name.size() > 2 && name.starts_with("vk") && name[2] >= 'A' && name[2] <= 'Z') {
        return true;
    }
    return false;
}

std::span<const HookDescriptor> NvnHookDescriptors() noexcept {
    return kNvnDescriptors;
}

std::span<const HookDescriptor> LibcHookDescriptors() noexcept {
    return kLibcDescriptors;
}

std::span<const HookDescriptor> EglGlesHookDescriptors() noexcept {
    return kEglGlesDescriptors;
}

std::span<const HookDescriptor> VulkanHookDescriptors() noexcept {
    return kVulkanDescriptors;
}

std::size_t TotalRegisteredHookCount() noexcept {
    return kNvnDescriptors.size() + kLibcDescriptors.size() +
           kEglGlesDescriptors.size() + kVulkanDescriptors.size();
}

std::string_view HookCategoryName(HookCategory category) noexcept {
    switch (category) {
        case HookCategory::NvnBootstrap: return "NvnBootstrap";
        case HookCategory::NvnProc:      return "NvnProc";
        case HookCategory::LibcMemory:   return "LibcMemory";
        case HookCategory::LibcString:   return "LibcString";
        case HookCategory::LibmMath:     return "LibmMath";
        case HookCategory::EglGlesShim:  return "EglGlesShim";
        case HookCategory::VulkanShim:   return "VulkanShim";
    }
    return "Unknown";
}

InterposeRegistry::InterposeRegistry() noexcept
    : category_mask_(CategoryBit(HookCategory::NvnBootstrap) |
                     CategoryBit(HookCategory::NvnProc) |
                     CategoryBit(HookCategory::LibcMemory) |
                     CategoryBit(HookCategory::LibcString) |
                     CategoryBit(HookCategory::LibmMath)) {}

void InterposeRegistry::SetCategoryEnabled(HookCategory category, bool enabled) noexcept {
    const u32 bit = CategoryBit(category);
    if (enabled) {
        category_mask_ |= bit;
    } else {
        category_mask_ &= ~bit;
    }
}

bool InterposeRegistry::IsCategoryEnabled(HookCategory category) const noexcept {
    return (category_mask_ & CategoryBit(category)) != 0;
}

void InterposeRegistry::SetHookEnabled(u32 hook_id, bool enabled) {
    if (enabled) {
        EraseId(disabled_overrides_, hook_id);
        if (!ContainsId(enabled_overrides_, hook_id)) {
            enabled_overrides_.push_back(hook_id);
        }
    } else {
        EraseId(enabled_overrides_, hook_id);
        if (!ContainsId(disabled_overrides_, hook_id)) {
            disabled_overrides_.push_back(hook_id);
        }
    }
}

void InterposeRegistry::ClearHookOverride(u32 hook_id) {
    EraseId(enabled_overrides_, hook_id);
    EraseId(disabled_overrides_, hook_id);
}

bool InterposeRegistry::IsHookEnabled(const HookDescriptor& desc) const noexcept {
    if (!disabled_overrides_.empty() && ContainsId(disabled_overrides_, desc.hook_id)) {
        return false;
    }
    if (!enabled_overrides_.empty() && ContainsId(enabled_overrides_, desc.hook_id)) {
        return true;
    }
    return IsCategoryEnabled(desc.category);
}

const HookDescriptor* InterposeRegistry::ResolveSymbol(std::string_view name) const noexcept {
    const HookDescriptor* desc = LookupSymbol(name);
    if (desc != nullptr && IsHookEnabled(*desc)) {
        return desc;
    }
    return nullptr;
}

const HookDescriptor* InterposeRegistry::ResolveHookId(u32 hook_id) const noexcept {
    const HookDescriptor* desc = LookupByHookId(hook_id);
    if (desc != nullptr && IsHookEnabled(*desc)) {
        return desc;
    }
    return nullptr;
}

const HookDescriptor* InterposeRegistry::ResolveSyntheticPc(VAddr synthetic_pc) const noexcept {
    const HookDescriptor* desc = LookupBySyntheticPc(synthetic_pc);
    if (desc != nullptr && IsHookEnabled(*desc)) {
        return desc;
    }
    return nullptr;
}

bool InterposeRegistry::DispatchLibc(u32 hook_id, abi::CpuContext& ctx,
                                     MemoryAccessor& mem) const noexcept {
    const HookDescriptor* desc = ResolveHookId(hook_id);
    if (desc == nullptr) {
        return false;
    }
    if (desc->category != HookCategory::LibcMemory &&
        desc->category != HookCategory::LibcString &&
        desc->category != HookCategory::LibmMath) {
        return false;
    }
    return wasmnx::interpose::DispatchLibc(hook_id, ctx, mem);
}

}  // namespace wasmnx::interpose
