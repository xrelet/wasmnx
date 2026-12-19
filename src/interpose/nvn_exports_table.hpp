#pragma once

#include <array>
#include <cstddef>
#include <span>
#include <string>
#include <string_view>

#include "common/abi.hpp"
#include "common/types.hpp"

namespace wasmnx::interpose {

// AAPCS64 scalar ABI type classification for NVN host calls
enum class AbiType : u8 {
    Void = 0,
    I32  = 1,
    I64  = 2,
    F32  = 3,
    F64  = 4,
};

inline constexpr std::size_t kMaxNvnArgs = 8;
inline constexpr std::size_t kNvnExportCount = 535;
inline constexpr u32 kNvnBootstrapLoaderIndex = 15;
inline constexpr u64 kNvnSyntheticStubStride = 4;

struct NvnExportInfo {
    std::string_view name;
    u32 index;
    u32 hook_id;
    VAddr synthetic_pc;
    AbiType return_type;
    u8 arg_count;
    std::array<AbiType, kMaxNvnArgs> arg_types;
    bool blocking;
    bool implemented;

    constexpr u8 IntArgCount() const noexcept {
        u8 count = 0;
        for (u8 i = 0; i < arg_count; ++i) {
            if (arg_types[i] == AbiType::I32 || arg_types[i] == AbiType::I64) {
                ++count;
            }
        }
        return count;
    }

    constexpr u8 FloatArgCount() const noexcept {
        u8 count = 0;
        for (u8 i = 0; i < arg_count; ++i) {
            if (arg_types[i] == AbiType::F32 || arg_types[i] == AbiType::F64) {
                ++count;
            }
        }
        return count;
    }
};

inline constexpr std::array<NvnExportInfo, kNvnExportCount> kNvnExports = {{
#include "interpose/nvn_exports_data.inc"
}};

// O(log N) binary search over strictly sorted canonical NVN exports.
constexpr const NvnExportInfo* FindNvnExport(std::string_view name) noexcept {
    std::size_t lo = 0;
    std::size_t hi = kNvnExports.size();
    while (lo < hi) {
        const std::size_t mid = lo + ((hi - lo) >> 1);
        const std::string_view mid_name = kNvnExports[mid].name;
        if (mid_name == name) {
            return &kNvnExports[mid];
        }
        if (mid_name < name) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    return nullptr;
}

// O(1) lookup by canonical hook ID (kHookNvnBootstrapLoader or kHookNvnBase + index).
constexpr const NvnExportInfo* GetNvnExportById(u32 hook_id) noexcept {
    if (hook_id == abi::kHookNvnBootstrapLoader) {
        return &kNvnExports[kNvnBootstrapLoaderIndex];
    }
    if (hook_id >= abi::kHookNvnBase) {
        const u32 idx = hook_id - abi::kHookNvnBase;
        if (idx < kNvnExports.size() && idx != kNvnBootstrapLoaderIndex) {
            return &kNvnExports[idx];
        }
    }
    return nullptr;
}

// O(1) lookup by canonical table index [0 .. kNvnExportCount).
constexpr const NvnExportInfo* GetNvnExportByIndex(u32 index) noexcept {
    if (index < kNvnExports.size()) {
        return &kNvnExports[index];
    }
    return nullptr;
}

// O(1) lookup by deterministic synthetic guest PC (kInterposeRegionBase + index * 4).
constexpr const NvnExportInfo* GetNvnExportByPc(VAddr synthetic_pc) noexcept {
    if (synthetic_pc < abi::kInterposeRegionBase) {
        return nullptr;
    }
    const u64 delta = synthetic_pc - abi::kInterposeRegionBase;
    if ((delta % kNvnSyntheticStubStride) != 0) {
        return nullptr;
    }
    const u64 idx = delta / kNvnSyntheticStubStride;
    if (idx < kNvnExports.size()) {
        return &kNvnExports[static_cast<std::size_t>(idx)];
    }
    return nullptr;
}

constexpr bool IsNvnHookId(u32 hook_id) noexcept {
    return GetNvnExportById(hook_id) != nullptr;
}

// Compile-time structural integrity verification of the canonical NVN export table.
namespace detail {

constexpr bool ValidateNvnExportTable() noexcept {
    for (std::size_t i = 0; i < kNvnExports.size(); ++i) {
        const auto& e = kNvnExports[i];
        if (e.index != i) return false;
        if (e.synthetic_pc != abi::kInterposeRegionBase + i * kNvnSyntheticStubStride) return false;
        if (e.arg_count > kMaxNvnArgs) return false;
        if (e.IntArgCount() > 8 || e.FloatArgCount() > 8) return false;
        for (std::size_t a = 0; a < kMaxNvnArgs; ++a) {
            if (a < e.arg_count && e.arg_types[a] == AbiType::Void) return false;
            if (a >= e.arg_count && e.arg_types[a] != AbiType::Void) return false;
        }
        if (i == kNvnBootstrapLoaderIndex) {
            if (e.name != "nvnBootstrapLoader") return false;
            if (e.hook_id != abi::kHookNvnBootstrapLoader) return false;
        } else {
            if (e.hook_id != abi::kHookNvnBase + static_cast<u32>(i)) return false;
        }
        if (i > 0 && !(kNvnExports[i - 1].name < e.name)) {
            return false;
        }
    }
    return true;
}

static_assert(ValidateNvnExportTable(), "Canonical NVN export table failed compile-time validation");
static_assert(FindNvnExport("nvnBootstrapLoader") == &kNvnExports[kNvnBootstrapLoaderIndex]);
static_assert(GetNvnExportById(abi::kHookNvnBootstrapLoader) == &kNvnExports[kNvnBootstrapLoaderIndex]);
static_assert(GetNvnExportById(abi::kHookNvnBase + kNvnBootstrapLoaderIndex) == nullptr);
static_assert(GetNvnExportByPc(abi::kInterposeRegionBase + kNvnBootstrapLoaderIndex * kNvnSyntheticStubStride) ==
              &kNvnExports[kNvnBootstrapLoaderIndex]);

}  // namespace detail

std::span<const NvnExportInfo> AllNvnExports() noexcept;
std::string_view AbiTypeName(AbiType type) noexcept;
std::string FormatNvnSignature(const NvnExportInfo& info);

}  // namespace wasmnx::interpose
