#pragma once

#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>

#include "common/abi.hpp"
#include "common/types.hpp"

namespace wasmnx::recompiler {

struct InterposeConfig {
    bool interpose_nvn = true;
    bool interpose_libc = false;
    std::unordered_map<std::string, u32> custom_hooks;
    std::unordered_map<u64, u32> offset_hooks;  // module-relative offset -> hook_id (for statically linked binaries e.g. qlaunch)
};

class InterposeTable {
public:
    explicit InterposeTable(const InterposeConfig& cfg = {});

    // Returns hook_id if symbol should be interposed instead of recompiled
    std::optional<u32> Lookup(std::string_view symbol_name) const;

    // Returns hook_id if module-relative code offset should be interposed
    std::optional<u32> LookupOffset(u64 offset) const;

    const std::unordered_map<u64, u32>& OffsetHooks() const { return offset_hooks_; }

private:
    std::unordered_map<std::string, u32> hooks_;
    std::unordered_map<u64, u32> offset_hooks_;
};

}  // namespace wasmnx::recompiler
