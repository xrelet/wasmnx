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
};

class InterposeTable {
public:
    explicit InterposeTable(const InterposeConfig& cfg = {});

    // Returns hook_id if symbol should be interposed instead of recompiled
    std::optional<u32> Lookup(std::string_view symbol_name) const;

private:
    std::unordered_map<std::string, u32> hooks_;
};

}  // namespace wasmnx::recompiler
