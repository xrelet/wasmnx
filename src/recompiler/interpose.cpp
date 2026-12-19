#include "recompiler/interpose.hpp"

namespace wasmnx::recompiler {

InterposeTable::InterposeTable(const InterposeConfig& cfg) {
    if (cfg.interpose_nvn) {
        hooks_.emplace("nvnBootstrapLoader", abi::kHookNvnBootstrapLoader);
    }
    if (cfg.interpose_libc) {
        hooks_.emplace("memcpy", abi::kHookLibcBase + 0);
        hooks_.emplace("memset", abi::kHookLibcBase + 1);
        hooks_.emplace("memmove", abi::kHookLibcBase + 2);
        hooks_.emplace("strlen", abi::kHookLibcBase + 3);
    }
    for (const auto& [sym, hook_id] : cfg.custom_hooks) {
        hooks_[sym] = hook_id;
    }
    offset_hooks_ = cfg.offset_hooks;
}

std::optional<u32> InterposeTable::Lookup(std::string_view symbol_name) const {
    if (symbol_name.empty()) {
        return std::nullopt;
    }
    auto it = hooks_.find(std::string(symbol_name));
    if (it == hooks_.end()) {
        return std::nullopt;
    }
    return it->second;
}

std::optional<u32> InterposeTable::LookupOffset(u64 offset) const {
    auto it = offset_hooks_.find(offset);
    if (it == offset_hooks_.end()) {
        return std::nullopt;
    }
    return it->second;
}

}  // namespace wasmnx::recompiler
