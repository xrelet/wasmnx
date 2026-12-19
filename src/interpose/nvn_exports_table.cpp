#include "interpose/nvn_exports_table.hpp"

namespace wasmnx::interpose {

std::span<const NvnExportInfo> AllNvnExports() noexcept {
    return kNvnExports;
}

std::string_view AbiTypeName(AbiType type) noexcept {
    switch (type) {
        case AbiType::Void: return "Void";
        case AbiType::I32:  return "I32";
        case AbiType::I64:  return "I64";
        case AbiType::F32:  return "F32";
        case AbiType::F64:  return "F64";
    }
    return "Unknown";
}

std::string FormatNvnSignature(const NvnExportInfo& info) {
    std::string out;
    out.reserve(64);
    out.append(info.name);
    out.push_back('(');
    for (u8 i = 0; i < info.arg_count; ++i) {
        if (i > 0) {
            out.append(", ");
        }
        out.append(AbiTypeName(info.arg_types[i]));
    }
    out.append(") -> ");
    out.append(AbiTypeName(info.return_type));
    return out;
}

}  // namespace wasmnx::interpose
