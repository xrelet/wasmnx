#pragma once

#include <span>
#include <string>

#include "common/types.hpp"

namespace wasmnx::gpu {

enum class SpirvStage : u32 {
    Vertex   = 0,
    Fragment = 1,
    Compute  = 2,
};

struct SpirvCompileResult {
    bool success = false;
    SpirvStage stage = SpirvStage::Vertex;
    std::string entry_point = "main";
    std::string wgsl;
    std::string error;
};

// Translates a binary SPIR-V shader module (magic 0x07230203) into WGSL.
SpirvCompileResult CompileSpirvToWgsl(std::span<const u32> spirv_words);
SpirvCompileResult CompileSpirvToWgsl(std::span<const u8> spirv_bytes);

}  // namespace wasmnx::gpu
