#pragma once

#include <functional>
#include <optional>
#include <span>
#include <vector>

#include "common/types.hpp"

namespace wasmnx::gpu {

struct UniformWord {
    u32 bank = 0;
    u32 offset = 0;
    u32 value = 0;
};

struct SpecializedShader {
    std::vector<u8> code;
    std::vector<UniformWord> uniforms;  // Every value the choice of paths depends on
    size_t live_instructions = 0;
};

using UniformReader = std::function<std::optional<u32>(u32 bank, u32 offset)>;

// Some games build one huge program for all materials and pick features with integer uniforms.
// Follows only the paths the given uniforms lead to and patches the branches that are settled,
// so the translator never sees the rest. The result is valid while `uniforms` keep their values.
std::optional<SpecializedShader> SpecializeBranches(std::span<const u8> bytes, u32 stage,
                                                    std::span<const u8> cb1, const UniformReader& read);

}  // namespace wasmnx::gpu
