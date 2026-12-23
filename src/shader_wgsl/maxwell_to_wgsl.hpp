#pragma once

#include <array>

#include "common/types.hpp"

namespace wasmnx::gpu {

struct CompiledWgsl {
    std::string wgsl;
    u32 cbuf_mask{}; // bit i selects group 0, binding i (banks 16 and 17 use bindings 32 and 33)
    u32 ssbo_mask{}; // bit i selects group 0, binding 16 + i
    u32 texture_count{};
    std::vector<u32> texture_cbuf_offsets; // byte offsets in group 1 texture/sampler pair order
};

// Pipeline state that isn't encoded in a SASS instruction stream.
struct MaxwellShaderOptions {
    std::array<u32, 3> workgroup_size{1, 1, 1};
    u32 compute_shared_memory_size{16 * 1024};
    u32 compute_local_memory_size{};
    bool flip_y{};
    bool depth_minus_one_to_one{true};
    std::span<const u8> cb1_data{}; // Compiler constant buffer (cb1) for BRX jump tables
};

// gpu_cmd stages 0 (vertex) and 1 (fragment) include the 80-byte Maxwell SPH.
// Stage 2 (compute) starts directly at the first scheduler word. Each scheduler
// word precedes up to three instructions. Throws std::exception on failure.
[[nodiscard]] CompiledWgsl CompileMaxwellShaderToWgsl(std::span<const u8> shader_bytes, u32 stage);
[[nodiscard]] CompiledWgsl CompileMaxwellShaderToWgsl(std::span<const u8> shader_bytes, u32 stage,
                                                     const MaxwellShaderOptions& options);

} // namespace wasmnx::gpu
