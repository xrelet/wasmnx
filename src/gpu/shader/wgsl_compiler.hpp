#pragma once

#include <string>
#include <vector>
#include <span>

#include "common/types.hpp"
#include "gpu/shader/shader_header.hpp"

namespace wasmnx::gpu {

enum class WgslTextureDim : u8 {
    Tex1D = 0,
    Tex1DArray = 1,
    Tex2D = 2,
    Tex2DArray = 3,
    Tex3D = 4,
    TexCube = 5,
    TexCubeArray = 6,
};

struct TextureBindingInfo {
    u32 binding_index = 0;   // Logical texture index -> @group(1) @binding(2*i) tex, @binding(2*i+1) samp
    u32 cbuf_offset = 0;     // Byte offset in constant buffer holding the NVN bindless texture handle (or slot)
    WgslTextureDim dim = WgslTextureDim::Tex2D;
    bool is_depth = false;
    bool is_bindless = false;
};

struct ShaderCompileOptions {
    GpuShaderStage stage = GpuShaderStage::Vertex;
    bool has_sph = true;                  // Graphics stages have 0x50-byte Maxwell SPH; Compute does not
    bool flip_y = false;                  // Flip clip-space Y for NVN LowerLeft origin -> WebGPU UpperLeft
    bool depth_minus_one_to_one = true;   // Remap clip-space Z from [-W, W] -> [0, W] for WebGPU
    ComputeShaderInfo compute{};
    u32 max_instructions = 65536;
};

struct CompiledWgslShader {
    bool success = false;
    std::string wgsl;
    std::string error;
    ShaderHeader header{};
    GpuShaderStage stage = GpuShaderStage::Vertex;

    u32 used_cbuf_mask = 0;      // Bitmask of @group(0) @binding(0..15) uniform buffers
    u32 used_ssbo_mask = 0;      // Bitmask of @group(0) @binding(16..23) storage buffers
    u32 input_attr_mask = 0;     // Bitmask of vertex/fragment input generic locations 0..31
    u32 output_attr_mask = 0;    // Bitmask of vertex output generic locations 0..31
    u32 color_output_mask = 0;   // Bitmask of fragment color outputs 0..7
    std::vector<TextureBindingInfo> textures;
    u32 instruction_count = 0;
};

// Compiles a Maxwell SASS binary (0x50-byte SPH + 64-bit SASS code for graphics, or raw SASS for compute)
// into a deterministic, WebGPU-compliant WGSL shader module.
CompiledWgslShader CompileMaxwellToWgsl(
    std::span<const u8> shader_bytes,
    const ShaderCompileOptions& options);

}  // namespace wasmnx::gpu
