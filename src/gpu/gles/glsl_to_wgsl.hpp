#pragma once

#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#include "common/types.hpp"

namespace wasmnx::gpu {

enum class GlslStage : u32 {
    Vertex   = 0,
    Fragment = 1,
    Compute  = 2,
};

enum class GlslDataType : u32 {
    Unknown = 0,
    Void,
    Bool,
    Int,
    Uint,
    Float,
    Vec2,
    Vec3,
    Vec4,
    IVec2,
    IVec3,
    IVec4,
    UVec2,
    UVec3,
    UVec4,
    BVec2,
    BVec3,
    BVec4,
    Mat2,
    Mat3,
    Mat4,
    Sampler2D,
    SamplerCube,
    Sampler2DArray,
    Sampler3D,
    Sampler2DShadow,
    ISampler2D,
    USampler2D,
    Struct,
};

struct UniformField {
    std::string name;
    GlslDataType type = GlslDataType::Unknown;
    u32 byte_offset = 0;      // Byte offset inside @group(0) @binding(0) GlDefaultUniforms
    u32 byte_size = 0;        // Total byte size in UBO
    u32 array_length = 1;     // 1 for non-arrays, >1 for arrays
    u32 element_stride = 0;   // Byte stride between elements (16B aligned for WGSL uniform arrays)
    u32 components = 1;       // 1..16
    bool is_sampler = false;
    u32 sampler_slot = 0;     // @group(1) texture/sampler slot (tex=2*slot, samp=2*slot+1)
};

struct UniformBlockInfo {
    std::string block_name;
    std::string instance_name;
    u32 gl_binding = 0;
    u32 wgsl_binding = 0;     // @group(0) @binding(wgsl_binding)
    u32 byte_size = 0;
};

struct GlslIoVar {
    std::string name;
    GlslDataType type = GlslDataType::Unknown;
    u32 location = 0;
    bool has_explicit_location = false;
    bool flat = false;
    std::string wgsl_type;
};

struct SharedUniformDecl {
    std::string name;
    GlslDataType type = GlslDataType::Unknown;
    std::string struct_name;
    u32 array_length = 1;
};

struct GlslCompileOptions {
    // Vertex attribute location overrides from glBindAttribLocation
    std::unordered_map<std::string, u32> attrib_locations;
    // Varying location map shared between VS outputs and FS inputs during linking
    std::unordered_map<std::string, u32> varying_locations;
    // Optional shared default-UBO uniform declarations (used when linking VS+FS together)
    std::vector<SharedUniformDecl> shared_uniforms;
    // Optional pre-assigned sampler slot indices (sampler name -> @group(1) slot)
    std::unordered_map<std::string, u32> sampler_slots;
    // Explicit UBO block binding overrides (block_name -> GL binding point)
    std::unordered_map<std::string, u32> ubo_bindings;
    // Optional clip-space Y inversion in vertex shader
    bool flip_y = false;
};

struct GlslCompileResult {
    bool success = false;
    std::string wgsl;
    std::unordered_map<std::string, UniformField> uniforms;
    u32 ubo_size = 0;
    std::unordered_map<std::string, u32> samplers;
    std::unordered_map<std::string, UniformBlockInfo> uniform_blocks;
    std::vector<GlslIoVar> inputs;
    std::vector<GlslIoVar> outputs;
    std::string error;
};

struct GlslLinkResult {
    bool success = false;
    GlslCompileResult vertex;
    GlslCompileResult fragment;
    std::unordered_map<std::string, UniformField> uniforms;
    u32 ubo_size = 0;
    std::unordered_map<std::string, u32> samplers;
    std::unordered_map<std::string, UniformBlockInfo> uniform_blocks;
    std::unordered_map<std::string, u32> attribs;
    std::string error;
};

// Compiles a single GLSL ES 1.00 / 3.00 / 3.20 or Desktop GLSL 330/450 shader stage to WGSL.
GlslCompileResult CompileGlslToWgsl(GlslStage stage,
                                    std::string_view glsl_source,
                                    const GlslCompileOptions& options = {});

// Links a Vertex + Fragment GLSL shader pair into matched WGSL modules sharing a single
// @group(0) @binding(0) default uniform layout, matched varying @location(N) indices,
// and consistent @group(1) texture/sampler binding slots.
GlslLinkResult LinkGlslProgramToWgsl(std::string_view vs_source,
                                     std::string_view fs_source,
                                     const GlslCompileOptions& options = {});

}  // namespace wasmnx::gpu
