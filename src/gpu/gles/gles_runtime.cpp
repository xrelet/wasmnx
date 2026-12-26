#include "gpu/gles/gles_runtime.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

#include "interpose/interpose_registry.hpp"

namespace wasmnx::gpu {

namespace {

// ---- GL <-> WebGpuExecutor enum mappings ----

GpuTopology GlModeToTopology(u32 mode) {
    switch (mode) {
        case gl::kGlPoints:        return GpuTopology::PointList;
        case gl::kGlLines:         return GpuTopology::LineList;
        case gl::kGlLineLoop:
        case gl::kGlLineStrip:     return GpuTopology::LineStrip;
        case gl::kGlTriangleStrip: return GpuTopology::TriangleStrip;
        case gl::kGlTriangleFan:   return GpuTopology::TriangleFan;
        case gl::kGlQuads:         return GpuTopology::Quads;
        case gl::kGlTriangles:
        default:                   return GpuTopology::TriangleList;
    }
}

// Matches webgpu_executor.ts COMPARE_FUNCS[0..7]
u32 GlCompareFuncToGpu(u32 func) {
    if (func >= gl::kGlNever && func <= gl::kGlAlways) {
        return func - gl::kGlNever;
    }
    return 1u;  // less
}

// Matches webgpu_executor.ts BLEND_FACTORS[0..12]
u32 GlBlendFactorToGpu(u32 factor) {
    switch (factor) {
        case gl::kGlZero:                  return 0;
        case gl::kGlOne:                   return 1;
        case gl::kGlSrcColor:              return 2;
        case gl::kGlOneMinusSrcColor:      return 3;
        case gl::kGlSrcAlpha:              return 4;
        case gl::kGlOneMinusSrcAlpha:      return 5;
        case gl::kGlDstAlpha:              return 6;
        case gl::kGlOneMinusDstAlpha:      return 7;
        case gl::kGlDstColor:              return 8;
        case gl::kGlOneMinusDstColor:      return 9;
        case gl::kGlSrcAlphaSaturate:      return 10;
        case gl::kGlConstantColor:
        case gl::kGlConstantAlpha:         return 11;
        case gl::kGlOneMinusConstantColor:
        case gl::kGlOneMinusConstantAlpha: return 12;
        default:                           return 1;
    }
}

// Matches webgpu_executor.ts BLEND_OPS[0..4]
u32 GlBlendOpToGpu(u32 op) {
    switch (op) {
        case gl::kGlFuncAdd:             return 0;
        case gl::kGlFuncSubtract:        return 1;
        case gl::kGlFuncReverseSubtract: return 2;
        case gl::kGlMin:                 return 3;
        case gl::kGlMax:                 return 4;
        default:                         return 0;
    }
}

// Matches webgpu_executor.ts ADDRESS_MODES[0..2]
u32 GlWrapToGpu(u32 wrap) {
    switch (wrap) {
        case gl::kGlRepeat:         return 0;
        case gl::kGlMirroredRepeat: return 1;
        case gl::kGlClampToEdge:
        default:                    return 2;
    }
}

u32 GlTargetToGpuTarget(u32 target) {
    switch (target) {
        case gl::kGlTexture3D:      return 2;
        case gl::kGlTextureCubeMap: return 3;
        case gl::kGlTexture2DArray: return 4;
        case gl::kGlTexture2D:
        default:                    return 1;
    }
}

u32 NormalizeTextureTarget(u32 target) {
    if (target >= gl::kGlTextureCubeMapPosX && target <= gl::kGlTextureCubeMapNegZ) {
        return gl::kGlTextureCubeMap;
    }
    return target;
}

u32 CubeFaceLayer(u32 target) {
    if (target >= gl::kGlTextureCubeMapPosX && target <= gl::kGlTextureCubeMapNegZ) {
        return target - gl::kGlTextureCubeMapPosX;
    }
    return 0;
}

GpuFormat GlInternalFormatToGpu(u32 internalformat, u32 format = 0, u32 type = 0, bool* out_needs_rgb_expand = nullptr) {
    if (out_needs_rgb_expand) *out_needs_rgb_expand = false;
    switch (internalformat) {
        case gl::kGlR8:
        case gl::kGlRed:
        case gl::kGlLuminance:
        case gl::kGlAlpha:                      return GpuFormat::R8Unorm;
        case gl::kGlR8I:                        return GpuFormat::R8Sint;
        case gl::kGlR8UI:                       return GpuFormat::R8Uint;
        case gl::kGlR16F:                       return GpuFormat::R16Float;
        case gl::kGlR16I:                       return GpuFormat::R16Sint;
        case gl::kGlR16UI:                      return GpuFormat::R16Uint;
        case gl::kGlR32F:                       return GpuFormat::R32Float;
        case gl::kGlR32I:                       return GpuFormat::R32Sint;
        case gl::kGlR32UI:                      return GpuFormat::R32Uint;
        case gl::kGlRg8:
        case gl::kGlRg:
        case gl::kGlLuminanceAlpha:             return GpuFormat::RG8Unorm;
        case gl::kGlRg16F:                      return GpuFormat::RG16Float;
        case gl::kGlRg32F:                      return GpuFormat::RG32Float;
        case gl::kGlRgb:
        case gl::kGlRgb8:
            if (type == gl::kGlUnsignedShort565) return GpuFormat::RGB565Unorm;
            if (out_needs_rgb_expand) *out_needs_rgb_expand = true;
            return GpuFormat::RGBA8Unorm;
        case gl::kGlSrgb8:
            if (out_needs_rgb_expand) *out_needs_rgb_expand = true;
            return GpuFormat::RGBA8UnormSrgb;
        case gl::kGlRgba:
            if (type == gl::kGlUnsignedShort4444) return GpuFormat::RGBA4Unorm;
            if (type == gl::kGlUnsignedShort5551) return GpuFormat::RGB5A1Unorm;
            if (type == gl::kGlHalfFloat)         return GpuFormat::RGBA16Float;
            if (type == gl::kGlFloat)             return GpuFormat::RGBA32Float;
            return GpuFormat::RGBA8Unorm;
        case gl::kGlRgba8:                      return GpuFormat::RGBA8Unorm;
        case gl::kGlSrgb8Alpha8:                return GpuFormat::RGBA8UnormSrgb;
        case gl::kGlRgba8Snorm:                 return GpuFormat::RGBA8Snorm;
        case gl::kGlRgba8UI:                    return GpuFormat::RGBA8Uint;
        case gl::kGlRgba8I:                     return GpuFormat::RGBA8Sint;
        case gl::kGlBgra:                       return GpuFormat::BGRA8Unorm;
        case gl::kGlRgb565:                     return GpuFormat::RGB565Unorm;
        case gl::kGlRgba4:                      return GpuFormat::RGBA4Unorm;
        case gl::kGlRgb5A1:                     return GpuFormat::RGB5A1Unorm;
        case gl::kGlRgb10A2:                    return GpuFormat::RGB10A2Unorm;
        case gl::kGlR11FG11FB10F:               return GpuFormat::RG11B10Float;
        case gl::kGlRgba16F:                    return GpuFormat::RGBA16Float;
        case gl::kGlRgba32F:                    return GpuFormat::RGBA32Float;
        case gl::kGlRgba32UI:                   return GpuFormat::RGBA32Uint;
        case gl::kGlDepthComponent16:           return GpuFormat::D16Unorm;
        case gl::kGlDepthComponent:
        case gl::kGlDepthComponent24:
        case gl::kGlDepthStencil:
        case gl::kGlDepth24Stencil8:            return GpuFormat::D24UnormS8Uint;
        case gl::kGlDepthComponent32F:          return GpuFormat::D32Float;
        case gl::kGlDepth32FStencil8:           return GpuFormat::D32FloatS8Uint;
        // Compressed formats
        case gl::kGlCompressedRgbS3tcDxt1:
        case gl::kGlCompressedRgbaS3tcDxt1:     return GpuFormat::BC1RgbaUnorm;
        case gl::kGlCompressedSrgbS3tcDxt1:
        case gl::kGlCompressedSrgbAlphaS3tcDxt1:return GpuFormat::BC1RgbaSrgb;
        case gl::kGlCompressedRgbaS3tcDxt3:     return GpuFormat::BC2RgbaUnorm;
        case gl::kGlCompressedSrgbAlphaS3tcDxt3:return GpuFormat::BC2RgbaSrgb;
        case gl::kGlCompressedRgbaS3tcDxt5:     return GpuFormat::BC3RgbaUnorm;
        case gl::kGlCompressedSrgbAlphaS3tcDxt5:return GpuFormat::BC3RgbaSrgb;
        case gl::kGlCompressedRedRgtc1:         return GpuFormat::BC4RUnorm;
        case gl::kGlCompressedSignedRedRgtc1:   return GpuFormat::BC4RSnorm;
        case gl::kGlCompressedRgRgtc2:          return GpuFormat::BC5RGUnorm;
        case gl::kGlCompressedSignedRgRgtc2:    return GpuFormat::BC5RGSnorm;
        case gl::kGlCompressedRgbBptcUnsignedF: return GpuFormat::BC6HRgbUfloat;
        case gl::kGlCompressedRgbBptcSignedF:   return GpuFormat::BC6HRgbFloat;
        case gl::kGlCompressedRgbaBptcUnorm:    return GpuFormat::BC7RgbaUnorm;
        case gl::kGlCompressedSrgbAlphaBptc:    return GpuFormat::BC7RgbaSrgb;
        case gl::kGlCompressedRgbaAstc4x4:      return GpuFormat::ASTC4x4Unorm;
        case gl::kGlCompressedSrgb8Alpha8Astc4x4:return GpuFormat::ASTC4x4Srgb;
        case gl::kGlCompressedRgbaAstc5x5:      return GpuFormat::ASTC5x5Unorm;
        case gl::kGlCompressedRgbaAstc6x6:      return GpuFormat::ASTC6x6Unorm;
        case gl::kGlCompressedRgbaAstc8x8:      return GpuFormat::ASTC8x8Unorm;
        default:
            if (format == gl::kGlRgb && type == gl::kGlUnsignedByte) {
                if (out_needs_rgb_expand) *out_needs_rgb_expand = true;
                return GpuFormat::RGBA8Unorm;
            }
            return GpuFormat::RGBA8Unorm;
    }
}

u32 GlPixelBytesPerTexel(u32 format, u32 type) {
    if (type == gl::kGlUnsignedShort565 || type == gl::kGlUnsignedShort4444 || type == gl::kGlUnsignedShort5551) {
        return 2;
    }
    if (type == gl::kGlUnsignedInt2101010Rev || type == gl::kGlUnsignedInt248) return 4;
    if (type == gl::kGlFloat32UnsignedInt248) return 8;

    u32 comp_size = 1;
    switch (type) {
        case gl::kGlByte:
        case gl::kGlUnsignedByte:  comp_size = 1; break;
        case gl::kGlShort:
        case gl::kGlUnsignedShort:
        case gl::kGlHalfFloat:     comp_size = 2; break;
        case gl::kGlInt:
        case gl::kGlUnsignedInt:
        case gl::kGlFloat:         comp_size = 4; break;
        default:                   comp_size = 1; break;
    }
    u32 comps = 4;
    switch (format) {
        case gl::kGlRed:
        case gl::kGlAlpha:
        case gl::kGlLuminance:
        case gl::kGlDepthComponent: comps = 1; break;
        case gl::kGlRg:
        case gl::kGlLuminanceAlpha: comps = 2; break;
        case gl::kGlRgb:            comps = 3; break;
        case gl::kGlRgba:
        case gl::kGlBgra:
        default:                    comps = 4; break;
    }
    return comps * comp_size;
}

u32 GlAttribBytes(i32 size, u32 type) {
    u32 comp = 4;
    switch (type) {
        case gl::kGlByte:
        case gl::kGlUnsignedByte:  comp = 1; break;
        case gl::kGlShort:
        case gl::kGlUnsignedShort:
        case gl::kGlHalfFloat:     comp = 2; break;
        case gl::kGlInt:
        case gl::kGlUnsignedInt:
        case gl::kGlFloat:         comp = 4; break;
        default:                   comp = 4; break;
    }
    return static_cast<u32>(std::clamp(size, 1, 4)) * comp;
}

// Matches webgpu_executor.ts gpuFormatToVertexFormat()
GpuFormat GlVertexAttribToGpuFormat(i32 size, u32 type, bool normalized, bool integer) {
    if (type == gl::kGlFloat) {
        switch (size) {
            case 1:  return GpuFormat::R32Float;
            case 2:  return GpuFormat::RG32Float;
            case 3:  return GpuFormat::Unknown;  // WebGpuExecutor maps Unknown -> 'float32x3'
            case 4:
            default: return GpuFormat::RGBA32Float;
        }
    }
    if (type == gl::kGlHalfFloat) {
        return size <= 2 ? GpuFormat::RG16Float : GpuFormat::RGBA16Float;
    }
    if (type == gl::kGlUnsignedByte) {
        if (integer) {
            if (size == 1) return GpuFormat::R8Uint;
            if (size == 2) return GpuFormat::RG8Uint;
            if (size == 3) return GpuFormat::RGB8Uint;
            return GpuFormat::RGBA8Uint;
        }
        if (!normalized) {
            if (size == 1) return GpuFormat::R8Uscaled;
            if (size == 2) return GpuFormat::RG8Uscaled;
            if (size == 3) return GpuFormat::RGB8Uscaled;
            return GpuFormat::RGBA8Uscaled;
        }
        if (size == 1) return GpuFormat::R8Unorm;
        if (size == 2) return GpuFormat::RG8Unorm;
        if (size == 3) return GpuFormat::RGB8Unorm;
        return GpuFormat::RGBA8Unorm;
    }
    if (type == gl::kGlByte) {
        if (integer) {
            if (size == 1) return GpuFormat::R8Sint;
            if (size == 2) return GpuFormat::RG8Sint;
            if (size == 3) return GpuFormat::RGB8Sint;
            return GpuFormat::RGBA8Sint;
        }
        if (!normalized) {
            if (size == 1) return GpuFormat::R8Sscaled;
            if (size == 2) return GpuFormat::RG8Sscaled;
            if (size == 3) return GpuFormat::RGB8Sscaled;
            return GpuFormat::RGBA8Sscaled;
        }
        if (size == 1) return GpuFormat::R8Snorm;
        if (size == 2) return GpuFormat::RG8Snorm;
        if (size == 3) return GpuFormat::RGB8Snorm;
        return GpuFormat::RGBA8Snorm;
    }
    if (type == gl::kGlUnsignedShort) {
        if (integer) {
            if (size == 1) return GpuFormat::R16Uint;
            if (size == 2) return GpuFormat::RG16Uint;
            if (size == 3) return GpuFormat::RGB16Uint;
            return GpuFormat::RGBA16Uint;
        }
        if (!normalized) {
            if (size == 1) return GpuFormat::R16Uscaled;
            if (size == 2) return GpuFormat::RG16Uscaled;
            if (size == 3) return GpuFormat::RGB16Uscaled;
            return GpuFormat::RGBA16Uscaled;
        }
        if (size == 1) return GpuFormat::R16Unorm;
        if (size == 2) return GpuFormat::RG16Unorm;
        if (size == 3) return GpuFormat::RGB16Unorm;
        return GpuFormat::RGBA16Unorm;
    }
    if (type == gl::kGlShort) {
        if (integer) {
            if (size == 1) return GpuFormat::R16Sint;
            if (size == 2) return GpuFormat::RG16Sint;
            if (size == 3) return GpuFormat::RGB16Sint;
            return GpuFormat::RGBA16Sint;
        }
        if (!normalized) {
            if (size == 1) return GpuFormat::R16Sscaled;
            if (size == 2) return GpuFormat::RG16Sscaled;
            if (size == 3) return GpuFormat::RGB16Sscaled;
            return GpuFormat::RGBA16Sscaled;
        }
        if (size == 1) return GpuFormat::R16Snorm;
        if (size == 2) return GpuFormat::RG16Snorm;
        if (size == 3) return GpuFormat::RGB16Snorm;
        return GpuFormat::RGBA16Snorm;
    }
    if (type == gl::kGlInt) {
        return GpuFormat::R32Sint;
    }
    if (type == gl::kGlUnsignedInt) {
        return size >= 4 ? GpuFormat::RGBA32Uint : GpuFormat::R32Uint;
    }
    return GpuFormat::RGBA32Float;
}

u32 GlIndexTypeToGpu(u32 gl_type) {
    switch (gl_type) {
        case gl::kGlUnsignedByte:  return 0;
        case gl::kGlUnsignedShort: return 1;
        case gl::kGlUnsignedInt:   return 2;
        default:                   return 1;
    }
}

u32 CalcMipLevels(u32 w, u32 h) {
    u32 m = std::max(w, h);
    u32 levels = 1;
    while (m > 1) {
        m >>= 1;
        ++levels;
    }
    return levels;
}

// Strip common GL extension suffixes for eglGetProcAddress alias resolution
std::string_view StripGlExtSuffix(std::string_view name) {
    constexpr std::string_view kSuffixes[] = {"OES", "EXT", "ARB", "KHR", "NV", "ANGLE", "APPLE"};
    for (auto suf : kSuffixes) {
        if (name.size() > suf.size() + 3 && name.ends_with(suf)) {
            return name.substr(0, name.size() - suf.size());
        }
    }
    return name;
}

f32 ReadF32Arg(const abi::CpuContext& ctx, u32 vreg) {
    f32 val = 0.0f;
    std::memcpy(&val, ctx.v[vreg], sizeof(f32));
    return val;
}

f64 ReadF64Arg(const abi::CpuContext& ctx, u32 vreg) {
    f64 val = 0.0;
    std::memcpy(&val, ctx.v[vreg], sizeof(f64));
    return val;
}

u64 ReadIntArg(const abi::CpuContext& ctx, const GuestMemCallbacks& mem, u32 idx) {
    if (idx < 8) return ctx.x[idx];
    return mem.Read<u64>(ctx.sp + static_cast<u64>(idx - 8u) * 8ULL);
}

// Well-known GLES extensions advertised by glGetString / glGetStringi
constexpr const char* kGlExtensionsList[] = {
    "GL_OES_vertex_array_object",
    "GL_OES_mapbuffer",
    "GL_EXT_map_buffer_range",
    "GL_EXT_texture_compression_s3tc",
    "GL_EXT_texture_compression_dxt1",
    "GL_EXT_texture_compression_rgtc",
    "GL_EXT_texture_compression_bptc",
    "GL_KHR_texture_compression_astc_ldr",
    "GL_EXT_texture_filter_anisotropic",
    "GL_EXT_sRGB",
    "GL_EXT_color_buffer_float",
    "GL_EXT_color_buffer_half_float",
    "GL_OES_element_index_uint",
    "GL_OES_depth24",
    "GL_OES_packed_depth_stencil",
    "GL_EXT_draw_elements_base_vertex",
    "GL_OES_draw_elements_base_vertex",
};

constexpr size_t kGlExtensionCount = sizeof(kGlExtensionsList) / sizeof(kGlExtensionsList[0]);

}  // namespace

// ============================================================================
// Construction & Utility
// ============================================================================

GlesRuntime::GlesRuntime() : writer_(&owned_writer_) {
    vaos_[0] = GlVao{0, 0, {}};
    EnableUploadStaging(2u * 1024u * 1024u);  // 2 MiB total (1 MiB per bank)
}

GlesRuntime::GlesRuntime(GpuCmdWriter& external_writer, u32 resource_id_base)
    : writer_(&external_writer),
      next_host_pool_id_(resource_id_base),
      next_host_tex_id_(resource_id_base),
      next_host_sampler_id_(resource_id_base),
      next_host_shader_id_(resource_id_base),
      next_sync_id_(resource_id_base) {
    vaos_[0] = GlVao{0, 0, {}};
    EnableUploadStaging(2u * 1024u * 1024u);
}

void GlesRuntime::EnableUploadStaging(size_t bytes) {
    const size_t per_bank = bytes > 0 ? std::max<size_t>(bytes / 2u, 4096u) : 0u;
    for (u32 b = 0; b < 2u; ++b) {
        upload_staging_[b] = {};
        upload_staging_cursor_[b] = 0;
        overflow_staging_[b].clear();
        overflow_slab_cursor_[b] = 0;
        staging_bank_in_use_[b] = false;
    }
    active_staging_bank_ = 0;
    staging_bank_bytes_ = per_bank;
}

u8* GlesRuntime::AllocUploadStaging(size_t size) {
    if (size == 0) return nullptr;
    const u32 bank = active_staging_bank_;
    auto& primary = upload_staging_[bank];
    auto& cursor = upload_staging_cursor_[bank];
    auto& overflow = overflow_staging_[bank];
    auto& overflow_cursor = overflow_slab_cursor_[bank];

    const size_t aligned = (size + 15u) & ~size_t{15u};
    if (primary.empty()) primary.resize(staging_bank_bytes_);
    if (cursor + aligned <= primary.size()) {
        u8* dst = primary.data() + cursor;
        cursor += aligned;
        return dst;
    }
    if (!overflow.empty() &&
        overflow_cursor + aligned <= overflow.back().size()) {
        u8* dst = overflow.back().data() + overflow_cursor;
        overflow_cursor += aligned;
        return dst;
    }
    constexpr size_t kMinOverflowSlab = 4ULL * 1024 * 1024;
    const size_t slab_bytes = std::max(aligned, kMinOverflowSlab);
    overflow.emplace_back(slab_bytes);
    overflow_cursor = aligned;
    return overflow.back().data();
}

void GlesRuntime::SetGuestScratchArena(VAddr base_va, size_t size) {
    guest_scratch_base_ = base_va;
    guest_scratch_size_ = size;
    guest_scratch_cursor_ = 0;
    interned_strings_.clear();
}

u32 GlesRuntime::GetHookId(std::string_view name) {
    if (auto id = interpose::FindEglGlesHookId(name)) {
        return *id;
    }
    auto base = StripGlExtSuffix(name);
    if (base != name) {
        if (auto id = interpose::FindEglGlesHookId(base)) {
            return *id;
        }
    }
    return 0;
}

VAddr GlesRuntime::GetProcAddress(std::string_view name) {
    const u32 hook_id = GetHookId(name);
    return hook_id != 0 ? HookIdToGuestPc(hook_id) : 0;
}

std::string_view GlesRuntime::GetStringView(u32 name) const {
    switch (name) {
        case gl::kGlVendor:             return "WasmNX";
        case gl::kGlRenderer:           return "WasmNX WebGPU GLES 3.2";
        case gl::kGlVersion:            return "OpenGL ES 3.2 WasmNX";
        case gl::kGlShadingLangVersion: return "OpenGL ES GLSL ES 3.20";
        case gl::kGlExtensions:
            return "GL_OES_vertex_array_object GL_OES_mapbuffer GL_EXT_map_buffer_range "
                   "GL_EXT_texture_compression_s3tc GL_KHR_texture_compression_astc_ldr "
                   "GL_EXT_texture_filter_anisotropic GL_EXT_sRGB GL_EXT_color_buffer_float "
                   "GL_OES_element_index_uint GL_OES_depth24 GL_OES_packed_depth_stencil "
                   "GL_EXT_draw_elements_base_vertex";
        default:
            return "";
    }
}

std::string_view GlesRuntime::GetEglStringView(u32 name) const {
    switch (name) {
        case gl::kEglVendor:     return "WasmNX";
        case gl::kEglVersion:    return "1.5 WasmNX";
        case gl::kEglClientApis: return "OpenGL_ES OpenGL";
        case gl::kEglExtensions:
            return "EGL_KHR_create_context EGL_KHR_surfaceless_context EGL_KHR_fence_sync "
                   "EGL_KHR_wait_sync EGL_KHR_get_all_proc_addresses EGL_NV_system_time";
        default:
            return "";
    }
}

const GlslLinkResult* GlesRuntime::GetLinkedProgram(u32 program_id) const {
    auto it = programs_.find(program_id);
    if (it == programs_.end() || !it->second.linked) return nullptr;
    return &it->second.link_result;
}

u32 GlesRuntime::ActiveDefaultColorTexId() const {
    auto it = surfaces_.find(current_draw_surface_);
    return it != surfaces_.end() ? it->second.color_tex_id : 0;
}

PAddr GlesRuntime::StageOrResolveGuestRange(const GuestMemCallbacks& mem, VAddr cpu_va, u64 size) {
    if (cpu_va == 0 || size == 0) return 0;
    const PAddr first_pa = mem.Translate(cpu_va);
    if (first_pa != 0) {
        bool contiguous = true;
        const u64 first_page = cpu_va & ~0xFFFULL;
        const u64 last_page = (cpu_va + size - 1) & ~0xFFFULL;
        const PAddr base_page_pa = first_pa & ~0xFFFULL;
        for (u64 page = first_page + 0x1000ULL; page <= last_page; page += 0x1000ULL) {
            if (mem.Translate(page) != base_page_pa + (page - first_page)) {
                contiguous = false;
                break;
            }
        }
        if (contiguous) return first_pa;
    }
    if (u8* dst = AllocUploadStaging(static_cast<size_t>(size))) {
        mem.ReadBytes(cpu_va, dst, static_cast<size_t>(size));
        return static_cast<PAddr>(reinterpret_cast<uintptr_t>(dst));
    }
    return first_pa;
}

PAddr GlesRuntime::StageHostBytes(const GuestMemCallbacks& mem, const void* data, size_t size) {
    if (!data || size == 0) return 0;
    // Prefer guest scratch arena if configured (makes flat-RAM tests verify actual uploaded bytes!)
    if (guest_scratch_base_ != 0 && size <= guest_scratch_size_ / 2) {
        VAddr va = AllocGuestScratch(size, 16);
        if (va != 0 && mem.WriteBytes(va, data, size)) {
            return mem.Translate(va);
        }
    }
    if (u8* dst = AllocUploadStaging(size)) {
        std::memcpy(dst, data, size);
        return static_cast<PAddr>(reinterpret_cast<uintptr_t>(dst));
    }
    return 0;
}

VAddr GlesRuntime::AllocGuestScratch(size_t size, size_t align) {
    if (guest_scratch_base_ == 0 || size == 0 || size > guest_scratch_size_) return 0;
    size_t cur = (guest_scratch_cursor_ + align - 1u) & ~(align - 1u);
    if (cur + size > guest_scratch_size_) {
        cur = 0;
    }
    VAddr out = guest_scratch_base_ + cur;
    guest_scratch_cursor_ = cur + size;
    return out;
}

VAddr GlesRuntime::InternGuestString(const GuestMemCallbacks& mem, std::string_view str) {
    std::string key(str);
    if (auto it = interned_strings_.find(key); it != interned_strings_.end()) {
        return it->second;
    }
    VAddr va = AllocGuestScratch(str.size() + 1, 8);
    if (va != 0) {
        mem.WriteBytes(va, str.data(), str.size());
        const u8 nul = 0;
        mem.WriteBytes(va + str.size(), &nul, 1);
        interned_strings_[key] = va;
        return va;
    }
    return 0;
}

// ============================================================================
// EGL 1.5 API
// ============================================================================

u64 GlesRuntime::EglGetDisplay(u64 /*native_display*/) {
    egl_error_ = gl::kEglSuccess;
    return 1ULL;  // Default display handle
}

u32 GlesRuntime::EglInitialize(const GuestMemCallbacks& mem, u64 dpy, VAddr major_ptr, VAddr minor_ptr) {
    if (dpy == 0) {
        egl_error_ = gl::kEglBadDisplay;
        return gl::kEglFalse;
    }
    egl_initialized_ = true;
    if (major_ptr != 0) mem.Write<i32>(major_ptr, 1);
    if (minor_ptr != 0) mem.Write<i32>(minor_ptr, 5);
    egl_error_ = gl::kEglSuccess;
    return gl::kEglTrue;
}

u32 GlesRuntime::EglTerminate(u64 dpy) {
    if (dpy == 0) {
        egl_error_ = gl::kEglBadDisplay;
        return gl::kEglFalse;
    }
    egl_initialized_ = false;
    egl_error_ = gl::kEglSuccess;
    return gl::kEglTrue;
}

u32 GlesRuntime::EglBindAPI(u32 api) {
    egl_bound_api_ = api;
    egl_error_ = gl::kEglSuccess;
    return gl::kEglTrue;
}

u32 GlesRuntime::EglChooseConfig(const GuestMemCallbacks& mem, u64 dpy, VAddr /*attrib_list*/,
                                 VAddr configs, i32 config_size, VAddr num_config) {
    if (dpy == 0) {
        egl_error_ = gl::kEglBadDisplay;
        return gl::kEglFalse;
    }
    if (configs != 0 && config_size >= 1) {
        mem.Write<u64>(configs, 1ULL);
    }
    if (num_config != 0) {
        mem.Write<i32>(num_config, 1);
    }
    egl_error_ = gl::kEglSuccess;
    return gl::kEglTrue;
}

u32 GlesRuntime::EglGetConfigs(const GuestMemCallbacks& mem, u64 dpy, VAddr configs,
                               i32 config_size, VAddr num_config) {
    return EglChooseConfig(mem, dpy, 0, configs, config_size, num_config);
}

u32 GlesRuntime::EglGetConfigAttrib(const GuestMemCallbacks& mem, u64 dpy, u64 /*config*/,
                                    i32 attribute, VAddr value_ptr) {
    if (dpy == 0 || value_ptr == 0) {
        egl_error_ = gl::kEglBadParameter;
        return gl::kEglFalse;
    }
    i32 val = 0;
    switch (static_cast<u32>(attribute)) {
        case gl::kEglBufferSize:       val = 32; break;
        case gl::kEglRedSize:
        case gl::kEglGreenSize:
        case gl::kEglBlueSize:
        case gl::kEglAlphaSize:        val = 8; break;
        case gl::kEglDepthSize:        val = 24; break;
        case gl::kEglStencilSize:      val = 8; break;
        case gl::kEglConfigId:         val = 1; break;
        case gl::kEglConfigCaveat:     val = static_cast<i32>(gl::kEglNone); break;
        case gl::kEglNativeRenderable: val = 1; break;
        case gl::kEglNativeVisualId:   val = 1; break;
        case gl::kEglSampleBuffers:    val = 0; break;
        case gl::kEglSamples:          val = 0; break;
        case gl::kEglSurfaceType:      val = static_cast<i32>(gl::kEglWindowBit | gl::kEglPbufferBit); break;
        case gl::kEglRenderableType:
            val = static_cast<i32>(gl::kEglOpenglEs2Bit | gl::kEglOpenglEs3Bit | gl::kEglOpenglBit);
            break;
        case gl::kEglMaxPbufferWidth:
        case gl::kEglMaxPbufferHeight: val = 8192; break;
        case gl::kEglMaxPbufferPixels: val = 8192 * 8192; break;
        default:                       val = 0; break;
    }
    mem.Write<i32>(value_ptr, val);
    egl_error_ = gl::kEglSuccess;
    return gl::kEglTrue;
}

u64 GlesRuntime::EglCreateWindowSurface(const GuestMemCallbacks& mem, u64 dpy, u64 /*config*/,
                                        u64 /*native_window*/, VAddr attrib_list) {
    if (dpy == 0) {
        egl_error_ = gl::kEglBadDisplay;
        return 0;
    }
    u32 width = 1280;
    u32 height = 720;
    if (attrib_list != 0) {
        for (size_t i = 0; i < 64; i += 2) {
            const u32 k = mem.Read<u32>(attrib_list + i * 4);
            if (k == gl::kEglNone) break;
            const i32 v = mem.Read<i32>(attrib_list + (i + 1) * 4);
            if (k == gl::kEglWidth && v > 0) width = static_cast<u32>(v);
            if (k == gl::kEglHeight && v > 0) height = static_cast<u32>(v);
        }
    }

    EglSurface surf;
    surf.handle = next_egl_surface_++;
    surf.width = width;
    surf.height = height;
    surf.color_tex_id = AllocHostTexId();
    surf.depth_tex_id = AllocHostTexId();
    surf.is_pbuffer = false;

    GpuCmdCreateTexture color_pkt{};
    color_pkt.tex_id = surf.color_tex_id;
    color_pkt.width = width;
    color_pkt.height = height;
    color_pkt.depth = 1;
    color_pkt.levels = 1;
    color_pkt.layers = 1;
    color_pkt.format = static_cast<u32>(GpuFormat::RGBA8Unorm);
    color_pkt.target = 1;
    writer_->EmitCreateTexture(color_pkt);

    GpuCmdCreateTexture depth_pkt{};
    depth_pkt.tex_id = surf.depth_tex_id;
    depth_pkt.width = width;
    depth_pkt.height = height;
    depth_pkt.depth = 1;
    depth_pkt.levels = 1;
    depth_pkt.layers = 1;
    depth_pkt.format = static_cast<u32>(GpuFormat::D24UnormS8Uint);
    depth_pkt.target = 1;
    writer_->EmitCreateTexture(depth_pkt);

    surfaces_[surf.handle] = surf;
    egl_error_ = gl::kEglSuccess;
    return surf.handle;
}

u64 GlesRuntime::EglCreatePbufferSurface(const GuestMemCallbacks& mem, u64 dpy, u64 config,
                                         VAddr attrib_list) {
    u64 h = EglCreateWindowSurface(mem, dpy, config, 0, attrib_list);
    if (h != 0) surfaces_[h].is_pbuffer = true;
    return h;
}

u32 GlesRuntime::EglDestroySurface(u64 /*dpy*/, u64 surface) {
    auto it = surfaces_.find(surface);
    if (it == surfaces_.end()) {
        egl_error_ = gl::kEglBadSurface;
        return gl::kEglFalse;
    }
    if (it->second.color_tex_id != 0) writer_->EmitDestroyTexture(it->second.color_tex_id);
    if (it->second.depth_tex_id != 0) writer_->EmitDestroyTexture(it->second.depth_tex_id);
    surfaces_.erase(it);
    if (current_draw_surface_ == surface) current_draw_surface_ = 0;
    if (current_read_surface_ == surface) current_read_surface_ = 0;
    egl_error_ = gl::kEglSuccess;
    return gl::kEglTrue;
}

u32 GlesRuntime::EglQuerySurface(const GuestMemCallbacks& mem, u64 /*dpy*/, u64 surface,
                                 i32 attribute, VAddr value_ptr) {
    auto it = surfaces_.find(surface);
    if (it == surfaces_.end() || value_ptr == 0) {
        egl_error_ = gl::kEglBadSurface;
        return gl::kEglFalse;
    }
    i32 val = 0;
    switch (static_cast<u32>(attribute)) {
        case gl::kEglWidth:    val = static_cast<i32>(it->second.width); break;
        case gl::kEglHeight:   val = static_cast<i32>(it->second.height); break;
        case gl::kEglConfigId: val = 1; break;
        default:               val = 0; break;
    }
    mem.Write<i32>(value_ptr, val);
    egl_error_ = gl::kEglSuccess;
    return gl::kEglTrue;
}

u64 GlesRuntime::EglCreateContext(const GuestMemCallbacks& mem, u64 dpy, u64 /*config*/,
                                  u64 /*share_ctx*/, VAddr attrib_list) {
    if (dpy == 0) {
        egl_error_ = gl::kEglBadDisplay;
        return 0;
    }
    u32 version = 3;
    if (attrib_list != 0) {
        for (size_t i = 0; i < 32; i += 2) {
            const u32 k = mem.Read<u32>(attrib_list + i * 4);
            if (k == gl::kEglNone) break;
            const u32 v = mem.Read<u32>(attrib_list + (i + 1) * 4);
            if (k == gl::kEglContextClientVersion) version = v;
        }
    }
    u64 handle = next_egl_context_++;
    contexts_[handle] = version;
    egl_error_ = gl::kEglSuccess;
    return handle;
}

u32 GlesRuntime::EglDestroyContext(u64 /*dpy*/, u64 ctx) {
    contexts_.erase(ctx);
    if (current_context_ == ctx) current_context_ = 0;
    egl_error_ = gl::kEglSuccess;
    return gl::kEglTrue;
}

u32 GlesRuntime::EglQueryContext(const GuestMemCallbacks& mem, u64 /*dpy*/, u64 ctx,
                                 i32 attribute, VAddr value_ptr) {
    auto it = contexts_.find(ctx);
    if (it == contexts_.end() || value_ptr == 0) {
        egl_error_ = gl::kEglBadContext;
        return gl::kEglFalse;
    }
    i32 val = 0;
    switch (static_cast<u32>(attribute)) {
        case gl::kEglConfigId:             val = 1; break;
        case gl::kEglContextClientType:    val = static_cast<i32>(egl_bound_api_); break;
        case gl::kEglContextClientVersion: val = static_cast<i32>(it->second); break;
        default:                           val = 0; break;
    }
    mem.Write<i32>(value_ptr, val);
    egl_error_ = gl::kEglSuccess;
    return gl::kEglTrue;
}

u32 GlesRuntime::EglMakeCurrent(u64 dpy, u64 draw_surf, u64 read_surf, u64 ctx) {
    current_display_ = dpy;
    current_draw_surface_ = draw_surf;
    current_read_surface_ = read_surf;
    current_context_ = ctx;
    if (auto it = surfaces_.find(draw_surf); it != surfaces_.end()) {
        vp_x_ = 0; vp_y_ = 0;
        vp_w_ = static_cast<i32>(it->second.width);
        vp_h_ = static_cast<i32>(it->second.height);
        sc_x_ = 0; sc_y_ = 0;
        sc_w_ = vp_w_; sc_h_ = vp_h_;
        active_rt_w_ = it->second.width;
        active_rt_h_ = it->second.height;
    }
    rt_dirty_ = true;
    viewport_dirty_ = true;
    scissor_dirty_ = true;
    egl_error_ = gl::kEglSuccess;
    return gl::kEglTrue;
}

u64 GlesRuntime::EglGetCurrentSurface(i32 readdraw) const {
    return static_cast<u32>(readdraw) == gl::kEglRead ? current_read_surface_ : current_draw_surface_;
}

u32 GlesRuntime::EglSwapInterval(u64 /*dpy*/, i32 interval) {
    if (auto it = surfaces_.find(current_draw_surface_); it != surfaces_.end()) {
        it->second.swap_interval = std::max(0, interval);
    }
    egl_error_ = gl::kEglSuccess;
    return gl::kEglTrue;
}

u32 GlesRuntime::EglSwapBuffers(u64 /*dpy*/, u64 surface) {
    u64 surf_h = surface != 0 ? surface : current_draw_surface_;
    auto it = surfaces_.find(surf_h);
    if (it == surfaces_.end()) {
        egl_error_ = gl::kEglBadSurface;
        return gl::kEglFalse;
    }
    writer_->EmitPresent(it->second.color_tex_id, 0, 0,
                         static_cast<i32>(it->second.width),
                         static_cast<i32>(it->second.height),
                         static_cast<u32>(std::max(0, it->second.swap_interval)),
                         kGpuPresentFlagFlipY);
    egl_error_ = gl::kEglSuccess;
    return gl::kEglTrue;
}

VAddr GlesRuntime::EglQueryString(const GuestMemCallbacks& mem, u64 /*dpy*/, i32 name) {
    egl_error_ = gl::kEglSuccess;
    return InternGuestString(mem, GetEglStringView(static_cast<u32>(name)));
}

u32 GlesRuntime::EglGetError() {
    u32 err = egl_error_;
    egl_error_ = gl::kEglSuccess;
    return err;
}

VAddr GlesRuntime::EglGetProcAddress(const GuestMemCallbacks& mem, VAddr procname_va) {
    std::string name = mem.ReadCString(procname_va, 256);
    egl_error_ = gl::kEglSuccess;
    return GetProcAddress(name);
}

// ============================================================================
// GL Queries & Pixel Store
// ============================================================================

VAddr GlesRuntime::GlGetString(const GuestMemCallbacks& mem, u32 name) {
    std::string_view sv = GetStringView(name);
    if (sv.empty()) {
        gl_error_ = gl::kGlInvalidEnum;
        return 0;
    }
    return InternGuestString(mem, sv);
}

VAddr GlesRuntime::GlGetStringi(const GuestMemCallbacks& mem, u32 name, u32 index) {
    if (name == gl::kGlExtensions && index < kGlExtensionCount) {
        return InternGuestString(mem, kGlExtensionsList[index]);
    }
    gl_error_ = gl::kGlInvalidValue;
    return 0;
}

void GlesRuntime::GlGetIntegerv(const GuestMemCallbacks& mem, u32 pname, VAddr data) {
    if (data == 0) return;
    auto write1 = [&](i32 v) { mem.Write<i32>(data, v); };
    switch (pname) {
        case gl::kGlMajorVersion:          write1(3); break;
        case gl::kGlMinorVersion:          write1(2); break;
        case gl::kGlNumExtensions:         write1(static_cast<i32>(kGlExtensionCount)); break;
        case gl::kGlMaxTextureSize:        write1(8192); break;
        case gl::kGlMaxCubeMapTexSize:     write1(8192); break;
        case gl::kGlMax3DTextureSize:      write1(2048); break;
        case gl::kGlMaxArrayTexLayers:     write1(256); break;
        case gl::kGlMaxVertexAttribs:      write1(16); break;
        case gl::kGlMaxTextureImageUnits:  write1(16); break;
        case gl::kGlMaxCombinedTexUnits:   write1(32); break;
        case gl::kGlMaxUniformBufferBinds: write1(16); break;
        case gl::kGlUniformBufOffAlign:    write1(256); break;
        case gl::kGlMaxColorAttachments:   write1(8); break;
        case gl::kGlMaxDrawBuffers:        write1(8); break;
        case gl::kGlMaxSamples:            write1(4); break;
        case gl::kGlCurrentProgram:        write1(static_cast<i32>(current_program_)); break;
        case gl::kGlArrayBufferBinding:    write1(static_cast<i32>(bound_array_buffer_)); break;
        case gl::kGlElemArrayBufBinding:   write1(static_cast<i32>(CurrentVao().element_array_buffer)); break;
        case gl::kGlVertexArrayBinding:    write1(static_cast<i32>(bound_vao_)); break;
        case gl::kGlFramebufferBinding:    write1(static_cast<i32>(bound_draw_fbo_)); break;
        case gl::kGlActiveTexture:         write1(static_cast<i32>(gl::kGlTexture0 + active_tex_unit_)); break;
        case gl::kGlTextureBinding2D:      write1(static_cast<i32>(bound_tex_2d_[active_tex_unit_])); break;
        case gl::kGlUnpackAlignment:       write1(unpack_alignment_); break;
        case gl::kGlPackAlignment:         write1(pack_alignment_); break;
        case gl::kGlUnpackRowLength:       write1(unpack_row_length_); break;
        case gl::kGlViewport: {
            i32 vp[4] = {vp_x_, vp_y_, vp_w_, vp_h_};
            mem.WriteBytes(data, vp, sizeof(vp));
            break;
        }
        case gl::kGlScissorBox: {
            i32 sc[4] = {sc_x_, sc_y_, sc_w_, sc_h_};
            mem.WriteBytes(data, sc, sizeof(sc));
            break;
        }
        case gl::kGlMaxViewportDims: {
            i32 dims[2] = {8192, 8192};
            mem.WriteBytes(data, dims, sizeof(dims));
            break;
        }
        default:
            write1(0);
            break;
    }
}

void GlesRuntime::GlGetBooleanv(const GuestMemCallbacks& mem, u32 pname, VAddr data) {
    if (data == 0) return;
    u8 val = static_cast<u8>(GlIsEnabled(pname) != 0 ? 1 : 0);
    mem.Write<u8>(data, val);
}

void GlesRuntime::GlGetFloatv(const GuestMemCallbacks& mem, u32 pname, VAddr data) {
    if (data == 0) return;
    if (pname == gl::kGlViewport) {
        f32 vp[4] = {static_cast<f32>(vp_x_), static_cast<f32>(vp_y_),
                     static_cast<f32>(vp_w_), static_cast<f32>(vp_h_)};
        mem.WriteBytes(data, vp, sizeof(vp));
        return;
    }
    mem.Write<f32>(data, 0.0f);
}

u32 GlesRuntime::GlGetError() {
    u32 e = gl_error_;
    gl_error_ = gl::kGlNoError;
    return e;
}

void GlesRuntime::GlPixelStorei(u32 pname, i32 param) {
    switch (pname) {
        case gl::kGlUnpackAlignment:   unpack_alignment_ = std::max(1, param); break;
        case gl::kGlUnpackRowLength:   unpack_row_length_ = std::max(0, param); break;
        case gl::kGlUnpackSkipRows:    unpack_skip_rows_ = std::max(0, param); break;
        case gl::kGlUnpackSkipPixels:  unpack_skip_pixels_ = std::max(0, param); break;
        case gl::kGlUnpackImageHeight: unpack_image_height_ = std::max(0, param); break;
        case gl::kGlPackAlignment:     pack_alignment_ = std::max(1, param); break;
        default: break;
    }
}

// ============================================================================
// Viewport / Scissor / Clear / Pipeline State
// ============================================================================

void GlesRuntime::GlViewport(i32 x, i32 y, i32 w, i32 h) {
    vp_x_ = x; vp_y_ = y; vp_w_ = std::max(0, w); vp_h_ = std::max(0, h);
    viewport_dirty_ = true;
}

void GlesRuntime::GlScissor(i32 x, i32 y, i32 w, i32 h) {
    sc_x_ = x; sc_y_ = y; sc_w_ = std::max(0, w); sc_h_ = std::max(0, h);
    scissor_dirty_ = true;
}

void GlesRuntime::GlDepthRangef(f32 n, f32 f) {
    depth_near_ = std::clamp(n, 0.0f, 1.0f);
    depth_far_ = std::clamp(f, 0.0f, 1.0f);
    viewport_dirty_ = true;
}

void GlesRuntime::GlClearColor(f32 r, f32 g, f32 b, f32 a) {
    clear_r_ = r; clear_g_ = g; clear_b_ = b; clear_a_ = a;
}

void GlesRuntime::GlClearDepthf(f32 d) {
    clear_depth_ = std::clamp(d, 0.0f, 1.0f);
}

void GlesRuntime::GlClearStencil(i32 s) {
    clear_stencil_ = s;
}

void GlesRuntime::GlClear(u32 mask) {
    FlushRenderTargets();
    FlushViewportAndScissor();
    if ((mask & gl::kGlColorBufferBit) != 0) {
        if (bound_draw_fbo_ == 0) {
            writer_->EmitClearColor(0, clear_r_, clear_g_, clear_b_, clear_a_);
        } else if (auto it = framebuffers_.find(bound_draw_fbo_); it != framebuffers_.end()) {
            const u32 n = std::max(1u, it->second.draw_buffer_count);
            for (u32 i = 0; i < n && i < 8; ++i) {
                writer_->EmitClearColor(i, clear_r_, clear_g_, clear_b_, clear_a_);
            }
        }
    }
    u32 ds_mask = 0;
    if ((mask & gl::kGlDepthBufferBit) != 0) ds_mask |= 1u;
    if ((mask & gl::kGlStencilBufferBit) != 0) ds_mask |= 2u;
    if (ds_mask != 0) {
        writer_->EmitClearDepthStencil(clear_depth_, static_cast<u32>(clear_stencil_), ds_mask);
    }
}

void GlesRuntime::GlClearBufferfv(const GuestMemCallbacks& mem, u32 buffer, i32 drawbuffer, VAddr value_va) {
    FlushRenderTargets();
    FlushViewportAndScissor();
    if (buffer == gl::kGlColor && value_va != 0) {
        f32 rgba[4]{};
        mem.ReadBytes(value_va, rgba, sizeof(rgba));
        writer_->EmitClearColor(static_cast<u32>(std::max(0, drawbuffer)), rgba[0], rgba[1], rgba[2], rgba[3]);
    } else if (buffer == gl::kGlDepth && value_va != 0) {
        f32 d = mem.Read<f32>(value_va);
        writer_->EmitClearDepthStencil(d, static_cast<u32>(clear_stencil_), 1u);
    }
}

void GlesRuntime::GlClearBufferiv(const GuestMemCallbacks& mem, u32 buffer, i32 drawbuffer, VAddr value_va) {
    FlushRenderTargets();
    FlushViewportAndScissor();
    if (buffer == gl::kGlStencil && value_va != 0) {
        i32 s = mem.Read<i32>(value_va);
        writer_->EmitClearDepthStencil(clear_depth_, static_cast<u32>(s), 2u);
    } else if (buffer == gl::kGlColor && value_va != 0) {
        i32 rgba[4]{};
        mem.ReadBytes(value_va, rgba, sizeof(rgba));
        writer_->EmitClearColor(static_cast<u32>(std::max(0, drawbuffer)),
                                static_cast<f32>(rgba[0]), static_cast<f32>(rgba[1]),
                                static_cast<f32>(rgba[2]), static_cast<f32>(rgba[3]));
    }
}

void GlesRuntime::GlClearBufferuiv(const GuestMemCallbacks& mem, u32 buffer, i32 drawbuffer, VAddr value_va) {
    FlushRenderTargets();
    FlushViewportAndScissor();
    if (buffer == gl::kGlColor && value_va != 0) {
        u32 rgba[4]{};
        mem.ReadBytes(value_va, rgba, sizeof(rgba));
        writer_->EmitClearColor(static_cast<u32>(std::max(0, drawbuffer)),
                                static_cast<f32>(rgba[0]), static_cast<f32>(rgba[1]),
                                static_cast<f32>(rgba[2]), static_cast<f32>(rgba[3]));
    }
}

void GlesRuntime::GlClearBufferfi(u32 /*buffer*/, i32 /*drawbuffer*/, f32 depth, i32 stencil) {
    FlushRenderTargets();
    FlushViewportAndScissor();
    writer_->EmitClearDepthStencil(depth, static_cast<u32>(stencil), 3u);
}

void GlesRuntime::GlEnable(u32 cap) {
    switch (cap) {
        case gl::kGlBlend:       blend_enabled_ = true; pipeline_dirty_ = true; break;
        case gl::kGlDepthTest:   depth_test_enabled_ = true; pipeline_dirty_ = true; break;
        case gl::kGlCullFace:    cull_face_enabled_ = true; pipeline_dirty_ = true; break;
        case gl::kGlScissorTest: scissor_test_enabled_ = true; scissor_dirty_ = true; break;
        case gl::kGlStencilTest: stencil_test_enabled_ = true; pipeline_dirty_ = true; break;
        default: break;
    }
}

void GlesRuntime::GlDisable(u32 cap) {
    switch (cap) {
        case gl::kGlBlend:       blend_enabled_ = false; pipeline_dirty_ = true; break;
        case gl::kGlDepthTest:   depth_test_enabled_ = false; pipeline_dirty_ = true; break;
        case gl::kGlCullFace:    cull_face_enabled_ = false; pipeline_dirty_ = true; break;
        case gl::kGlScissorTest: scissor_test_enabled_ = false; scissor_dirty_ = true; break;
        case gl::kGlStencilTest: stencil_test_enabled_ = false; pipeline_dirty_ = true; break;
        default: break;
    }
}

u32 GlesRuntime::GlIsEnabled(u32 cap) const {
    switch (cap) {
        case gl::kGlBlend:       return blend_enabled_ ? 1u : 0u;
        case gl::kGlDepthTest:   return depth_test_enabled_ ? 1u : 0u;
        case gl::kGlCullFace:    return cull_face_enabled_ ? 1u : 0u;
        case gl::kGlScissorTest: return scissor_test_enabled_ ? 1u : 0u;
        case gl::kGlStencilTest: return stencil_test_enabled_ ? 1u : 0u;
        default: return 0u;
    }
}

void GlesRuntime::GlBlendFunc(u32 sfactor, u32 dfactor) {
    GlBlendFuncSeparate(sfactor, dfactor, sfactor, dfactor);
}

void GlesRuntime::GlBlendFuncSeparate(u32 src_rgb, u32 dst_rgb, u32 src_a, u32 dst_a) {
    blend_src_rgb_ = src_rgb; blend_dst_rgb_ = dst_rgb;
    blend_src_a_ = src_a; blend_dst_a_ = dst_a;
    pipeline_dirty_ = true;
}

void GlesRuntime::GlBlendEquation(u32 mode) {
    GlBlendEquationSeparate(mode, mode);
}

void GlesRuntime::GlBlendEquationSeparate(u32 mode_rgb, u32 mode_a) {
    blend_op_rgb_ = mode_rgb; blend_op_a_ = mode_a;
    pipeline_dirty_ = true;
}

void GlesRuntime::GlBlendColor(f32 r, f32 g, f32 b, f32 a) {
    blend_color_[0] = r; blend_color_[1] = g; blend_color_[2] = b; blend_color_[3] = a;
}

void GlesRuntime::GlDepthFunc(u32 func) {
    depth_func_ = func;
    pipeline_dirty_ = true;
}

void GlesRuntime::GlDepthMask(u32 flag) {
    depth_write_enabled_ = (flag != 0);
    pipeline_dirty_ = true;
}

void GlesRuntime::GlStencilFunc(u32 func, i32 ref, u32 mask) {
    stencil_func_front_ = func; stencil_ref_front_ = ref; stencil_mask_front_ = mask;
}

void GlesRuntime::GlStencilFuncSeparate(u32 /*face*/, u32 func, i32 ref, u32 mask) {
    GlStencilFunc(func, ref, mask);
}

void GlesRuntime::GlStencilMask(u32 mask) {
    stencil_write_mask_front_ = mask;
}

void GlesRuntime::GlStencilMaskSeparate(u32 /*face*/, u32 mask) {
    stencil_write_mask_front_ = mask;
}

void GlesRuntime::GlStencilOp(u32 sfail, u32 dpfail, u32 dppass) {
    stencil_sfail_front_ = sfail; stencil_dpfail_front_ = dpfail; stencil_dppass_front_ = dppass;
}

void GlesRuntime::GlStencilOpSeparate(u32 /*face*/, u32 sfail, u32 dpfail, u32 dppass) {
    GlStencilOp(sfail, dpfail, dppass);
}

void GlesRuntime::GlCullFace(u32 mode) {
    cull_mode_ = mode;
    pipeline_dirty_ = true;
}

void GlesRuntime::GlFrontFace(u32 mode) {
    front_face_ = mode;
    pipeline_dirty_ = true;
}

void GlesRuntime::GlColorMask(u32 r, u32 g, u32 b, u32 a) {
    color_write_mask_ = (r ? 1u : 0u) | (g ? 2u : 0u) | (b ? 4u : 0u) | (a ? 8u : 0u);
    pipeline_dirty_ = true;
}

// ============================================================================
// Buffers (VBO, EBO, UBO, SSBO, PBO, Copy, MapBufferRange)
// ============================================================================

u32& GlesRuntime::BoundBufferSlot(u32 target) {
    switch (target) {
        case gl::kGlArrayBuffer:         return bound_array_buffer_;
        case gl::kGlElementArrayBuffer:  return CurrentVao().element_array_buffer;
        case gl::kGlUniformBuffer:       return bound_uniform_buffer_;
        case gl::kGlShaderStorageBuffer: return bound_storage_buffer_;
        case gl::kGlCopyReadBuffer:      return bound_copy_read_buffer_;
        case gl::kGlCopyWriteBuffer:     return bound_copy_write_buffer_;
        case gl::kGlPixelPackBuffer:     return bound_pixel_pack_buffer_;
        case gl::kGlPixelUnpackBuffer:   return bound_pixel_unpack_buffer_;
        default:                         return dummy_buffer_binding_;
    }
}

GlesRuntime::GlBuffer* GlesRuntime::GetBoundBuffer(u32 target) {
    u32 id = BoundBufferSlot(target);
    if (id == 0) return nullptr;
    auto it = buffers_.find(id);
    return it != buffers_.end() ? &it->second : nullptr;
}

void GlesRuntime::GlGenBuffers(const GuestMemCallbacks& mem, i32 n, VAddr buffers_va) {
    if (n <= 0 || buffers_va == 0) return;
    for (i32 i = 0; i < n; ++i) {
        u32 id = next_gl_buffer_++;
        GlBuffer buf;
        buf.gl_id = id;
        buf.pool_id = AllocHostPoolId();
        buffers_[id] = std::move(buf);
        mem.Write<u32>(buffers_va + static_cast<u64>(i) * 4ULL, id);
    }
}

void GlesRuntime::GlDeleteBuffers(const GuestMemCallbacks& mem, i32 n, VAddr buffers_va) {
    if (n <= 0 || buffers_va == 0) return;
    for (i32 i = 0; i < n; ++i) {
        u32 id = mem.Read<u32>(buffers_va + static_cast<u64>(i) * 4ULL);
        auto it = buffers_.find(id);
        if (it != buffers_.end()) {
            if (it->second.allocated_size > 0) {
                writer_->EmitDestroyBufferPool(it->second.pool_id);
            }
            buffers_.erase(it);
        }
        if (bound_array_buffer_ == id) bound_array_buffer_ = 0;
        if (bound_uniform_buffer_ == id) bound_uniform_buffer_ = 0;
        if (bound_storage_buffer_ == id) bound_storage_buffer_ = 0;
        if (bound_pixel_unpack_buffer_ == id) bound_pixel_unpack_buffer_ = 0;
        if (CurrentVao().element_array_buffer == id) CurrentVao().element_array_buffer = 0;
    }
}

u32 GlesRuntime::GlIsBuffer(u32 buffer) const {
    return buffers_.count(buffer) > 0 ? 1u : 0u;
}

void GlesRuntime::GlBindBuffer(u32 target, u32 buffer) {
    if (buffer != 0 && buffers_.find(buffer) == buffers_.end()) {
        GlBuffer b;
        b.gl_id = buffer;
        b.pool_id = AllocHostPoolId();
        buffers_[buffer] = std::move(b);
    }
    BoundBufferSlot(target) = buffer;
    if (target == gl::kGlElementArrayBuffer) {
        vertex_format_dirty_ = true;
    }
}

void GlesRuntime::GlBufferData(const GuestMemCallbacks& mem, u32 target, i64 size, VAddr data_va, u32 usage) {
    GlBuffer* buf = GetBoundBuffer(target);
    if (!buf || size < 0) {
        gl_error_ = gl::kGlInvalidValue;
        return;
    }
    const u64 byte_size = static_cast<u64>(size);
    const u64 aligned_size = std::max<u64>(256ULL, (byte_size + 3ULL) & ~3ULL);
    buf->size = byte_size;
    buf->usage = usage;
    buf->cpu_data.assign(static_cast<size_t>(aligned_size), 0);

    PAddr ram_off = 0;
    if (data_va != 0 && byte_size > 0) {
        mem.ReadBytes(data_va, buf->cpu_data.data(), static_cast<size_t>(byte_size));
        ram_off = StageOrResolveGuestRange(mem, data_va, byte_size);
    }

    // Create/recreate WebGPU buffer pool
    buf->allocated_size = aligned_size;
    writer_->EmitCreateBufferPool(buf->pool_id, 0, ram_off, aligned_size);
    if (data_va != 0 && byte_size > 0) {
        // Also emit explicit UploadBufferData if size is non-4-byte aligned or staging used
        const u64 upload_len = (byte_size + 3ULL) & ~3ULL;
        const PAddr upload_off = (upload_len == byte_size && ram_off != 0)
            ? ram_off
            : StageHostBytes(mem, buf->cpu_data.data(), static_cast<size_t>(upload_len));
        writer_->EmitUploadBufferData(buf->pool_id, 0, upload_len, upload_off);
    }
}

void GlesRuntime::GlBufferSubData(const GuestMemCallbacks& mem, u32 target, i64 offset, i64 size, VAddr data_va) {
    GlBuffer* buf = GetBoundBuffer(target);
    if (!buf || offset < 0 || size <= 0 || data_va == 0) return;
    const u64 off = static_cast<u64>(offset);
    const u64 sz = static_cast<u64>(size);
    if (off + sz > buf->cpu_data.size()) {
        buf->cpu_data.resize(static_cast<size_t>((off + sz + 3ULL) & ~3ULL), 0);
    }
    mem.ReadBytes(data_va, buf->cpu_data.data() + off, static_cast<size_t>(sz));
    const u64 aligned_off = off & ~3ULL;
    const u64 aligned_end = (off + sz + 3ULL) & ~3ULL;
    const u64 aligned_len = aligned_end - aligned_off;
    PAddr ram_off = (aligned_off == off && aligned_len == sz)
        ? StageOrResolveGuestRange(mem, data_va, sz)
        : StageHostBytes(mem, buf->cpu_data.data() + aligned_off, static_cast<size_t>(aligned_len));
    writer_->EmitUploadBufferData(buf->pool_id, aligned_off, aligned_len, ram_off);
}

void GlesRuntime::GlBindBufferBase(u32 target, u32 index, u32 buffer) {
    GlBindBuffer(target, buffer);
    u64 sz = 0;
    if (auto it = buffers_.find(buffer); it != buffers_.end()) sz = it->second.size;
    GlBindBufferRange(target, index, buffer, 0, static_cast<i64>(sz));
}

void GlesRuntime::GlBindBufferRange(u32 target, u32 index, u32 buffer, i64 offset, i64 size) {
    GlBindBuffer(target, buffer);
    if (target == gl::kGlUniformBuffer && index < ubo_bindings_.size()) {
        ubo_bindings_[index] = {buffer, static_cast<u64>(std::max<i64>(0, offset)),
                                static_cast<u64>(std::max<i64>(0, size))};
    } else if (target == gl::kGlShaderStorageBuffer && index < ssbo_bindings_.size()) {
        ssbo_bindings_[index] = {buffer, static_cast<u64>(std::max<i64>(0, offset)),
                                 static_cast<u64>(std::max<i64>(0, size))};
    }
}

void GlesRuntime::GlCopyBufferSubData(u32 read_target, u32 write_target,
                                      i64 read_off, i64 write_off, i64 size) {
    GlBuffer* src = GetBoundBuffer(read_target);
    GlBuffer* dst = GetBoundBuffer(write_target);
    if (!src || !dst || size <= 0 || read_off < 0 || write_off < 0) return;
    const u64 sz = static_cast<u64>(size);
    const u64 ro = static_cast<u64>(read_off);
    const u64 wo = static_cast<u64>(write_off);
    if (ro + sz <= src->cpu_data.size() && wo + sz <= dst->cpu_data.size()) {
        std::memcpy(dst->cpu_data.data() + wo, src->cpu_data.data() + ro, static_cast<size_t>(sz));
    }
    writer_->EmitCopyBufferToBuffer(src->pool_id, ro, dst->pool_id, wo, (sz + 3ULL) & ~3ULL);
}

VAddr GlesRuntime::GlMapBufferRange(const GuestMemCallbacks& mem, u32 target,
                                    i64 offset, i64 length, u32 access) {
    GlBuffer* buf = GetBoundBuffer(target);
    if (!buf || offset < 0 || length <= 0) {
        gl_error_ = gl::kGlInvalidOperation;
        return 0;
    }
    const u64 off = static_cast<u64>(offset);
    const u64 len = static_cast<u64>(length);
    if (off + len > buf->cpu_data.size()) {
        buf->cpu_data.resize(static_cast<size_t>((off + len + 3ULL) & ~3ULL), 0);
    }
    VAddr va = AllocGuestScratch(static_cast<size_t>(len), 16);
    if (va == 0) {
        // Fallback: return host buffer address in WASM64 flat mode
        va = static_cast<VAddr>(reinterpret_cast<uintptr_t>(buf->cpu_data.data() + off));
    } else if ((access & (gl::kGlMapInvalidateRangeBit | gl::kGlMapInvalidateBufBit)) == 0) {
        mem.WriteBytes(va, buf->cpu_data.data() + off, static_cast<size_t>(len));
    }
    buf->mapped = true;
    buf->map_va = va;
    buf->map_offset = off;
    buf->map_length = len;
    buf->map_access = access;
    return va;
}

VAddr GlesRuntime::GlMapBuffer(const GuestMemCallbacks& mem, u32 target, u32 access) {
    GlBuffer* buf = GetBoundBuffer(target);
    if (!buf || buf->size == 0) return 0;
    u32 bits = gl::kGlMapReadBit | gl::kGlMapWriteBit;
    if (access == gl::kGlWriteOnly) bits = gl::kGlMapWriteBit;
    return GlMapBufferRange(mem, target, 0, static_cast<i64>(buf->size), bits);
}

void GlesRuntime::GlFlushMappedBufferRange(const GuestMemCallbacks& mem, u32 target,
                                           i64 offset, i64 length) {
    GlBuffer* buf = GetBoundBuffer(target);
    if (!buf || !buf->mapped || offset < 0 || length <= 0) return;
    const u64 abs_off = buf->map_offset + static_cast<u64>(offset);
    const u64 len = std::min<u64>(static_cast<u64>(length), buf->map_length - static_cast<u64>(offset));
    if (guest_scratch_base_ != 0 && buf->map_va >= guest_scratch_base_ &&
        buf->map_va < guest_scratch_base_ + guest_scratch_size_) {
        mem.ReadBytes(buf->map_va + static_cast<u64>(offset),
                      buf->cpu_data.data() + abs_off, static_cast<size_t>(len));
    }
    const u64 aligned_off = abs_off & ~3ULL;
    const u64 aligned_len = ((abs_off + len + 3ULL) & ~3ULL) - aligned_off;
    PAddr ram_off = StageHostBytes(mem, buf->cpu_data.data() + aligned_off, static_cast<size_t>(aligned_len));
    writer_->EmitUploadBufferData(buf->pool_id, aligned_off, aligned_len, ram_off);
}

u32 GlesRuntime::GlUnmapBuffer(const GuestMemCallbacks& mem, u32 target) {
    GlBuffer* buf = GetBoundBuffer(target);
    if (!buf || !buf->mapped) return 0;
    if ((buf->map_access & gl::kGlMapWriteBit) != 0 &&
        (buf->map_access & gl::kGlMapFlushExplicitBit) == 0) {
        GlFlushMappedBufferRange(mem, target, 0, static_cast<i64>(buf->map_length));
    }
    buf->mapped = false;
    buf->map_va = 0;
    return 1u;
}

// ============================================================================
// Vertex Array Objects (VAOs) & Vertex Attributes
// ============================================================================

GlesRuntime::GlVao& GlesRuntime::CurrentVao() {
    auto it = vaos_.find(bound_vao_);
    if (it == vaos_.end()) {
        vaos_[bound_vao_] = GlVao{bound_vao_, 0, {}};
        return vaos_[bound_vao_];
    }
    return it->second;
}

void GlesRuntime::GlGenVertexArrays(const GuestMemCallbacks& mem, i32 n, VAddr arrays_va) {
    if (n <= 0 || arrays_va == 0) return;
    for (i32 i = 0; i < n; ++i) {
        u32 id = next_gl_vao_++;
        vaos_[id] = GlVao{id, 0, {}};
        mem.Write<u32>(arrays_va + static_cast<u64>(i) * 4ULL, id);
    }
}

void GlesRuntime::GlDeleteVertexArrays(const GuestMemCallbacks& mem, i32 n, VAddr arrays_va) {
    if (n <= 0 || arrays_va == 0) return;
    for (i32 i = 0; i < n; ++i) {
        u32 id = mem.Read<u32>(arrays_va + static_cast<u64>(i) * 4ULL);
        if (id == 0) continue;
        vaos_.erase(id);
        if (bound_vao_ == id) {
            bound_vao_ = 0;
            vertex_format_dirty_ = true;
        }
    }
}

u32 GlesRuntime::GlIsVertexArray(u32 array) const {
    return array != 0 && vaos_.count(array) > 0 ? 1u : 0u;
}

void GlesRuntime::GlBindVertexArray(u32 array) {
    if (vaos_.find(array) == vaos_.end()) {
        vaos_[array] = GlVao{array, 0, {}};
    }
    bound_vao_ = array;
    vertex_format_dirty_ = true;
}

void GlesRuntime::GlEnableVertexAttribArray(u32 index) {
    if (index >= 16) return;
    CurrentVao().attribs[index].enabled = true;
    vertex_format_dirty_ = true;
}

void GlesRuntime::GlDisableVertexAttribArray(u32 index) {
    if (index >= 16) return;
    CurrentVao().attribs[index].enabled = false;
    vertex_format_dirty_ = true;
}

void GlesRuntime::GlVertexAttribPointer(u32 index, i32 size, u32 type, u32 normalized,
                                        i32 stride, VAddr pointer) {
    if (index >= 16) return;
    auto& a = CurrentVao().attribs[index];
    a.size = size;
    a.type = type;
    a.normalized = (normalized != 0);
    a.integer = false;
    a.stride = stride;
    a.offset = pointer;
    a.buffer_id = bound_array_buffer_;
    vertex_format_dirty_ = true;
}

void GlesRuntime::GlVertexAttribIPointer(u32 index, i32 size, u32 type, i32 stride, VAddr pointer) {
    if (index >= 16) return;
    auto& a = CurrentVao().attribs[index];
    a.size = size;
    a.type = type;
    a.normalized = false;
    a.integer = true;
    a.stride = stride;
    a.offset = pointer;
    a.buffer_id = bound_array_buffer_;
    vertex_format_dirty_ = true;
}

void GlesRuntime::GlVertexAttribDivisor(u32 index, u32 divisor) {
    if (index >= 16) return;
    CurrentVao().attribs[index].divisor = divisor;
    vertex_format_dirty_ = true;
}

// ============================================================================
// Textures, Compressed Textures, Mipmaps, Samplers
// ============================================================================

GlesRuntime::GlTexture* GlesRuntime::GetBoundTexture(u32 target) {
    u32 norm = NormalizeTextureTarget(target);
    u32 id = 0;
    switch (norm) {
        case gl::kGlTextureCubeMap: id = bound_tex_cube_[active_tex_unit_]; break;
        case gl::kGlTexture2DArray: id = bound_tex_2d_array_[active_tex_unit_]; break;
        case gl::kGlTexture3D:      id = bound_tex_3d_[active_tex_unit_]; break;
        case gl::kGlTexture2D:
        default:                    id = bound_tex_2d_[active_tex_unit_]; break;
    }
    if (id == 0) return nullptr;
    auto it = textures_.find(id);
    return it != textures_.end() ? &it->second : nullptr;
}

void GlesRuntime::GlGenTextures(const GuestMemCallbacks& mem, i32 n, VAddr textures_va) {
    if (n <= 0 || textures_va == 0) return;
    for (i32 i = 0; i < n; ++i) {
        u32 id = next_gl_tex_++;
        GlTexture t;
        t.gl_id = id;
        t.host_tex_id = AllocHostTexId();
        textures_[id] = std::move(t);
        mem.Write<u32>(textures_va + static_cast<u64>(i) * 4ULL, id);
    }
}

void GlesRuntime::GlDeleteTextures(const GuestMemCallbacks& mem, i32 n, VAddr textures_va) {
    if (n <= 0 || textures_va == 0) return;
    for (i32 i = 0; i < n; ++i) {
        u32 id = mem.Read<u32>(textures_va + static_cast<u64>(i) * 4ULL);
        auto it = textures_.find(id);
        if (it != textures_.end()) {
            if (it->second.created) writer_->EmitDestroyTexture(it->second.host_tex_id);
            if (it->second.sampler.host_sampler_id != 0) {
                writer_->EmitDestroySampler(it->second.sampler.host_sampler_id);
            }
            textures_.erase(it);
        }
        for (u32 u = 0; u < 32; ++u) {
            if (bound_tex_2d_[u] == id) bound_tex_2d_[u] = 0;
            if (bound_tex_cube_[u] == id) bound_tex_cube_[u] = 0;
            if (bound_tex_2d_array_[u] == id) bound_tex_2d_array_[u] = 0;
            if (bound_tex_3d_[u] == id) bound_tex_3d_[u] = 0;
        }
    }
}

u32 GlesRuntime::GlIsTexture(u32 texture) const {
    return textures_.count(texture) > 0 ? 1u : 0u;
}

void GlesRuntime::GlActiveTexture(u32 texture_unit) {
    if (texture_unit >= gl::kGlTexture0 && texture_unit < gl::kGlTexture0 + 32) {
        active_tex_unit_ = texture_unit - gl::kGlTexture0;
    }
}

void GlesRuntime::GlBindTexture(u32 target, u32 texture) {
    u32 norm = NormalizeTextureTarget(target);
    if (texture != 0 && textures_.find(texture) == textures_.end()) {
        GlTexture t;
        t.gl_id = texture;
        t.host_tex_id = AllocHostTexId();
        t.gl_target = norm;
        t.gpu_target = GlTargetToGpuTarget(norm);
        textures_[texture] = std::move(t);
    }
    switch (norm) {
        case gl::kGlTextureCubeMap: bound_tex_cube_[active_tex_unit_] = texture; break;
        case gl::kGlTexture2DArray: bound_tex_2d_array_[active_tex_unit_] = texture; break;
        case gl::kGlTexture3D:      bound_tex_3d_[active_tex_unit_] = texture; break;
        case gl::kGlTexture2D:
        default:                    bound_tex_2d_[active_tex_unit_] = texture; break;
    }
}

void GlesRuntime::GlTexStorage2D(u32 target, i32 levels, u32 internalformat, i32 width, i32 height) {
    GlTexture* tex = GetBoundTexture(target);
    if (!tex || width <= 0 || height <= 0 || levels <= 0) return;
    u32 norm = NormalizeTextureTarget(target);
    tex->gl_target = norm;
    tex->gpu_target = GlTargetToGpuTarget(norm);
    tex->width = static_cast<u32>(width);
    tex->height = static_cast<u32>(height);
    tex->depth = 1;
    tex->levels = static_cast<u32>(levels);
    tex->layers = (norm == gl::kGlTextureCubeMap) ? 6u : 1u;
    tex->internal_format = internalformat;
    tex->gpu_format = GlInternalFormatToGpu(internalformat);
    tex->immutable = true;
    tex->created = true;

    GpuCmdCreateTexture pkt{};
    pkt.tex_id = tex->host_tex_id;
    pkt.width = tex->width;
    pkt.height = tex->height;
    pkt.depth = 1;
    pkt.levels = tex->levels;
    pkt.layers = tex->layers;
    pkt.format = static_cast<u32>(tex->gpu_format);
    pkt.target = tex->gpu_target;
    writer_->EmitCreateTexture(pkt);
}

void GlesRuntime::GlTexStorage3D(u32 target, i32 levels, u32 internalformat,
                                 i32 width, i32 height, i32 depth) {
    GlTexture* tex = GetBoundTexture(target);
    if (!tex || width <= 0 || height <= 0 || depth <= 0 || levels <= 0) return;
    u32 norm = NormalizeTextureTarget(target);
    tex->gl_target = norm;
    tex->gpu_target = GlTargetToGpuTarget(norm);
    tex->width = static_cast<u32>(width);
    tex->height = static_cast<u32>(height);
    tex->depth = (norm == gl::kGlTexture3D) ? static_cast<u32>(depth) : 1u;
    tex->layers = (norm == gl::kGlTexture2DArray) ? static_cast<u32>(depth) : 1u;
    tex->levels = static_cast<u32>(levels);
    tex->internal_format = internalformat;
    tex->gpu_format = GlInternalFormatToGpu(internalformat);
    tex->immutable = true;
    tex->created = true;

    GpuCmdCreateTexture pkt{};
    pkt.tex_id = tex->host_tex_id;
    pkt.width = tex->width;
    pkt.height = tex->height;
    pkt.depth = tex->depth;
    pkt.levels = tex->levels;
    pkt.layers = tex->layers;
    pkt.format = static_cast<u32>(tex->gpu_format);
    pkt.target = tex->gpu_target;
    writer_->EmitCreateTexture(pkt);
}

void GlesRuntime::GlTexImage2D(const GuestMemCallbacks& mem, u32 target, i32 level, i32 internalformat,
                               i32 width, i32 height, i32 /*border*/, u32 format, u32 type, VAddr pixels_va) {
    GlTexture* tex = GetBoundTexture(target);
    if (!tex || width <= 0 || height <= 0 || level < 0) return;

    const u32 norm = NormalizeTextureTarget(target);
    const u32 layer = CubeFaceLayer(target);
    bool needs_rgb_expand = false;
    GpuFormat gpu_fmt = GlInternalFormatToGpu(static_cast<u32>(internalformat), format, type, &needs_rgb_expand);
    if (format == gl::kGlRgb && type == gl::kGlUnsignedByte) {
        needs_rgb_expand = true;
    }

    const u32 w = static_cast<u32>(width);
    const u32 h = static_cast<u32>(height);
    const u32 mip = static_cast<u32>(level);

    if (mip == 0 && (!tex->created || tex->width != w || tex->height != h || tex->gpu_format != gpu_fmt)) {
        tex->gl_target = norm;
        tex->gpu_target = GlTargetToGpuTarget(norm);
        tex->width = w;
        tex->height = h;
        tex->depth = 1;
        tex->layers = (norm == gl::kGlTextureCubeMap) ? 6u : 1u;
        tex->levels = std::max(tex->levels, 1u);
        tex->internal_format = static_cast<u32>(internalformat);
        tex->gpu_format = gpu_fmt;
        tex->is_compressed = false;
        tex->created = true;

        GpuCmdCreateTexture pkt{};
        pkt.tex_id = tex->host_tex_id;
        pkt.width = tex->width;
        pkt.height = tex->height;
        pkt.depth = 1;
        pkt.levels = tex->levels;
        pkt.layers = tex->layers;
        pkt.format = static_cast<u32>(tex->gpu_format);
        pkt.target = tex->gpu_target;
        writer_->EmitCreateTexture(pkt);
    } else if (mip >= tex->levels && tex->created) {
        tex->levels = mip + 1u;
        GpuCmdCreateTexture pkt{};
        pkt.tex_id = tex->host_tex_id;
        pkt.width = tex->width;
        pkt.height = tex->height;
        pkt.depth = 1;
        pkt.levels = tex->levels;
        pkt.layers = tex->layers;
        pkt.format = static_cast<u32>(tex->gpu_format);
        pkt.target = tex->gpu_target;
        writer_->EmitCreateTexture(pkt);
    }

    // Check PBO vs guest VA pixel source
    const GlBuffer* pbo = (bound_pixel_unpack_buffer_ != 0) ? GetBoundBuffer(gl::kGlPixelUnpackBuffer) : nullptr;
    if (!pbo && pixels_va == 0) {
        return;  // Allocate-only texture (e.g. FBO render target)
    }

    const u32 src_bpp = GlPixelBytesPerTexel(format, type);
    const u32 row_pixels = unpack_row_length_ > 0 ? static_cast<u32>(unpack_row_length_) : w;
    const u32 align = static_cast<u32>(std::max(1, unpack_alignment_));
    const u32 src_row_stride = ((row_pixels * src_bpp + align - 1u) / align) * align;
    const u64 skip_bytes = static_cast<u64>(unpack_skip_rows_) * src_row_stride +
                           static_cast<u64>(unpack_skip_pixels_) * src_bpp;

    const bool tightly_packed = !needs_rgb_expand && !pbo &&
                                unpack_row_length_ == 0 && unpack_skip_rows_ == 0 &&
                                unpack_skip_pixels_ == 0 && src_row_stride == w * src_bpp;

    std::vector<u8> converted;
    u32 upload_row_stride = w * src_bpp;
    PAddr ram_off = 0;
    u64 upload_bytes = 0;

    if (tightly_packed) {
        upload_bytes = static_cast<u64>(w) * h * src_bpp;
        ram_off = StageOrResolveGuestRange(mem, pixels_va, upload_bytes);
        if (mip == 0 && gpu_fmt == GpuFormat::RGBA8Unorm && upload_bytes <= 16ULL * 1024ULL * 1024ULL) {
            tex->mip0_rgba.resize(static_cast<size_t>(upload_bytes));
            mem.ReadBytes(pixels_va, tex->mip0_rgba.data(), static_cast<size_t>(upload_bytes));
        }
    } else {
        const u32 dst_bpp = needs_rgb_expand ? 4u : src_bpp;
        upload_row_stride = w * dst_bpp;
        upload_bytes = static_cast<u64>(upload_row_stride) * h;
        converted.resize(static_cast<size_t>(upload_bytes), 0);

        std::vector<u8> row_buf(w * src_bpp, 0);
        for (u32 y = 0; y < h; ++y) {
            const u64 src_off = skip_bytes + static_cast<u64>(y) * src_row_stride;
            if (pbo) {
                if (pixels_va + src_off + row_buf.size() <= pbo->cpu_data.size()) {
                    std::memcpy(row_buf.data(), pbo->cpu_data.data() + pixels_va + src_off, row_buf.size());
                }
            } else {
                mem.ReadBytes(pixels_va + src_off, row_buf.data(), row_buf.size());
            }
            u8* dst_row = converted.data() + static_cast<size_t>(y) * upload_row_stride;
            if (needs_rgb_expand) {
                for (u32 x = 0; x < w; ++x) {
                    dst_row[x * 4 + 0] = row_buf[x * 3 + 0];
                    dst_row[x * 4 + 1] = row_buf[x * 3 + 1];
                    dst_row[x * 4 + 2] = row_buf[x * 3 + 2];
                    dst_row[x * 4 + 3] = 255u;
                }
            } else {
                std::memcpy(dst_row, row_buf.data(), row_buf.size());
            }
        }
        if (mip == 0 && (gpu_fmt == GpuFormat::RGBA8Unorm || gpu_fmt == GpuFormat::RGBA8UnormSrgb) &&
            upload_bytes <= 16ULL * 1024ULL * 1024ULL) {
            tex->mip0_rgba = converted;
        }
        ram_off = StageHostBytes(mem, converted.data(), converted.size());
    }

    GpuCmdUploadTexture up{};
    up.tex_id = tex->host_tex_id;
    up.mip_level = mip;
    up.array_layer = layer;
    up.is_block_linear = 0;
    up.gob_height_log2 = 0;
    up.row_stride = upload_row_stride;
    up.guest_ram_offset = ram_off;
    up.byte_size = upload_bytes;
    writer_->EmitUploadTexture(up);
}

void GlesRuntime::GlTexSubImage2D(const GuestMemCallbacks& mem, u32 target, i32 level,
                                  i32 xoffset, i32 yoffset, i32 width, i32 height,
                                  u32 format, u32 type, VAddr pixels_va) {
    GlTexture* tex = GetBoundTexture(target);
    if (!tex || !tex->created || width <= 0 || height <= 0 || level < 0) return;

    const u32 mip_w = std::max(1u, tex->width >> static_cast<u32>(level));
    const u32 mip_h = std::max(1u, tex->height >> static_cast<u32>(level));
    if (xoffset == 0 && yoffset == 0 && static_cast<u32>(width) == mip_w && static_cast<u32>(height) == mip_h) {
        GlTexImage2D(mem, target, level, static_cast<i32>(tex->internal_format),
                     width, height, 0, format, type, pixels_va);
        return;
    }

    // Partial region update: stage into a temp buffer pool & CopyBufferToTexture!
    const GlBuffer* pbo = (bound_pixel_unpack_buffer_ != 0) ? GetBoundBuffer(gl::kGlPixelUnpackBuffer) : nullptr;
    if (!pbo && pixels_va == 0) return;

    const bool rgb_expand = (format == gl::kGlRgb && type == gl::kGlUnsignedByte);
    const u32 src_bpp = GlPixelBytesPerTexel(format, type);
    const u32 dst_bpp = rgb_expand ? 4u : src_bpp;
    const u32 w = static_cast<u32>(width);
    const u32 h = static_cast<u32>(height);
    const u32 row_pixels = unpack_row_length_ > 0 ? static_cast<u32>(unpack_row_length_) : w;
    const u32 align = static_cast<u32>(std::max(1, unpack_alignment_));
    const u32 src_row_stride = ((row_pixels * src_bpp + align - 1u) / align) * align;
    const u64 skip_bytes = static_cast<u64>(unpack_skip_rows_) * src_row_stride +
                           static_cast<u64>(unpack_skip_pixels_) * src_bpp;
    // WebGPU CopyBufferToTexture requires 256-byte row alignment
    const u32 dst_row_stride = ((w * dst_bpp + 255u) & ~255u);
    std::vector<u8> staged(static_cast<size_t>(dst_row_stride) * h, 0);
    std::vector<u8> row_buf(w * src_bpp, 0);

    for (u32 y = 0; y < h; ++y) {
        const u64 src_off = skip_bytes + static_cast<u64>(y) * src_row_stride;
        if (pbo) {
            if (pixels_va + src_off + row_buf.size() <= pbo->cpu_data.size()) {
                std::memcpy(row_buf.data(), pbo->cpu_data.data() + pixels_va + src_off, row_buf.size());
            }
        } else {
            mem.ReadBytes(pixels_va + src_off, row_buf.data(), row_buf.size());
        }
        u8* dst_row = staged.data() + static_cast<size_t>(y) * dst_row_stride;
        if (rgb_expand) {
            for (u32 x = 0; x < w; ++x) {
                dst_row[x * 4 + 0] = row_buf[x * 3 + 0];
                dst_row[x * 4 + 1] = row_buf[x * 3 + 1];
                dst_row[x * 4 + 2] = row_buf[x * 3 + 2];
                dst_row[x * 4 + 3] = 255u;
            }
        } else {
            std::memcpy(dst_row, row_buf.data(), row_buf.size());
        }
    }

    const u32 tmp_pool = AllocHostPoolId();
    const PAddr ram_off = StageHostBytes(mem, staged.data(), staged.size());
    writer_->EmitCreateBufferPool(tmp_pool, 0, ram_off, staged.size());
    GpuCmdCopyBufferToTexture cpy{};
    cpy.src_pool = tmp_pool;
    cpy.dst_tex = tex->host_tex_id;
    cpy.src_off = 0;
    cpy.x = static_cast<u32>(std::max(0, xoffset));
    cpy.y = static_cast<u32>(std::max(0, yoffset));
    cpy.z = 0;
    cpy.w = w;
    cpy.h = h;
    cpy.d = 1;
    cpy.mip = static_cast<u32>(level);
    cpy.layer = CubeFaceLayer(target);
    writer_->EmitCopyBufferToTexture(cpy);
    writer_->EmitDestroyBufferPool(tmp_pool);
}

void GlesRuntime::GlTexImage3D(const GuestMemCallbacks& mem, u32 target, i32 level, i32 internalformat,
                               i32 width, i32 height, i32 depth, i32 /*border*/,
                               u32 format, u32 type, VAddr pixels_va) {
    GlTexture* tex = GetBoundTexture(target);
    if (!tex || width <= 0 || height <= 0 || depth <= 0 || level < 0) return;
    u32 norm = NormalizeTextureTarget(target);
    GpuFormat gpu_fmt = GlInternalFormatToGpu(static_cast<u32>(internalformat), format, type);
    if (level == 0 && !tex->created) {
        tex->gl_target = norm;
        tex->gpu_target = GlTargetToGpuTarget(norm);
        tex->width = static_cast<u32>(width);
        tex->height = static_cast<u32>(height);
        tex->depth = (norm == gl::kGlTexture3D) ? static_cast<u32>(depth) : 1u;
        tex->layers = (norm == gl::kGlTexture2DArray) ? static_cast<u32>(depth) : 1u;
        tex->levels = 1;
        tex->internal_format = static_cast<u32>(internalformat);
        tex->gpu_format = gpu_fmt;
        tex->created = true;

        GpuCmdCreateTexture pkt{};
        pkt.tex_id = tex->host_tex_id;
        pkt.width = tex->width;
        pkt.height = tex->height;
        pkt.depth = tex->depth;
        pkt.levels = tex->levels;
        pkt.layers = tex->layers;
        pkt.format = static_cast<u32>(tex->gpu_format);
        pkt.target = tex->gpu_target;
        writer_->EmitCreateTexture(pkt);
    }
    if (pixels_va == 0) return;
    const u32 bpp = GlPixelBytesPerTexel(format, type);
    const u64 slice_bytes = static_cast<u64>(width) * static_cast<u64>(height) * bpp;
    for (i32 z = 0; z < depth; ++z) {
        GpuCmdUploadTexture up{};
        up.tex_id = tex->host_tex_id;
        up.mip_level = static_cast<u32>(level);
        up.array_layer = static_cast<u32>(z);
        up.row_stride = static_cast<u32>(width) * bpp;
        up.guest_ram_offset = StageOrResolveGuestRange(mem, pixels_va + static_cast<u64>(z) * slice_bytes, slice_bytes);
        up.byte_size = slice_bytes;
        writer_->EmitUploadTexture(up);
    }
}

void GlesRuntime::GlTexSubImage3D(const GuestMemCallbacks& mem, u32 target, i32 level,
                                  i32 /*xoff*/, i32 /*yoff*/, i32 zoff,
                                  i32 width, i32 height, i32 depth, u32 format, u32 type, VAddr pixels_va) {
    GlTexture* tex = GetBoundTexture(target);
    if (!tex || !tex->created || pixels_va == 0 || width <= 0 || height <= 0 || depth <= 0) return;
    const u32 bpp = GlPixelBytesPerTexel(format, type);
    const u64 slice_bytes = static_cast<u64>(width) * static_cast<u64>(height) * bpp;
    for (i32 z = 0; z < depth; ++z) {
        GpuCmdUploadTexture up{};
        up.tex_id = tex->host_tex_id;
        up.mip_level = static_cast<u32>(level);
        up.array_layer = static_cast<u32>(std::max(0, zoff + z));
        up.row_stride = static_cast<u32>(width) * bpp;
        up.guest_ram_offset = StageOrResolveGuestRange(mem, pixels_va + static_cast<u64>(z) * slice_bytes, slice_bytes);
        up.byte_size = slice_bytes;
        writer_->EmitUploadTexture(up);
    }
}

void GlesRuntime::GlCompressedTexImage2D(const GuestMemCallbacks& mem, u32 target, i32 level,
                                         u32 internalformat, i32 width, i32 height, i32 /*border*/,
                                         i32 image_size, VAddr data_va) {
    GlTexture* tex = GetBoundTexture(target);
    if (!tex || width <= 0 || height <= 0 || level < 0 || image_size <= 0) return;
    const u32 norm = NormalizeTextureTarget(target);
    const GpuFormat gpu_fmt = GlInternalFormatToGpu(internalformat);
    if (level == 0 && !tex->created) {
        tex->gl_target = norm;
        tex->gpu_target = GlTargetToGpuTarget(norm);
        tex->width = static_cast<u32>(width);
        tex->height = static_cast<u32>(height);
        tex->depth = 1;
        tex->layers = (norm == gl::kGlTextureCubeMap) ? 6u : 1u;
        tex->levels = 1;
        tex->internal_format = internalformat;
        tex->gpu_format = gpu_fmt;
        tex->is_compressed = true;
        tex->created = true;

        GpuCmdCreateTexture pkt{};
        pkt.tex_id = tex->host_tex_id;
        pkt.width = tex->width;
        pkt.height = tex->height;
        pkt.depth = 1;
        pkt.levels = tex->levels;
        pkt.layers = tex->layers;
        pkt.format = static_cast<u32>(tex->gpu_format);
        pkt.target = tex->gpu_target;
        writer_->EmitCreateTexture(pkt);
    }
    const GlBuffer* pbo = (bound_pixel_unpack_buffer_ != 0) ? GetBoundBuffer(gl::kGlPixelUnpackBuffer) : nullptr;
    if (!pbo && data_va == 0) return;

    PAddr ram_off = 0;
    if (pbo && data_va + static_cast<u64>(image_size) <= pbo->cpu_data.size()) {
        ram_off = StageHostBytes(mem, pbo->cpu_data.data() + data_va, static_cast<size_t>(image_size));
    } else {
        ram_off = StageOrResolveGuestRange(mem, data_va, static_cast<u64>(image_size));
    }

    GpuCmdUploadTexture up{};
    up.tex_id = tex->host_tex_id;
    up.mip_level = static_cast<u32>(level);
    up.array_layer = CubeFaceLayer(target);
    up.is_block_linear = 0;
    up.row_stride = 0;  // WebGpuExecutor computes compressed block row stride automatically
    up.guest_ram_offset = ram_off;
    up.byte_size = static_cast<u64>(image_size);
    writer_->EmitUploadTexture(up);
}

void GlesRuntime::GlCompressedTexSubImage2D(const GuestMemCallbacks& mem, u32 target, i32 level,
                                            i32 /*xoff*/, i32 /*yoff*/, i32 width, i32 height,
                                            u32 format, i32 image_size, VAddr data_va) {
    GlCompressedTexImage2D(mem, target, level, format, width, height, 0, image_size, data_va);
}

void GlesRuntime::GlTexParameteri(u32 target, u32 pname, i32 param) {
    GlTexture* tex = GetBoundTexture(target);
    if (!tex) return;
    auto& sp = tex->sampler;
    switch (pname) {
        case gl::kGlTextureMinFilter:   sp.min_filter = static_cast<u32>(param); sp.dirty = true; break;
        case gl::kGlTextureMagFilter:   sp.mag_filter = static_cast<u32>(param); sp.dirty = true; break;
        case gl::kGlTextureWrapS:       sp.wrap_s = static_cast<u32>(param); sp.dirty = true; break;
        case gl::kGlTextureWrapT:       sp.wrap_t = static_cast<u32>(param); sp.dirty = true; break;
        case gl::kGlTextureWrapR:       sp.wrap_r = static_cast<u32>(param); sp.dirty = true; break;
        case gl::kGlTextureCompareMode: sp.compare_mode = static_cast<u32>(param); sp.dirty = true; break;
        case gl::kGlTextureCompareFunc: sp.compare_func = static_cast<u32>(param); sp.dirty = true; break;
        default: break;
    }
}

void GlesRuntime::GlTexParameterf(u32 target, u32 pname, f32 param) {
    GlTexture* tex = GetBoundTexture(target);
    if (!tex) return;
    auto& sp = tex->sampler;
    switch (pname) {
        case gl::kGlTextureMinLod:        sp.lod_min = param; sp.dirty = true; break;
        case gl::kGlTextureMaxLod:        sp.lod_max = param; sp.dirty = true; break;
        case gl::kGlTextureMaxAnisotropy: sp.max_aniso = std::clamp(param, 1.0f, 16.0f); sp.dirty = true; break;
        default:                          GlTexParameteri(target, pname, static_cast<i32>(param)); break;
    }
}

void GlesRuntime::GlGenerateMipmap(const GuestMemCallbacks& mem, u32 target) {
    GlTexture* tex = GetBoundTexture(target);
    if (!tex || !tex->created || tex->width == 0 || tex->height == 0) return;
    const u32 target_levels = CalcMipLevels(tex->width, tex->height);
    if (target_levels <= 1) return;

    if (tex->levels < target_levels) {
        tex->levels = target_levels;
        GpuCmdCreateTexture pkt{};
        pkt.tex_id = tex->host_tex_id;
        pkt.width = tex->width;
        pkt.height = tex->height;
        pkt.depth = tex->depth;
        pkt.levels = tex->levels;
        pkt.layers = tex->layers;
        pkt.format = static_cast<u32>(tex->gpu_format);
        pkt.target = tex->gpu_target;
        writer_->EmitCreateTexture(pkt);
        if (!tex->mip0_rgba.empty()) {
            GpuCmdUploadTexture up{};
            up.tex_id = tex->host_tex_id;
            up.mip_level = 0;
            up.array_layer = 0;
            up.row_stride = tex->width * 4u;
            up.guest_ram_offset = StageHostBytes(mem, tex->mip0_rgba.data(), tex->mip0_rgba.size());
            up.byte_size = tex->mip0_rgba.size();
            writer_->EmitUploadTexture(up);
        }
    }

    // Generate software box-filtered RGBA8 mip chain when base level shadow is available
    if (!tex->mip0_rgba.empty() && tex->mip0_rgba.size() == static_cast<size_t>(tex->width) * tex->height * 4u) {
        std::vector<u8> prev = tex->mip0_rgba;
        u32 pw = tex->width;
        u32 ph = tex->height;
        for (u32 lvl = 1; lvl < tex->levels; ++lvl) {
            u32 nw = std::max(1u, pw >> 1);
            u32 nh = std::max(1u, ph >> 1);
            std::vector<u8> cur(static_cast<size_t>(nw) * nh * 4u, 0);
            for (u32 y = 0; y < nh; ++y) {
                for (u32 x = 0; x < nw; ++x) {
                    u32 x0 = std::min(pw - 1, x * 2);
                    u32 x1 = std::min(pw - 1, x * 2 + 1);
                    u32 y0 = std::min(ph - 1, y * 2);
                    u32 y1 = std::min(ph - 1, y * 2 + 1);
                    for (u32 c = 0; c < 4; ++c) {
                        u32 sum = prev[(y0 * pw + x0) * 4 + c] + prev[(y0 * pw + x1) * 4 + c] +
                                  prev[(y1 * pw + x0) * 4 + c] + prev[(y1 * pw + x1) * 4 + c];
                        cur[(y * nw + x) * 4 + c] = static_cast<u8>((sum + 2u) >> 2);
                    }
                }
            }
            GpuCmdUploadTexture up{};
            up.tex_id = tex->host_tex_id;
            up.mip_level = lvl;
            up.array_layer = 0;
            up.row_stride = nw * 4u;
            up.guest_ram_offset = StageHostBytes(mem, cur.data(), cur.size());
            up.byte_size = cur.size();
            writer_->EmitUploadTexture(up);
            prev = std::move(cur);
            pw = nw;
            ph = nh;
        }
    }
}

void GlesRuntime::GlGenSamplers(const GuestMemCallbacks& mem, i32 n, VAddr samplers_va) {
    if (n <= 0 || samplers_va == 0) return;
    for (i32 i = 0; i < n; ++i) {
        u32 id = next_gl_sampler_++;
        samplers_[id] = GlSamplerObj{id, {}};
        mem.Write<u32>(samplers_va + static_cast<u64>(i) * 4ULL, id);
    }
}

void GlesRuntime::GlDeleteSamplers(const GuestMemCallbacks& mem, i32 n, VAddr samplers_va) {
    if (n <= 0 || samplers_va == 0) return;
    for (i32 i = 0; i < n; ++i) {
        u32 id = mem.Read<u32>(samplers_va + static_cast<u64>(i) * 4ULL);
        auto it = samplers_.find(id);
        if (it != samplers_.end()) {
            if (it->second.params.host_sampler_id != 0) {
                writer_->EmitDestroySampler(it->second.params.host_sampler_id);
            }
            samplers_.erase(it);
        }
        for (u32 u = 0; u < 32; ++u) {
            if (bound_samplers_[u] == id) bound_samplers_[u] = 0;
        }
    }
}

u32 GlesRuntime::GlIsSampler(u32 sampler) const {
    return samplers_.count(sampler) > 0 ? 1u : 0u;
}

void GlesRuntime::GlBindSampler(u32 unit, u32 sampler) {
    if (unit < bound_samplers_.size()) {
        bound_samplers_[unit] = sampler;
    }
}

void GlesRuntime::GlSamplerParameteri(u32 sampler, u32 pname, i32 param) {
    auto it = samplers_.find(sampler);
    if (it == samplers_.end()) return;
    auto& sp = it->second.params;
    switch (pname) {
        case gl::kGlTextureMinFilter:   sp.min_filter = static_cast<u32>(param); sp.dirty = true; break;
        case gl::kGlTextureMagFilter:   sp.mag_filter = static_cast<u32>(param); sp.dirty = true; break;
        case gl::kGlTextureWrapS:       sp.wrap_s = static_cast<u32>(param); sp.dirty = true; break;
        case gl::kGlTextureWrapT:       sp.wrap_t = static_cast<u32>(param); sp.dirty = true; break;
        case gl::kGlTextureWrapR:       sp.wrap_r = static_cast<u32>(param); sp.dirty = true; break;
        case gl::kGlTextureCompareMode: sp.compare_mode = static_cast<u32>(param); sp.dirty = true; break;
        case gl::kGlTextureCompareFunc: sp.compare_func = static_cast<u32>(param); sp.dirty = true; break;
        default: break;
    }
}

void GlesRuntime::GlSamplerParameterf(u32 sampler, u32 pname, f32 param) {
    auto it = samplers_.find(sampler);
    if (it == samplers_.end()) return;
    auto& sp = it->second.params;
    switch (pname) {
        case gl::kGlTextureMinLod:        sp.lod_min = param; sp.dirty = true; break;
        case gl::kGlTextureMaxLod:        sp.lod_max = param; sp.dirty = true; break;
        case gl::kGlTextureMaxAnisotropy: sp.max_aniso = std::clamp(param, 1.0f, 16.0f); sp.dirty = true; break;
        default:                          GlSamplerParameteri(sampler, pname, static_cast<i32>(param)); break;
    }
}

u32 GlesRuntime::EnsureSamplerEmitted(GlSamplerParams& sp) {
    if (sp.host_sampler_id == 0) {
        sp.host_sampler_id = AllocHostSamplerId();
        sp.dirty = true;
    }
    if (sp.dirty) {
        GpuCmdCreateSampler pkt{};
        pkt.sampler_id = sp.host_sampler_id;
        pkt.min_filter = (sp.min_filter == gl::kGlNearest ||
                          sp.min_filter == gl::kGlNearestMipmapNearest ||
                          sp.min_filter == gl::kGlNearestMipmapLinear) ? 0u : 1u;
        pkt.mag_filter = (sp.mag_filter == gl::kGlNearest) ? 0u : 1u;
        pkt.wrap_s = GlWrapToGpu(sp.wrap_s);
        pkt.wrap_t = GlWrapToGpu(sp.wrap_t);
        pkt.wrap_r = GlWrapToGpu(sp.wrap_r);
        pkt.lod_min = std::max(0.0f, sp.lod_min);
        pkt.lod_max = std::max(pkt.lod_min, sp.lod_max);
        pkt.max_aniso = sp.max_aniso;
        pkt.compare_mode = (sp.compare_mode == gl::kGlCompareRefToTexture) ? 1u : 0u;
        pkt.compare_func = GlCompareFuncToGpu(sp.compare_func);
        // Offset 0x34 (reserved) carries mipFilter in WebGpuExecutor (0=nearest, 1=linear)
        pkt.reserved = (sp.min_filter == gl::kGlNearestMipmapNearest ||
                        sp.min_filter == gl::kGlLinearMipmapNearest ||
                        sp.min_filter == gl::kGlNearest) ? 0u : 1u;
        writer_->EmitCreateSampler(pkt);
        sp.dirty = false;
    }
    return sp.host_sampler_id;
}

// ============================================================================
// Renderbuffers & Framebuffers (FBO / RBO / Blit)
// ============================================================================

void GlesRuntime::GlGenRenderbuffers(const GuestMemCallbacks& mem, i32 n, VAddr rbs_va) {
    if (n <= 0 || rbs_va == 0) return;
    for (i32 i = 0; i < n; ++i) {
        u32 id = next_gl_rbo_++;
        GlRenderbuffer rb;
        rb.gl_id = id;
        rb.host_tex_id = AllocHostTexId();
        renderbuffers_[id] = rb;
        mem.Write<u32>(rbs_va + static_cast<u64>(i) * 4ULL, id);
    }
}

void GlesRuntime::GlDeleteRenderbuffers(const GuestMemCallbacks& mem, i32 n, VAddr rbs_va) {
    if (n <= 0 || rbs_va == 0) return;
    for (i32 i = 0; i < n; ++i) {
        u32 id = mem.Read<u32>(rbs_va + static_cast<u64>(i) * 4ULL);
        auto it = renderbuffers_.find(id);
        if (it != renderbuffers_.end()) {
            if (it->second.width > 0) writer_->EmitDestroyTexture(it->second.host_tex_id);
            renderbuffers_.erase(it);
        }
        if (bound_rbo_ == id) bound_rbo_ = 0;
    }
}

u32 GlesRuntime::GlIsRenderbuffer(u32 rb) const {
    return renderbuffers_.count(rb) > 0 ? 1u : 0u;
}

void GlesRuntime::GlBindRenderbuffer(u32 /*target*/, u32 rb) {
    if (rb != 0 && renderbuffers_.find(rb) == renderbuffers_.end()) {
        GlRenderbuffer r;
        r.gl_id = rb;
        r.host_tex_id = AllocHostTexId();
        renderbuffers_[rb] = r;
    }
    bound_rbo_ = rb;
}

void GlesRuntime::GlRenderbufferStorage(u32 /*target*/, u32 internalformat, i32 width, i32 height) {
    auto it = renderbuffers_.find(bound_rbo_);
    if (it == renderbuffers_.end() || width <= 0 || height <= 0) return;
    auto& rb = it->second;
    rb.width = static_cast<u32>(width);
    rb.height = static_cast<u32>(height);
    rb.internal_format = internalformat;
    rb.gpu_format = GlInternalFormatToGpu(internalformat);

    GpuCmdCreateTexture pkt{};
    pkt.tex_id = rb.host_tex_id;
    pkt.width = rb.width;
    pkt.height = rb.height;
    pkt.depth = 1;
    pkt.levels = 1;
    pkt.layers = 1;
    pkt.format = static_cast<u32>(rb.gpu_format);
    pkt.target = 1;
    writer_->EmitCreateTexture(pkt);
}

void GlesRuntime::GlGenFramebuffers(const GuestMemCallbacks& mem, i32 n, VAddr fbs_va) {
    if (n <= 0 || fbs_va == 0) return;
    for (i32 i = 0; i < n; ++i) {
        u32 id = next_gl_fbo_++;
        GlFramebuffer fb;
        fb.gl_id = id;
        framebuffers_[id] = fb;
        mem.Write<u32>(fbs_va + static_cast<u64>(i) * 4ULL, id);
    }
}

void GlesRuntime::GlDeleteFramebuffers(const GuestMemCallbacks& mem, i32 n, VAddr fbs_va) {
    if (n <= 0 || fbs_va == 0) return;
    for (i32 i = 0; i < n; ++i) {
        u32 id = mem.Read<u32>(fbs_va + static_cast<u64>(i) * 4ULL);
        framebuffers_.erase(id);
        if (bound_draw_fbo_ == id) { bound_draw_fbo_ = 0; rt_dirty_ = true; }
        if (bound_read_fbo_ == id) { bound_read_fbo_ = 0; }
    }
}

u32 GlesRuntime::GlIsFramebuffer(u32 fb) const {
    return framebuffers_.count(fb) > 0 ? 1u : 0u;
}

void GlesRuntime::GlBindFramebuffer(u32 target, u32 fb) {
    if (fb != 0 && framebuffers_.find(fb) == framebuffers_.end()) {
        GlFramebuffer f;
        f.gl_id = fb;
        framebuffers_[fb] = f;
    }
    if (target == gl::kGlFramebuffer || target == gl::kGlDrawFramebuffer) {
        bound_draw_fbo_ = fb;
        rt_dirty_ = true;
    }
    if (target == gl::kGlFramebuffer || target == gl::kGlReadFramebuffer) {
        bound_read_fbo_ = fb;
    }
}

void GlesRuntime::GlFramebufferTexture2D(u32 target, u32 attachment, u32 /*textarget*/, u32 texture, i32 level) {
    GlFramebufferTextureLayer(target, attachment, texture, level, 0);
}

void GlesRuntime::GlFramebufferTextureLayer(u32 target, u32 attachment, u32 texture, i32 level, i32 layer) {
    const u32 fbo_id = (target == gl::kGlReadFramebuffer) ? bound_read_fbo_ : bound_draw_fbo_;
    auto fit = framebuffers_.find(fbo_id);
    if (fit == framebuffers_.end()) return;

    GlFboAttachment att{};
    if (texture != 0) {
        auto tit = textures_.find(texture);
        if (tit != textures_.end()) {
            att.host_tex_id = tit->second.host_tex_id;
            att.gl_obj_id = texture;
            att.width = std::max(1u, tit->second.width >> static_cast<u32>(std::max(0, level)));
            att.height = std::max(1u, tit->second.height >> static_cast<u32>(std::max(0, level)));
            att.level = level;
            att.layer = layer;
            att.is_rbo = false;
        }
    }

    if (attachment >= gl::kGlColorAttachment0 && attachment < gl::kGlColorAttachment0 + 8) {
        fit->second.color[attachment - gl::kGlColorAttachment0] = att;
    } else if (attachment == gl::kGlDepthAttachment) {
        fit->second.depth = att;
    } else if (attachment == gl::kGlStencilAttachment) {
        fit->second.stencil = att;
    } else if (attachment == gl::kGlDepthStencilAttach) {
        fit->second.depth = att;
        fit->second.stencil = att;
    }
    if (target != gl::kGlReadFramebuffer) rt_dirty_ = true;
}

void GlesRuntime::GlFramebufferRenderbuffer(u32 target, u32 attachment, u32 /*rbtarget*/, u32 renderbuffer) {
    const u32 fbo_id = (target == gl::kGlReadFramebuffer) ? bound_read_fbo_ : bound_draw_fbo_;
    auto fit = framebuffers_.find(fbo_id);
    if (fit == framebuffers_.end()) return;

    GlFboAttachment att{};
    if (renderbuffer != 0) {
        auto rit = renderbuffers_.find(renderbuffer);
        if (rit != renderbuffers_.end()) {
            att.host_tex_id = rit->second.host_tex_id;
            att.gl_obj_id = renderbuffer;
            att.width = rit->second.width;
            att.height = rit->second.height;
            att.is_rbo = true;
        }
    }
    if (attachment >= gl::kGlColorAttachment0 && attachment < gl::kGlColorAttachment0 + 8) {
        fit->second.color[attachment - gl::kGlColorAttachment0] = att;
    } else if (attachment == gl::kGlDepthAttachment) {
        fit->second.depth = att;
    } else if (attachment == gl::kGlStencilAttachment) {
        fit->second.stencil = att;
    } else if (attachment == gl::kGlDepthStencilAttach) {
        fit->second.depth = att;
        fit->second.stencil = att;
    }
    if (target != gl::kGlReadFramebuffer) rt_dirty_ = true;
}

void GlesRuntime::GlDrawBuffers(const GuestMemCallbacks& mem, i32 n, VAddr bufs_va) {
    auto fit = framebuffers_.find(bound_draw_fbo_);
    if (fit == framebuffers_.end() || n <= 0 || bufs_va == 0) return;
    u32 count = static_cast<u32>(std::min(n, 8));
    fit->second.draw_buffer_count = count;
    for (u32 i = 0; i < count; ++i) {
        fit->second.draw_buffers[i] = mem.Read<u32>(bufs_va + static_cast<u64>(i) * 4ULL);
    }
    rt_dirty_ = true;
}

void GlesRuntime::GlReadBuffer(u32 mode) {
    if (auto fit = framebuffers_.find(bound_read_fbo_); fit != framebuffers_.end()) {
        fit->second.read_buffer = mode;
    }
}

u32 GlesRuntime::GlCheckFramebufferStatus(u32 /*target*/) const {
    return gl::kGlFramebufferComplete;
}

void GlesRuntime::GlBlitFramebuffer(i32 sx0, i32 sy0, i32 sx1, i32 sy1,
                                    i32 dx0, i32 dy0, i32 dx1, i32 dy1, u32 mask, u32 /*filter*/) {
    auto resolve_color = [&](u32 fbo_id) -> u32 {
        if (fbo_id == 0) {
            auto sit = surfaces_.find(current_draw_surface_);
            return sit != surfaces_.end() ? sit->second.color_tex_id : 0;
        }
        auto fit = framebuffers_.find(fbo_id);
        return fit != framebuffers_.end() ? fit->second.color[0].host_tex_id : 0;
    };
    auto resolve_depth = [&](u32 fbo_id) -> u32 {
        if (fbo_id == 0) {
            auto sit = surfaces_.find(current_draw_surface_);
            return sit != surfaces_.end() ? sit->second.depth_tex_id : 0;
        }
        auto fit = framebuffers_.find(fbo_id);
        return fit != framebuffers_.end() ? fit->second.depth.host_tex_id : 0;
    };

    const u32 w = static_cast<u32>(std::min(std::abs(sx1 - sx0), std::abs(dx1 - dx0)));
    const u32 h = static_cast<u32>(std::min(std::abs(sy1 - sy0), std::abs(dy1 - dy0)));
    if (w == 0 || h == 0) return;

    auto emit_copy = [&](u32 src_tex, u32 dst_tex) {
        if (src_tex == 0 || dst_tex == 0 || src_tex == dst_tex) return;
        GpuCmdCopyTextureToTexture pkt{};
        pkt.src_tex = src_tex;
        pkt.dst_tex = dst_tex;
        pkt.src_x = static_cast<u32>(std::max(0, std::min(sx0, sx1)));
        pkt.src_y = static_cast<u32>(std::max(0, std::min(sy0, sy1)));
        pkt.dst_x = static_cast<u32>(std::max(0, std::min(dx0, dx1)));
        pkt.dst_y = static_cast<u32>(std::max(0, std::min(dy0, dy1)));
        pkt.width = w;
        pkt.height = h;
        pkt.depth = 1;
        writer_->EmitCopyTextureToTexture(pkt);
    };

    if ((mask & gl::kGlColorBufferBit) != 0) {
        emit_copy(resolve_color(bound_read_fbo_), resolve_color(bound_draw_fbo_));
    }
    if ((mask & gl::kGlDepthBufferBit) != 0) {
        emit_copy(resolve_depth(bound_read_fbo_), resolve_depth(bound_draw_fbo_));
    }
}

// ============================================================================
// Shaders, Programs, Uniforms
// ============================================================================

u32 GlesRuntime::GlCreateShader(u32 type) {
    u32 id = next_gl_shader_++;
    GlShader sh;
    sh.gl_id = id;
    sh.gl_type = type;
    shaders_[id] = std::move(sh);
    return id;
}

void GlesRuntime::GlShaderSource(const GuestMemCallbacks& mem, u32 shader, i32 count,
                                 VAddr strings_va, VAddr lengths_va) {
    auto it = shaders_.find(shader);
    if (it == shaders_.end() || count <= 0 || strings_va == 0) return;
    std::string combined;
    for (i32 i = 0; i < count; ++i) {
        VAddr str_va = mem.Read<u64>(strings_va + static_cast<u64>(i) * 8ULL);
        if (str_va == 0) continue;
        i32 len = -1;
        if (lengths_va != 0) {
            len = mem.Read<i32>(lengths_va + static_cast<u64>(i) * 4ULL);
        }
        if (len >= 0) {
            std::string part(static_cast<size_t>(len), '\0');
            mem.ReadBytes(str_va, part.data(), static_cast<size_t>(len));
            combined += part;
        } else {
            combined += mem.ReadCString(str_va, 256u * 1024u);
        }
    }
    it->second.source = std::move(combined);
}

void GlesRuntime::GlCompileShader(u32 shader) {
    auto it = shaders_.find(shader);
    if (it == shaders_.end()) return;
    auto& sh = it->second;
    GlslStage stage = (sh.gl_type == gl::kGlFragmentShader)
        ? GlslStage::Fragment
        : (sh.gl_type == gl::kGlComputeShader ? GlslStage::Compute : GlslStage::Vertex);
    sh.compile_result = CompileGlslToWgsl(stage, sh.source);
    sh.compiled = sh.compile_result.success;
    sh.info_log = sh.compile_result.error;
}

void GlesRuntime::GlGetShaderiv(const GuestMemCallbacks& mem, u32 shader, u32 pname, VAddr params_va) {
    if (params_va == 0) return;
    auto it = shaders_.find(shader);
    if (it == shaders_.end()) {
        mem.Write<i32>(params_va, 0);
        return;
    }
    const auto& sh = it->second;
    switch (pname) {
        case gl::kGlShaderType:         mem.Write<i32>(params_va, static_cast<i32>(sh.gl_type)); break;
        case gl::kGlCompileStatus:      mem.Write<i32>(params_va, sh.compiled ? 1 : 0); break;
        case gl::kGlInfoLogLength:      mem.Write<i32>(params_va, sh.info_log.empty() ? 0 : static_cast<i32>(sh.info_log.size() + 1)); break;
        case gl::kGlShaderSourceLength: mem.Write<i32>(params_va, static_cast<i32>(sh.source.size() + 1)); break;
        case gl::kGlDeleteStatus:       mem.Write<i32>(params_va, 0); break;
        default:                        mem.Write<i32>(params_va, 0); break;
    }
}

void GlesRuntime::GlGetShaderInfoLog(const GuestMemCallbacks& mem, u32 shader, i32 max_len,
                                     VAddr length_va, VAddr info_log_va) {
    auto it = shaders_.find(shader);
    std::string_view log = (it != shaders_.end()) ? std::string_view(it->second.info_log) : std::string_view{};
    const size_t copy_len = (max_len > 0) ? std::min(log.size(), static_cast<size_t>(max_len - 1)) : 0;
    if (length_va != 0) mem.Write<i32>(length_va, static_cast<i32>(copy_len));
    if (info_log_va != 0 && max_len > 0) {
        if (copy_len > 0) mem.WriteBytes(info_log_va, log.data(), copy_len);
        const u8 nul = 0;
        mem.WriteBytes(info_log_va + copy_len, &nul, 1);
    }
}

void GlesRuntime::GlDeleteShader(u32 shader) {
    shaders_.erase(shader);
}

u32 GlesRuntime::GlIsShader(u32 shader) const {
    return shaders_.count(shader) > 0 ? 1u : 0u;
}

u32 GlesRuntime::GlCreateProgram() {
    u32 id = next_gl_program_++;
    GlProgram p;
    p.gl_id = id;
    programs_[id] = std::move(p);
    return id;
}

void GlesRuntime::GlAttachShader(u32 program, u32 shader) {
    auto pit = programs_.find(program);
    auto sit = shaders_.find(shader);
    if (pit == programs_.end() || sit == shaders_.end()) return;
    if (sit->second.gl_type == gl::kGlVertexShader) pit->second.vs_shader_id = shader;
    else if (sit->second.gl_type == gl::kGlFragmentShader) pit->second.fs_shader_id = shader;
}

void GlesRuntime::GlDetachShader(u32 program, u32 shader) {
    auto pit = programs_.find(program);
    if (pit == programs_.end()) return;
    if (pit->second.vs_shader_id == shader) pit->second.vs_shader_id = 0;
    if (pit->second.fs_shader_id == shader) pit->second.fs_shader_id = 0;
}

void GlesRuntime::GlBindAttribLocation(const GuestMemCallbacks& mem, u32 program, u32 index, VAddr name_va) {
    auto pit = programs_.find(program);
    if (pit == programs_.end() || name_va == 0) return;
    pit->second.attrib_bindings[mem.ReadCString(name_va, 256)] = index;
}

void GlesRuntime::GlLinkProgram(u32 program) {
    auto pit = programs_.find(program);
    if (pit == programs_.end()) return;
    auto& prog = pit->second;

    auto vs_it = shaders_.find(prog.vs_shader_id);
    auto fs_it = shaders_.find(prog.fs_shader_id);
    if (vs_it == shaders_.end() || fs_it == shaders_.end()) {
        prog.linked = false;
        prog.info_log = "Missing vertex or fragment shader";
        return;
    }

    GlslCompileOptions opts;
    opts.attrib_locations = prog.attrib_bindings;
    // Match OpenGL ES lower-left FBO orientation inside WebGPU's top-left FBOs
    // (paired with inverted front_face and kGpuPresentFlagFlipY on EglSwapBuffers)
    // so both direct draws and offscreen-FBO passes have consistent Y orientation.
    opts.flip_y = true;
    prog.link_result = LinkGlslProgramToWgsl(vs_it->second.source, fs_it->second.source, opts);
    prog.linked = prog.link_result.success;
    prog.info_log = prog.link_result.error;
    if (!prog.linked) return;

    // Emit CreateShaderModule for both compiled WGSL stages
    prog.host_vs_id = AllocHostShaderId();
    prog.host_fs_id = AllocHostShaderId();
    writer_->EmitCreateShaderModule(prog.host_vs_id, 0u, prog.link_result.vertex.wgsl);
    writer_->EmitCreateShaderModule(prog.host_fs_id, 1u, prog.link_result.fragment.wgsl);

    // Initialize default UBO backing storage
    prog.default_ubo_data.assign(prog.link_result.ubo_size, 0);
    prog.default_ubo_dirty = (prog.link_result.ubo_size > 0);
    if (prog.link_result.ubo_size > 0 && prog.default_ubo_pool_id == 0) {
        prog.default_ubo_pool_id = AllocHostPoolId();
        prog.default_ubo_pool_size = std::max<u64>(256ULL, prog.link_result.ubo_size);
        writer_->EmitCreateBufferPool(prog.default_ubo_pool_id, 0, 0, prog.default_ubo_pool_size);
    }

    // Build deterministic uniform location table
    prog.uniform_name_to_loc.clear();
    prog.uniform_locs.clear();
    std::vector<UniformField> sorted_fields;
    for (const auto& [_, uf] : prog.link_result.uniforms) sorted_fields.push_back(uf);
    std::sort(sorted_fields.begin(), sorted_fields.end(), [](const UniformField& a, const UniformField& b) {
        if (a.is_sampler != b.is_sampler) return !a.is_sampler;
        if (a.byte_offset != b.byte_offset) return a.byte_offset < b.byte_offset;
        return a.name < b.name;
    });

    for (const auto& uf : sorted_fields) {
        const i32 base_loc = static_cast<i32>(prog.uniform_locs.size());
        UniformLocEntry e;
        e.base_name = uf.name;
        e.byte_offset = uf.byte_offset;
        e.element_stride = uf.element_stride;
        e.array_remaining = uf.array_length;
        e.type = uf.type;
        e.is_sampler = uf.is_sampler;
        e.sampler_slot = uf.sampler_slot;
        prog.uniform_name_to_loc[uf.name] = base_loc;
        prog.uniform_locs.push_back(e);

        if (uf.is_sampler) {
            // Default GL sampler unit = sampler slot (or 0 if only 1 sampler)
            prog.sampler_slot_to_tex_unit[uf.sampler_slot] = uf.sampler_slot;
        }
        if (uf.array_length > 1) {
            prog.uniform_name_to_loc[uf.name + "[0]"] = base_loc;
            for (u32 idx = 1; idx < uf.array_length; ++idx) {
                i32 elem_loc = static_cast<i32>(prog.uniform_locs.size());
                UniformLocEntry ee = e;
                ee.byte_offset = uf.byte_offset + idx * uf.element_stride;
                ee.array_remaining = uf.array_length - idx;
                prog.uniform_name_to_loc[uf.name + "[" + std::to_string(idx) + "]"] = elem_loc;
                prog.uniform_locs.push_back(ee);
            }
        }
    }

    // Build UBO block index table
    prog.ubo_block_names.clear();
    prog.ubo_block_index_to_gl_binding.clear();
    for (const auto& [bname, binfo] : prog.link_result.uniform_blocks) {
        u32 idx = static_cast<u32>(prog.ubo_block_names.size());
        prog.ubo_block_names.push_back(bname);
        prog.ubo_block_index_to_gl_binding[idx] = binfo.gl_binding;
    }

    if (current_program_ == program) {
        pipeline_dirty_ = true;
    }
}

void GlesRuntime::GlValidateProgram(u32 /*program*/) {}

void GlesRuntime::GlGetProgramiv(const GuestMemCallbacks& mem, u32 program, u32 pname, VAddr params_va) {
    if (params_va == 0) return;
    auto it = programs_.find(program);
    if (it == programs_.end()) {
        mem.Write<i32>(params_va, 0);
        return;
    }
    const auto& p = it->second;
    switch (pname) {
        case gl::kGlLinkStatus:          mem.Write<i32>(params_va, p.linked ? 1 : 0); break;
        case gl::kGlValidateStatus:      mem.Write<i32>(params_va, p.linked ? 1 : 0); break;
        case gl::kGlInfoLogLength:       mem.Write<i32>(params_va, p.info_log.empty() ? 0 : static_cast<i32>(p.info_log.size() + 1)); break;
        case gl::kGlAttachedShaders:     mem.Write<i32>(params_va, (p.vs_shader_id ? 1 : 0) + (p.fs_shader_id ? 1 : 0)); break;
        case gl::kGlActiveUniforms:      mem.Write<i32>(params_va, static_cast<i32>(p.link_result.uniforms.size())); break;
        case gl::kGlActiveAttributes:    mem.Write<i32>(params_va, static_cast<i32>(p.link_result.attribs.size())); break;
        case gl::kGlActiveUniformBlocks: mem.Write<i32>(params_va, static_cast<i32>(p.ubo_block_names.size())); break;
        case gl::kGlActiveUniformMaxLen:
        case gl::kGlActiveAttrMaxLen:    mem.Write<i32>(params_va, 64); break;
        default:                         mem.Write<i32>(params_va, 0); break;
    }
}

void GlesRuntime::GlGetProgramInfoLog(const GuestMemCallbacks& mem, u32 program, i32 max_len,
                                      VAddr length_va, VAddr info_log_va) {
    auto it = programs_.find(program);
    std::string_view log = (it != programs_.end()) ? std::string_view(it->second.info_log) : std::string_view{};
    const size_t copy_len = (max_len > 0) ? std::min(log.size(), static_cast<size_t>(max_len - 1)) : 0;
    if (length_va != 0) mem.Write<i32>(length_va, static_cast<i32>(copy_len));
    if (info_log_va != 0 && max_len > 0) {
        if (copy_len > 0) mem.WriteBytes(info_log_va, log.data(), copy_len);
        const u8 nul = 0;
        mem.WriteBytes(info_log_va + copy_len, &nul, 1);
    }
}

void GlesRuntime::GlUseProgram(u32 program) {
    if (current_program_ != program) {
        current_program_ = program;
        pipeline_dirty_ = true;
    }
}

void GlesRuntime::GlDeleteProgram(u32 program) {
    auto it = programs_.find(program);
    if (it != programs_.end()) {
        if (it->second.default_ubo_pool_id != 0) {
            writer_->EmitDestroyBufferPool(it->second.default_ubo_pool_id);
        }
        programs_.erase(it);
    }
    if (current_program_ == program) {
        current_program_ = 0;
        pipeline_dirty_ = true;
    }
}

u32 GlesRuntime::GlIsProgram(u32 program) const {
    return programs_.count(program) > 0 ? 1u : 0u;
}

i32 GlesRuntime::GlGetAttribLocation(const GuestMemCallbacks& mem, u32 program, VAddr name_va) {
    auto it = programs_.find(program);
    if (it == programs_.end() || !it->second.linked || name_va == 0) return -1;
    std::string name = mem.ReadCString(name_va, 256);
    auto ait = it->second.link_result.attribs.find(name);
    return ait != it->second.link_result.attribs.end() ? static_cast<i32>(ait->second) : -1;
}

i32 GlesRuntime::GlGetUniformLocation(const GuestMemCallbacks& mem, u32 program, VAddr name_va) {
    auto it = programs_.find(program);
    if (it == programs_.end() || !it->second.linked || name_va == 0) return -1;
    std::string name = mem.ReadCString(name_va, 256);
    auto uit = it->second.uniform_name_to_loc.find(name);
    return uit != it->second.uniform_name_to_loc.end() ? uit->second : -1;
}

u32 GlesRuntime::GlGetUniformBlockIndex(const GuestMemCallbacks& mem, u32 program, VAddr name_va) {
    auto it = programs_.find(program);
    if (it == programs_.end() || !it->second.linked || name_va == 0) return gl::kGlInvalidIndex;
    std::string name = mem.ReadCString(name_va, 256);
    for (u32 i = 0; i < it->second.ubo_block_names.size(); ++i) {
        if (it->second.ubo_block_names[i] == name) return i;
    }
    return gl::kGlInvalidIndex;
}

void GlesRuntime::GlUniformBlockBinding(u32 program, u32 block_index, u32 binding_point) {
    auto it = programs_.find(program);
    if (it == programs_.end() || block_index >= it->second.ubo_block_names.size()) return;
    it->second.ubo_block_index_to_gl_binding[block_index] = binding_point;
}

void GlesRuntime::WriteUniformFloats(i32 loc, i32 count, u32 vec_components, const f32* data) {
    if (loc < 0 || count <= 0 || !data) return;
    auto pit = programs_.find(current_program_);
    if (pit == programs_.end() || !pit->second.linked) return;
    auto& prog = pit->second;
    if (static_cast<size_t>(loc) >= prog.uniform_locs.size()) return;
    const auto& entry = prog.uniform_locs[static_cast<size_t>(loc)];
    if (entry.is_sampler) return;

    const u32 n = std::min(static_cast<u32>(count), entry.array_remaining);
    const size_t copy_bytes = vec_components * sizeof(f32);
    for (u32 i = 0; i < n; ++i) {
        const size_t off = entry.byte_offset + i * entry.element_stride;
        if (off + copy_bytes <= prog.default_ubo_data.size()) {
            std::memcpy(prog.default_ubo_data.data() + off, data + i * vec_components, copy_bytes);
        }
    }
    prog.default_ubo_dirty = true;
}

void GlesRuntime::WriteUniformInts(i32 loc, i32 count, u32 vec_components, const i32* data) {
    if (loc < 0 || count <= 0 || !data) return;
    auto pit = programs_.find(current_program_);
    if (pit == programs_.end() || !pit->second.linked) return;
    auto& prog = pit->second;
    if (static_cast<size_t>(loc) >= prog.uniform_locs.size()) return;
    const auto& entry = prog.uniform_locs[static_cast<size_t>(loc)];
    if (entry.is_sampler) {
        prog.sampler_slot_to_tex_unit[entry.sampler_slot] = static_cast<u32>(std::clamp(data[0], 0, 31));
        return;
    }
    const u32 n = std::min(static_cast<u32>(count), entry.array_remaining);
    const size_t copy_bytes = vec_components * sizeof(i32);
    for (u32 i = 0; i < n; ++i) {
        const size_t off = entry.byte_offset + i * entry.element_stride;
        if (off + copy_bytes <= prog.default_ubo_data.size()) {
            std::memcpy(prog.default_ubo_data.data() + off, data + i * vec_components, copy_bytes);
        }
    }
    prog.default_ubo_dirty = true;
}

void GlesRuntime::WriteUniformMatrix(i32 loc, i32 count, u32 dim, bool transpose, const f32* data) {
    if (loc < 0 || count <= 0 || !data) return;
    auto pit = programs_.find(current_program_);
    if (pit == programs_.end() || !pit->second.linked) return;
    auto& prog = pit->second;
    if (static_cast<size_t>(loc) >= prog.uniform_locs.size()) return;
    const auto& entry = prog.uniform_locs[static_cast<size_t>(loc)];

    const u32 n = std::min(static_cast<u32>(count), entry.array_remaining);
    // std140 / WGSL column stride: mat2 = 8B (vec2), mat3 = 16B (padded vec3), mat4 = 16B (vec4)
    const u32 col_stride = (dim == 2) ? 8u : 16u;

    for (u32 m = 0; m < n; ++m) {
        const f32* src = data + m * dim * dim;
        const size_t base = entry.byte_offset + m * entry.element_stride;
        for (u32 c = 0; c < dim; ++c) {
            f32 col[4]{};
            for (u32 r = 0; r < dim; ++r) {
                col[r] = transpose ? src[r * dim + c] : src[c * dim + r];
            }
            const size_t dst_off = base + c * col_stride;
            if (dst_off + dim * sizeof(f32) <= prog.default_ubo_data.size()) {
                std::memcpy(prog.default_ubo_data.data() + dst_off, col, dim * sizeof(f32));
            }
        }
    }
    prog.default_ubo_dirty = true;
}

void GlesRuntime::GlUniform1i(i32 loc, i32 v0) { WriteUniformInts(loc, 1, 1, &v0); }
void GlesRuntime::GlUniform2i(i32 loc, i32 v0, i32 v1) { i32 v[2] = {v0, v1}; WriteUniformInts(loc, 1, 2, v); }
void GlesRuntime::GlUniform3i(i32 loc, i32 v0, i32 v1, i32 v2) { i32 v[3] = {v0, v1, v2}; WriteUniformInts(loc, 1, 3, v); }
void GlesRuntime::GlUniform4i(i32 loc, i32 v0, i32 v1, i32 v2, i32 v3) { i32 v[4] = {v0, v1, v2, v3}; WriteUniformInts(loc, 1, 4, v); }

void GlesRuntime::GlUniform1iv(const GuestMemCallbacks& mem, i32 loc, i32 count, VAddr value_va) {
    if (count <= 0 || value_va == 0) return;
    std::vector<i32> buf(static_cast<size_t>(count));
    mem.ReadBytes(value_va, buf.data(), buf.size() * sizeof(i32));
    WriteUniformInts(loc, count, 1, buf.data());
}
void GlesRuntime::GlUniform2iv(const GuestMemCallbacks& mem, i32 loc, i32 count, VAddr value_va) {
    if (count <= 0 || value_va == 0) return;
    std::vector<i32> buf(static_cast<size_t>(count) * 2u);
    mem.ReadBytes(value_va, buf.data(), buf.size() * sizeof(i32));
    WriteUniformInts(loc, count, 2, buf.data());
}
void GlesRuntime::GlUniform3iv(const GuestMemCallbacks& mem, i32 loc, i32 count, VAddr value_va) {
    if (count <= 0 || value_va == 0) return;
    std::vector<i32> buf(static_cast<size_t>(count) * 3u);
    mem.ReadBytes(value_va, buf.data(), buf.size() * sizeof(i32));
    WriteUniformInts(loc, count, 3, buf.data());
}
void GlesRuntime::GlUniform4iv(const GuestMemCallbacks& mem, i32 loc, i32 count, VAddr value_va) {
    if (count <= 0 || value_va == 0) return;
    std::vector<i32> buf(static_cast<size_t>(count) * 4u);
    mem.ReadBytes(value_va, buf.data(), buf.size() * sizeof(i32));
    WriteUniformInts(loc, count, 4, buf.data());
}

void GlesRuntime::GlUniform1ui(i32 loc, u32 v0) { i32 v = static_cast<i32>(v0); WriteUniformInts(loc, 1, 1, &v); }
void GlesRuntime::GlUniform1f(i32 loc, f32 v0) { WriteUniformFloats(loc, 1, 1, &v0); }
void GlesRuntime::GlUniform2f(i32 loc, f32 v0, f32 v1) { f32 v[2] = {v0, v1}; WriteUniformFloats(loc, 1, 2, v); }
void GlesRuntime::GlUniform3f(i32 loc, f32 v0, f32 v1, f32 v2) { f32 v[3] = {v0, v1, v2}; WriteUniformFloats(loc, 1, 3, v); }
void GlesRuntime::GlUniform4f(i32 loc, f32 v0, f32 v1, f32 v2, f32 v3) { f32 v[4] = {v0, v1, v2, v3}; WriteUniformFloats(loc, 1, 4, v); }

void GlesRuntime::GlUniform1fv(const GuestMemCallbacks& mem, i32 loc, i32 count, VAddr value_va) {
    if (count <= 0 || value_va == 0) return;
    std::vector<f32> buf(static_cast<size_t>(count));
    mem.ReadBytes(value_va, buf.data(), buf.size() * sizeof(f32));
    WriteUniformFloats(loc, count, 1, buf.data());
}
void GlesRuntime::GlUniform2fv(const GuestMemCallbacks& mem, i32 loc, i32 count, VAddr value_va) {
    if (count <= 0 || value_va == 0) return;
    std::vector<f32> buf(static_cast<size_t>(count) * 2u);
    mem.ReadBytes(value_va, buf.data(), buf.size() * sizeof(f32));
    WriteUniformFloats(loc, count, 2, buf.data());
}
void GlesRuntime::GlUniform3fv(const GuestMemCallbacks& mem, i32 loc, i32 count, VAddr value_va) {
    if (count <= 0 || value_va == 0) return;
    std::vector<f32> buf(static_cast<size_t>(count) * 3u);
    mem.ReadBytes(value_va, buf.data(), buf.size() * sizeof(f32));
    WriteUniformFloats(loc, count, 3, buf.data());
}
void GlesRuntime::GlUniform4fv(const GuestMemCallbacks& mem, i32 loc, i32 count, VAddr value_va) {
    if (count <= 0 || value_va == 0) return;
    std::vector<f32> buf(static_cast<size_t>(count) * 4u);
    mem.ReadBytes(value_va, buf.data(), buf.size() * sizeof(f32));
    WriteUniformFloats(loc, count, 4, buf.data());
}

void GlesRuntime::GlUniformMatrix2fv(const GuestMemCallbacks& mem, i32 loc, i32 count,
                                     u32 transpose, VAddr value_va) {
    if (count <= 0 || value_va == 0) return;
    std::vector<f32> buf(static_cast<size_t>(count) * 4u);
    mem.ReadBytes(value_va, buf.data(), buf.size() * sizeof(f32));
    WriteUniformMatrix(loc, count, 2, transpose != 0, buf.data());
}

void GlesRuntime::GlUniformMatrix3fv(const GuestMemCallbacks& mem, i32 loc, i32 count,
                                     u32 transpose, VAddr value_va) {
    if (count <= 0 || value_va == 0) return;
    std::vector<f32> buf(static_cast<size_t>(count) * 9u);
    mem.ReadBytes(value_va, buf.data(), buf.size() * sizeof(f32));
    WriteUniformMatrix(loc, count, 3, transpose != 0, buf.data());
}

void GlesRuntime::GlUniformMatrix4fv(const GuestMemCallbacks& mem, i32 loc, i32 count,
                                     u32 transpose, VAddr value_va) {
    if (count <= 0 || value_va == 0) return;
    std::vector<f32> buf(static_cast<size_t>(count) * 16u);
    mem.ReadBytes(value_va, buf.data(), buf.size() * sizeof(f32));
    WriteUniformMatrix(loc, count, 4, transpose != 0, buf.data());
}

// ============================================================================
// State Flush & Draw Calls
// ============================================================================

void GlesRuntime::FlushRenderTargets() {
    if (!rt_dirty_) return;
    GpuCmdSetRenderTargets pkt{};
    if (bound_draw_fbo_ == 0) {
        auto sit = surfaces_.find(current_draw_surface_);
        if (sit != surfaces_.end()) {
            pkt.color_count = 1;
            pkt.color_tex_ids[0] = sit->second.color_tex_id;
            pkt.depth_tex_id = sit->second.depth_tex_id;
            pkt.width = sit->second.width;
            pkt.height = sit->second.height;
        } else {
            pkt.width = 1280;
            pkt.height = 720;
        }
    } else if (auto fit = framebuffers_.find(bound_draw_fbo_); fit != framebuffers_.end()) {
        const auto& fb = fit->second;
        u32 w = 0, h = 0;
        u32 cnt = 0;
        for (u32 i = 0; i < fb.draw_buffer_count && i < 8; ++i) {
            u32 db = fb.draw_buffers[i];
            if (db >= gl::kGlColorAttachment0 && db < gl::kGlColorAttachment0 + 8) {
                const auto& att = fb.color[db - gl::kGlColorAttachment0];
                if (att.host_tex_id != 0) {
                    pkt.color_tex_ids[cnt++] = att.host_tex_id;
                    if (w == 0) { w = att.width; h = att.height; }
                }
            }
        }
        pkt.color_count = cnt;
        if (fb.depth.host_tex_id != 0) {
            pkt.depth_tex_id = fb.depth.host_tex_id;
            if (w == 0) { w = fb.depth.width; h = fb.depth.height; }
        }
        pkt.width = w > 0 ? w : 1280u;
        pkt.height = h > 0 ? h : 720u;
    }
    if (active_rt_w_ != pkt.width || active_rt_h_ != pkt.height) {
        if (!scissor_test_enabled_) {
            scissor_dirty_ = true;
        }
    }
    active_rt_w_ = pkt.width;
    active_rt_h_ = pkt.height;
    writer_->EmitSetRenderTargets(pkt);
    rt_dirty_ = false;
}

void GlesRuntime::FlushViewportAndScissor() {
    if (viewport_dirty_) {
        writer_->EmitSetViewport(static_cast<f32>(vp_x_), static_cast<f32>(vp_y_),
                                 static_cast<f32>(vp_w_), static_cast<f32>(vp_h_),
                                 depth_near_, depth_far_);
        viewport_dirty_ = false;
    }
    if (scissor_dirty_) {
        if (scissor_test_enabled_) {
            writer_->EmitSetScissor(sc_x_, sc_y_, sc_w_, sc_h_);
        } else {
            writer_->EmitSetScissor(0, 0, static_cast<i32>(active_rt_w_), static_cast<i32>(active_rt_h_));
        }
        scissor_dirty_ = false;
    }
}

void GlesRuntime::FlushPipelineState(GpuTopology topo) {
    const u32 topo_u = static_cast<u32>(topo);
    if (!pipeline_dirty_ && last_topology_ == topo_u) return;

    GpuCmdSetPipelineState pkt{};
    if (auto pit = programs_.find(current_program_); pit != programs_.end() && pit->second.linked) {
        pkt.vs_id = pit->second.host_vs_id;
        pkt.fs_id = pit->second.host_fs_id;
    }
    pkt.topology = topo_u;
    if (!cull_face_enabled_) {
        pkt.cull_mode = 0;
    } else if (cull_mode_ == gl::kGlFront) {
        pkt.cull_mode = 1;
    } else {
        pkt.cull_mode = 2;
    }
    // Vertex shaders negate gl_Position.y for lower-left GLES FBO parity, which inverts winding.
    pkt.front_face = (front_face_ == gl::kGlCw) ? 0u : 1u;
    pkt.depth_test = depth_test_enabled_ ? 1u : 0u;
    pkt.depth_write = depth_write_enabled_ ? 1u : 0u;
    pkt.depth_func = GlCompareFuncToGpu(depth_func_);
    pkt.blend_enable = blend_enabled_ ? 0xFFu : 0u;
    pkt.blend_src_rgb = GlBlendFactorToGpu(blend_src_rgb_);
    pkt.blend_dst_rgb = GlBlendFactorToGpu(blend_dst_rgb_);
    pkt.blend_op_rgb = GlBlendOpToGpu(blend_op_rgb_);
    pkt.blend_src_a = GlBlendFactorToGpu(blend_src_a_);
    pkt.blend_dst_a = GlBlendFactorToGpu(blend_dst_a_);
    pkt.blend_op_a = GlBlendOpToGpu(blend_op_a_);
    pkt.color_write_mask = color_write_mask_;

    writer_->EmitSetPipelineState(pkt);
    last_topology_ = topo_u;
    pipeline_dirty_ = false;
}

std::pair<u32, u64> GlesRuntime::StageClientArraySlice(const GuestMemCallbacks& mem, VAddr src_va, u64 bytes) {
    const u64 upload_len = std::max<u64>(4ULL, (bytes + 3ULL) & ~3ULL);
    const u64 alloc_step = (upload_len + 255ULL) & ~255ULL;
    if (client_array_pool_id_ == 0 || client_array_cursor_ + alloc_step > client_array_pool_size_) {
        const u64 next_size = std::max<u64>(
            std::max<u64>(65536ULL, client_array_pool_size_ * 2ULL),
            alloc_step * 2ULL);
        client_array_pool_id_ = AllocHostPoolId();
        client_array_pool_size_ = next_size;
        client_array_cursor_ = 0;
        writer_->EmitCreateBufferPool(client_array_pool_id_, 0, 0, client_array_pool_size_);
    }
    const u64 offset = client_array_cursor_;
    client_array_cursor_ += alloc_step;
    const PAddr ram_off = StageOrResolveGuestRange(mem, src_va, upload_len);
    writer_->EmitUploadBufferData(client_array_pool_id_, offset, upload_len, ram_off);
    return {client_array_pool_id_, offset};
}

void GlesRuntime::FlushVertexState(const GuestMemCallbacks& mem, u32 vertex_count_hint) {
    const GlVao& vao = CurrentVao();
    struct StreamKey {
        u32 buffer_id;
        u32 stride;
        u32 divisor;
        u64 base_offset;
        bool operator==(const StreamKey&) const = default;
    };

    std::vector<GpuVertexAttrib> attribs;
    std::vector<GpuVertexStream> streams;
    std::vector<StreamKey> stream_keys;

    for (u32 loc = 0; loc < 16; ++loc) {
        const auto& a = vao.attribs[loc];
        if (!a.enabled) continue;
        const u32 elem_bytes = GlAttribBytes(a.size, a.type);
        const u32 stride = a.stride > 0 ? static_cast<u32>(a.stride) : elem_bytes;

        // Group interleaved VBO attributes sharing the same (buffer_id, stride, divisor)
        u32 stream_idx = static_cast<u32>(stream_keys.size());
        u64 rel_off = a.offset;
        if (a.buffer_id != 0) {
            for (u32 s = 0; s < stream_keys.size(); ++s) {
                if (stream_keys[s].buffer_id == a.buffer_id &&
                    stream_keys[s].stride == stride &&
                    stream_keys[s].divisor == a.divisor &&
                    a.offset >= stream_keys[s].base_offset &&
                    (a.offset - stream_keys[s].base_offset) < stride) {
                    stream_idx = s;
                    rel_off = a.offset - stream_keys[s].base_offset;
                    break;
                }
            }
        }

        if (stream_idx == stream_keys.size()) {
            u64 base_off = (a.buffer_id != 0) ? (a.offset >= stride ? (a.offset / stride) * stride : 0ULL) : a.offset;
            rel_off = (a.buffer_id != 0) ? (a.offset - base_off) : 0ULL;
            stream_keys.push_back({a.buffer_id, stride, a.divisor, base_off});
            streams.push_back({stride, a.divisor});
        }

        GpuVertexAttrib ga{};
        ga.location = loc;
        ga.stream = stream_idx;
        ga.offset = static_cast<u32>(rel_off);
        ga.format = static_cast<u32>(GlVertexAttribToGpuFormat(a.size, a.type, a.normalized, a.integer));
        attribs.push_back(ga);
    }

    if (vertex_format_dirty_) {
        writer_->EmitSetVertexFormat(attribs, streams);
        vertex_format_dirty_ = false;
    }

    // Bind vertex buffers for each stream
    for (u32 s = 0; s < stream_keys.size(); ++s) {
        const auto& sk = stream_keys[s];
        if (sk.buffer_id != 0) {
            auto bit = buffers_.find(sk.buffer_id);
            if (bit != buffers_.end() && bit->second.allocated_size > 0) {
                const u64 rem = bit->second.allocated_size > sk.base_offset
                    ? (bit->second.allocated_size - sk.base_offset)
                    : 0ULL;
                writer_->EmitBindBuffer(GpuCmdOp::BindVertexBuffer, 0, s, bit->second.pool_id, sk.base_offset, rem);
            }
        } else if (sk.base_offset != 0 && vertex_count_hint > 0) {
            // Client-side vertex array: bump-allocate a unique slice so multiple streams
            // within the same draw or command stream never clobber one another.
            const u64 bytes = std::max<u64>(256ULL, (static_cast<u64>(vertex_count_hint) * sk.stride + 3ULL) & ~3ULL);
            const auto [pool_id, slice_off] = StageClientArraySlice(mem, sk.base_offset, bytes);
            writer_->EmitBindBuffer(GpuCmdOp::BindVertexBuffer, 0, s, pool_id, slice_off, bytes);
        }
    }
}

void GlesRuntime::FlushUniformsAndTextures(const GuestMemCallbacks& mem) {
    auto pit = programs_.find(current_program_);
    if (pit == programs_.end() || !pit->second.linked) return;
    auto& prog = pit->second;

    // 1. Default uniform block (@group(0) @binding(0))
    if (prog.link_result.ubo_size > 0 && prog.default_ubo_pool_id != 0) {
        if (prog.default_ubo_dirty) {
            const u64 upload_len = (prog.default_ubo_data.size() + 3ULL) & ~3ULL;
            const PAddr ram_off = StageHostBytes(mem, prog.default_ubo_data.data(), prog.default_ubo_data.size());
            writer_->EmitUploadBufferData(prog.default_ubo_pool_id, 0, upload_len, ram_off);
            prog.default_ubo_dirty = false;
        }
        writer_->EmitBindBuffer(GpuCmdOp::BindUniformBuffer, 0, 0,
                                prog.default_ubo_pool_id, 0, prog.default_ubo_pool_size);
    }

    // 2. Explicit UBO blocks bound via glBindBufferBase/Range + glUniformBlockBinding
    for (u32 idx = 0; idx < prog.ubo_block_names.size(); ++idx) {
        const std::string& bname = prog.ubo_block_names[idx];
        auto bit = prog.link_result.uniform_blocks.find(bname);
        if (bit == prog.link_result.uniform_blocks.end()) continue;
        const u32 gl_bind = prog.ubo_block_index_to_gl_binding.count(idx)
            ? prog.ubo_block_index_to_gl_binding.at(idx)
            : bit->second.gl_binding;
        if (gl_bind < ubo_bindings_.size() && ubo_bindings_[gl_bind].buffer_id != 0) {
            const auto& ub = ubo_bindings_[gl_bind];
            if (auto buf_it = buffers_.find(ub.buffer_id); buf_it != buffers_.end()) {
                const u64 sz = ub.size > 0 ? ub.size : buf_it->second.allocated_size;
                writer_->EmitBindBuffer(GpuCmdOp::BindUniformBuffer, 0, bit->second.wgsl_binding,
                                        buf_it->second.pool_id, ub.offset, sz);
            }
        }
    }

    // 3. Explicit SSBO bindings
    for (u32 slot = 0; slot < ssbo_bindings_.size(); ++slot) {
        const auto& sb = ssbo_bindings_[slot];
        if (sb.buffer_id == 0) continue;
        if (auto buf_it = buffers_.find(sb.buffer_id); buf_it != buffers_.end()) {
            const u64 sz = sb.size > 0 ? sb.size : buf_it->second.allocated_size;
            writer_->EmitBindBuffer(GpuCmdOp::BindStorageBuffer, 0, slot,
                                    buf_it->second.pool_id, sb.offset, sz);
        }
    }

    // 4. Samplers & Textures (@group(1) @binding(2*slot, 2*slot+1))
    for (const auto& [sname, slot] : prog.link_result.samplers) {
        const u32 tex_unit = prog.sampler_slot_to_tex_unit.count(slot)
            ? prog.sampler_slot_to_tex_unit.at(slot)
            : slot;
        if (tex_unit >= 32) continue;

        u32 gl_tex_id = bound_tex_2d_[tex_unit];
        if (gl_tex_id == 0) gl_tex_id = bound_tex_cube_[tex_unit];
        if (gl_tex_id == 0) gl_tex_id = bound_tex_2d_array_[tex_unit];
        if (gl_tex_id == 0) gl_tex_id = bound_tex_3d_[tex_unit];
        if (gl_tex_id == 0) continue;

        auto tit = textures_.find(gl_tex_id);
        if (tit == textures_.end() || !tit->second.created) continue;

        u32 host_samp_id = 0;
        const u32 gl_samp_id = bound_samplers_[tex_unit];
        if (gl_samp_id != 0) {
            if (auto sit = samplers_.find(gl_samp_id); sit != samplers_.end()) {
                host_samp_id = EnsureSamplerEmitted(sit->second.params);
            }
        }
        if (host_samp_id == 0) {
            host_samp_id = EnsureSamplerEmitted(tit->second.sampler);
        }

        writer_->EmitBindTextureSampler(0, slot, tit->second.host_tex_id, host_samp_id);
    }
}

void GlesRuntime::PrepareForDraw(const GuestMemCallbacks& mem, u32 gl_mode, u32 vertex_count_hint) {
    FlushRenderTargets();
    FlushViewportAndScissor();
    FlushPipelineState(GlModeToTopology(gl_mode));
    FlushVertexState(mem, vertex_count_hint);
    FlushUniformsAndTextures(mem);
}

void GlesRuntime::GlDrawArrays(const GuestMemCallbacks& mem, u32 mode, i32 first, i32 count) {
    GlDrawArraysInstanced(mem, mode, first, count, 1);
}

void GlesRuntime::GlDrawArraysInstanced(const GuestMemCallbacks& mem, u32 mode,
                                        i32 first, i32 count, i32 instance_count) {
    if (count <= 0 || instance_count <= 0) return;
    PrepareForDraw(mem, mode, static_cast<u32>(std::max(0, first) + count));
    writer_->EmitDrawArrays(GlModeToTopology(mode),
                            static_cast<u32>(std::max(0, first)),
                            static_cast<u32>(count),
                            0u,
                            static_cast<u32>(instance_count));
}

void GlesRuntime::GlDrawElements(const GuestMemCallbacks& mem, u32 mode, i32 count, u32 type, VAddr indices) {
    GlDrawElementsInstanced(mem, mode, count, type, indices, 1);
}

void GlesRuntime::GlDrawElementsInstanced(const GuestMemCallbacks& mem, u32 mode, i32 count,
                                          u32 type, VAddr indices, i32 instance_count) {
    if (count <= 0 || instance_count <= 0) return;
    PrepareForDraw(mem, mode, static_cast<u32>(count));

    const u32 gpu_idx_type = GlIndexTypeToGpu(type);
    const u32 elem_bytes = (gpu_idx_type == 0) ? 1u : (gpu_idx_type == 1 ? 2u : 4u);
    const u32 ebo_id = CurrentVao().element_array_buffer;
    u64 idx_offset = 0;

    if (ebo_id != 0) {
        if (auto bit = buffers_.find(ebo_id); bit != buffers_.end()) {
            writer_->EmitBindBuffer(GpuCmdOp::BindIndexBuffer, 0, 0,
                                    bit->second.pool_id, 0, bit->second.allocated_size, gpu_idx_type);
            idx_offset = indices;
        }
    } else if (indices != 0) {
        const u64 bytes = std::max<u64>(256ULL, (static_cast<u64>(count) * elem_bytes + 3ULL) & ~3ULL);
        const auto [pool_id, slice_off] = StageClientArraySlice(mem, indices, bytes);
        writer_->EmitBindBuffer(GpuCmdOp::BindIndexBuffer, 0, 0, pool_id, slice_off, bytes, gpu_idx_type);
    }

    writer_->EmitDrawElements(GlModeToTopology(mode), gpu_idx_type, static_cast<u32>(count),
                              idx_offset, 0, 0, static_cast<u32>(instance_count));
}

void GlesRuntime::GlDrawRangeElements(const GuestMemCallbacks& mem, u32 mode, u32 /*start*/, u32 /*end*/,
                                      i32 count, u32 type, VAddr indices) {
    GlDrawElements(mem, mode, count, type, indices);
}

void GlesRuntime::GlDrawElementsBaseVertex(const GuestMemCallbacks& mem, u32 mode, i32 count,
                                           u32 type, VAddr indices, i32 base_vertex) {
    if (count <= 0) return;
    PrepareForDraw(mem, mode, static_cast<u32>(count));
    const u32 gpu_idx_type = GlIndexTypeToGpu(type);
    const u32 ebo_id = CurrentVao().element_array_buffer;
    if (ebo_id != 0) {
        if (auto bit = buffers_.find(ebo_id); bit != buffers_.end()) {
            writer_->EmitBindBuffer(GpuCmdOp::BindIndexBuffer, 0, 0,
                                    bit->second.pool_id, 0, bit->second.allocated_size, gpu_idx_type);
        }
    }
    writer_->EmitDrawElements(GlModeToTopology(mode), gpu_idx_type, static_cast<u32>(count),
                              ebo_id != 0 ? indices : 0ULL, static_cast<u32>(base_vertex), 0u, 1u);
}

u64 GlesRuntime::GlFenceSync(u32 /*condition*/, u32 /*flags*/) {
    u64 handle = next_gl_sync_++;
    writer_->EmitSignalSync(next_sync_id_++, handle);
    return handle;
}

u32 GlesRuntime::GlClientWaitSync(u64 /*sync*/, u32 /*flags*/, u64 /*timeout*/) {
    return gl::kGlAlreadySignaled;
}

void GlesRuntime::GlWaitSync(u64 /*sync*/, u32 /*flags*/, u64 /*timeout*/) {}
void GlesRuntime::GlDeleteSync(u64 /*sync*/) {}

// ============================================================================
// AAPCS64 Guest Dispatcher
// ============================================================================

bool GlesRuntime::Dispatch(abi::CpuContext& ctx, const GuestMemCallbacks& mem, u32 hook_id) {
    if (hook_id == interpose::kEglGlesNoopEglHookId) {
        ctx.x[0] = static_cast<u64>(gl::kEglTrue);
        return true;
    }
    if (hook_id == interpose::kEglGlesNoopGlHookId) {
        ctx.x[0] = 0;
        return true;
    }

    const std::string_view name = interpose::GetEglGlesSymbolName(hook_id);
    if (name.empty()) return false;

    auto ret32 = [&](u32 v) { ctx.x[0] = static_cast<u64>(v); };
    auto reti32 = [&](i32 v) { ctx.x[0] = static_cast<u64>(static_cast<u32>(v)); };
    auto ret64 = [&](u64 v) { ctx.x[0] = v; };
    auto iarg = [&](u32 idx) -> u64 { return ReadIntArg(ctx, mem, idx); };

    // ---- EGL ----
    if (name == "eglGetDisplay")          { ret64(EglGetDisplay(ctx.x[0])); return true; }
    if (name == "eglInitialize")          { ret32(EglInitialize(mem, ctx.x[0], ctx.x[1], ctx.x[2])); return true; }
    if (name == "eglTerminate")           { ret32(EglTerminate(ctx.x[0])); return true; }
    if (name == "eglBindAPI")             { ret32(EglBindAPI(static_cast<u32>(ctx.x[0]))); return true; }
    if (name == "eglChooseConfig")        { ret32(EglChooseConfig(mem, ctx.x[0], ctx.x[1], ctx.x[2], static_cast<i32>(ctx.x[3]), ctx.x[4])); return true; }
    if (name == "eglGetConfigs")          { ret32(EglGetConfigs(mem, ctx.x[0], ctx.x[1], static_cast<i32>(ctx.x[2]), ctx.x[3])); return true; }
    if (name == "eglGetConfigAttrib")     { ret32(EglGetConfigAttrib(mem, ctx.x[0], ctx.x[1], static_cast<i32>(ctx.x[2]), ctx.x[3])); return true; }
    if (name == "eglCreateWindowSurface") { ret64(EglCreateWindowSurface(mem, ctx.x[0], ctx.x[1], ctx.x[2], ctx.x[3])); return true; }
    if (name == "eglCreatePbufferSurface"){ ret64(EglCreatePbufferSurface(mem, ctx.x[0], ctx.x[1], ctx.x[2])); return true; }
    if (name == "eglCreatePbufferFromClientBuffer") { ret64(EglCreatePbufferSurface(mem, ctx.x[0], ctx.x[3], ctx.x[4])); return true; }
    if (name == "eglCreatePixmapSurface") { ret64(EglCreatePbufferSurface(mem, ctx.x[0], ctx.x[1], ctx.x[3])); return true; }
    if (name == "eglDestroySurface")      { ret32(EglDestroySurface(ctx.x[0], ctx.x[1])); return true; }
    if (name == "eglQuerySurface")        { ret32(EglQuerySurface(mem, ctx.x[0], ctx.x[1], static_cast<i32>(ctx.x[2]), ctx.x[3])); return true; }
    if (name == "eglCreateContext")       { ret64(EglCreateContext(mem, ctx.x[0], ctx.x[1], ctx.x[2], ctx.x[3])); return true; }
    if (name == "eglDestroyContext")      { ret32(EglDestroyContext(ctx.x[0], ctx.x[1])); return true; }
    if (name == "eglQueryContext")        { ret32(EglQueryContext(mem, ctx.x[0], ctx.x[1], static_cast<i32>(ctx.x[2]), ctx.x[3])); return true; }
    if (name == "eglMakeCurrent")         { ret32(EglMakeCurrent(ctx.x[0], ctx.x[1], ctx.x[2], ctx.x[3])); return true; }
    if (name == "eglGetCurrentContext")   { ret64(EglGetCurrentContext()); return true; }
    if (name == "eglGetCurrentDisplay")   { ret64(EglGetCurrentDisplay()); return true; }
    if (name == "eglGetCurrentSurface")   { ret64(EglGetCurrentSurface(static_cast<i32>(ctx.x[0]))); return true; }
    if (name == "eglSwapInterval")        { ret32(EglSwapInterval(ctx.x[0], static_cast<i32>(ctx.x[1]))); return true; }
    if (name == "eglSwapBuffers")         { ret32(EglSwapBuffers(ctx.x[0], ctx.x[1])); return true; }
    if (name == "eglQueryString")         { ret64(EglQueryString(mem, ctx.x[0], static_cast<i32>(ctx.x[1]))); return true; }
    if (name == "eglGetError")            { ret32(EglGetError()); return true; }
    if (name == "eglGetProcAddress")      { ret64(EglGetProcAddress(mem, ctx.x[0])); return true; }
    if (name == "eglQueryAPI")            { ret32(egl_bound_api_ != 0 ? egl_bound_api_ : gl::kEglOpenglEsApi); return true; }
    if (name == "eglWaitClient" || name == "eglWaitGL" || name == "eglWaitNative" ||
        name == "eglReleaseThread" || name == "eglBindTexImage" || name == "eglReleaseTexImage" ||
        name == "eglSurfaceAttrib" || name == "eglCopyBuffers") {
        ret32(gl::kEglTrue);
        return true;
    }

    // ---- GL Queries & Errors ----
    if (name == "glGetString")            { ret64(GlGetString(mem, static_cast<u32>(ctx.x[0]))); return true; }
    if (name == "glGetStringi")           { ret64(GlGetStringi(mem, static_cast<u32>(ctx.x[0]), static_cast<u32>(ctx.x[1]))); return true; }
    if (name == "glGetIntegerv")          { GlGetIntegerv(mem, static_cast<u32>(ctx.x[0]), ctx.x[1]); return true; }
    if (name == "glGetIntegeri_v")        { GlGetIntegerv(mem, static_cast<u32>(ctx.x[0]), ctx.x[2]); return true; }
    if (name == "glGetBooleanv")          { GlGetBooleanv(mem, static_cast<u32>(ctx.x[0]), ctx.x[1]); return true; }
    if (name == "glGetFloatv")            { GlGetFloatv(mem, static_cast<u32>(ctx.x[0]), ctx.x[1]); return true; }
    if (name == "glGetError")             { ret32(GlGetError()); return true; }
    if (name == "glGetDebugMessageLog")   { ret32(0); return true; }
    if (name == "glPixelStorei")          { GlPixelStorei(static_cast<u32>(ctx.x[0]), static_cast<i32>(ctx.x[1])); return true; }
    if (name == "glFlush" || name == "glFinish" || name == "glHint" ||
        name == "glLineWidth" || name == "glPolygonOffset" || name == "glPolygonMode" ||
        name == "glSampleCoverage" || name == "glInvalidateFramebuffer" ||
        name == "glDebugMessageCallback" || name == "glDebugMessageControl" ||
        name == "glDebugMessageInsert" || name == "glObjectLabel" ||
        name == "glObjectPtrLabel" || name == "glGetObjectLabel" ||
        name == "glGetObjectPtrLabel" || name == "glPushDebugGroup" ||
        name == "glPopDebugGroup") { return true; }

    // ---- Viewport / Scissor / Clear / Fixed-function State ----
    if (name == "glViewport")             { GlViewport(static_cast<i32>(ctx.x[0]), static_cast<i32>(ctx.x[1]), static_cast<i32>(ctx.x[2]), static_cast<i32>(ctx.x[3])); return true; }
    if (name == "glScissor")              { GlScissor(static_cast<i32>(ctx.x[0]), static_cast<i32>(ctx.x[1]), static_cast<i32>(ctx.x[2]), static_cast<i32>(ctx.x[3])); return true; }
    if (name == "glDepthRangef")          { GlDepthRangef(ReadF32Arg(ctx, 0), ReadF32Arg(ctx, 1)); return true; }
    if (name == "glDepthRange")           { GlDepthRangef(static_cast<f32>(ReadF64Arg(ctx, 0)), static_cast<f32>(ReadF64Arg(ctx, 1))); return true; }
    if (name == "glClearColor")           { GlClearColor(ReadF32Arg(ctx, 0), ReadF32Arg(ctx, 1), ReadF32Arg(ctx, 2), ReadF32Arg(ctx, 3)); return true; }
    if (name == "glClearDepthf")          { GlClearDepthf(ReadF32Arg(ctx, 0)); return true; }
    if (name == "glClearDepth")           { GlClearDepthf(static_cast<f32>(ReadF64Arg(ctx, 0))); return true; }
    if (name == "glClearStencil")         { GlClearStencil(static_cast<i32>(ctx.x[0])); return true; }
    if (name == "glClear")                { GlClear(static_cast<u32>(ctx.x[0])); return true; }
    if (name == "glClearBufferfv")        { GlClearBufferfv(mem, static_cast<u32>(ctx.x[0]), static_cast<i32>(ctx.x[1]), ctx.x[2]); return true; }
    if (name == "glClearBufferiv")        { GlClearBufferiv(mem, static_cast<u32>(ctx.x[0]), static_cast<i32>(ctx.x[1]), ctx.x[2]); return true; }
    if (name == "glClearBufferuiv")       { GlClearBufferuiv(mem, static_cast<u32>(ctx.x[0]), static_cast<i32>(ctx.x[1]), ctx.x[2]); return true; }
    if (name == "glClearBufferfi")        { GlClearBufferfi(static_cast<u32>(ctx.x[0]), static_cast<i32>(ctx.x[1]), ReadF32Arg(ctx, 0), static_cast<i32>(ctx.x[2])); return true; }
    if (name == "glEnable")               { GlEnable(static_cast<u32>(ctx.x[0])); return true; }
    if (name == "glDisable")              { GlDisable(static_cast<u32>(ctx.x[0])); return true; }
    if (name == "glIsEnabled")            { ret32(GlIsEnabled(static_cast<u32>(ctx.x[0]))); return true; }
    if (name == "glBlendFunc")            { GlBlendFunc(static_cast<u32>(ctx.x[0]), static_cast<u32>(ctx.x[1])); return true; }
    if (name == "glBlendFuncSeparate")    { GlBlendFuncSeparate(static_cast<u32>(ctx.x[0]), static_cast<u32>(ctx.x[1]), static_cast<u32>(ctx.x[2]), static_cast<u32>(ctx.x[3])); return true; }
    if (name == "glBlendEquation")        { GlBlendEquation(static_cast<u32>(ctx.x[0])); return true; }
    if (name == "glBlendEquationSeparate"){ GlBlendEquationSeparate(static_cast<u32>(ctx.x[0]), static_cast<u32>(ctx.x[1])); return true; }
    if (name == "glBlendColor")           { GlBlendColor(ReadF32Arg(ctx, 0), ReadF32Arg(ctx, 1), ReadF32Arg(ctx, 2), ReadF32Arg(ctx, 3)); return true; }
    if (name == "glDepthFunc")            { GlDepthFunc(static_cast<u32>(ctx.x[0])); return true; }
    if (name == "glDepthMask")            { GlDepthMask(static_cast<u32>(ctx.x[0])); return true; }
    if (name == "glStencilFunc")          { GlStencilFunc(static_cast<u32>(ctx.x[0]), static_cast<i32>(ctx.x[1]), static_cast<u32>(ctx.x[2])); return true; }
    if (name == "glStencilFuncSeparate")  { GlStencilFuncSeparate(static_cast<u32>(ctx.x[0]), static_cast<u32>(ctx.x[1]), static_cast<i32>(ctx.x[2]), static_cast<u32>(ctx.x[3])); return true; }
    if (name == "glStencilMask")          { GlStencilMask(static_cast<u32>(ctx.x[0])); return true; }
    if (name == "glStencilMaskSeparate")  { GlStencilMaskSeparate(static_cast<u32>(ctx.x[0]), static_cast<u32>(ctx.x[1])); return true; }
    if (name == "glStencilOp")            { GlStencilOp(static_cast<u32>(ctx.x[0]), static_cast<u32>(ctx.x[1]), static_cast<u32>(ctx.x[2])); return true; }
    if (name == "glStencilOpSeparate")    { GlStencilOpSeparate(static_cast<u32>(ctx.x[0]), static_cast<u32>(ctx.x[1]), static_cast<u32>(ctx.x[2]), static_cast<u32>(ctx.x[3])); return true; }
    if (name == "glCullFace")             { GlCullFace(static_cast<u32>(ctx.x[0])); return true; }
    if (name == "glFrontFace")            { GlFrontFace(static_cast<u32>(ctx.x[0])); return true; }
    if (name == "glColorMask")            { GlColorMask(static_cast<u32>(ctx.x[0]), static_cast<u32>(ctx.x[1]), static_cast<u32>(ctx.x[2]), static_cast<u32>(ctx.x[3])); return true; }

    // ---- Buffers ----
    if (name == "glGenBuffers")           { GlGenBuffers(mem, static_cast<i32>(ctx.x[0]), ctx.x[1]); return true; }
    if (name == "glDeleteBuffers")        { GlDeleteBuffers(mem, static_cast<i32>(ctx.x[0]), ctx.x[1]); return true; }
    if (name == "glIsBuffer")             { ret32(GlIsBuffer(static_cast<u32>(ctx.x[0]))); return true; }
    if (name == "glBindBuffer")           { GlBindBuffer(static_cast<u32>(ctx.x[0]), static_cast<u32>(ctx.x[1])); return true; }
    if (name == "glBufferData")           { GlBufferData(mem, static_cast<u32>(ctx.x[0]), static_cast<i64>(ctx.x[1]), ctx.x[2], static_cast<u32>(ctx.x[3])); return true; }
    if (name == "glBufferSubData")        { GlBufferSubData(mem, static_cast<u32>(ctx.x[0]), static_cast<i64>(ctx.x[1]), static_cast<i64>(ctx.x[2]), ctx.x[3]); return true; }
    if (name == "glBindBufferBase")       { GlBindBufferBase(static_cast<u32>(ctx.x[0]), static_cast<u32>(ctx.x[1]), static_cast<u32>(ctx.x[2])); return true; }
    if (name == "glBindBufferRange")      { GlBindBufferRange(static_cast<u32>(ctx.x[0]), static_cast<u32>(ctx.x[1]), static_cast<u32>(ctx.x[2]), static_cast<i64>(ctx.x[3]), static_cast<i64>(ctx.x[4])); return true; }
    if (name == "glCopyBufferSubData")    { GlCopyBufferSubData(static_cast<u32>(ctx.x[0]), static_cast<u32>(ctx.x[1]), static_cast<i64>(ctx.x[2]), static_cast<i64>(ctx.x[3]), static_cast<i64>(ctx.x[4])); return true; }
    if (name == "glMapBufferRange")       { ret64(GlMapBufferRange(mem, static_cast<u32>(ctx.x[0]), static_cast<i64>(ctx.x[1]), static_cast<i64>(ctx.x[2]), static_cast<u32>(ctx.x[3]))); return true; }
    if (name == "glMapBuffer")            { ret64(GlMapBuffer(mem, static_cast<u32>(ctx.x[0]), static_cast<u32>(ctx.x[1]))); return true; }
    if (name == "glFlushMappedBufferRange"){ GlFlushMappedBufferRange(mem, static_cast<u32>(ctx.x[0]), static_cast<i64>(ctx.x[1]), static_cast<i64>(ctx.x[2])); return true; }
    if (name == "glUnmapBuffer")          { ret32(GlUnmapBuffer(mem, static_cast<u32>(ctx.x[0]))); return true; }

    // ---- VAOs & Vertex Attribs ----
    if (name == "glGenVertexArrays")      { GlGenVertexArrays(mem, static_cast<i32>(ctx.x[0]), ctx.x[1]); return true; }
    if (name == "glDeleteVertexArrays")   { GlDeleteVertexArrays(mem, static_cast<i32>(ctx.x[0]), ctx.x[1]); return true; }
    if (name == "glIsVertexArray")        { ret32(GlIsVertexArray(static_cast<u32>(ctx.x[0]))); return true; }
    if (name == "glBindVertexArray")      { GlBindVertexArray(static_cast<u32>(ctx.x[0])); return true; }
    if (name == "glEnableVertexAttribArray")  { GlEnableVertexAttribArray(static_cast<u32>(ctx.x[0])); return true; }
    if (name == "glDisableVertexAttribArray") { GlDisableVertexAttribArray(static_cast<u32>(ctx.x[0])); return true; }
    if (name == "glVertexAttribPointer")  { GlVertexAttribPointer(static_cast<u32>(ctx.x[0]), static_cast<i32>(ctx.x[1]), static_cast<u32>(ctx.x[2]), static_cast<u32>(ctx.x[3]), static_cast<i32>(ctx.x[4]), ctx.x[5]); return true; }
    if (name == "glVertexAttribIPointer") { GlVertexAttribIPointer(static_cast<u32>(ctx.x[0]), static_cast<i32>(ctx.x[1]), static_cast<u32>(ctx.x[2]), static_cast<i32>(ctx.x[3]), ctx.x[4]); return true; }
    if (name == "glVertexAttribDivisor")  { GlVertexAttribDivisor(static_cast<u32>(ctx.x[0]), static_cast<u32>(ctx.x[1])); return true; }
    if (name == "glVertexAttrib1f" || name == "glVertexAttrib2f" || name == "glVertexAttrib3f" ||
        name == "glVertexAttrib4f" || name == "glVertexAttrib4fv") { return true; }

    // ---- Textures & Samplers ----
    if (name == "glGenTextures")          { GlGenTextures(mem, static_cast<i32>(ctx.x[0]), ctx.x[1]); return true; }
    if (name == "glDeleteTextures")       { GlDeleteTextures(mem, static_cast<i32>(ctx.x[0]), ctx.x[1]); return true; }
    if (name == "glIsTexture")            { ret32(GlIsTexture(static_cast<u32>(ctx.x[0]))); return true; }
    if (name == "glActiveTexture")        { GlActiveTexture(static_cast<u32>(ctx.x[0])); return true; }
    if (name == "glBindTexture")          { GlBindTexture(static_cast<u32>(ctx.x[0]), static_cast<u32>(ctx.x[1])); return true; }
    if (name == "glTexStorage2D")         { GlTexStorage2D(static_cast<u32>(ctx.x[0]), static_cast<i32>(ctx.x[1]), static_cast<u32>(ctx.x[2]), static_cast<i32>(ctx.x[3]), static_cast<i32>(ctx.x[4])); return true; }
    if (name == "glTexStorage3D")         { GlTexStorage3D(static_cast<u32>(ctx.x[0]), static_cast<i32>(ctx.x[1]), static_cast<u32>(ctx.x[2]), static_cast<i32>(ctx.x[3]), static_cast<i32>(ctx.x[4]), static_cast<i32>(ctx.x[5])); return true; }
    if (name == "glTexImage2D") {
        GlTexImage2D(mem, static_cast<u32>(iarg(0)), static_cast<i32>(iarg(1)), static_cast<i32>(iarg(2)),
                     static_cast<i32>(iarg(3)), static_cast<i32>(iarg(4)), static_cast<i32>(iarg(5)),
                     static_cast<u32>(iarg(6)), static_cast<u32>(iarg(7)), iarg(8));
        return true;
    }
    if (name == "glTexSubImage2D") {
        GlTexSubImage2D(mem, static_cast<u32>(iarg(0)), static_cast<i32>(iarg(1)), static_cast<i32>(iarg(2)),
                        static_cast<i32>(iarg(3)), static_cast<i32>(iarg(4)), static_cast<i32>(iarg(5)),
                        static_cast<u32>(iarg(6)), static_cast<u32>(iarg(7)), iarg(8));
        return true;
    }
    if (name == "glTexImage3D") {
        GlTexImage3D(mem, static_cast<u32>(iarg(0)), static_cast<i32>(iarg(1)), static_cast<i32>(iarg(2)),
                     static_cast<i32>(iarg(3)), static_cast<i32>(iarg(4)), static_cast<i32>(iarg(5)),
                     static_cast<i32>(iarg(6)), static_cast<u32>(iarg(7)), static_cast<u32>(iarg(8)), iarg(9));
        return true;
    }
    if (name == "glTexSubImage3D") {
        GlTexSubImage3D(mem, static_cast<u32>(iarg(0)), static_cast<i32>(iarg(1)), static_cast<i32>(iarg(2)),
                        static_cast<i32>(iarg(3)), static_cast<i32>(iarg(4)), static_cast<i32>(iarg(5)),
                        static_cast<i32>(iarg(6)), static_cast<i32>(iarg(7)), static_cast<u32>(iarg(8)),
                        static_cast<u32>(iarg(9)), iarg(10));
        return true;
    }
    if (name == "glCompressedTexImage2D") {
        GlCompressedTexImage2D(mem, static_cast<u32>(iarg(0)), static_cast<i32>(iarg(1)), static_cast<u32>(iarg(2)),
                               static_cast<i32>(iarg(3)), static_cast<i32>(iarg(4)), static_cast<i32>(iarg(5)),
                               static_cast<i32>(iarg(6)), iarg(7));
        return true;
    }
    if (name == "glCompressedTexSubImage2D") {
        GlCompressedTexSubImage2D(mem, static_cast<u32>(iarg(0)), static_cast<i32>(iarg(1)), static_cast<i32>(iarg(2)),
                                  static_cast<i32>(iarg(3)), static_cast<i32>(iarg(4)), static_cast<i32>(iarg(5)),
                                  static_cast<u32>(iarg(6)), static_cast<i32>(iarg(7)), iarg(8));
        return true;
    }
    if (name == "glTexParameteri")        { GlTexParameteri(static_cast<u32>(ctx.x[0]), static_cast<u32>(ctx.x[1]), static_cast<i32>(ctx.x[2])); return true; }
    if (name == "glTexParameterf")        { GlTexParameterf(static_cast<u32>(ctx.x[0]), static_cast<u32>(ctx.x[1]), ReadF32Arg(ctx, 0)); return true; }
    if (name == "glTexParameteriv")       { GlTexParameteri(static_cast<u32>(ctx.x[0]), static_cast<u32>(ctx.x[1]), mem.Read<i32>(ctx.x[2])); return true; }
    if (name == "glTexParameterfv")       { GlTexParameterf(static_cast<u32>(ctx.x[0]), static_cast<u32>(ctx.x[1]), mem.Read<f32>(ctx.x[2])); return true; }
    if (name == "glGenerateMipmap")       { GlGenerateMipmap(mem, static_cast<u32>(ctx.x[0])); return true; }
    if (name == "glGenSamplers")          { GlGenSamplers(mem, static_cast<i32>(ctx.x[0]), ctx.x[1]); return true; }
    if (name == "glDeleteSamplers")       { GlDeleteSamplers(mem, static_cast<i32>(ctx.x[0]), ctx.x[1]); return true; }
    if (name == "glIsSampler")            { ret32(GlIsSampler(static_cast<u32>(ctx.x[0]))); return true; }
    if (name == "glBindSampler")          { GlBindSampler(static_cast<u32>(ctx.x[0]), static_cast<u32>(ctx.x[1])); return true; }
    if (name == "glSamplerParameteri")    { GlSamplerParameteri(static_cast<u32>(ctx.x[0]), static_cast<u32>(ctx.x[1]), static_cast<i32>(ctx.x[2])); return true; }
    if (name == "glSamplerParameterf")    { GlSamplerParameterf(static_cast<u32>(ctx.x[0]), static_cast<u32>(ctx.x[1]), ReadF32Arg(ctx, 0)); return true; }
    if (name == "glSamplerParameteriv")   { GlSamplerParameteri(static_cast<u32>(ctx.x[0]), static_cast<u32>(ctx.x[1]), mem.Read<i32>(ctx.x[2])); return true; }
    if (name == "glSamplerParameterfv")   { GlSamplerParameterf(static_cast<u32>(ctx.x[0]), static_cast<u32>(ctx.x[1]), mem.Read<f32>(ctx.x[2])); return true; }

    // ---- FBO / RBO ----
    if (name == "glGenRenderbuffers")     { GlGenRenderbuffers(mem, static_cast<i32>(ctx.x[0]), ctx.x[1]); return true; }
    if (name == "glDeleteRenderbuffers")  { GlDeleteRenderbuffers(mem, static_cast<i32>(ctx.x[0]), ctx.x[1]); return true; }
    if (name == "glIsRenderbuffer")       { ret32(GlIsRenderbuffer(static_cast<u32>(ctx.x[0]))); return true; }
    if (name == "glBindRenderbuffer")     { GlBindRenderbuffer(static_cast<u32>(ctx.x[0]), static_cast<u32>(ctx.x[1])); return true; }
    if (name == "glRenderbufferStorage")  { GlRenderbufferStorage(static_cast<u32>(ctx.x[0]), static_cast<u32>(ctx.x[1]), static_cast<i32>(ctx.x[2]), static_cast<i32>(ctx.x[3])); return true; }
    if (name == "glRenderbufferStorageMultisample") { GlRenderbufferStorage(static_cast<u32>(ctx.x[0]), static_cast<u32>(ctx.x[2]), static_cast<i32>(ctx.x[3]), static_cast<i32>(ctx.x[4])); return true; }
    if (name == "glGenFramebuffers")      { GlGenFramebuffers(mem, static_cast<i32>(ctx.x[0]), ctx.x[1]); return true; }
    if (name == "glDeleteFramebuffers")   { GlDeleteFramebuffers(mem, static_cast<i32>(ctx.x[0]), ctx.x[1]); return true; }
    if (name == "glIsFramebuffer")        { ret32(GlIsFramebuffer(static_cast<u32>(ctx.x[0]))); return true; }
    if (name == "glBindFramebuffer")      { GlBindFramebuffer(static_cast<u32>(ctx.x[0]), static_cast<u32>(ctx.x[1])); return true; }
    if (name == "glFramebufferTexture2D") { GlFramebufferTexture2D(static_cast<u32>(ctx.x[0]), static_cast<u32>(ctx.x[1]), static_cast<u32>(ctx.x[2]), static_cast<u32>(ctx.x[3]), static_cast<i32>(ctx.x[4])); return true; }
    if (name == "glFramebufferTextureLayer") { GlFramebufferTextureLayer(static_cast<u32>(ctx.x[0]), static_cast<u32>(ctx.x[1]), static_cast<u32>(ctx.x[2]), static_cast<i32>(ctx.x[3]), static_cast<i32>(ctx.x[4])); return true; }
    if (name == "glFramebufferRenderbuffer") { GlFramebufferRenderbuffer(static_cast<u32>(ctx.x[0]), static_cast<u32>(ctx.x[1]), static_cast<u32>(ctx.x[2]), static_cast<u32>(ctx.x[3])); return true; }
    if (name == "glDrawBuffers")          { GlDrawBuffers(mem, static_cast<i32>(ctx.x[0]), ctx.x[1]); return true; }
    if (name == "glReadBuffer")           { GlReadBuffer(static_cast<u32>(ctx.x[0])); return true; }
    if (name == "glCheckFramebufferStatus"){ ret32(GlCheckFramebufferStatus(static_cast<u32>(ctx.x[0]))); return true; }
    if (name == "glBlitFramebuffer") {
        GlBlitFramebuffer(static_cast<i32>(iarg(0)), static_cast<i32>(iarg(1)), static_cast<i32>(iarg(2)),
                          static_cast<i32>(iarg(3)), static_cast<i32>(iarg(4)), static_cast<i32>(iarg(5)),
                          static_cast<i32>(iarg(6)), static_cast<i32>(iarg(7)), static_cast<u32>(iarg(8)),
                          static_cast<u32>(iarg(9)));
        return true;
    }
    if (name == "glReadPixels") { return true; }

    // ---- Shaders / Programs / Uniforms ----
    if (name == "glCreateShader")         { ret32(GlCreateShader(static_cast<u32>(ctx.x[0]))); return true; }
    if (name == "glShaderSource")         { GlShaderSource(mem, static_cast<u32>(ctx.x[0]), static_cast<i32>(ctx.x[1]), ctx.x[2], ctx.x[3]); return true; }
    if (name == "glCompileShader")        { GlCompileShader(static_cast<u32>(ctx.x[0])); return true; }
    if (name == "glGetShaderiv")          { GlGetShaderiv(mem, static_cast<u32>(ctx.x[0]), static_cast<u32>(ctx.x[1]), ctx.x[2]); return true; }
    if (name == "glGetShaderInfoLog")     { GlGetShaderInfoLog(mem, static_cast<u32>(ctx.x[0]), static_cast<i32>(ctx.x[1]), ctx.x[2], ctx.x[3]); return true; }
    if (name == "glGetShaderSource") {
        auto it = shaders_.find(static_cast<u32>(ctx.x[0]));
        std::string_view src = (it != shaders_.end()) ? std::string_view(it->second.source) : std::string_view{};
        const i32 buf_sz = static_cast<i32>(ctx.x[1]);
        const size_t copy_len = (buf_sz > 0) ? std::min(src.size(), static_cast<size_t>(buf_sz - 1)) : 0;
        if (ctx.x[2] != 0) mem.Write<i32>(ctx.x[2], static_cast<i32>(copy_len));
        if (ctx.x[3] != 0 && buf_sz > 0) {
            if (copy_len > 0) mem.WriteBytes(ctx.x[3], src.data(), copy_len);
            const u8 nul = 0;
            mem.WriteBytes(ctx.x[3] + copy_len, &nul, 1);
        }
        return true;
    }
    if (name == "glDeleteShader")         { GlDeleteShader(static_cast<u32>(ctx.x[0])); return true; }
    if (name == "glIsShader")             { ret32(GlIsShader(static_cast<u32>(ctx.x[0]))); return true; }
    if (name == "glCreateProgram")        { ret32(GlCreateProgram()); return true; }
    if (name == "glAttachShader")         { GlAttachShader(static_cast<u32>(ctx.x[0]), static_cast<u32>(ctx.x[1])); return true; }
    if (name == "glDetachShader")         { GlDetachShader(static_cast<u32>(ctx.x[0]), static_cast<u32>(ctx.x[1])); return true; }
    if (name == "glBindAttribLocation")   { GlBindAttribLocation(mem, static_cast<u32>(ctx.x[0]), static_cast<u32>(ctx.x[1]), ctx.x[2]); return true; }
    if (name == "glLinkProgram")          { GlLinkProgram(static_cast<u32>(ctx.x[0])); return true; }
    if (name == "glValidateProgram")      { GlValidateProgram(static_cast<u32>(ctx.x[0])); return true; }
    if (name == "glGetProgramiv")         { GlGetProgramiv(mem, static_cast<u32>(ctx.x[0]), static_cast<u32>(ctx.x[1]), ctx.x[2]); return true; }
    if (name == "glGetProgramInfoLog")    { GlGetProgramInfoLog(mem, static_cast<u32>(ctx.x[0]), static_cast<i32>(ctx.x[1]), ctx.x[2], ctx.x[3]); return true; }
    if (name == "glUseProgram")           { GlUseProgram(static_cast<u32>(ctx.x[0])); return true; }
    if (name == "glDeleteProgram")        { GlDeleteProgram(static_cast<u32>(ctx.x[0])); return true; }
    if (name == "glIsProgram")            { ret32(GlIsProgram(static_cast<u32>(ctx.x[0]))); return true; }
    if (name == "glGetAttribLocation")    { reti32(GlGetAttribLocation(mem, static_cast<u32>(ctx.x[0]), ctx.x[1])); return true; }
    if (name == "glGetUniformLocation")   { reti32(GlGetUniformLocation(mem, static_cast<u32>(ctx.x[0]), ctx.x[1])); return true; }
    if (name == "glGetActiveUniform") {
        auto it = programs_.find(static_cast<u32>(ctx.x[0]));
        const u32 index = static_cast<u32>(ctx.x[1]);
        const i32 buf_sz = static_cast<i32>(ctx.x[2]);
        const VAddr len_va = ctx.x[3];
        const VAddr size_va = ctx.x[4];
        const VAddr type_va = ctx.x[5];
        const VAddr name_va = ctx.x[6];
        if (it != programs_.end() && index < it->second.uniform_locs.size()) {
            const auto& u = it->second.uniform_locs[index];
            const size_t copy_len = (buf_sz > 0) ? std::min(u.base_name.size(), static_cast<size_t>(buf_sz - 1)) : 0;
            if (len_va != 0) mem.Write<i32>(len_va, static_cast<i32>(copy_len));
            if (size_va != 0) mem.Write<i32>(size_va, static_cast<i32>(u.array_remaining));
            if (type_va != 0) mem.Write<u32>(type_va, gl::kGlFloat);
            if (name_va != 0 && buf_sz > 0) {
                if (copy_len > 0) mem.WriteBytes(name_va, u.base_name.data(), copy_len);
                const u8 nul = 0;
                mem.WriteBytes(name_va + copy_len, &nul, 1);
            }
        } else {
            if (len_va != 0) mem.Write<i32>(len_va, 0);
            if (size_va != 0) mem.Write<i32>(size_va, 0);
        }
        return true;
    }
    if (name == "glGetActiveAttrib") {
        auto it = programs_.find(static_cast<u32>(ctx.x[0]));
        const u32 index = static_cast<u32>(ctx.x[1]);
        const i32 buf_sz = static_cast<i32>(ctx.x[2]);
        const VAddr len_va = ctx.x[3];
        const VAddr size_va = ctx.x[4];
        const VAddr type_va = ctx.x[5];
        const VAddr name_va = ctx.x[6];
        if (it != programs_.end() && index < it->second.link_result.vertex.inputs.size()) {
            const auto& a = it->second.link_result.vertex.inputs[index];
            const size_t copy_len = (buf_sz > 0) ? std::min(a.name.size(), static_cast<size_t>(buf_sz - 1)) : 0;
            if (len_va != 0) mem.Write<i32>(len_va, static_cast<i32>(copy_len));
            if (size_va != 0) mem.Write<i32>(size_va, 1);
            if (type_va != 0) mem.Write<u32>(type_va, gl::kGlFloat);
            if (name_va != 0 && buf_sz > 0) {
                if (copy_len > 0) mem.WriteBytes(name_va, a.name.data(), copy_len);
                const u8 nul = 0;
                mem.WriteBytes(name_va + copy_len, &nul, 1);
            }
        } else {
            if (len_va != 0) mem.Write<i32>(len_va, 0);
            if (size_va != 0) mem.Write<i32>(size_va, 0);
        }
        return true;
    }
    if (name == "glGetUniformBlockIndex") { ret32(GlGetUniformBlockIndex(mem, static_cast<u32>(ctx.x[0]), ctx.x[1])); return true; }
    if (name == "glUniformBlockBinding")  { GlUniformBlockBinding(static_cast<u32>(ctx.x[0]), static_cast<u32>(ctx.x[1]), static_cast<u32>(ctx.x[2])); return true; }

    if (name == "glUniform1i")            { GlUniform1i(static_cast<i32>(ctx.x[0]), static_cast<i32>(ctx.x[1])); return true; }
    if (name == "glUniform2i")            { GlUniform2i(static_cast<i32>(ctx.x[0]), static_cast<i32>(ctx.x[1]), static_cast<i32>(ctx.x[2])); return true; }
    if (name == "glUniform3i")            { GlUniform3i(static_cast<i32>(ctx.x[0]), static_cast<i32>(ctx.x[1]), static_cast<i32>(ctx.x[2]), static_cast<i32>(ctx.x[3])); return true; }
    if (name == "glUniform4i")            { GlUniform4i(static_cast<i32>(ctx.x[0]), static_cast<i32>(ctx.x[1]), static_cast<i32>(ctx.x[2]), static_cast<i32>(ctx.x[3]), static_cast<i32>(ctx.x[4])); return true; }
    if (name == "glUniform1iv")           { GlUniform1iv(mem, static_cast<i32>(ctx.x[0]), static_cast<i32>(ctx.x[1]), ctx.x[2]); return true; }
    if (name == "glUniform2iv")           { GlUniform2iv(mem, static_cast<i32>(ctx.x[0]), static_cast<i32>(ctx.x[1]), ctx.x[2]); return true; }
    if (name == "glUniform3iv")           { GlUniform3iv(mem, static_cast<i32>(ctx.x[0]), static_cast<i32>(ctx.x[1]), ctx.x[2]); return true; }
    if (name == "glUniform4iv")           { GlUniform4iv(mem, static_cast<i32>(ctx.x[0]), static_cast<i32>(ctx.x[1]), ctx.x[2]); return true; }
    if (name == "glUniform1ui")           { GlUniform1ui(static_cast<i32>(ctx.x[0]), static_cast<u32>(ctx.x[1])); return true; }
    if (name == "glUniform1uiv")          { GlUniform1iv(mem, static_cast<i32>(ctx.x[0]), static_cast<i32>(ctx.x[1]), ctx.x[2]); return true; }
    if (name == "glUniform1f")            { GlUniform1f(static_cast<i32>(ctx.x[0]), ReadF32Arg(ctx, 0)); return true; }
    if (name == "glUniform2f")            { GlUniform2f(static_cast<i32>(ctx.x[0]), ReadF32Arg(ctx, 0), ReadF32Arg(ctx, 1)); return true; }
    if (name == "glUniform3f")            { GlUniform3f(static_cast<i32>(ctx.x[0]), ReadF32Arg(ctx, 0), ReadF32Arg(ctx, 1), ReadF32Arg(ctx, 2)); return true; }
    if (name == "glUniform4f")            { GlUniform4f(static_cast<i32>(ctx.x[0]), ReadF32Arg(ctx, 0), ReadF32Arg(ctx, 1), ReadF32Arg(ctx, 2), ReadF32Arg(ctx, 3)); return true; }
    if (name == "glUniform1fv")           { GlUniform1fv(mem, static_cast<i32>(ctx.x[0]), static_cast<i32>(ctx.x[1]), ctx.x[2]); return true; }
    if (name == "glUniform2fv")           { GlUniform2fv(mem, static_cast<i32>(ctx.x[0]), static_cast<i32>(ctx.x[1]), ctx.x[2]); return true; }
    if (name == "glUniform3fv")           { GlUniform3fv(mem, static_cast<i32>(ctx.x[0]), static_cast<i32>(ctx.x[1]), ctx.x[2]); return true; }
    if (name == "glUniform4fv")           { GlUniform4fv(mem, static_cast<i32>(ctx.x[0]), static_cast<i32>(ctx.x[1]), ctx.x[2]); return true; }
    if (name == "glUniformMatrix2fv")     { GlUniformMatrix2fv(mem, static_cast<i32>(ctx.x[0]), static_cast<i32>(ctx.x[1]), static_cast<u32>(ctx.x[2]), ctx.x[3]); return true; }
    if (name == "glUniformMatrix3fv")     { GlUniformMatrix3fv(mem, static_cast<i32>(ctx.x[0]), static_cast<i32>(ctx.x[1]), static_cast<u32>(ctx.x[2]), ctx.x[3]); return true; }
    if (name == "glUniformMatrix4fv")     { GlUniformMatrix4fv(mem, static_cast<i32>(ctx.x[0]), static_cast<i32>(ctx.x[1]), static_cast<u32>(ctx.x[2]), ctx.x[3]); return true; }

    // ---- Draw & Sync ----
    if (name == "glDrawArrays")           { GlDrawArrays(mem, static_cast<u32>(ctx.x[0]), static_cast<i32>(ctx.x[1]), static_cast<i32>(ctx.x[2])); return true; }
    if (name == "glDrawArraysInstanced")  { GlDrawArraysInstanced(mem, static_cast<u32>(ctx.x[0]), static_cast<i32>(ctx.x[1]), static_cast<i32>(ctx.x[2]), static_cast<i32>(ctx.x[3])); return true; }
    if (name == "glDrawElements")         { GlDrawElements(mem, static_cast<u32>(ctx.x[0]), static_cast<i32>(ctx.x[1]), static_cast<u32>(ctx.x[2]), ctx.x[3]); return true; }
    if (name == "glDrawElementsInstanced"){ GlDrawElementsInstanced(mem, static_cast<u32>(ctx.x[0]), static_cast<i32>(ctx.x[1]), static_cast<u32>(ctx.x[2]), ctx.x[3], static_cast<i32>(ctx.x[4])); return true; }
    if (name == "glDrawRangeElements")    { GlDrawRangeElements(mem, static_cast<u32>(ctx.x[0]), static_cast<u32>(ctx.x[1]), static_cast<u32>(ctx.x[2]), static_cast<i32>(ctx.x[3]), static_cast<u32>(ctx.x[4]), ctx.x[5]); return true; }
    if (name == "glDrawElementsBaseVertex"){ GlDrawElementsBaseVertex(mem, static_cast<u32>(ctx.x[0]), static_cast<i32>(ctx.x[1]), static_cast<u32>(ctx.x[2]), ctx.x[3], static_cast<i32>(ctx.x[4])); return true; }
    if (name == "glDrawRangeElementsBaseVertex") { GlDrawElementsBaseVertex(mem, static_cast<u32>(ctx.x[0]), static_cast<i32>(ctx.x[3]), static_cast<u32>(ctx.x[4]), ctx.x[5], static_cast<i32>(ctx.x[6])); return true; }
    if (name == "glFenceSync")            { ret64(GlFenceSync(static_cast<u32>(ctx.x[0]), static_cast<u32>(ctx.x[1]))); return true; }
    if (name == "glClientWaitSync")       { ret32(GlClientWaitSync(ctx.x[0], static_cast<u32>(ctx.x[1]), ctx.x[2])); return true; }
    if (name == "glWaitSync")             { GlWaitSync(ctx.x[0], static_cast<u32>(ctx.x[1]), ctx.x[2]); return true; }
    if (name == "glDeleteSync")           { GlDeleteSync(ctx.x[0]); return true; }

    // Safe no-op for remaining cataloged query/debug GL functions
    return true;
}

}  // namespace wasmnx::gpu
