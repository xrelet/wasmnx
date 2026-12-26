#pragma once

#include "common/types.hpp"

namespace wasmnx::gpu {

// ============================================================================
// Flat binary NVN -> WebGPU command stream protocol
// Written in C++/WASM during nvnQueueSubmitCommands / nvnQueuePresentTexture,
// read directly out of WASM64 shared memory by the TypeScript WebGPU executor.
// Every packet starts with GpuCmdHeader (8 bytes), padded to 8-byte alignment.
// ============================================================================

inline constexpr u32 kGpuCmdStreamMagic   = 0x574E5847u;  // "WNXG"
inline constexpr u32 kGpuCmdStreamVersion = 1;
inline constexpr u16 kGpuPresentFlagFlipY = 1u << 0;
inline constexpr u16 kGpuPipelineFlagPerRtWriteMask = 1u << 0;
inline constexpr u16 kGpuPipelineFlagDepthClamp = 1u << 1;  // Keep what lies in front of the near or behind the far plane
inline constexpr u16 kGpuCopyFlagApplyDstSwizzle = 1u << 0;
inline constexpr u16 kGpuCopyFlagLinearFilter = 1u << 1;

enum class GpuCmdOp : u16 {
    Nop                  = 0,
    CreateBufferPool     = 1,   // pool_id, guest_ram_offset, size, flags
    DestroyBufferPool    = 2,   // pool_id
    UploadBufferData     = 3,   // pool_id, offset, size, guest_ram_offset
    CreateTexture        = 4,   // tex_id, pool_id, pool_offset, width, height, depth, levels, layers, format, target, flags
    DestroyTexture       = 5,   // tex_id
    UploadTexture        = 6,   // tex_id, guest_ram_offset, size, mip_level, array_layer, is_block_linear, gob_height_log2
    CreateSampler        = 7,   // sampler_id, min_filter, mag_filter, wrap_s, wrap_t, wrap_r, lod_min, lod_max, max_aniso, compare_mode, compare_func
    DestroySampler       = 8,   // sampler_id
    CreateShaderModule   = 9,   // shader_id, stage (0=VS,1=FS,2=CS,3=GS,4=TCS,5=TES), wgsl_byte_len + UTF-8 WGSL bytes
    SetRenderTargets     = 10,  // color_count, color_tex_ids[8], depth_tex_id, width, height
    SetViewport          = 11,  // x, y, w, h, z_near, z_far
    SetScissor           = 12,  // x, y, w, h
    SetPipelineState     = 13,  // vs_id, fs_id, topology, cull, front_face, depth_test, depth_write, depth_func, blend_enable, blend_eq/funcs, color_mask
    SetVertexFormat      = 14,  // attrib_count, stream_count, attribs[], streams[]
    BindVertexBuffer     = 15,  // slot, pool_id, offset, size
    BindIndexBuffer      = 16,  // pool_id, offset, size, index_type (0=u8,1=u16,2=u32)
    BindUniformBuffer    = 17,  // stage, slot, pool_id, offset, size
    BindStorageBuffer    = 18,  // stage, slot, pool_id, offset, size
    BindTextureSampler   = 19,  // stage, slot, tex_id, sampler_id
    ClearColor           = 20,  // rt_index, r, g, b, a (f32x4)
    ClearDepthStencil    = 21,  // depth (f32), stencil (u32), mask (u32)
    DrawArrays           = 22,  // topology, first, count, base_instance, instance_count
    DrawElements         = 23,  // topology, index_type, count, index_offset, base_vertex, base_instance, instance_count
    DispatchCompute      = 24,  // cs_id, groups_x, groups_y, groups_z
    CopyBufferToBuffer   = 25,  // src_pool, src_off, dst_pool, dst_off, size
    CopyBufferToTexture  = 26,  // src_pool, src_off, dst_tex, x, y, z, w, h, d, mip, layer
    CopyTextureToTexture = 27,  // src_tex, dst_tex, regions...
    Present              = 28,  // tex_id, crop_x, crop_y, crop_w, crop_h, swap_interval
    SignalSync           = 29,  // sync_id, value
    SetBlendConstant     = 30,  // r, g, b, a (f32x4)
    ResetSamples         = 31,  // Restarts the count of samples that pass the depth and stencil tests
    ReportSamples        = 32,  // address, estimate, seq
    ReadTexture          = 33,  // tex_id, width, height, seq
};

struct GpuCmdHeader {
    u16 op;         // GpuCmdOp
    u16 flags;      // op-specific flags
    u32 byte_size;  // total packet size in bytes (including header, multiple of 8)
};
static_assert(sizeof(GpuCmdHeader) == 8);

// Normalized texture formats shared between NVN HLE and TypeScript WebGPU renderer
enum class GpuFormat : u32 {
    Unknown         = 0,
    R8Unorm         = 1,
    R8Snorm         = 2,
    R8Uint          = 3,
    R8Sint          = 4,
    R16Float        = 5,
    R16Unorm        = 6,
    R16Uint         = 7,
    R16Sint         = 8,
    RG8Unorm        = 9,
    RG8Snorm        = 10,
    R32Float        = 11,
    R32Uint         = 12,
    R32Sint         = 13,
    RG16Float       = 14,
    RG16Unorm       = 15,
    RGBA8Unorm      = 16,
    RGBA8UnormSrgb  = 17,
    RGBA8Snorm      = 18,
    RGBA8Uint       = 19,
    RGBA8Sint       = 20,
    BGRA8Unorm      = 21,
    BGRA8UnormSrgb  = 22,
    RGB10A2Unorm    = 23,
    RG11B10Float    = 24,
    RG32Float       = 25,
    RGBA16Float     = 26,
    RGBA16Unorm     = 27,
    RGBA32Float     = 28,
    RGBA32Uint      = 29,
    D16Unorm        = 30,
    D24UnormS8Uint  = 31,
    D32Float        = 32,
    D32FloatS8Uint  = 33,
    BC1RgbaUnorm    = 34,
    BC1RgbaSrgb     = 35,
    BC2RgbaUnorm    = 36,
    BC2RgbaSrgb     = 37,
    BC3RgbaUnorm    = 38,
    BC3RgbaSrgb     = 39,
    BC4RUnorm       = 40,
    BC4RSnorm       = 41,
    BC5RGUnorm      = 42,
    BC5RGSnorm      = 43,
    BC6HRgbUfloat   = 44,
    BC6HRgbFloat    = 45,
    BC7RgbaUnorm    = 46,
    BC7RgbaSrgb     = 47,
    ASTC4x4Unorm    = 48,
    ASTC4x4Srgb     = 49,
    ASTC5x5Unorm    = 50,
    ASTC6x6Unorm    = 51,
    ASTC8x8Unorm    = 52,
    RGB565Unorm     = 53,
    RGBA4Unorm      = 54,
    RGB5A1Unorm     = 55,
    RGB32Float      = 56,
    RGB32Uint       = 57,
    RGB32Sint       = 58,
    RG32Uint        = 59,
    RG32Sint        = 60,
    RGBA32Sint      = 61,
    RG8Uint         = 62,
    RG8Sint         = 63,
    R16Snorm        = 64,
    RG16Snorm       = 65,
    RG16Uint        = 66,
    RG16Sint        = 67,
    RGBA16Snorm     = 68,
    RGBA16Uint      = 69,
    RGBA16Sint      = 70,
    ASTC5x4Unorm    = 71,
    ASTC6x5Unorm    = 72,
    ASTC8x5Unorm    = 73,
    ASTC8x6Unorm    = 74,
    ASTC10x5Unorm   = 75,
    ASTC10x6Unorm   = 76,
    ASTC10x8Unorm   = 77,
    ASTC10x10Unorm  = 78,
    ASTC12x10Unorm  = 79,
    ASTC12x12Unorm  = 80,
    ASTC5x4Srgb     = 81,
    ASTC5x5Srgb     = 82,
    ASTC6x5Srgb     = 83,
    ASTC6x6Srgb     = 84,
    ASTC8x5Srgb     = 85,
    ASTC8x6Srgb     = 86,
    ASTC8x8Srgb     = 87,
    ASTC10x5Srgb    = 88,
    ASTC10x6Srgb    = 89,
    ASTC10x8Srgb    = 90,
    ASTC10x10Srgb   = 91,
    ASTC12x10Srgb   = 92,
    ASTC12x12Srgb   = 93,
    RGB10A2Snorm    = 94,
    RGB9E5Ufloat    = 95,
    BGR565Unorm     = 96,
    BGR5A1Unorm     = 97,
    A1BGR5Unorm     = 98,
    RGB8Unorm       = 99,
    RGB8Snorm       = 100,
    RGB8Uint        = 101,
    RGB8Sint        = 102,
    RGB16Float      = 103,
    RGB16Unorm      = 104,
    RGB16Snorm      = 105,
    RGB16Uint       = 106,
    RGB16Sint       = 107,
    R8Uscaled       = 108,
    R8Sscaled       = 109,
    RG8Uscaled      = 110,
    RG8Sscaled      = 111,
    RGB8Uscaled     = 112,
    RGB8Sscaled     = 113,
    RGBA8Uscaled    = 114,
    RGBA8Sscaled    = 115,
    R16Uscaled      = 116,
    R16Sscaled      = 117,
    RG16Uscaled     = 118,
    RG16Sscaled     = 119,
    RGB16Uscaled    = 120,
    RGB16Sscaled    = 121,
    RGBA16Uscaled   = 122,
    RGBA16Sscaled   = 123,
    R32Uscaled      = 124,
    R32Sscaled      = 125,
    RG32Uscaled     = 126,
    RG32Sscaled     = 127,
    RGB32Uscaled    = 128,
    RGB32Sscaled    = 129,
    RGBA32Uscaled   = 130,
    RGBA32Sscaled   = 131,
    RGB10A2Uint     = 132,
    RGB10A2Sint     = 133,
    RGB10A2Uscaled  = 134,
    RGB10A2Sscaled  = 135,
    ABGR4Unorm      = 136,
};

enum class GpuTopology : u32 {
    PointList     = 0,
    LineList      = 1,
    LineStrip     = 2,
    TriangleList  = 3,
    TriangleStrip = 4,
    TriangleFan   = 5,
    Quads         = 6,
};

struct GpuVertexAttrib {
    u32 location;
    u32 stream;
    u32 offset;
    u32 format;  // GpuFormat / vertex format code
};

struct GpuVertexStream {
    u32 stride;
    u32 divisor;
};

struct GpuCmdCreateBufferPool {
    GpuCmdHeader hdr;
    u32 pool_id;
    u32 flags;
    u64 guest_ram_offset;
    u64 size;
};

struct GpuCmdCreateTexture {
    GpuCmdHeader hdr;
    u32 tex_id;
    u32 pool_id;
    u64 pool_offset;
    u32 width;
    u32 height;
    u32 depth;
    u32 levels;
    u32 layers;
    u32 format;  // GpuFormat
    u32 target;  // 0=1D, 1=2D, 2=3D, 3=Cube, 4=2DArray, 5=CubeArray
    u32 flags;
};

struct GpuCmdUploadTexture {
    GpuCmdHeader hdr;
    u32 tex_id;
    u32 mip_level;
    u32 array_layer;
    u32 is_block_linear;
    u32 gob_height_log2;
    u32 row_stride;
    u64 guest_ram_offset;
    u64 byte_size;
};

struct GpuCmdSetRenderTargets {
    GpuCmdHeader hdr;
    u32 color_count;
    u32 depth_tex_id;  // 0 = none
    u32 width;
    u32 height;
    u32 color_tex_ids[8];
    u8 color_view_formats[8];  // GpuFormat override per RT (0 = use texture base format)
    u8 color_view_mips[8];     // Base mip level per color RT
    u16 color_view_layers[8];  // Base array layer / 3D depth slice per color RT
    u8 depth_view_mip;         // Base mip level for depth RT
    u8 reserved_pad;
    u16 depth_view_layer;      // Base array layer for depth RT
    u32 reserved_pad2;
};

struct GpuCmdSetViewport {
    GpuCmdHeader hdr;
    f32 x, y, w, h;
    f32 z_near, z_far;
};

struct GpuCmdSetScissor {
    GpuCmdHeader hdr;
    i32 x, y, w, h;
};

struct GpuCmdSetPipelineState {
    GpuCmdHeader hdr;
    u32 vs_id;
    u32 fs_id;
    u32 topology;
    u32 cull_mode;      // 0=none, 1=front, 2=back
    u32 front_face;     // 0=CCW, 1=CW
    u32 depth_test;
    u32 depth_write;
    u32 depth_func;     // 0..7
    u32 blend_enable;   // bitmask per RT
    u32 blend_src_rgb;
    u32 blend_dst_rgb;
    u32 blend_op_rgb;
    u32 blend_src_a;
    u32 blend_dst_a;
    u32 blend_op_a;
    u32 color_write_mask;
    f32 depth_bias;        // constant term, in units of the smallest resolvable depth step
    f32 depth_bias_slope;
    f32 depth_bias_clamp;  // 0=unclamped
    u32 stencil;        // bit 0=enable, 1-3 front func, 4-6 back func, then 3 bits per op: front fail, depth fail,
                        // pass, back fail, depth fail, pass (0=keep, zero, replace, incr, decr, invert, incr/decr wrap)
    u32 stencil_masks;  // bits 0-7 read, 8-15 write
    u32 stencil_ref;
};
static_assert(sizeof(GpuCmdSetPipelineState) == 96);

struct GpuCmdBindBuffer {
    GpuCmdHeader hdr;
    u32 stage;
    u32 slot;
    u32 pool_id;
    u32 extra;  // index_type for BindIndexBuffer
    u64 offset;
    u64 size;
};

struct GpuCmdBindTextureSampler {
    GpuCmdHeader hdr;
    u32 stage;
    u32 slot;
    u32 tex_id;
    u32 sampler_id;
};

struct GpuCmdClearColor {
    GpuCmdHeader hdr;
    u32 rt_index;
    u32 mask;  // 4-bit RGBA write mask (0 treated as 0xF for backwards compatibility)
    f32 r, g, b, a;
};

struct GpuCmdSetBlendConstant {
    GpuCmdHeader hdr;
    f32 r, g, b, a;
};
static_assert(sizeof(GpuCmdSetBlendConstant) == 24);

struct GpuCmdResetSamples {
    GpuCmdHeader hdr;
};

struct GpuCmdReportSamples {
    GpuCmdHeader hdr;
    u64 address;   // Guest GPU address the count goes to
    u64 estimate;  // For hosts that can't count
    u32 seq;
    u32 reserved;
};
static_assert(sizeof(GpuCmdReportSamples) == 32);

struct GpuCmdReadTexture {
    GpuCmdHeader hdr;
    u32 tex_id;
    u32 width;
    u32 height;
    u32 seq;
};
static_assert(sizeof(GpuCmdReadTexture) == 24);

struct GpuCmdClearDepthStencil {
    GpuCmdHeader hdr;
    f32 depth;
    u32 stencil;
    u32 mask;  // bit 0 = depth, bit 1 = stencil
    u32 reserved;
};

struct GpuCmdDrawArrays {
    GpuCmdHeader hdr;
    u32 topology;
    u32 first;
    u32 count;
    u32 base_instance;
    u32 instance_count;
    u32 reserved;
};

struct GpuCmdDrawElements {
    GpuCmdHeader hdr;
    u32 topology;
    u32 index_type;  // 0=u8, 1=u16, 2=u32
    u32 count;
    u32 base_vertex;
    u32 base_instance;
    u32 instance_count;
    u64 index_offset;
};

struct GpuCmdPresent {
    GpuCmdHeader hdr;
    u32 tex_id;
    u32 swap_interval;
    i32 crop_x, crop_y, crop_w, crop_h;
};

struct GpuCmdSignalSync {
    GpuCmdHeader hdr;
    u32 sync_id;
    u32 reserved;
    u64 value;
};

}  // namespace wasmnx::gpu
