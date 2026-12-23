#pragma once

#include <array>
#include <cstdint>

#include "common/gpu_cmd.hpp"
#include "common/types.hpp"
#include "gpu/shader/shader_header.hpp"

namespace wasmnx::gpu {

// ============================================================================
// NVN Enums, Struct Field Offsets, Device Info Table & Format Table
// Verified against Switch NVN ABI and Switch NVN ABI.
// ============================================================================

inline constexpr u32 kNvnFormatFlagsInteger = 1u << 0;
inline constexpr u32 kNvnFormatFlagsSrgb    = 1u << 1;
inline constexpr u32 kNvnFormatFlagsNoAlpha = 1u << 2;
inline constexpr u32 kNvnFormatFlagsDepth   = 1u << 3;
inline constexpr u32 kNvnFormatFlagsStencil = 1u << 4;

struct NvnFormatInfo {
    u32 support;
    u32 bytes_per_block;
    u32 block_width;
    u32 block_height;
    u32 flags;
    GpuFormat gpu_format;

    constexpr bool IsInteger() const { return (flags & kNvnFormatFlagsInteger) != 0; }
    constexpr bool IsSrgb() const { return (flags & kNvnFormatFlagsSrgb) != 0; }
    constexpr bool IsDepthStencil() const { return (flags & (kNvnFormatFlagsDepth | kNvnFormatFlagsStencil)) != 0; }
    constexpr bool IsCompressed() const { return block_width > 1 || block_height > 1; }
};

// NVNformat enum values (common subset named for convenience; full 161-entry table below)
namespace nvn_fmt {
inline constexpr i32 kNone            = 0;
inline constexpr i32 kR8              = 1;
inline constexpr i32 kR16F            = 5;
inline constexpr i32 kR32F            = 10;
inline constexpr i32 kRG8             = 13;
inline constexpr i32 kRG16F           = 17;
inline constexpr i32 kRG32F           = 22;
inline constexpr i32 kRGB32F          = 34;
inline constexpr i32 kRGBA8           = 37;  // 0x25
inline constexpr i32 kRGBA16F         = 41;  // 0x29
inline constexpr i32 kRGBA32F         = 46;
inline constexpr i32 kStencil8        = 49;  // 0x31
inline constexpr i32 kDepth16         = 50;  // 0x32
inline constexpr i32 kDepth24         = 51;  // 0x33
inline constexpr i32 kDepth32F        = 52;  // 0x34
inline constexpr i32 kDepth24Stencil8 = 53;  // 0x35
inline constexpr i32 kDepth32FStencil8= 54;  // 0x36
inline constexpr i32 kRGBA8Srgb       = 56;  // 0x38
inline constexpr i32 kRGB10A2         = 61;  // 0x3D
inline constexpr i32 kRGBA_DXT1       = 66;
inline constexpr i32 kRGBA_DXT3       = 67;
inline constexpr i32 kRGBA_DXT5       = 68;
inline constexpr i32 kRGBA_ASTC_4x4   = 121;
inline constexpr i32 kBGRA8           = 154; // 0x9A
inline constexpr i32 kBGRA8Srgb       = 156; // 0x9C
}  // namespace nvn_fmt

inline constexpr std::array<NvnFormatInfo, 161> kNvnFormatTable = {{
    {0x00, 0, 1, 1, 0, GpuFormat::Unknown},                                                 // 0 NONE
    {0x3f, 1, 1, 1, 0, GpuFormat::R8Unorm},                                                 // 1 R8
    {0x3f, 1, 1, 1, 0, GpuFormat::R8Snorm},                                                 // 2 R8SN
    {0x1f, 1, 1, 1, kNvnFormatFlagsInteger, GpuFormat::R8Uint},                             // 3 R8UI
    {0x1f, 1, 1, 1, kNvnFormatFlagsInteger, GpuFormat::R8Sint},                             // 4 R8I
    {0x3f, 2, 1, 1, 0, GpuFormat::R16Float},                                                // 5 R16F
    {0x3f, 2, 1, 1, 0, GpuFormat::R16Unorm},                                                // 6 R16
    {0x3f, 2, 1, 1, 0, GpuFormat::R16Snorm},                                                // 7 R16SN
    {0x1f, 2, 1, 1, kNvnFormatFlagsInteger, GpuFormat::R16Uint},                            // 8 R16UI
    {0x1f, 2, 1, 1, kNvnFormatFlagsInteger, GpuFormat::R16Sint},                            // 9 R16I
    {0x3f, 4, 1, 1, 0, GpuFormat::R32Float},                                                // 10 R32F
    {0x1f, 4, 1, 1, kNvnFormatFlagsInteger, GpuFormat::R32Uint},                            // 11 R32UI
    {0x1f, 4, 1, 1, kNvnFormatFlagsInteger, GpuFormat::R32Sint},                            // 12 R32I
    {0x3f, 2, 1, 1, 0, GpuFormat::RG8Unorm},                                                // 13 RG8
    {0x3f, 2, 1, 1, 0, GpuFormat::RG8Snorm},                                                // 14 RG8SN
    {0x1f, 2, 1, 1, kNvnFormatFlagsInteger, GpuFormat::RG8Uint},                            // 15 RG8UI
    {0x1f, 2, 1, 1, kNvnFormatFlagsInteger, GpuFormat::RG8Sint},                            // 16 RG8I
    {0x3f, 4, 1, 1, 0, GpuFormat::RG16Float},                                               // 17 RG16F
    {0x3f, 4, 1, 1, 0, GpuFormat::RG16Unorm},                                               // 18 RG16
    {0x3f, 4, 1, 1, 0, GpuFormat::RG16Snorm},                                               // 19 RG16SN
    {0x1f, 4, 1, 1, kNvnFormatFlagsInteger, GpuFormat::RG16Uint},                           // 20 RG16UI
    {0x1f, 4, 1, 1, kNvnFormatFlagsInteger, GpuFormat::RG16Sint},                           // 21 RG16I
    {0x3f, 8, 1, 1, 0, GpuFormat::RG32Float},                                               // 22 RG32F
    {0x1f, 8, 1, 1, kNvnFormatFlagsInteger, GpuFormat::RG32Uint},                           // 23 RG32UI
    {0x1f, 8, 1, 1, kNvnFormatFlagsInteger, GpuFormat::RG32Sint},                           // 24 RG32I
    {0x04, 3, 1, 1, 0, GpuFormat::RGB8Unorm},                                               // 25 RGB8
    {0x04, 3, 1, 1, 0, GpuFormat::RGB8Snorm},                                               // 26 RGB8SN
    {0x04, 3, 1, 1, kNvnFormatFlagsInteger, GpuFormat::RGB8Uint},                           // 27 RGB8UI
    {0x04, 3, 1, 1, kNvnFormatFlagsInteger, GpuFormat::RGB8Sint},                           // 28 RGB8I
    {0x04, 6, 1, 1, 0, GpuFormat::RGB16Float},                                              // 29 RGB16F
    {0x04, 6, 1, 1, 0, GpuFormat::RGB16Unorm},                                              // 30 RGB16
    {0x04, 6, 1, 1, 0, GpuFormat::RGB16Snorm},                                              // 31 RGB16SN
    {0x04, 6, 1, 1, kNvnFormatFlagsInteger, GpuFormat::RGB16Uint},                          // 32 RGB16UI
    {0x04, 6, 1, 1, kNvnFormatFlagsInteger, GpuFormat::RGB16Sint},                          // 33 RGB16I
    {0x05, 12, 1, 1, 0, GpuFormat::RGB32Float},                                             // 34 RGB32F
    {0x05, 12, 1, 1, kNvnFormatFlagsInteger, GpuFormat::RGB32Uint},                         // 35 RGB32UI
    {0x05, 12, 1, 1, kNvnFormatFlagsInteger, GpuFormat::RGB32Sint},                         // 36 RGB32I
    {0x3f, 4, 1, 1, 0, GpuFormat::RGBA8Unorm},                                              // 37 RGBA8
    {0x3f, 4, 1, 1, 0, GpuFormat::RGBA8Snorm},                                              // 38 RGBA8SN
    {0x1f, 4, 1, 1, kNvnFormatFlagsInteger, GpuFormat::RGBA8Uint},                          // 39 RGBA8UI
    {0x1f, 4, 1, 1, kNvnFormatFlagsInteger, GpuFormat::RGBA8Sint},                          // 40 RGBA8I
    {0x3f, 8, 1, 1, 0, GpuFormat::RGBA16Float},                                             // 41 RGBA16F
    {0x3f, 8, 1, 1, 0, GpuFormat::RGBA16Unorm},                                             // 42 RGBA16
    {0x3f, 8, 1, 1, 0, GpuFormat::RGBA16Snorm},                                             // 43 RGBA16SN
    {0x1f, 8, 1, 1, kNvnFormatFlagsInteger, GpuFormat::RGBA16Uint},                         // 44 RGBA16UI
    {0x1f, 8, 1, 1, kNvnFormatFlagsInteger, GpuFormat::RGBA16Sint},                         // 45 RGBA16I
    {0x3f, 16, 1, 1, 0, GpuFormat::RGBA32Float},                                            // 46 RGBA32F
    {0x1f, 16, 1, 1, kNvnFormatFlagsInteger, GpuFormat::RGBA32Uint},                        // 47 RGBA32UI
    {0x1f, 16, 1, 1, kNvnFormatFlagsInteger, GpuFormat::RGBA32Sint},                        // 48 RGBA32I
    {0x13, 1, 1, 1, kNvnFormatFlagsStencil, GpuFormat::D24UnormS8Uint},                     // 49 STENCIL8
    {0x13, 2, 1, 1, kNvnFormatFlagsDepth, GpuFormat::D16Unorm},                             // 50 DEPTH16
    {0x13, 4, 1, 1, kNvnFormatFlagsNoAlpha | kNvnFormatFlagsDepth, GpuFormat::D24UnormS8Uint}, // 51 DEPTH24
    {0x13, 4, 1, 1, kNvnFormatFlagsDepth, GpuFormat::D32Float},                             // 52 DEPTH32F
    {0x13, 4, 1, 1, kNvnFormatFlagsDepth | kNvnFormatFlagsStencil, GpuFormat::D24UnormS8Uint}, // 53 DEPTH24_STENCIL8
    {0x13, 8, 1, 1, kNvnFormatFlagsDepth | kNvnFormatFlagsStencil, GpuFormat::D32FloatS8Uint}, // 54 DEPTH32F_STENCIL8
    {0x33, 4, 1, 1, kNvnFormatFlagsSrgb | kNvnFormatFlagsNoAlpha, GpuFormat::RGBA8UnormSrgb},  // 55 RGBX8_SRGB
    {0x33, 4, 1, 1, kNvnFormatFlagsSrgb, GpuFormat::RGBA8UnormSrgb},                        // 56 RGBA8_SRGB
    {0x11, 2, 1, 1, 0, GpuFormat::ABGR4Unorm},                                              // 57 RGBA4 (LSB->MSB: R4 G4 B4 A4 = A4B4G4R4_PACK16)
    {0x31, 2, 1, 1, kNvnFormatFlagsNoAlpha, GpuFormat::A1BGR5Unorm},                        // 58 RGB5  (LSB->MSB: R5 G5 B5 X1)
    {0x31, 2, 1, 1, 0, GpuFormat::A1BGR5Unorm},                                             // 59 RGB5A1 (LSB->MSB: R5 G5 B5 A1 = A1B5G5R5_PACK16)
    {0x31, 2, 1, 1, 0, GpuFormat::BGR565Unorm},                                             // 60 RGB565 (LSB->MSB: R5 G6 B5 = B5G6R5_PACK16)
    {0x3f, 4, 1, 1, 0, GpuFormat::RGB10A2Unorm},                                            // 61 RGB10A2
    {0x1f, 4, 1, 1, kNvnFormatFlagsInteger, GpuFormat::RGB10A2Uint},                        // 62 RGB10A2UI
    {0x3f, 4, 1, 1, 0, GpuFormat::RG11B10Float},                                            // 63 R11G11B10F
    {0x11, 4, 1, 1, 0, GpuFormat::RGB9E5Ufloat},                                            // 64 RGB9E5F
    {0x11, 8, 4, 4, 0, GpuFormat::BC1RgbaUnorm},                                            // 65 RGB_DXT1
    {0x11, 8, 4, 4, 0, GpuFormat::BC1RgbaUnorm},                                            // 66 RGBA_DXT1
    {0x11, 16, 4, 4, 0, GpuFormat::BC2RgbaUnorm},                                           // 67 RGBA_DXT3
    {0x11, 16, 4, 4, 0, GpuFormat::BC3RgbaUnorm},                                           // 68 RGBA_DXT5
    {0x11, 8, 4, 4, kNvnFormatFlagsSrgb, GpuFormat::BC1RgbaSrgb},                           // 69 RGB_DXT1_SRGB
    {0x11, 8, 4, 4, kNvnFormatFlagsSrgb, GpuFormat::BC1RgbaSrgb},                           // 70 RGBA_DXT1_SRGB
    {0x11, 16, 4, 4, kNvnFormatFlagsSrgb, GpuFormat::BC2RgbaSrgb},                          // 71 RGBA_DXT3_SRGB
    {0x11, 16, 4, 4, kNvnFormatFlagsSrgb, GpuFormat::BC3RgbaSrgb},                          // 72 RGBA_DXT5_SRGB
    {0x11, 8, 4, 4, 0, GpuFormat::BC4RUnorm},                                               // 73 RGTC1_UNORM
    {0x11, 8, 4, 4, 0, GpuFormat::BC4RSnorm},                                               // 74 RGTC1_SNORM
    {0x11, 16, 4, 4, 0, GpuFormat::BC5RGUnorm},                                             // 75 RGTC2_UNORM
    {0x11, 16, 4, 4, 0, GpuFormat::BC5RGSnorm},                                             // 76 RGTC2_SNORM
    {0x11, 16, 4, 4, 0, GpuFormat::BC7RgbaUnorm},                                           // 77 BPTC_UNORM
    {0x11, 16, 4, 4, kNvnFormatFlagsSrgb, GpuFormat::BC7RgbaSrgb},                          // 78 BPTC_UNORM_SRGB
    {0x11, 16, 4, 4, 0, GpuFormat::BC6HRgbFloat},                                           // 79 BPTC_SFLOAT
    {0x11, 16, 4, 4, 0, GpuFormat::BC6HRgbUfloat},                                          // 80 BPTC_UFLOAT
    {0x04, 1, 1, 1, 0, GpuFormat::R8Uscaled},                                               // 81 R8_UI2F
    {0x04, 1, 1, 1, 0, GpuFormat::R8Sscaled},                                               // 82 R8_I2F
    {0x04, 2, 1, 1, 0, GpuFormat::R16Uscaled},                                              // 83 R16_UI2F
    {0x04, 2, 1, 1, 0, GpuFormat::R16Sscaled},                                              // 84 R16_I2F
    {0x04, 4, 1, 1, 0, GpuFormat::R32Uscaled},                                              // 85 R32_UI2F
    {0x04, 4, 1, 1, 0, GpuFormat::R32Sscaled},                                              // 86 R32_I2F
    {0x04, 2, 1, 1, 0, GpuFormat::RG8Uscaled},                                              // 87 RG8_UI2F
    {0x04, 2, 1, 1, 0, GpuFormat::RG8Sscaled},                                              // 88 RG8_I2F
    {0x04, 4, 1, 1, 0, GpuFormat::RG16Uscaled},                                             // 89 RG16_UI2F
    {0x04, 4, 1, 1, 0, GpuFormat::RG16Sscaled},                                             // 90 RG16_I2F
    {0x04, 8, 1, 1, 0, GpuFormat::RG32Uscaled},                                             // 91 RG32_UI2F
    {0x04, 8, 1, 1, 0, GpuFormat::RG32Sscaled},                                             // 92 RG32_I2F
    {0x04, 3, 1, 1, 0, GpuFormat::RGB8Uscaled},                                             // 93 RGB8_UI2F
    {0x04, 3, 1, 1, 0, GpuFormat::RGB8Sscaled},                                             // 94 RGB8_I2F
    {0x04, 6, 1, 1, 0, GpuFormat::RGB16Uscaled},                                            // 95 RGB16_UI2F
    {0x04, 6, 1, 1, 0, GpuFormat::RGB16Sscaled},                                            // 96 RGB16_I2F
    {0x04, 12, 1, 1, 0, GpuFormat::RGB32Uscaled},                                           // 97 RGB32_UI2F
    {0x04, 12, 1, 1, 0, GpuFormat::RGB32Sscaled},                                           // 98 RGB32_I2F
    {0x04, 4, 1, 1, 0, GpuFormat::RGBA8Uscaled},                                            // 99 RGBA8_UI2F
    {0x04, 4, 1, 1, 0, GpuFormat::RGBA8Sscaled},                                            // 100 RGBA8_I2F
    {0x04, 8, 1, 1, 0, GpuFormat::RGBA16Uscaled},                                           // 101 RGBA16_UI2F
    {0x04, 8, 1, 1, 0, GpuFormat::RGBA16Sscaled},                                           // 102 RGBA16_I2F
    {0x04, 16, 1, 1, 0, GpuFormat::RGBA32Uscaled},                                          // 103 RGBA32_UI2F
    {0x04, 16, 1, 1, 0, GpuFormat::RGBA32Sscaled},                                          // 104 RGBA32_I2F
    {0x04, 4, 1, 1, 0, GpuFormat::RGB10A2Snorm},                                            // 105 RGB10A2SN
    {0x04, 4, 1, 1, kNvnFormatFlagsInteger, GpuFormat::RGB10A2Sint},                        // 106 RGB10A2I
    {0x04, 4, 1, 1, 0, GpuFormat::RGB10A2Uscaled},                                          // 107 RGB10A2_UI2F
    {0x04, 4, 1, 1, 0, GpuFormat::RGB10A2Sscaled},                                          // 108 RGB10A2_I2F
    {0x33, 4, 1, 1, kNvnFormatFlagsNoAlpha, GpuFormat::RGBA8Unorm},                         // 109 RGBX8
    {0x33, 4, 1, 1, 0, GpuFormat::RGBA8Snorm},                                              // 110 RGBX8SN
    {0x13, 4, 1, 1, kNvnFormatFlagsInteger, GpuFormat::RGBA8Uint},                          // 111 RGBX8UI
    {0x13, 4, 1, 1, kNvnFormatFlagsInteger, GpuFormat::RGBA8Sint},                          // 112 RGBX8I
    {0x33, 8, 1, 1, kNvnFormatFlagsNoAlpha, GpuFormat::RGBA16Float},                        // 113 RGBX16F
    {0x33, 8, 1, 1, 0, GpuFormat::RGBA16Unorm},                                             // 114 RGBX16
    {0x33, 8, 1, 1, 0, GpuFormat::RGBA16Snorm},                                             // 115 RGBX16SN
    {0x13, 8, 1, 1, kNvnFormatFlagsInteger, GpuFormat::RGBA16Uint},                         // 116 RGBX16UI
    {0x13, 8, 1, 1, kNvnFormatFlagsInteger, GpuFormat::RGBA16Sint},                         // 117 RGBX16I
    {0x33, 16, 1, 1, kNvnFormatFlagsNoAlpha, GpuFormat::RGBA32Float},                       // 118 RGBX32F
    {0x13, 16, 1, 1, kNvnFormatFlagsInteger | kNvnFormatFlagsNoAlpha, GpuFormat::RGBA32Uint}, // 119 RGBX32UI
    {0x13, 16, 1, 1, kNvnFormatFlagsInteger | kNvnFormatFlagsNoAlpha, GpuFormat::RGBA32Sint}, // 120 RGBX32I
    {0x11, 16, 4, 4, 0, GpuFormat::ASTC4x4Unorm},                                           // 121 RGBA_ASTC_4x4
    {0x11, 16, 5, 4, 0, GpuFormat::ASTC5x4Unorm},                                           // 122 RGBA_ASTC_5x4
    {0x11, 16, 5, 5, 0, GpuFormat::ASTC5x5Unorm},                                           // 123 RGBA_ASTC_5x5
    {0x11, 16, 6, 5, 0, GpuFormat::ASTC6x5Unorm},                                           // 124 RGBA_ASTC_6x5
    {0x11, 16, 6, 6, 0, GpuFormat::ASTC6x6Unorm},                                           // 125 RGBA_ASTC_6x6
    {0x11, 16, 8, 5, 0, GpuFormat::ASTC8x5Unorm},                                           // 126 RGBA_ASTC_8x5
    {0x11, 16, 8, 6, 0, GpuFormat::ASTC8x6Unorm},                                           // 127 RGBA_ASTC_8x6
    {0x11, 16, 8, 8, 0, GpuFormat::ASTC8x8Unorm},                                           // 128 RGBA_ASTC_8x8
    {0x11, 16, 10, 5, 0, GpuFormat::ASTC10x5Unorm},                                         // 129 RGBA_ASTC_10x5
    {0x11, 16, 10, 6, 0, GpuFormat::ASTC10x6Unorm},                                         // 130 RGBA_ASTC_10x6
    {0x11, 16, 10, 8, 0, GpuFormat::ASTC10x8Unorm},                                         // 131 RGBA_ASTC_10x8
    {0x11, 16, 10, 10, 0, GpuFormat::ASTC10x10Unorm},                                       // 132 RGBA_ASTC_10x10
    {0x11, 16, 12, 10, 0, GpuFormat::ASTC12x10Unorm},                                       // 133 RGBA_ASTC_12x10
    {0x11, 16, 12, 12, 0, GpuFormat::ASTC12x12Unorm},                                       // 134 RGBA_ASTC_12x12
    {0x11, 16, 4, 4, kNvnFormatFlagsSrgb, GpuFormat::ASTC4x4Srgb},                          // 135 RGBA_ASTC_4x4_SRGB
    {0x11, 16, 5, 4, kNvnFormatFlagsSrgb, GpuFormat::ASTC5x4Srgb},                          // 136 RGBA_ASTC_5x4_SRGB
    {0x11, 16, 5, 5, kNvnFormatFlagsSrgb, GpuFormat::ASTC5x5Srgb},                          // 137 RGBA_ASTC_5x5_SRGB
    {0x11, 16, 6, 5, kNvnFormatFlagsSrgb, GpuFormat::ASTC6x5Srgb},                          // 138 RGBA_ASTC_6x5_SRGB
    {0x11, 16, 6, 6, kNvnFormatFlagsSrgb, GpuFormat::ASTC6x6Srgb},                          // 139 RGBA_ASTC_6x6_SRGB
    {0x11, 16, 8, 5, kNvnFormatFlagsSrgb, GpuFormat::ASTC8x5Srgb},                          // 140 RGBA_ASTC_8x5_SRGB
    {0x11, 16, 8, 6, kNvnFormatFlagsSrgb, GpuFormat::ASTC8x6Srgb},                          // 141 RGBA_ASTC_8x6_SRGB
    {0x11, 16, 8, 8, kNvnFormatFlagsSrgb, GpuFormat::ASTC8x8Srgb},                          // 142 RGBA_ASTC_8x8_SRGB
    {0x11, 16, 10, 5, kNvnFormatFlagsSrgb, GpuFormat::ASTC10x5Srgb},                        // 143 RGBA_ASTC_10x5_SRGB
    {0x11, 16, 10, 6, kNvnFormatFlagsSrgb, GpuFormat::ASTC10x6Srgb},                        // 144 RGBA_ASTC_10x6_SRGB
    {0x11, 16, 10, 8, kNvnFormatFlagsSrgb, GpuFormat::ASTC10x8Srgb},                        // 145 RGBA_ASTC_10x8_SRGB
    {0x11, 16, 10, 10, kNvnFormatFlagsSrgb, GpuFormat::ASTC10x10Srgb},                      // 146 RGBA_ASTC_10x10_SRGB
    {0x11, 16, 12, 10, kNvnFormatFlagsSrgb, GpuFormat::ASTC12x10Srgb},                      // 147 RGBA_ASTC_12x10_SRGB
    {0x11, 16, 12, 12, kNvnFormatFlagsSrgb, GpuFormat::ASTC12x12Srgb},                      // 148 RGBA_ASTC_12x12_SRGB
    {0x33, 2, 1, 1, 0, GpuFormat::RGB565Unorm},                                             // 149 BGR565 (LSB->MSB: B5 G6 R5 = R5G6B5_PACK16)
    {0x33, 2, 1, 1, kNvnFormatFlagsNoAlpha, GpuFormat::BGR5A1Unorm},                        // 150 BGR5   (LSB->MSB: B5 G5 R5 X1)
    {0x33, 2, 1, 1, 0, GpuFormat::BGR5A1Unorm},                                             // 151 BGR5A1 (LSB->MSB: B5 G5 R5 A1 = A1R5G5B5_PACK16)
    {0x11, 2, 1, 1, 0, GpuFormat::RGB5A1Unorm},                                             // 152 A1BGR5 (LSB->MSB: A1 B5 G5 R5 = R5G5B5A1_PACK16)
    {0x33, 4, 1, 1, kNvnFormatFlagsNoAlpha, GpuFormat::BGRA8Unorm},                         // 153 BGRX8
    {0x3b, 4, 1, 1, 0, GpuFormat::BGRA8Unorm},                                              // 154 BGRA8
    {0x33, 4, 1, 1, kNvnFormatFlagsSrgb | kNvnFormatFlagsNoAlpha, GpuFormat::BGRA8UnormSrgb}, // 155 BGRX8_SRGB
    {0x33, 4, 1, 1, kNvnFormatFlagsSrgb, GpuFormat::BGRA8UnormSrgb},                        // 156 BGRA8_SRGB
    {0x51, 8, 4, 4, 0, GpuFormat::BC1RgbaUnorm},                                            // 157 RGB_ETC1
    {0x51, 16, 4, 4, 0, GpuFormat::BC2RgbaUnorm},                                           // 158 RGBA_ETC1
    {0x51, 8, 4, 4, kNvnFormatFlagsSrgb, GpuFormat::BC1RgbaSrgb},                           // 159 RGB_ETC1_SRGB
    {0x51, 16, 4, 4, kNvnFormatFlagsSrgb, GpuFormat::BC2RgbaSrgb},                          // 160 RGBA_ETC1_SRGB
}};

inline const NvnFormatInfo& GetNvnFormatInfo(i32 format) {
    if (format < 0 || static_cast<size_t>(format) >= kNvnFormatTable.size()) {
        return kNvnFormatTable[0];
    }
    return kNvnFormatTable[static_cast<size_t>(format)];
}

inline GpuFormat NvnFormatToGpuFormat(i32 format) {
    return GetNvnFormatInfo(format).gpu_format;
}

// NVN 1-based depth/compare func (1=NEVER..8=ALWAYS) -> 0-based gpu_cmd (0..7)
inline u32 NvnCompareFuncToGpu(u32 nvn_func) {
    return (nvn_func >= 1u && nvn_func <= 8u) ? (nvn_func - 1u) : 1u;
}

// NVN depth stencil state -> GpuCmdSetPipelineState::stencil
inline u32 NvnStencilStateToGpu(u64 state) {
    if ((state & 4u) == 0) return 0;
    u32 out = 1u | (NvnCompareFuncToGpu((state >> 16) & 0xFFu) << 1) | (NvnCompareFuncToGpu((state >> 24) & 0xFFu) << 4);
    for (u32 i = 0; i < 6; ++i) {
        const u32 op = static_cast<u32>(state >> (32 + 4 * i)) & 0xFu;
        out |= (op >= 1 && op <= 8 ? op - 1 : 0u) << (7 + 3 * i);
    }
    return out;
}

// NVN blend factor -> 0-based gpu_cmd WebGPU blend factor index
inline u32 NvnBlendFactorToGpu(u32 nvn_factor) {
    switch (nvn_factor) {
        case 1u:    return 0u;   // ZERO
        case 2u:    return 1u;   // ONE
        case 3u:    return 2u;   // SRC_COLOR
        case 4u:    return 3u;   // ONE_MINUS_SRC_COLOR
        case 5u:    return 4u;   // SRC_ALPHA
        case 6u:    return 5u;   // ONE_MINUS_SRC_ALPHA
        case 7u:    return 6u;   // DST_ALPHA
        case 8u:    return 7u;   // ONE_MINUS_DST_ALPHA
        case 9u:    return 8u;   // DST_COLOR
        case 10u:   return 9u;   // ONE_MINUS_DST_COLOR
        case 11u:   return 10u;  // SRC_ALPHA_SATURATE
        case 0x61u:              // CONSTANT_COLOR
        case 0x63u: return 11u;  // CONSTANT_ALPHA
        case 0x62u:              // ONE_MINUS_CONSTANT_COLOR
        case 0x64u: return 12u;  // ONE_MINUS_CONSTANT_ALPHA
        default:    return 1u;   // ONE
    }
}

// NVN 1-based blend equation (1=ADD..5=MAX) -> 0-based gpu_cmd (0..4)
inline u32 NvnBlendOpToGpu(u32 nvn_op) {
    return (nvn_op >= 1u && nvn_op <= 5u) ? (nvn_op - 1u) : 0u;
}

// NVN wrap mode -> gpu_cmd address mode (0=repeat, 1=mirror-repeat, 2=clamp-to-edge)
// Tegra X1 NVNwrapMode enum:
//   0 = CLAMP, 1 = REPEAT, 2 = MIRROR_CLAMP, 3 = MIRROR_CLAMP_TO_EDGE,
//   4 = MIRROR_CLAMP_TO_BORDER, 5 = CLAMP_TO_BORDER, 6 = MIRRORED_REPEAT, 7 = CLAMP_TO_EDGE
inline u32 NvnWrapModeToGpu(u32 nvn_wrap) {
    switch (nvn_wrap) {
        case 1u: return 0u;  // REPEAT
        case 2u:             // MIRROR_CLAMP
        case 3u:             // MIRROR_CLAMP_TO_EDGE (used heavily by qlaunch UI rounded rects)
        case 4u:             // MIRROR_CLAMP_TO_BORDER
        case 6u: return 1u;  // MIRRORED_REPEAT
        case 0u:             // CLAMP
        case 5u:             // CLAMP_TO_BORDER
        case 7u:             // CLAMP_TO_EDGE
        default: return 2u;
    }
}

// NVN min filter (0=NEAREST, 1=LINEAR, 2=NEAREST_MIP_NEAREST, 3=LINEAR_MIP_NEAREST,
// 4=NEAREST_MIP_LINEAR, 5=LINEAR_MIP_LINEAR) -> 0=nearest, 1=linear
inline u32 NvnMinFilterToGpu(u32 nvn_min) { return (nvn_min & 1u) ? 1u : 0u; }
inline u32 NvnMagFilterToGpu(u32 nvn_mag) { return (nvn_mag & 1u) ? 1u : 0u; }
inline u32 NvnMipFilterFromMin(u32 nvn_min) { return (nvn_min == 1u || nvn_min >= 4u) ? 1u : 0u; }

// Tegra X1 NVN DeviceInfo values (105 properties)
inline constexpr std::array<i32, 105> kNvnDeviceInfoValues = {
    55,        // 0  API_MAJOR_VERSION
    16,        // 1  API_MINOR_VERSION (FW 21.0+/23.x requires >= 55.15)
    14,        // 2  UNIFORM_BUFFER_BINDINGS_PER_STAGE
    65536,     // 3  MAX_UNIFORM_BUFFER_SIZE
    256,       // 4  UNIFORM_BUFFER_ALIGNMENT
    8,         // 5  COLOR_BUFFER_BINDINGS
    16,        // 6  VERTEX_BUFFER_BINDINGS
    4,         // 7  TRANSFORM_FEEDBACK_BUFFER_BINDINGS
    16,        // 8  SHADER_STORAGE_BUFFER_BINDINGS_PER_STAGE
    32,        // 9  TEXTURE_BINDINGS_PER_STAGE
    16,        // 10 COUNTER_ALIGNMENT
    4,         // 11 TRANSFORM_FEEDBACK_BUFFER_ALIGNMENT
    4,         // 12 TRANSFORM_FEEDBACK_CONTROL_ALIGNMENT
    4,         // 13 INDIRECT_DRAW_ALIGNMENT
    16,        // 14 VERTEX_ATTRIBUTES
    32,        // 15 TEXTURE_DESCRIPTOR_SIZE
    32,        // 16 SAMPLER_DESCRIPTOR_SIZE
    256,       // 17 RESERVED_TEXTURE_DESCRIPTORS
    256,       // 18 RESERVED_SAMPLER_DESCRIPTORS
    4,         // 19 COMMAND_BUFFER_COMMAND_ALIGNMENT
    8,         // 20 COMMAND_BUFFER_CONTROL_ALIGNMENT
    512,       // 21 COMMAND_BUFFER_MIN_COMMAND_SIZE
    256,       // 22 COMMAND_BUFFER_MIN_CONTROL_SIZE
    2,         // 23 SHADER_SCRATCH_MEMORY_SCALE_FACTOR_MINIMUM
    256,       // 24 SHADER_SCRATCH_MEMORY_SCALE_FACTOR_RECOMMENDED
    4096,      // 25 SHADER_SCRATCH_MEMORY_ALIGNMENT
    131072,    // 26 SHADER_SCRATCH_MEMORY_GRANULARITY
    16,        // 27 MAX_TEXTURE_ANISOTROPY
    1536,      // 28 MAX_COMPUTE_WORK_GROUP_SIZE_X
    1024,      // 29 MAX_COMPUTE_WORK_GROUP_SIZE_Y
    64,        // 30 MAX_COMPUTE_WORK_GROUP_SIZE_Z
    1536,      // 31 MAX_COMPUTE_WORK_GROUP_SIZE_THREADS
    65535,     // 32 MAX_COMPUTE_DISPATCH_WORK_GROUPS_X
    65535,     // 33 MAX_COMPUTE_DISPATCH_WORK_GROUPS_Y
    65535,     // 34 MAX_COMPUTE_DISPATCH_WORK_GROUPS_Z
    8,         // 35 IMAGE_BINDINGS_PER_STAGE
    1048576,   // 36 MAX_TEXTURE_POOL_SIZE
    4096,      // 37 MAX_SAMPLER_POOL_SIZE
    16,        // 38 MAX_VIEWPORTS
    4096,      // 39 MEMPOOL_TEXTURE_OBJECT_PAGE_ALIGNMENT
    1,         // 40 SUPPORTS_MIN_MAX_FILTERING
    1,         // 41 SUPPORTS_STENCIL8_FORMAT
    1,         // 42 SUPPORTS_ASTC_FORMATS
    262144,    // 43 L2_SIZE
    15,        // 44 MAX_TEXTURE_LEVELS
    2048,      // 45 MAX_TEXTURE_LAYERS
    1,         // 46 GLSLC_MAX_SUPPORTED_GPU_CODE_MAJOR_VERSION
    1,         // 47 GLSLC_MIN_SUPPORTED_GPU_CODE_MAJOR_VERSION
    16,        // 48 GLSLC_MAX_SUPPORTED_GPU_CODE_MINOR_VERSION
    5,         // 49 GLSLC_MIN_SUPPORTED_GPU_CODE_MINOR_VERSION
    1,         // 50 SUPPORTS_CONSERVATIVE_RASTER
    8,         // 51 SUBPIXEL_BITS
    8,         // 52 MAX_SUBPIXEL_BIAS_BITS
    4,         // 53 INDIRECT_DISPATCH_ALIGNMENT
    32,        // 54 ZCULL_SAVE_RESTORE_ALIGNMENT
    128,       // 55 SHADER_SCRATCH_MEMORY_COMPUTE_SCALE_FACTOR_MINIMUM
    32,        // 56 LINEAR_TEXTURE_STRIDE_ALIGNMENT
    128,       // 57 LINEAR_RENDER_TARGET_STRIDE_ALIGNMENT
    65536,     // 58 MEMORY_POOL_PAGE_SIZE
    1,         // 59 SUPPORTS_ZERO_FROM_UNMAPPED_VIRTUAL_POOL_PAGES
    4,         // 60 UNIFORM_BUFFER_UPDATE_ALIGNMENT
    16384,     // 61 MAX_TEXTURE_SIZE
    134217728, // 62 MAX_BUFFER_TEXTURE_SIZE
    2048,      // 63 MAX_3D_TEXTURE_SIZE
    16384,     // 64 MAX_CUBE_MAP_TEXTURE_SIZE
    16384,     // 65 MAX_RECTANGLE_TEXTURE_SIZE
    1,         // 66 SUPPORTS_PASSTHROUGH_GEOMETRY_SHADERS
    1,         // 67 SUPPORTS_VIEWPORT_SWIZZLE
    1,         // 68 SUPPORTS_SPARSE_TILED_PACKAGED_TEXTURES
    1,         // 69 SUPPORTS_ADVANCED_BLEND_MODES
    5,         // 70 MAX_PRESENT_INTERVAL
    1,         // 71 SUPPORTS_DRAW_TEXTURE
    1,         // 72 SUPPORTS_TARGET_INDEPENDENT_RASTERIZATION
    1,         // 73 SUPPORTS_FRAGMENT_COVERAGE_TO_COLOR
    1,         // 74 SUPPORTS_POST_DEPTH_COVERAGE
    1,         // 75 SUPPORTS_IMAGES_USING_TEXTURE_HANDLES
    1,         // 76 SUPPORTS_SAMPLE_LOCATIONS
    16,        // 77 MAX_SAMPLE_LOCATION_TABLE_ENTRIES
    1024,      // 78 SHADER_CODE_MEMORY_POOL_PADDING_SIZE
    32,        // 79 MAX_PATCH_SIZE
    4096,      // 80 QUEUE_COMMAND_MEMORY_GRANULARITY
    65536,     // 81 QUEUE_COMMAND_MEMORY_MIN_SIZE
    65536,     // 82 QUEUE_COMMAND_MEMORY_DEFAULT_SIZE
    256,       // 83 QUEUE_COMPUTE_MEMORY_GRANULARITY
    16384,     // 84 QUEUE_COMPUTE_MEMORY_MIN_SIZE
    262144,    // 85 QUEUE_COMPUTE_MEMORY_DEFAULT_SIZE
    4096,      // 86 QUEUE_COMMAND_MEMORY_MIN_FLUSH_THRESHOLD
    1,         // 87 SUPPORTS_FRAGMENT_SHADER_INTERLOCK
    4,         // 88 MAX_TEXTURES_PER_WINDOW
    2,         // 89 MIN_TEXTURES_PER_WINDOW
    0,         // 90 SUPPORTS_DEBUG_LAYER
    4096,      // 91 QUEUE_CONTROL_MEMORY_MIN_SIZE
    16384,     // 92 QUEUE_CONTROL_MEMORY_DEFAULT_SIZE
    4096,      // 93 QUEUE_CONTROL_MEMORY_GRANULARITY
    128,       // 94 SEPARATE_TEXTURE_BINDINGS_PER_STAGE
    32,        // 95 SEPARATE_SAMPLER_BINDINGS_PER_STAGE
    65535,     // 96 DEBUG_GROUPS_MAX_DOMAIN_ID
    1,         // 97 EVENTS_SUPPORT_REDUCTION_OPERATIONS
    32,        // 98 SHADER_SUBGROUP_SIZE
    256,       // 99 CHECKPOINT_MAXIMUM_DYNAMIC_MARKER_DATA_SIZE
    16,        // 100 CHECKPOINT_MAXIMUM_CALL_STACK_CAPTURE_DEPTH
    65535,     // 101 CHECKPOINT_MAXIMUM_SAMPLING_INTERVAL_LENGTH
    65535,     // 102 CHECKPOINT_MAXIMUM_STATIC_MARKER_DATA_SIZE
    256,       // 103 SHADER_CODE_ALIGNMENT
    16383,     // 104 VERTEX_ATTRIBUTE_STATE_MAXIMUM_RELATIVE_OFFSET
};

// Reports are {u64 value, u64 timestamp}. A render condition compares the values of two in a row.
inline constexpr u64 kNvnReportSize = 16;
inline constexpr u32 kNvnCounterTimestamp = 0;
inline constexpr u32 kNvnCounterSamplesPassed = 1;
inline constexpr u32 kNvnCounterTimestampTop = 16;
inline constexpr i32 kNvnRenderIfEqual = 0;
inline constexpr i32 kNvnRenderIfNotEqual = 1;

// NVN shader stages
inline constexpr i32 kNvnStageVertex   = 0;
inline constexpr i32 kNvnStageFragment = 1;
inline constexpr i32 kNvnStageGeometry = 2;
inline constexpr i32 kNvnStageTessCtrl = 3;
inline constexpr i32 kNvnStageTessEval = 4;
inline constexpr i32 kNvnStageCompute  = 5;
inline constexpr i32 kNvnStageCount    = 6;

inline GpuShaderStage NvnStageToGpuStage(i32 nvn_stage) {
    switch (nvn_stage) {
        case kNvnStageVertex:   return GpuShaderStage::Vertex;
        case kNvnStageFragment: return GpuShaderStage::Fragment;
        case kNvnStageCompute:  return GpuShaderStage::Compute;
        case kNvnStageGeometry: return GpuShaderStage::Geometry;
        case kNvnStageTessCtrl: return GpuShaderStage::TessControl;
        case kNvnStageTessEval: return GpuShaderStage::TessEval;
        default:                return GpuShaderStage::Vertex;
    }
}

// NVN draw primitives -> GpuTopology
inline GpuTopology NvnPrimitiveToGpuTopology(i32 mode) {
    switch (mode) {
        case 0: return GpuTopology::PointList;
        case 1: return GpuTopology::LineList;
        case 2:
        case 3: return GpuTopology::LineStrip;
        case 4: return GpuTopology::TriangleList;
        case 5: return GpuTopology::TriangleStrip;
        case 6: return GpuTopology::TriangleFan;
        case 7: return GpuTopology::Quads;
        default: return GpuTopology::TriangleList;
    }
}

inline bool NeedsExpandedIndices(GpuTopology topo) {
    return topo == GpuTopology::Quads || topo == GpuTopology::TriangleFan;
}

// NVN texture targets
inline constexpr i32 kNvnTarget1D                 = 0;
inline constexpr i32 kNvnTarget2D                 = 1;
inline constexpr i32 kNvnTarget3D                 = 2;
inline constexpr i32 kNvnTarget1DArray            = 3;
inline constexpr i32 kNvnTarget2DArray            = 4;
inline constexpr i32 kNvnTarget2DMultisample      = 5;
inline constexpr i32 kNvnTarget2DMultisampleArray = 6;
inline constexpr i32 kNvnTargetRectangle          = 7;
inline constexpr i32 kNvnTargetCubemap            = 8;
inline constexpr i32 kNvnTargetCubemapArray       = 9;
inline constexpr i32 kNvnTargetBuffer             = 10;

// GpuCmdCreateTexture target: 0=1D, 1=2D, 2=3D, 3=Cube, 4=2DArray, 5=CubeArray
inline u32 NvnTargetToGpuTarget(i32 target) {
    switch (target) {
        case kNvnTarget1D:
        case kNvnTargetBuffer: return 0;
        case kNvnTarget2D:
        case kNvnTarget2DMultisample:
        case kNvnTargetRectangle: return 1;
        case kNvnTarget3D: return 2;
        case kNvnTargetCubemap: return 3;
        case kNvnTarget1DArray:
        case kNvnTarget2DArray:
        case kNvnTarget2DMultisampleArray: return 4;
        case kNvnTargetCubemapArray: return 5;
        default: return 1;
    }
}

// NVN memory pool flags
inline constexpr i32 kNvnPoolCpuNoAccess  = 0x001;
inline constexpr i32 kNvnPoolCpuUncached  = 0x002;
inline constexpr i32 kNvnPoolCpuCached    = 0x004;
inline constexpr i32 kNvnPoolGpuNoAccess  = 0x008;
inline constexpr i32 kNvnPoolGpuUncached  = 0x010;
inline constexpr i32 kNvnPoolGpuCached    = 0x020;
inline constexpr i32 kNvnPoolShaderCode   = 0x040;
inline constexpr i32 kNvnPoolCompressible = 0x080;
inline constexpr i32 kNvnPoolPhysical     = 0x100;
inline constexpr i32 kNvnPoolVirtual      = 0x200;

// NVN texture flags
inline constexpr i32 kNvnTexFlagDisplay           = 0x001;
inline constexpr i32 kNvnTexFlagVideoDecode       = 0x002;
inline constexpr i32 kNvnTexFlagImage             = 0x004;
inline constexpr i32 kNvnTexFlagCompressible      = 0x008;
inline constexpr i32 kNvnTexFlagLinear            = 0x010;
inline constexpr i32 kNvnTexFlagSparse            = 0x020;
inline constexpr i32 kNvnTexFlagLinearRenderTarget= 0x040;
inline constexpr i32 kNvnTexFlagMinimalLayout     = 0x200;

// NVN copy flags (nvnCommandBufferCopy* flags bitmask)
inline constexpr u32 kNvnCopyFlagLinearFilter     = 1u << 0;  // 0x01
inline constexpr u32 kNvnCopyFlagEngine2D         = 1u << 1;  // 0x02
inline constexpr u32 kNvnCopyFlagMirrorX          = 1u << 2;  // 0x04
inline constexpr u32 kNvnCopyFlagMirrorY          = 1u << 3;  // 0x08
inline constexpr u32 kNvnCopyFlagMirrorZ          = 1u << 4;  // 0x10

// NVN guest struct field offsets (exact match to Switch NVN / Switch NVN ABI)
namespace nvn_off {

// NVNdeviceBuilder (64B opaque)
inline constexpr u64 kDevBuilderFlags = 0x04;
// NVNdevice (0x3000B opaque)
inline constexpr u64 kDevWindowOrigin = 0x00;
inline constexpr u64 kDevDepthMode    = 0x04;
inline constexpr u64 kDevFlags        = 0x08;

// NVNmemoryPoolBuilder (64B opaque)
inline constexpr u64 kPoolBuilderFlags        = 0x04;
inline constexpr u64 kPoolBuilderDevice       = 0x08;
inline constexpr u64 kPoolBuilderStorage      = 0x10;
inline constexpr u64 kPoolBuilderSize         = 0x18;
inline constexpr u64 kPoolBuilderNativeHandle = 0x20;
// NVNmemoryPool (0x100B opaque)
inline constexpr u64 kPoolType         = 0x00;
inline constexpr u64 kPoolDevice       = 0x08;
inline constexpr u64 kPoolFlags        = 0x10;
inline constexpr u64 kPoolGpuAddr      = 0x18;
inline constexpr u64 kPoolStorage      = 0x30;
inline constexpr u64 kPoolSize         = 0x38;
inline constexpr u64 kPoolHostId       = 0x40;
inline constexpr u64 kPoolNativeHandle = 0x58;

// NVNbufferBuilder (64B opaque)
inline constexpr u64 kBufBuilderDevice = 0x00;
inline constexpr u64 kBufBuilderPool   = 0x08;
inline constexpr u64 kBufBuilderOffset = 0x10;
inline constexpr u64 kBufBuilderSize   = 0x18;
// NVNbuffer (48B opaque)
inline constexpr u64 kBufDevice  = 0x00;
inline constexpr u64 kBufPool    = 0x08;
inline constexpr u64 kBufOffset  = 0x10;
inline constexpr u64 kBufSize    = 0x18;
inline constexpr u64 kBufGpuAddr = 0x20;
inline constexpr u64 kBufDebugId = 0x28;

// NVNtextureBuilder (0x80B opaque)
inline constexpr u64 kTexBuilderDevice   = 0x08;
inline constexpr u64 kTexBuilderPool     = 0x10;
inline constexpr u64 kTexBuilderOffset   = 0x18;
inline constexpr u64 kTexBuilderFlags    = 0x20;
inline constexpr u64 kTexBuilderTarget   = 0x24;
inline constexpr u64 kTexBuilderWidth    = 0x28;
inline constexpr u64 kTexBuilderHeight   = 0x2C;
inline constexpr u64 kTexBuilderDepth    = 0x30;
inline constexpr u64 kTexBuilderLevels   = 0x34;
inline constexpr u64 kTexBuilderFormat   = 0x38;
inline constexpr u64 kTexBuilderSamples  = 0x3C;
inline constexpr u64 kTexBuilderSwizzle  = 0x40;
inline constexpr u64 kTexBuilderDsMode   = 0x50;
inline constexpr u64 kTexBuilderLayout   = 0x54;
inline constexpr u64 kTexBuilderStride   = 0x58;
inline constexpr u64 kTexBuilderGlName   = 0x5C;
inline constexpr u64 kTexBuilderPkgData  = 0x60;

// NVNtexture (0xC0B opaque)
inline constexpr u64 kTexDevice      = 0x00;
inline constexpr u64 kTexPool        = 0x08;
inline constexpr u64 kTexOffset      = 0x10;
inline constexpr u64 kTexAddress     = 0x18;
inline constexpr u64 kTexStorageSize = 0x20;
inline constexpr u64 kTexFlags       = 0x28;
inline constexpr u64 kTexTarget      = 0x2C;
inline constexpr u64 kTexWidth       = 0x30;
inline constexpr u64 kTexHeight      = 0x34;
inline constexpr u64 kTexDepth       = 0x38;
inline constexpr u64 kTexLevels      = 0x3C;
inline constexpr u64 kTexFormat      = 0x40;
inline constexpr u64 kTexSamples     = 0x44;
inline constexpr u64 kTexSwizzle     = 0x48;
inline constexpr u64 kTexDsMode      = 0x4C;
inline constexpr u64 kTexStride      = 0x50;
inline constexpr u64 kTexGobY        = 0x54;
inline constexpr u64 kTexGobZ        = 0x55;
inline constexpr u64 kTexTileX       = 0x56;
inline constexpr u64 kTexCompress    = 0x57;
inline constexpr u64 kTexLayerSize   = 0x58;
inline constexpr u64 kTexDebugId     = 0x60;
inline constexpr u64 kTexHostId      = 0x70;

// NVNtexturePool & NVNsamplerPool (0x20B opaque)
inline constexpr u64 kDescPoolMemPool = 0x00;
inline constexpr u64 kDescPoolOffset  = 0x08;
inline constexpr u64 kDescPoolSize    = 0x10;
inline constexpr u64 kDescPoolHostId  = 0x14;

// NVNsamplerBuilder (0x40B) & NVNsampler (0x60B)
inline constexpr u64 kSampDevice    = 0x00;
inline constexpr u64 kSampMinLod    = 0x08;
inline constexpr u64 kSampMaxLod    = 0x0C;
inline constexpr u64 kSampLodBias   = 0x10;
inline constexpr u64 kSampMaxAniso  = 0x14;
inline constexpr u64 kSampLodSnap   = 0x18;
inline constexpr u64 kSampBorder    = 0x1C;
inline constexpr u64 kSampPacked    = 0x2C;
inline constexpr u64 kSampDebugId   = 0x30;
inline constexpr u64 kSampHostId    = 0x38;

// NVNprogram (0xC0B opaque)
inline constexpr u64 kProgIndex  = 0x00;
inline constexpr u64 kProgTag    = 0x04;
inline constexpr u64 kProgDevice = 0x08;
inline constexpr u32 kProgTagVal = 0x5250564Eu;

// NVNcommandBuffer (0xA0B opaque)
inline constexpr u64 kCmdBufIndex  = 0x00;
inline constexpr u64 kCmdBufTag    = 0x04;
inline constexpr u64 kCmdBufDevice = 0x08;
inline constexpr u32 kCmdBufTagVal = 0x4E42434Eu;

// NVNqueueBuilder (0x40B opaque)
inline constexpr u64 kQBuilderDevice    = 0x08;
inline constexpr u64 kQBuilderMemory    = 0x10;
inline constexpr u64 kQBuilderFlags     = 0x18;
inline constexpr u64 kQBuilderCmdSet    = 0x1C;
inline constexpr u64 kQBuilderCompSet   = 0x1D;
inline constexpr u64 kQBuilderCtrlSet   = 0x1E;
inline constexpr u64 kQBuilderThreshSet = 0x1F;
inline constexpr u64 kQBuilderCmdSize   = 0x20;
inline constexpr u64 kQBuilderCompSize  = 0x24;
inline constexpr u64 kQBuilderCtrlSize  = 0x28;
inline constexpr u64 kQBuilderMemSize   = 0x2C;
inline constexpr u64 kQBuilderThresh    = 0x30;
inline constexpr u64 kQBuilderPriority  = 0x34;

// NVNqueue (0x2000B opaque)
inline constexpr u64 kQueueIndex  = 0x00;
inline constexpr u64 kQueueTag    = 0x04;
inline constexpr u64 kQueueDevice = 0x08;
inline constexpr u32 kQueueTagVal = 0x5155564Eu;

// NVNwindowBuilder (0x40B opaque)
inline constexpr u64 kWinBuilderDevice     = 0x08;
inline constexpr u64 kWinBuilderNumTex     = 0x10;
inline constexpr u64 kWinBuilderNumActive  = 0x14;
inline constexpr u64 kWinBuilderNativeWin  = 0x18;
inline constexpr u64 kWinBuilderInterval   = 0x20;
inline constexpr u64 kWinBuilderTextures   = 0x28;

// NVNwindow (0x180B opaque)
inline constexpr u64 kWinIndex  = 0x00;
inline constexpr u64 kWinTag    = 0x04;
inline constexpr u64 kWinDevice = 0x08;
inline constexpr u32 kWinTagVal = 0x4E49574Eu;

// NVNsync (0x40B opaque)
inline constexpr u64 kSyncDevice = 0x00;
inline constexpr u64 kSyncType   = 0x08;
inline constexpr u64 kSyncHostId = 0x0C;
inline constexpr u64 kSyncQueue  = 0x10;
inline constexpr u64 kSyncValLo  = 0x14;
inline constexpr u64 kSyncValue  = 0x18;

// NVNeventBuilder & NVNevent (0x20B opaque)
inline constexpr u64 kEvBuilderPool   = 0x08;
inline constexpr u64 kEvBuilderOffset = 0x10;
inline constexpr u64 kEvPool          = 0x00;
inline constexpr u64 kEvOffset        = 0x08;
inline constexpr u64 kEvCpuAddr       = 0x10;
inline constexpr u64 kEvGpuAddr       = 0x18;

// State objects
inline constexpr u64 kBlendTarget    = 0;
inline constexpr u64 kBlendSrcColor  = 1;
inline constexpr u64 kBlendDstColor  = 2;
inline constexpr u64 kBlendSrcAlpha  = 3;
inline constexpr u64 kBlendDstAlpha  = 4;
inline constexpr u64 kBlendEquations = 5;
inline constexpr u64 kBlendAdvanced  = 6;

inline constexpr u64 kColorBlendEnable = 0;
inline constexpr u64 kColorLogicOp     = 1;
inline constexpr u64 kColorAlphaTest   = 2;

inline constexpr u64 kDsEnables   = 0;
inline constexpr u64 kDsDepthFunc = 1;
inline constexpr u64 kDsFrontFunc = 2;
inline constexpr u64 kDsBackFunc  = 3;
inline constexpr u64 kDsOps       = 4;

inline constexpr u64 kPolyCullFace   = 0;
inline constexpr u64 kPolyFrontFace  = 1;
inline constexpr u64 kPolyMode       = 2;
inline constexpr u64 kPolyOffsetEn   = 3;
inline constexpr u32 kPolyOffsetFillBit = 4;

inline constexpr u64 kMsFlags        = 0;
inline constexpr u64 kMsCovMod       = 2;
inline constexpr u64 kMsCovColorOut  = 3;
inline constexpr u64 kMsSamples      = 4;
inline constexpr u64 kMsRasterSamp   = 5;
inline constexpr u64 kMsSampleLocs   = 8;

inline constexpr u32 kVertexAttribEnable = 1u << 6;

// NVN shader control section offsets (magic 0x98761234)
inline constexpr u32 kControlMagic        = 0x98761234u;
inline constexpr u64 kControlMajor        = 4;
inline constexpr u64 kControlMinor        = 8;
inline constexpr u64 kControlConstSize    = 1788;
inline constexpr u64 kControlConstOffset  = 1792;
inline constexpr u64 kControlProgOffset   = 1800;
inline constexpr u64 kControlRegCount     = 1804;
inline constexpr u64 kControlLocalMemWarp = 1808;
inline constexpr u64 kControlStage        = 1812;
inline constexpr u64 kControlColorOutCnt  = 1844;
inline constexpr u64 kControlVertexAOff   = 1864;
inline constexpr u64 kControlVertexASize  = 1868;
inline constexpr u64 kControlVertexBOff   = 1876;
inline constexpr u64 kControlVertexBSize  = 1880;
inline constexpr u64 kControlWorkgroup    = 1864;
inline constexpr u64 kControlSharedMem    = 1876;
inline constexpr u64 kControlLocalMemLow  = 1880;
inline constexpr u64 kControlLocalMemHigh = 1884;

}  // namespace nvn_off

}  // namespace wasmnx::gpu
