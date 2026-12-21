#pragma once

#include "common/types.hpp"

namespace wasmnx::gpu {

// Target BCn recompression format for ASTC textures on GPUs without native ASTC support.
enum class BcnRecompressFormat : u32 {
    None       = 0,
    Bc3        = 1,  // Fast BC3 (DXT5) via rgbcx, 16 bytes / 4x4 block (4x VRAM savings vs RGBA8)
    Bc7Fast    = 2,  // Real-time BC7 (modes 5+6) via bc7enc, 16 bytes / 4x4 block (4x VRAM savings)
    Bc7Quality = 3,  // Higher-quality BC7 (multi-mode + partitions) via bc7enc
};

// Byte size required to hold BC3 or BC7 blocks for a 2D image of size width x height.
constexpr u32 BcnCompressedByteSize(u32 width, u32 height) noexcept {
    if (width == 0 || height == 0) return 0;
    const u32 blocks_x = (width + 3u) >> 2;
    const u32 blocks_y = (height + 3u) >> 2;
    return blocks_x * blocks_y * 16u;
}

// Initializes lookup tables for bc7enc and rgbcx once (thread-safe).
void InitBcnEncoder();

// Encodes tightly-packed RGBA8 pixels (width * height * 4 bytes) into BC3 or BC7 4x4 blocks.
// Partial edge blocks (for non-multiple-of-4 sub-mip levels) are edge-clamped cleanly.
// Returns the number of compressed bytes written, or 0 on invalid arguments.
u32 EncodeRgba8ToBcn(const u8* rgba,
                     u32 width,
                     u32 height,
                     BcnRecompressFormat fmt,
                     u8* out_blocks,
                     u32 out_capacity_bytes);

}  // namespace wasmnx::gpu
