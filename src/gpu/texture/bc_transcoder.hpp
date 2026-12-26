#pragma once

#include "common/types.hpp"

namespace wasmnx::gpu {

// Block formats that can be converted for GPUs without BC support, such as most phones.
enum class BcSourceFormat : u32 {
    Bc1 = 1,
    Bc2 = 2,
    Bc3 = 3,
    Bc4 = 4,
    Bc7 = 7,
};

// Converts BC blocks to ASTC 4x4 blocks (16 bytes each). `swizzle` packs four 3-bit component
// selectors (0=zero, 1=one, 2..5=r,g,b,a), or is 0 for none. Returns the number of bytes written.
u32 TranscodeBcToAstc4x4(const u8* src, u32 src_row_bytes, u32 blocks_x, u32 blocks_y, BcSourceFormat format,
                         u32 swizzle, u8* out, u32 out_cap);

// Unpacks BC4 (one channel) or BC5 (two channels) to 8 bits per channel without losing precision.
// Rows are blocks_x * 4 texels wide. Returns the number of bytes written.
u32 UnpackBc4Or5(const u8* src, u32 src_row_bytes, u32 blocks_x, u32 blocks_y, u32 channels, bool is_signed,
                 u8* out, u32 out_cap);

}  // namespace wasmnx::gpu
