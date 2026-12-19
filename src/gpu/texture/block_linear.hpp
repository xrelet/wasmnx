#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <utility>
#include <vector>

#include "common/types.hpp"

namespace wasmnx::gpu {

// Tegra X1 Block Linear (Generic16Bx2) GOB constants
inline constexpr u32 kGobStride = 64;
inline constexpr u32 kGobHeight = 8;
inline constexpr u32 kGobSize   = kGobStride * kGobHeight;  // 512 bytes

struct BlockLinearSizeInfo {
    std::vector<u32> mip_offsets;
    std::vector<u64> all_offsets;
    std::vector<u32> slice_sizes;
    std::vector<u32> level_sizes;
    u32 depth = 1;
    u32 levels = 1;
    u32 layer_size = 0;
    u64 total_size = 0;
    bool is_3d = false;

    u32 GetMipOffset(u32 level) const {
        return level < mip_offsets.size() ? mip_offsets[level] : 0;
    }

    u32 GetLevelSize(u32 level) const {
        return level < level_sizes.size() ? level_sizes[level] : 0;
    }

    u64 GetSubresourceOffset(u32 layer, u32 level) const {
        if (is_3d) {
            // Walk depth slices per mip level
            u32 idx = 0;
            u32 d = depth;
            for (u32 l = 0; l < level; ++l) {
                idx += d;
                d = d > 1 ? (d >> 1) : 1;
            }
            idx += layer;
            return idx < all_offsets.size() ? all_offsets[idx] : 0;
        }
        const u32 idx = layer * levels + level;
        return idx < all_offsets.size() ? all_offsets[idx] : 0;
    }
};

// Utility math
inline constexpr u32 DivRoundUp(u32 value, u32 divisor) {
    return (value + divisor - 1u) / divisor;
}

inline constexpr u64 AlignUpU64(u64 value, u64 alignment) {
    return alignment <= 1 ? value : ((value + alignment - 1ULL) / alignment) * alignment;
}

inline constexpr u32 AlignUpU32(u32 value, u32 alignment) {
    return alignment <= 1 ? value : ((value + alignment - 1u) / alignment) * alignment;
}

// Optimal GOB log2 heights/depths used by NVN when layout is not explicitly packaged/sparse
u32 GetOptimalGobYLog2(u32 height_in_blocks);
u32 GetOptimalGobZLog2(u32 depth);

// Computes shrunk GOB block counts for a given mip level
std::pair<u32, u32> GetMipGobBlockSizes(
    u32 level_height,
    u32 level_depth,
    u32 block_height,
    u32 gob_blocks_in_y,
    u32 gob_blocks_in_z,
    u32 level = 0xFFFFFFFFu);

// Tegra X1 Block Linear size & mip/layer offset calculator
BlockLinearSizeInfo CalculateBlockLinearSize(
    u32 width,
    u32 height,
    u32 depth,
    u32 levels,
    u32 layers,
    u32 block_width,
    u32 block_height,
    u32 bytes_per_block,
    u32 gob_blocks_in_y,
    u32 gob_blocks_in_z = 1,
    u32 gob_blocks_in_tile_x = 1,
    u32 gpu_layer_size = 0);

// Address calculator for a single Tegra X1 Generic16Bx2 Block Linear mip level
class BlockLinearLayout {
public:
    BlockLinearLayout(
        u32 width_in_blocks,
        u32 height_in_blocks,
        u32 gob_blocks_in_y,
        u32 gob_blocks_in_z,
        u32 bytes_per_block);

    u32 GetOffset(u32 x_block, u32 y_block, u32 z = 0) const;
    u32 GetOffsetWithLineOffset(u32 x_byte, u32 y_block, u32 z = 0) const;

    void SetY(u32 y_block);
    void SetZ(u32 z);
    u32 GetOffsetForCurrentYZ(u32 x_byte) const;

    u32 RobSize() const { return rob_size_; }
    u32 SliceSize() const { return slice_size_; }
    u32 BytesPerBlock() const { return bpb_; }

private:
    u32 bpb_;
    u32 bh_mask_;
    u32 bd_mask_;
    u32 bh_shift_;
    u32 bd_shift_;
    u32 x_shift_;
    u32 rob_size_;
    u32 slice_size_;

    u32 y_part_ = 0;
    u32 z_part_ = 0;
    u32 yz_part_ = 0;
};

struct BlockLinearSurfaceDesc {
    u32 width = 1;           // Width in texels (level 0)
    u32 height = 1;          // Height in texels (level 0)
    u32 depth = 1;           // Depth in slices (level 0, 1 for 2D/Array)
    u32 levels = 1;          // Mip levels
    u32 layers = 1;          // Array layers (6 for cubemap)
    u32 block_width = 1;     // Format block width (1 for uncompressed, 4 for BCn, 4..12 for ASTC)
    u32 block_height = 1;    // Format block height
    u32 bytes_per_block = 4; // Bytes per texel or compressed block
    u32 gob_blocks_in_y = 1; // 1 << gob_y_log2
    u32 gob_blocks_in_z = 1; // 1 << gob_z_log2
    u32 gob_blocks_in_tile_x = 1;
};

// Deswizzles a single mip level & array layer from Tegra Block Linear to tightly-packed (or custom-strided) pitch linear.
// For 3D textures, deswizzles all `max(1, depth >> level)` slices sequentially.
void DeswizzleBlockLinearLevel(
    std::span<const u8> src_block_linear,
    std::span<u8> dst_linear,
    const BlockLinearSurfaceDesc& desc,
    u32 level = 0,
    u32 layer = 0,
    u32 dst_row_stride = 0,
    u32 dst_slice_stride = 0);

// Swizzles a single mip level & array layer from pitch linear into Tegra Block Linear.
void SwizzleBlockLinearLevel(
    std::span<const u8> src_linear,
    std::span<u8> dst_block_linear,
    const BlockLinearSurfaceDesc& desc,
    u32 level = 0,
    u32 layer = 0,
    u32 src_row_stride = 0,
    u32 src_slice_stride = 0);

// Sub-region swizzle/deswizzle (used by nvnTextureWriteTexels / nvnTextureReadTexels).
// Coordinates (x, y, z, w, h, d) are in texels (for compressed formats, must be block-aligned).
// If `write_to_bl` is true, copies from linear_buf -> bl_buf; otherwise bl_buf -> linear_buf.
void CopySubregionBlockLinear(
    std::span<u8> bl_buf,
    std::span<u8> linear_buf,
    const BlockLinearSurfaceDesc& desc,
    u32 level,
    u32 x, u32 y, u32 z,
    u32 width, u32 height, u32 depth,
    u32 linear_row_stride,
    u32 linear_image_stride,
    bool write_to_bl);

}  // namespace wasmnx::gpu
