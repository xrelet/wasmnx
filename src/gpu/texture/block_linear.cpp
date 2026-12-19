#include "gpu/texture/block_linear.hpp"

#include <algorithm>
#include <bit>
#include <cstring>

#ifdef __wasm_simd128__
#include <wasm_simd128.h>
#endif

namespace wasmnx::gpu {

namespace {

inline void Copy16(u8* __restrict dst, const u8* __restrict src) {
#ifdef __wasm_simd128__
    wasm_v128_store(dst, wasm_v128_load(src));
#else
    std::memcpy(dst, src, 16);
#endif
}

// Fully unrolled Tegra X1 Generic16Bx2 512-byte GOB transfer (64B wide x 8 rows tall = 32 x 16B v128 chunks).
// Zero per-pixel bit-twiddling, zero branches, pure sequential v128 loads/stores.
template <bool WriteToBl>
inline void TransferGobFast(u8* __restrict gob, u8* __restrict lin, size_t row_stride) {
    auto xfer_pair = [&](size_t gob_off0, size_t gob_off1, u8* row0, u8* row1) {
        if constexpr (WriteToBl) {
            Copy16(gob + gob_off0, row0);
            Copy16(gob + gob_off1, row1);
        } else {
            Copy16(row0, gob + gob_off0);
            Copy16(row1, gob + gob_off1);
        }
    };

    u8* r0 = lin;
    u8* r1 = lin + row_stride;
    u8* r2 = r1 + row_stride;
    u8* r3 = r2 + row_stride;
    u8* r4 = r3 + row_stride;
    u8* r5 = r4 + row_stride;
    u8* r6 = r5 + row_stride;
    u8* r7 = r6 + row_stride;

    // Left half of GOB (bytes [0..255]: x in [0..31])
    // Sector x=0 (0..15) & x=1 (16..31) for rows 0..7
    xfer_pair(0,   16,  r0 + 0,  r1 + 0);
    xfer_pair(32,  48,  r0 + 16, r1 + 16);
    xfer_pair(64,  80,  r2 + 0,  r3 + 0);
    xfer_pair(96,  112, r2 + 16, r3 + 16);
    xfer_pair(128, 144, r4 + 0,  r5 + 0);
    xfer_pair(160, 176, r4 + 16, r5 + 16);
    xfer_pair(192, 208, r6 + 0,  r7 + 0);
    xfer_pair(224, 240, r6 + 16, r7 + 16);

    // Right half of GOB (bytes [256..511]: x in [32..63])
    // Sector x=2 (32..47) & x=3 (48..63) for rows 0..7
    xfer_pair(256, 272, r0 + 32, r1 + 32);
    xfer_pair(288, 304, r0 + 48, r1 + 48);
    xfer_pair(320, 336, r2 + 32, r3 + 32);
    xfer_pair(352, 368, r2 + 48, r3 + 48);
    xfer_pair(384, 400, r4 + 32, r5 + 32);
    xfer_pair(416, 432, r4 + 48, r5 + 48);
    xfer_pair(448, 464, r6 + 32, r7 + 32);
    xfer_pair(480, 496, r6 + 48, r7 + 48);
}

// Clipped single-GOB transfer for partial right/bottom edge GOBs (width_bytes in 1..64, rows in 1..8).
template <bool WriteToBl>
inline void TransferGobClipped(
    u8* __restrict gob,
    size_t gob_avail,
    u8* __restrict lin,
    size_t lin_avail,
    size_t row_stride,
    u32 width_bytes,
    u32 rows) {
    static constexpr u32 kSecXOff[4] = {0, 32, 256, 288};
    static constexpr u32 kRowYOff[8] = {0, 16, 64, 80, 128, 144, 192, 208};

    const u32 full_sec = width_bytes >> 4;
    const u32 tail_bytes = width_bytes & 15u;

    for (u32 r = 0; r < rows; ++r) {
        const size_t lin_row_off = static_cast<size_t>(r) * row_stride;
        if (lin_row_off >= lin_avail) break;
        const size_t row_rem = lin_avail - lin_row_off;
        u8* row_ptr = lin + lin_row_off;
        const u32 y_off = kRowYOff[r];

        for (u32 s = 0; s < full_sec; ++s) {
            const u32 goff = y_off + kSecXOff[s];
            const u32 xoff = s << 4;
            if (static_cast<size_t>(goff) + 16u <= gob_avail && static_cast<size_t>(xoff) + 16u <= row_rem) {
                if constexpr (WriteToBl) {
                    Copy16(gob + goff, row_ptr + xoff);
                } else {
                    Copy16(row_ptr + xoff, gob + goff);
                }
            }
        }
        if (tail_bytes > 0) {
            const u32 goff = y_off + kSecXOff[full_sec];
            const u32 xoff = full_sec << 4;
            if (static_cast<size_t>(goff) + tail_bytes <= gob_avail &&
                static_cast<size_t>(xoff) + tail_bytes <= row_rem) {
                if constexpr (WriteToBl) {
                    std::memcpy(gob + goff, row_ptr + xoff, tail_bytes);
                } else {
                    std::memcpy(row_ptr + xoff, gob + goff, tail_bytes);
                }
            }
        }
    }
}

u32 Calculate3DOffsetCount(u32 levels, u32 depth) {
    u32 count = depth;
    while (levels > 1) {
        --levels;
        depth = std::max(1u, depth >> 1);
        count += depth;
    }
    return count;
}

u32 AlignLayerSize(
    u32 size,
    u32 height,
    u32 depth,
    u32 block_height,
    u32 gob_blocks_in_y,
    u32 gob_blocks_in_z,
    u32 gob_blocks_in_tile_x) {
    if (gob_blocks_in_tile_x < 2) {
        const u32 h_blocks = DivRoundUp(height, block_height);
        while (h_blocks <= (gob_blocks_in_y >> 1) * kGobHeight && gob_blocks_in_y != 1) {
            gob_blocks_in_y >>= 1;
        }
        while (depth <= (gob_blocks_in_z >> 1) && gob_blocks_in_z != 1) {
            gob_blocks_in_z >>= 1;
        }
        const u32 block_of_gobs_size = gob_blocks_in_y * gob_blocks_in_z * kGobSize;
        const u32 count = size / block_of_gobs_size;
        if (size != count * block_of_gobs_size) {
            size = (count + 1u) * block_of_gobs_size;
        }
    } else {
        const u32 alignment = (gob_blocks_in_tile_x * kGobSize) * gob_blocks_in_y * gob_blocks_in_z;
        size = AlignUpU32(size, alignment);
    }
    return size;
}

}  // namespace

u32 GetOptimalGobYLog2(u32 height_in_blocks) {
    const u32 t = height_in_blocks + height_in_blocks / 2u;
    if (t >= 128) return 4;
    if (t >= 64) return 3;
    if (t >= 32) return 2;
    if (t >= 16) return 1;
    return 0;
}

u32 GetOptimalGobZLog2(u32 depth) {
    const u32 t = depth + depth / 2u;
    if (t > 15) return 4;
    if (t > 7) return 3;
    if (t > 3) return 2;
    if (t > 1) return 1;
    return 0;
}

std::pair<u32, u32> GetMipGobBlockSizes(
    u32 level_height,
    u32 level_depth,
    u32 block_height,
    u32 gob_blocks_in_y,
    u32 gob_blocks_in_z,
    u32 level) {
    const u32 h_blocks = DivRoundUp(level_height, std::max(1u, block_height));

    while (h_blocks <= (gob_blocks_in_y >> 1) * kGobHeight && gob_blocks_in_y != 1) {
        gob_blocks_in_y >>= 1;
    }

    u32 rem = level;
    while (rem > 0 && level_depth <= (gob_blocks_in_z >> 1) && gob_blocks_in_z != 1) {
        gob_blocks_in_z >>= 1;
        --rem;
    }

    return {gob_blocks_in_y, gob_blocks_in_z};
}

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
    u32 gob_blocks_in_z,
    u32 gob_blocks_in_tile_x,
    u32 gpu_layer_size) {
    width = std::max(1u, width);
    height = std::max(1u, height);
    depth = std::max(1u, depth);
    levels = std::max(1u, levels);
    layers = std::max(1u, layers);
    block_width = std::max(1u, block_width);
    block_height = std::max(1u, block_height);
    bytes_per_block = std::max(1u, bytes_per_block);
    gob_blocks_in_y = std::max(1u, gob_blocks_in_y);
    gob_blocks_in_z = std::max(1u, gob_blocks_in_z);
    gob_blocks_in_tile_x = std::max(1u, gob_blocks_in_tile_x);

    const bool is_3d = depth > 1 || (gob_blocks_in_z > 1 && layers == 1);

    BlockLinearSizeInfo info;
    info.depth = depth;
    info.levels = levels;
    info.is_3d = is_3d;
    info.mip_offsets.resize(levels);
    info.slice_sizes.resize(levels);
    info.level_sizes.resize(levels);
    info.all_offsets.resize(is_3d ? Calculate3DOffsetCount(levels, depth) : levels * layers * depth);

    u32 layer_size = 0;
    u32 layer_size_aligned = 0;

    u32 mip_gob_y = gob_blocks_in_y;
    u32 mip_gob_z = gob_blocks_in_z;
    const u32 gob_height = gob_blocks_in_y * kGobHeight;
    u32 depth_level_offset = 0;

    for (u32 level = 0; level < levels; ++level) {
        u32 w = std::max(1u, width >> level);
        u32 h = std::max(1u, height >> level);
        const u32 d = std::max(1u, depth >> level);

        w = DivRoundUp(w, block_width);
        h = DivRoundUp(h, block_height);

        while (h <= (mip_gob_y >> 1) * kGobHeight && mip_gob_y != 1) {
            mip_gob_y >>= 1;
        }
        while (d <= (mip_gob_z >> 1) && mip_gob_z != 1) {
            mip_gob_z >>= 1;
        }

        u32 width_in_gobs = DivRoundUp(w * bytes_per_block, kGobStride);
        u32 alignment = gob_blocks_in_tile_x;
        if (d < gob_blocks_in_z || w * bytes_per_block <= kGobStride * gob_blocks_in_tile_x || h <= gob_height) {
            alignment = 1;
        }
        width_in_gobs = AlignUpU32(width_in_gobs, alignment);

        const u32 total_blocks_z = DivRoundUp(d, mip_gob_z);
        const u32 total_blocks_y = DivRoundUp(DivRoundUp(h, kGobHeight), mip_gob_y);
        const u32 rob_size = width_in_gobs * mip_gob_y * mip_gob_z * kGobSize;

        info.mip_offsets[level] = layer_size;
        info.slice_sizes[level] = total_blocks_y * rob_size;
        info.level_sizes[level] = total_blocks_z * info.slice_sizes[level];

        layer_size_aligned += info.level_sizes[level];

        if (is_3d) {
            const u32 gob_size_y = mip_gob_y * kGobSize;
            const u32 slice_size = total_blocks_y * width_in_gobs * gob_size_y;
            const u32 base_offset = layer_size;
            const u32 mask = mip_gob_z - 1u;

            for (u32 z = 0; z < d; ++z) {
                const u32 z_low = z & mask;
                const u32 z_high = z & ~mask;
                info.all_offsets[z + depth_level_offset] =
                    static_cast<u64>(base_offset) + static_cast<u64>(z_low) * gob_size_y +
                    static_cast<u64>(z_high) * slice_size;
            }

            const u32 rem_z = d % mip_gob_z;
            if (rem_z != 0 && level == levels - 1) {
                info.level_sizes[level] -= gob_size_y * (mip_gob_z - rem_z);
                if (info.slice_sizes[level] > info.level_sizes[level]) {
                    info.slice_sizes[level] = info.level_sizes[level];
                }
            }
        }

        layer_size += info.level_sizes[level];
        depth_level_offset += d;
    }

    if (layers > 1) {
        layer_size_aligned = AlignLayerSize(
            layer_size_aligned, height, depth, block_height,
            gob_blocks_in_y, gob_blocks_in_z, gob_blocks_in_tile_x);

        if (layer_size_aligned < gpu_layer_size) {
            info.total_size = static_cast<u64>(layers - 1) * gpu_layer_size + layer_size_aligned;
            layer_size_aligned = gpu_layer_size;
        } else {
            info.total_size = static_cast<u64>(layer_size_aligned) * layers;
        }
    } else {
        info.total_size = layer_size;
    }

    info.layer_size = layer_size_aligned;

    if (!is_3d) {
        for (u32 layer = 0; layer < layers; ++layer) {
            const u32 base_idx = layer * levels;
            const u64 base_off = static_cast<u64>(layer) * layer_size_aligned;
            for (u32 level = 0; level < levels; ++level) {
                info.all_offsets[base_idx + level] = base_off + info.mip_offsets[level];
            }
        }
    }

    return info;
}

BlockLinearLayout::BlockLinearLayout(
    u32 width_in_blocks,
    u32 height_in_blocks,
    u32 gob_blocks_in_y,
    u32 gob_blocks_in_z,
    u32 bytes_per_block)
    : bpb_(std::max(1u, bytes_per_block)) {
    gob_blocks_in_y = std::max(1u, gob_blocks_in_y);
    gob_blocks_in_z = std::max(1u, gob_blocks_in_z);

    bh_mask_ = gob_blocks_in_y - 1u;
    bd_mask_ = gob_blocks_in_z - 1u;
    bh_shift_ = static_cast<u32>(std::countr_zero(gob_blocks_in_y));
    bd_shift_ = static_cast<u32>(std::countr_zero(gob_blocks_in_z));
    x_shift_ = static_cast<u32>(std::countr_zero(kGobSize * gob_blocks_in_y * gob_blocks_in_z));

    const u32 width_in_gobs = DivRoundUp(width_in_blocks * bpb_, kGobStride);
    rob_size_ = kGobSize * gob_blocks_in_y * gob_blocks_in_z * width_in_gobs;
    slice_size_ = DivRoundUp(height_in_blocks, gob_blocks_in_y * kGobHeight) * rob_size_;
}

u32 BlockLinearLayout::GetOffset(u32 x_block, u32 y_block, u32 z) const {
    return GetOffsetWithLineOffset(x_block * bpb_, y_block, z);
}

u32 BlockLinearLayout::GetOffsetWithLineOffset(u32 x_byte, u32 y_block, u32 z) const {
    const u32 yh = y_block / kGobHeight;
    u32 offset = (z >> bd_shift_) * slice_size_ + (yh >> bh_shift_) * rob_size_;
    offset += (x_byte / kGobStride) << x_shift_;
    offset += (yh & bh_mask_) * kGobSize;
    offset += ((z & bd_mask_) * kGobSize) << bh_shift_;

    // Generic16Bx2 intra-GOB swizzle
    offset += ((x_byte & 0x3Fu) >> 5) << 8;
    offset += ((y_block & 0x07u) >> 1) << 6;
    offset += ((x_byte & 0x1Fu) >> 4) << 5;
    offset += ((y_block & 0x01u) >> 0) << 4;
    offset += (x_byte & 0x0Fu);
    return offset;
}

void BlockLinearLayout::SetY(u32 y_block) {
    const u32 yh = y_block / kGobHeight;
    u32 offset = (yh >> bh_shift_) * rob_size_;
    offset += (yh & bh_mask_) * kGobSize;
    offset += ((y_block & 0x07u) >> 1) << 6;
    offset += ((y_block & 0x01u) >> 0) << 4;
    y_part_ = offset;
    yz_part_ = y_part_ + z_part_;
}

void BlockLinearLayout::SetZ(u32 z) {
    u32 offset = (z >> bd_shift_) * slice_size_;
    offset += ((z & bd_mask_) * kGobSize) << bh_shift_;
    z_part_ = offset;
    yz_part_ = y_part_ + z_part_;
}

u32 BlockLinearLayout::GetOffsetForCurrentYZ(u32 x_byte) const {
    u32 offset = (x_byte / kGobStride) << x_shift_;
    offset += ((x_byte & 0x3Fu) >> 5) << 8;
    offset += ((x_byte & 0x1Fu) >> 4) << 5;
    offset += (x_byte & 0x0Fu);
    return offset + yz_part_;
}

namespace {

void TransferRowClipped(
    u8* bl_base,
    size_t bl_size,
    u8* linear_row,
    size_t linear_size,
    const BlockLinearLayout& layout,
    u32 start_x_byte,
    u32 byte_width,
    bool write_to_bl) {
    u32 x = 0;
    while (x < byte_width) {
        const u32 cur_x = start_x_byte + x;
        const u32 rem_in_16 = 16u - (cur_x & 15u);
        const u32 chunk = std::min(byte_width - x, rem_in_16);
        const u32 bl_off = layout.GetOffsetForCurrentYZ(cur_x);
        if (static_cast<size_t>(bl_off) + chunk <= bl_size &&
            static_cast<size_t>(x) + chunk <= linear_size) {
            if (chunk == 16u) {
                if (write_to_bl) {
                    Copy16(bl_base + bl_off, linear_row + x);
                } else {
                    Copy16(linear_row + x, bl_base + bl_off);
                }
            } else if (write_to_bl) {
                std::memcpy(bl_base + bl_off, linear_row + x, chunk);
            } else {
                std::memcpy(linear_row + x, bl_base + bl_off, chunk);
            }
        }
        x += chunk;
    }
}

void ComputeLevelParams(
    const BlockLinearSurfaceDesc& desc,
    u32 level,
    u32& out_w_blocks,
    u32& out_h_blocks,
    u32& out_depth,
    u32& out_gob_y,
    u32& out_gob_z) {
    const u32 lw = std::max(1u, desc.width >> level);
    const u32 lh = std::max(1u, desc.height >> level);
    const u32 ld = desc.depth > 1 ? std::max(1u, desc.depth >> level) : 1u;

    const auto [gy, gz] = GetMipGobBlockSizes(
        lh, ld, desc.block_height, desc.gob_blocks_in_y, desc.gob_blocks_in_z, level);

    u32 w_blocks = DivRoundUp(lw, std::max(1u, desc.block_width));
    const u32 h_blocks = DivRoundUp(lh, std::max(1u, desc.block_height));

    if (desc.gob_blocks_in_tile_x > 1) {
        const u32 tile_w = (kGobStride / std::max(1u, desc.bytes_per_block)) * desc.gob_blocks_in_tile_x;
        const u32 gob_h = desc.gob_blocks_in_y * kGobHeight;
        if (w_blocks > tile_w && h_blocks > gob_h && ld >= desc.gob_blocks_in_z) {
            w_blocks = AlignUpU32(w_blocks, tile_w);
        }
    }

    out_w_blocks = w_blocks;
    out_h_blocks = h_blocks;
    out_depth = ld;
    out_gob_y = gy;
    out_gob_z = gz;
}

// Fast GOB-level swizzle / deswizzle driver:
// Hoists all block/GOB address arithmetic out of the inner loop, uses TransferGobFast (32 unrolled v128 ops)
// for every interior 64B x 8-row GOB, and TransferGobClipped only for partial right/bottom edge GOBs.
template <bool WriteToBl>
void TransferBlockLinearLevelFast(
    u8* bl_ptr,
    size_t bl_rem,
    u8* lin_ptr,
    size_t lin_rem,
    u32 w_blocks_padded,
    u32 actual_row_bytes,
    u32 h_blocks,
    u32 depth,
    u32 gob_y,
    u32 gob_z,
    u32 bpb,
    u32 row_stride,
    u32 slice_stride) {
    const u32 bh_mask = gob_y - 1u;
    const u32 bd_mask = gob_z - 1u;
    const u32 bh_shift = static_cast<u32>(std::countr_zero(gob_y));
    const u32 bd_shift = static_cast<u32>(std::countr_zero(gob_z));
    const u32 gob_x_step = kGobSize * gob_y * gob_z;

    const u32 width_in_gobs = DivRoundUp(w_blocks_padded * bpb, kGobStride);
    const u32 rob_size = gob_x_step * width_in_gobs;
    const u32 slice_size = DivRoundUp(h_blocks, gob_y * kGobHeight) * rob_size;

    const u32 full_gobs_x = actual_row_bytes / kGobStride;
    const u32 tail_x_bytes = actual_row_bytes & (kGobStride - 1u);
    const u32 total_gobs_y = DivRoundUp(h_blocks, kGobHeight);
    const u32 full_gobs_y = h_blocks / kGobHeight;
    const u32 tail_y_rows = h_blocks & (kGobHeight - 1u);

    for (u32 z = 0; z < depth; ++z) {
        const size_t z_bl_off = static_cast<size_t>(z >> bd_shift) * slice_size +
                                (static_cast<size_t>(z & bd_mask) * kGobSize << bh_shift);
        const size_t z_lin_off = static_cast<size_t>(z) * slice_stride;
        if (z_bl_off >= bl_rem || z_lin_off >= lin_rem) break;

        // Interior full-height GOB rows (8 rows tall)
        for (u32 yh = 0; yh < full_gobs_y; ++yh) {
            const size_t y_bl_off = z_bl_off +
                                    static_cast<size_t>(yh >> bh_shift) * rob_size +
                                    static_cast<size_t>(yh & bh_mask) * kGobSize;
            const size_t y_lin_off = z_lin_off + static_cast<size_t>(yh * kGobHeight) * row_stride;
            if (y_lin_off >= lin_rem) break;

            // Check if the entire 8-row strip fits safely inside lin_rem
            const bool lin_strip_safe =
                (y_lin_off + static_cast<size_t>(kGobHeight - 1u) * row_stride + actual_row_bytes) <= lin_rem;

            size_t gob_off = y_bl_off;
            u8* row_lin = lin_ptr + y_lin_off;

            if (lin_strip_safe && full_gobs_x > 0 &&
                (y_bl_off + static_cast<size_t>(full_gobs_x - 1u) * gob_x_step + kGobSize) <= bl_rem) {
                for (u32 gx = 0; gx < full_gobs_x; ++gx) {
                    TransferGobFast<WriteToBl>(bl_ptr + gob_off, row_lin, row_stride);
                    gob_off += gob_x_step;
                    row_lin += kGobStride;
                }
            } else {
                for (u32 gx = 0; gx < full_gobs_x; ++gx) {
                    if (gob_off + kGobSize <= bl_rem &&
                        y_lin_off + static_cast<size_t>(kGobHeight - 1u) * row_stride + static_cast<size_t>(gx + 1u) * kGobStride <= lin_rem) {
                        TransferGobFast<WriteToBl>(bl_ptr + gob_off, row_lin, row_stride);
                    } else if (gob_off < bl_rem) {
                        const size_t x_lin = y_lin_off + static_cast<size_t>(gx) * kGobStride;
                        if (x_lin < lin_rem) {
                            TransferGobClipped<WriteToBl>(bl_ptr + gob_off, bl_rem - gob_off,
                                                          lin_ptr + x_lin, lin_rem - x_lin,
                                                          row_stride, kGobStride, kGobHeight);
                        }
                    }
                    gob_off += gob_x_step;
                    row_lin += kGobStride;
                }
            }

            // Right-edge partial GOB (1..63 bytes wide x 8 rows tall)
            if (tail_x_bytes > 0 && gob_off < bl_rem) {
                const size_t x_lin = y_lin_off + static_cast<size_t>(full_gobs_x) * kGobStride;
                if (x_lin < lin_rem) {
                    TransferGobClipped<WriteToBl>(bl_ptr + gob_off, bl_rem - gob_off,
                                                  lin_ptr + x_lin, lin_rem - x_lin,
                                                  row_stride, tail_x_bytes, kGobHeight);
                }
            }
        }

        // Bottom-edge partial GOB row (1..7 rows tall)
        if (tail_y_rows > 0 && full_gobs_y < total_gobs_y) {
            const u32 yh = full_gobs_y;
            const size_t y_bl_off = z_bl_off +
                                    static_cast<size_t>(yh >> bh_shift) * rob_size +
                                    static_cast<size_t>(yh & bh_mask) * kGobSize;
            const size_t y_lin_off = z_lin_off + static_cast<size_t>(yh * kGobHeight) * row_stride;
            if (y_lin_off < lin_rem) {
                size_t gob_off = y_bl_off;
                for (u32 gx = 0; gx < full_gobs_x; ++gx) {
                    const size_t x_lin = y_lin_off + static_cast<size_t>(gx) * kGobStride;
                    if (gob_off < bl_rem && x_lin < lin_rem) {
                        TransferGobClipped<WriteToBl>(bl_ptr + gob_off, bl_rem - gob_off,
                                                      lin_ptr + x_lin, lin_rem - x_lin,
                                                      row_stride, kGobStride, tail_y_rows);
                    }
                    gob_off += gob_x_step;
                }
                if (tail_x_bytes > 0 && gob_off < bl_rem) {
                    const size_t x_lin = y_lin_off + static_cast<size_t>(full_gobs_x) * kGobStride;
                    if (x_lin < lin_rem) {
                        TransferGobClipped<WriteToBl>(bl_ptr + gob_off, bl_rem - gob_off,
                                                      lin_ptr + x_lin, lin_rem - x_lin,
                                                      row_stride, tail_x_bytes, tail_y_rows);
                    }
                }
            }
        }
    }
}

}  // namespace

void DeswizzleBlockLinearLevel(
    std::span<const u8> src_block_linear,
    std::span<u8> dst_linear,
    const BlockLinearSurfaceDesc& desc,
    u32 level,
    u32 layer,
    u32 dst_row_stride,
    u32 dst_slice_stride) {
    const BlockLinearSizeInfo size_info = CalculateBlockLinearSize(
        desc.width, desc.height, desc.depth, desc.levels, desc.layers,
        desc.block_width, desc.block_height, desc.bytes_per_block,
        desc.gob_blocks_in_y, desc.gob_blocks_in_z, desc.gob_blocks_in_tile_x);

    u32 w_blocks = 1, h_blocks = 1, ld = 1, gy = 1, gz = 1;
    ComputeLevelParams(desc, level, w_blocks, h_blocks, ld, gy, gz);

    const u32 lw = std::max(1u, desc.width >> level);
    const u32 actual_w_blocks = DivRoundUp(lw, std::max(1u, desc.block_width));
    const u32 bpb = std::max(1u, desc.bytes_per_block);
    const u32 row_bytes = actual_w_blocks * bpb;
    const u32 row_stride = dst_row_stride != 0 ? dst_row_stride : row_bytes;
    const u32 slice_stride = dst_slice_stride != 0 ? dst_slice_stride : row_stride * h_blocks;

    const u64 base_off = size_info.is_3d
                             ? static_cast<u64>(size_info.GetMipOffset(level))
                             : size_info.GetSubresourceOffset(layer, level);
    if (base_off >= src_block_linear.size()) {
        return;
    }

    u8* bl_ptr = const_cast<u8*>(src_block_linear.data() + base_off);
    const size_t bl_rem = src_block_linear.size() - static_cast<size_t>(base_off);

    TransferBlockLinearLevelFast<false>(
        bl_ptr, bl_rem, dst_linear.data(), dst_linear.size(),
        w_blocks, row_bytes, h_blocks, ld, gy, gz, bpb, row_stride, slice_stride);
}

void SwizzleBlockLinearLevel(
    std::span<const u8> src_linear,
    std::span<u8> dst_block_linear,
    const BlockLinearSurfaceDesc& desc,
    u32 level,
    u32 layer,
    u32 src_row_stride,
    u32 src_slice_stride) {
    const BlockLinearSizeInfo size_info = CalculateBlockLinearSize(
        desc.width, desc.height, desc.depth, desc.levels, desc.layers,
        desc.block_width, desc.block_height, desc.bytes_per_block,
        desc.gob_blocks_in_y, desc.gob_blocks_in_z, desc.gob_blocks_in_tile_x);

    u32 w_blocks = 1, h_blocks = 1, ld = 1, gy = 1, gz = 1;
    ComputeLevelParams(desc, level, w_blocks, h_blocks, ld, gy, gz);

    const u32 lw = std::max(1u, desc.width >> level);
    const u32 actual_w_blocks = DivRoundUp(lw, std::max(1u, desc.block_width));
    const u32 bpb = std::max(1u, desc.bytes_per_block);
    const u32 row_bytes = actual_w_blocks * bpb;
    const u32 row_stride = src_row_stride != 0 ? src_row_stride : row_bytes;
    const u32 slice_stride = src_slice_stride != 0 ? src_slice_stride : row_stride * h_blocks;

    const u64 base_off = size_info.is_3d
                             ? static_cast<u64>(size_info.GetMipOffset(level))
                             : size_info.GetSubresourceOffset(layer, level);
    if (base_off >= dst_block_linear.size()) {
        return;
    }

    u8* bl_ptr = dst_block_linear.data() + base_off;
    const size_t bl_rem = dst_block_linear.size() - static_cast<size_t>(base_off);

    TransferBlockLinearLevelFast<true>(
        bl_ptr, bl_rem, const_cast<u8*>(src_linear.data()), src_linear.size(),
        w_blocks, row_bytes, h_blocks, ld, gy, gz, bpb, row_stride, slice_stride);
}

void CopySubregionBlockLinear(
    std::span<u8> bl_buf,
    std::span<u8> linear_buf,
    const BlockLinearSurfaceDesc& desc,
    u32 level,
    u32 x, u32 y, u32 z,
    u32 width, u32 height, u32 depth,
    u32 linear_row_stride,
    u32 linear_image_stride,
    bool write_to_bl) {
    const BlockLinearSizeInfo size_info = CalculateBlockLinearSize(
        desc.width, desc.height, desc.depth, desc.levels, desc.layers,
        desc.block_width, desc.block_height, desc.bytes_per_block,
        desc.gob_blocks_in_y, desc.gob_blocks_in_z, desc.gob_blocks_in_tile_x);

    u32 w_blocks = 1, h_blocks = 1, ld = 1, gy = 1, gz = 1;
    ComputeLevelParams(desc, level, w_blocks, h_blocks, ld, gy, gz);

    const u32 bw = std::max(1u, desc.block_width);
    const u32 bh = std::max(1u, desc.block_height);
    const u32 bpb = std::max(1u, desc.bytes_per_block);

    const u32 bx = x / bw;
    const u32 by = y / bh;
    const u32 copy_w_blocks = DivRoundUp(width, bw);
    const u32 copy_h_blocks = DivRoundUp(height, bh);
    const u32 row_bytes = copy_w_blocks * bpb;
    const u32 row_stride = linear_row_stride != 0 ? linear_row_stride : row_bytes;
    const u32 img_stride = linear_image_stride != 0 ? linear_image_stride : row_stride * copy_h_blocks;

    // Fast path when sub-region is a full level copy at (0, 0)
    if (bx == 0 && by == 0 && copy_h_blocks == h_blocks &&
        !size_info.is_3d && depth == 1) {
        const u64 base_off = size_info.GetSubresourceOffset(z, level);
        if (base_off < bl_buf.size()) {
            if (write_to_bl) {
                TransferBlockLinearLevelFast<true>(
                    bl_buf.data() + base_off, bl_buf.size() - static_cast<size_t>(base_off),
                    linear_buf.data(), linear_buf.size(),
                    w_blocks, row_bytes, h_blocks, 1, gy, gz, bpb, row_stride, img_stride);
            } else {
                TransferBlockLinearLevelFast<false>(
                    bl_buf.data() + base_off, bl_buf.size() - static_cast<size_t>(base_off),
                    linear_buf.data(), linear_buf.size(),
                    w_blocks, row_bytes, h_blocks, 1, gy, gz, bpb, row_stride, img_stride);
            }
            return;
        }
    }

    BlockLinearLayout layout(w_blocks, h_blocks, gy, gz, bpb);

    for (u32 slice = 0; slice < depth; ++slice) {
        const u32 cur_z = z + slice;
        u64 base_off = 0;
        u32 bl_z = 0;
        if (size_info.is_3d) {
            base_off = size_info.GetMipOffset(level);
            bl_z = cur_z;
        } else {
            base_off = size_info.GetSubresourceOffset(cur_z, level);
            bl_z = 0;
        }
        if (base_off >= bl_buf.size()) continue;

        layout.SetZ(bl_z);
        u8* bl_ptr = bl_buf.data() + base_off;
        const size_t bl_rem = bl_buf.size() - static_cast<size_t>(base_off);

        for (u32 row = 0; row < copy_h_blocks; ++row) {
            layout.SetY(by + row);
            const size_t lin_off = static_cast<size_t>(slice) * img_stride + static_cast<size_t>(row) * row_stride;
            if (lin_off >= linear_buf.size()) break;
            TransferRowClipped(bl_ptr, bl_rem, linear_buf.data() + lin_off,
                               linear_buf.size() - lin_off, layout, bx * bpb, row_bytes, write_to_bl);
        }
    }
}

}  // namespace wasmnx::gpu
