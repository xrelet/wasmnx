#include "gpu/texture/bcn_encoder.hpp"

#include <algorithm>
#include <array>
#include <cstring>
#include <mutex>

#include "bc7enc.h"
#include "rgbcx.h"

namespace wasmnx::gpu {

namespace {

std::once_flag g_bcn_init_once;

void InitBcnTablesOnce() {
    bc7enc_compress_block_init();
    rgbcx::init(rgbcx::bc1_approx_mode::cBC1Ideal);
}

bc7enc_compress_block_params MakeBc7Params(BcnRecompressFormat fmt) {
    bc7enc_compress_block_params p{};
    bc7enc_compress_block_params_init(&p);
    // Use linear equal channel weights so both sRGB color art and UNORM UI/alpha masks stay accurate.
    bc7enc_compress_block_params_init_linear_weights(&p);
    p.m_uber_level = 0;
    p.m_try_least_squares = true;
    p.m_mode17_partition_estimation_filterbank = true;

    if (fmt == BcnRecompressFormat::Bc7Fast) {
        // Modes 5 (separate RGB + A interpolation) and 6 (7-bit RGBA + 4-bit selectors):
        // handles both smooth gradients and sharp alpha cutouts in real time with zero partition search.
        p.m_mode_mask = (1u << 5) | (1u << 6);
        p.m_max_partitions = 0;
    } else {
        // Multi-mode BC7 with moderate partition search for higher fidelity on complex 2-subset tiles.
        p.m_mode_mask = UINT32_MAX;
        p.m_max_partitions = 16;
    }
    return p;
}

inline void ExtractBlockRgba(const u8* rgba, u32 width, u32 height, u32 bx, u32 by, u8 dst[64]) {
    const u32 base_x = bx << 2;
    const u32 base_y = by << 2;
    const u32 stride = width * 4u;
    if (base_x + 4u <= width && base_y + 4u <= height) {
        for (u32 y = 0; y < 4u; ++y) {
            std::memcpy(dst + y * 16u, rgba + (base_y + y) * stride + base_x * 4u, 16u);
        }
        return;
    }
    for (u32 y = 0; y < 4u; ++y) {
        const u32 sy = std::min(base_y + y, height - 1u);
        const u8* row = rgba + sy * stride;
        for (u32 x = 0; x < 4u; ++x) {
            const u32 sx = std::min(base_x + x, width - 1u);
            std::memcpy(dst + (y * 4u + x) * 4u, row + sx * 4u, 4u);
        }
    }
}

}  // namespace

void InitBcnEncoder() {
    std::call_once(g_bcn_init_once, InitBcnTablesOnce);
}

u32 EncodeRgba8ToBcn(const u8* rgba,
                     u32 width,
                     u32 height,
                     BcnRecompressFormat fmt,
                     u8* out_blocks,
                     u32 out_capacity_bytes) {
    if (!rgba || !out_blocks || width == 0 || height == 0 || fmt == BcnRecompressFormat::None) {
        return 0;
    }
    const u32 blocks_x = (width + 3u) >> 2;
    const u32 blocks_y = (height + 3u) >> 2;
    const u64 needed64 = static_cast<u64>(blocks_x) * static_cast<u64>(blocks_y) * 16ULL;
    if (needed64 == 0 || needed64 > out_capacity_bytes) {
        return 0;
    }

    InitBcnEncoder();

    alignas(16) u8 block_rgba[64];
    u8* dst = out_blocks;

    if (fmt == BcnRecompressFormat::Bc3) {
        constexpr u32 kBc3FastLevel = 3u;
        for (u32 by = 0; by < blocks_y; ++by) {
            for (u32 bx = 0; bx < blocks_x; ++bx) {
                ExtractBlockRgba(rgba, width, height, bx, by, block_rgba);
                rgbcx::encode_bc3(kBc3FastLevel, dst, block_rgba);
                dst += 16;
            }
        }
        return static_cast<u32>(needed64);
    }

    if (fmt == BcnRecompressFormat::Bc7Fast || fmt == BcnRecompressFormat::Bc7Quality) {
        const bc7enc_compress_block_params params = MakeBc7Params(fmt);
        for (u32 by = 0; by < blocks_y; ++by) {
            for (u32 bx = 0; bx < blocks_x; ++bx) {
                ExtractBlockRgba(rgba, width, height, bx, by, block_rgba);
                bc7enc_compress_block(dst, block_rgba, &params);
                dst += 16;
            }
        }
        return static_cast<u32>(needed64);
    }

    return 0;
}

}  // namespace wasmnx::gpu
