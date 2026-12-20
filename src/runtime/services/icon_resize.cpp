#include "runtime/services/icon_resize.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

#define STBI_ONLY_JPEG
#define STBI_NO_STDIO
#define STBI_NO_LINEAR
#define STBI_NO_HDR
#define STB_IMAGE_IMPLEMENTATION
#include "stb/stb_image.h"

#define STBIW_NO_STDIO
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "stb/stb_image_write.h"

namespace wasmnx::runtime {

namespace {

constexpr int kTargetIconDim = 174;
constexpr std::size_t kMaxIconJpegBytes = 0x20000;

void AppendJpegBytes(void* context, void* data, int size) {
    if (!context || !data || size <= 0) return;
    auto* out = static_cast<std::vector<u8>*>(context);
    const auto* bytes = static_cast<const u8*>(data);
    out->insert(out->end(), bytes, bytes + size);
}

// Area-averaged box filter in RGB space for crisp downscaling (e.g. 256x256 -> 174x174).
void ResizeRgbArea(const u8* src, int src_w, int src_h, u8* dst, int dst_w, int dst_h) {
    const double scale_x = static_cast<double>(src_w) / static_cast<double>(dst_w);
    const double scale_y = static_cast<double>(src_h) / static_cast<double>(dst_h);

    for (int dy = 0; dy < dst_h; ++dy) {
        const double sy0 = static_cast<double>(dy) * scale_y;
        const double sy1 = std::min(static_cast<double>(src_h), static_cast<double>(dy + 1) * scale_y);
        const int iy0 = std::max(0, static_cast<int>(std::floor(sy0)));
        const int iy1 = std::min(src_h - 1, static_cast<int>(std::ceil(sy1)) - 1);

        for (int dx = 0; dx < dst_w; ++dx) {
            const double sx0 = static_cast<double>(dx) * scale_x;
            const double sx1 = std::min(static_cast<double>(src_w), static_cast<double>(dx + 1) * scale_x);
            const int ix0 = std::max(0, static_cast<int>(std::floor(sx0)));
            const int ix1 = std::min(src_w - 1, static_cast<int>(std::ceil(sx1)) - 1);

            double acc_r = 0.0;
            double acc_g = 0.0;
            double acc_b = 0.0;
            double total_w = 0.0;

            for (int sy = iy0; sy <= iy1; ++sy) {
                const double wy = std::min(sy1, static_cast<double>(sy + 1)) -
                                  std::max(sy0, static_cast<double>(sy));
                if (wy <= 0.0) continue;
                const u8* row = src + static_cast<std::size_t>(sy) * static_cast<std::size_t>(src_w) * 3u;
                for (int sx = ix0; sx <= ix1; ++sx) {
                    const double wx = std::min(sx1, static_cast<double>(sx + 1)) -
                                      std::max(sx0, static_cast<double>(sx));
                    if (wx <= 0.0) continue;
                    const double w = wx * wy;
                    const u8* px = row + static_cast<std::size_t>(sx) * 3u;
                    acc_r += static_cast<double>(px[0]) * w;
                    acc_g += static_cast<double>(px[1]) * w;
                    acc_b += static_cast<double>(px[2]) * w;
                    total_w += w;
                }
            }

            u8* out_px = dst + (static_cast<std::size_t>(dy) * static_cast<std::size_t>(dst_w) +
                                static_cast<std::size_t>(dx)) * 3u;
            if (total_w > 0.0) {
                const double inv = 1.0 / total_w;
                out_px[0] = static_cast<u8>(std::clamp(static_cast<int>(std::lround(acc_r * inv)), 0, 255));
                out_px[1] = static_cast<u8>(std::clamp(static_cast<int>(std::lround(acc_g * inv)), 0, 255));
                out_px[2] = static_cast<u8>(std::clamp(static_cast<int>(std::lround(acc_b * inv)), 0, 255));
            } else {
                const int cx = std::clamp(static_cast<int>(sx0), 0, src_w - 1);
                const int cy = std::clamp(static_cast<int>(sy0), 0, src_h - 1);
                const u8* px = src + (static_cast<std::size_t>(cy) * static_cast<std::size_t>(src_w) +
                                      static_cast<std::size_t>(cx)) * 3u;
                out_px[0] = px[0];
                out_px[1] = px[1];
                out_px[2] = px[2];
            }
        }
    }
}

}  // namespace

std::vector<u8> ResizeIconJpegTo174(std::span<const u8> jpeg_bytes) {
    if (jpeg_bytes.empty()) {
        return {};
    }

    int src_w = 0;
    int src_h = 0;
    int channels = 0;
    u8* decoded = stbi_load_from_memory(
        jpeg_bytes.data(), static_cast<int>(jpeg_bytes.size()), &src_w, &src_h, &channels, 3);
    if (!decoded || src_w <= 0 || src_h <= 0) {
        if (decoded) stbi_image_free(decoded);
        return std::vector<u8>(jpeg_bytes.begin(), jpeg_bytes.end());
    }

    if (src_w == kTargetIconDim && src_h == kTargetIconDim && jpeg_bytes.size() <= kMaxIconJpegBytes) {
        stbi_image_free(decoded);
        return std::vector<u8>(jpeg_bytes.begin(), jpeg_bytes.end());
    }

    std::vector<u8> resized(static_cast<std::size_t>(kTargetIconDim) * kTargetIconDim * 3u);
    ResizeRgbArea(decoded, src_w, src_h, resized.data(), kTargetIconDim, kTargetIconDim);
    stbi_image_free(decoded);

    std::vector<u8> out;
    out.reserve(16 * 1024);
    for (int quality : {90, 75, 60}) {
        out.clear();
        if (stbi_write_jpg_to_func(AppendJpegBytes, &out, kTargetIconDim, kTargetIconDim, 3,
                                   resized.data(), quality) &&
            !out.empty() && out.size() <= kMaxIconJpegBytes) {
            return out;
        }
    }

    if (out.size() > kMaxIconJpegBytes) {
        out.resize(kMaxIconJpegBytes);
    }
    if (out.empty()) {
        return std::vector<u8>(jpeg_bytes.begin(), jpeg_bytes.end());
    }
    return out;
}

}  // namespace wasmnx::runtime
