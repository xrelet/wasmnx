#pragma once

#include <span>
#include <vector>

#include "common/types.hpp"

namespace wasmnx::runtime {

// Resize a Switch application icon JPEG (typically 256x256) to 174x174 JPEG
// for Horizon OS All Software grid view (IReadOnlyApplicationControlDataInterface flag1 == 1).
// Returns the resized JPEG bytes (<= 0x20000 bytes), or the original bytes if decode fails.
std::vector<u8> ResizeIconJpegTo174(std::span<const u8> jpeg_bytes);

}  // namespace wasmnx::runtime
