// WasmNX: zero-dependency C++20 stand-in for the yuzu header of the same name.
// SPDX-License-Identifier: GPL-2.0-or-later
#pragma once

#include "common/common_types.h"

// The shader recompiler only reads resolution scaling and debug toggles. WasmNX renders at
// native resolution, so the defaults keep the rescaling pass an identity transform.
namespace Settings {
struct ResolutionScalingInfo {
    u32 up_scale{1};
    u32 down_shift{0};
    f32 up_factor{1.0f};
    f32 down_factor{1.0f};
    bool active{false};
    bool downscale{false};
};

struct Values {
    ResolutionScalingInfo resolution_info{};
    bool renderer_debug{false};
};

inline Values values{};
} // namespace Settings
