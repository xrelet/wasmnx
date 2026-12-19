#include "audio/dsp_internal.hpp"

#ifdef __wasm_simd128__
#include <wasm_simd128.h>
#endif

namespace wasmnx::audio::detail {

namespace {

template <bool Accumulate>
void Ramp(Block& destination, const Block& source, float from, float to) {
    if constexpr (Accumulate) {
        if (from == 0 && to == 0) return;
    } else {
        if (from == 1 && to == 1) return;
    }
    const float step = (to - from) / FrameSamples;
#ifdef __wasm_simd128__
    static_assert(FrameSamples % 4 == 0);
    const v128_t base = wasm_f32x4_splat(from);
    const v128_t delta = wasm_f32x4_splat(step);
    v128_t indices = wasm_f32x4_make(0, 1, 2, 3);
    for (u32 i = 0; i < FrameSamples; i += 4) {
        auto gain = wasm_f32x4_add(base, wasm_f32x4_mul(delta, indices));
        auto value = wasm_f32x4_mul(wasm_v128_load(source.data() + i), gain);
        if constexpr (Accumulate) {
            value = wasm_f32x4_add(value, wasm_v128_load(destination.data() + i));
        }
        wasm_v128_store(destination.data() + i, value);
        indices = wasm_f32x4_add(indices, wasm_f32x4_splat(4));
    }
#else
    for (u32 i = 0; i < FrameSamples; ++i) {
        float value = source[i] * (from + step * static_cast<float>(i));
        if constexpr (Accumulate) value += destination[i];
        destination[i] = value;
    }
#endif
}

}  // namespace

void Gain(Block& samples, float start, float end) { Ramp<false>(samples, samples, start, end); }

void Mix(Block& destination, const Block& source, float start, float end) {
    Ramp<true>(destination, source, start, end);
}

void Filter(Block& samples, const Filters& filters, Histories& history) {
    for (u32 stage = 0; stage < filters.size(); ++stage) {
        const auto& p = filters[stage];
        auto& h = history[stage];
        if (!p.enabled) {
            h = {};
            continue;
        }
        // Horizon stores the feedback coefficients with the sign already applied.
        constexpr float scale = 1.0f / 16384;
        const float a0 = p.numerator[0] * scale, a1 = p.numerator[1] * scale;
        const float a2 = p.numerator[2] * scale;
        const float b1 = p.denominator[0] * scale, b2 = p.denominator[1] * scale;
        for (auto& sample : samples) {
            const float out = Clean(a0 * sample + a1 * h.x1 + a2 * h.x2 + b1 * h.y1 + b2 * h.y2);
            h = {sample, h.x1, out, h.y1};
            sample = out;
        }
    }
}

}  // namespace wasmnx::audio::detail
