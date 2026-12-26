#include "gpu/texture/bc_transcoder.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <type_traits>

#include "bc7decomp.h"

namespace wasmnx::gpu {
namespace {

using Texel = std::array<u8, 4>;
using Block = std::array<Texel, 16>;

// 4x4 texels, one partition. The modes differ in weight precision and in a separate alpha weight.
constexpr u32 kModeWeights4 = 0x042;
constexpr u32 kModeWeights8 = 0x053;
constexpr u32 kModeWeights4DualPlane = 0x442;
constexpr u32 kEndpointsRgb = 8;
constexpr u32 kEndpointsRgba = 12;
constexpr u32 kFirstEndpointBit = 17;

struct BitWriter {
    u64 lo = 0;
    u64 hi = 0;

    void Put(u32 pos, u32 value, u32 count) {
        const u64 v = value & ((1ULL << count) - 1);
        if (pos >= 64) {
            hi |= v << (pos - 64);
            return;
        }
        lo |= v << pos;
        if (pos + count > 64) hi |= v >> (64 - pos);
    }

    // Weights are stored from the last bit backwards, with their bits reversed
    void PutWeight(u32 index, u32 value, u32 count) {
        for (u32 i = 0; i < count; ++i) Put(127 - (index * count + i), (value >> i) & 1, 1);
    }

    void Store(u8* out) const {
        std::memcpy(out, &lo, 8);
        std::memcpy(out + 8, &hi, 8);
    }
};

// Five base-3 digits packed into 8 bits
std::array<u8, 5> UnpackTrits(u32 t) {
    const auto bit = [&](u32 v, u32 i) { return (v >> i) & 1; };
    std::array<u8, 5> d{};
    u32 c = 0;
    if (((t >> 2) & 7) == 7) {
        c = (((t >> 5) & 7) << 2) | (t & 3);
        d[4] = d[3] = 2;
    } else {
        c = t & 0x1F;
        if (((t >> 5) & 3) == 3) {
            d[4] = 2;
            d[3] = static_cast<u8>(bit(t, 7));
        } else {
            d[4] = static_cast<u8>(bit(t, 7));
            d[3] = static_cast<u8>((t >> 5) & 3);
        }
    }
    if ((c & 3) == 3) {
        d[2] = 2;
        d[1] = static_cast<u8>(bit(c, 4));
        d[0] = static_cast<u8>((bit(c, 3) << 1) | (bit(c, 2) & ~bit(c, 3) & 1));
    } else if (((c >> 2) & 3) == 3) {
        d[2] = 2;
        d[1] = 2;
        d[0] = static_cast<u8>(c & 3);
    } else {
        d[2] = static_cast<u8>(bit(c, 4));
        d[1] = static_cast<u8>((c >> 2) & 3);
        d[0] = static_cast<u8>((bit(c, 1) << 1) | (bit(c, 0) & ~bit(c, 1) & 1));
    }
    return d;
}

// An endpoint range of three times a power of two: every value is a base-3 digit plus plain bits
struct TritRange {
    u32 bits = 0;
    std::array<u8, 256> nearest{};  // 8-bit value -> code (digit << bits | plain bits)
    std::array<u8, 192> value{};    // code -> 8-bit value

    explicit TritRange(u32 plain_bits) : bits(plain_bits) {
        const u32 count = 3u << bits;
        for (u32 code = 0; code < count; ++code) {
            const u32 m = code & ((1u << bits) - 1);
            const u32 a = (m & 1) ? 0x1FF : 0;
            const u32 h = m >> 1;
            // Bit patterns and factors from the ASTC endpoint unquantization table
            const u32 b = bits == 4 ? (h << 6) | h : (h << 4) | (h >> 4);
            const u32 factor = bits == 4 ? 22 : 5;
            const u32 t = ((code >> bits) * factor + b) ^ a;
            value[code] = static_cast<u8>((a & 0x80) | (t >> 2));
        }
        for (u32 v = 0; v < 256; ++v) {
            u32 best = 0;
            for (u32 code = 1; code < count; ++code) {
                if (std::abs(static_cast<int>(value[code]) - static_cast<int>(v)) <
                    std::abs(static_cast<int>(value[best]) - static_cast<int>(v))) {
                    best = code;
                }
            }
            nearest[v] = static_cast<u8>(best);
        }
    }

    void Put(BitWriter& w, const std::array<u8, 8>& codes) const {
        static const std::array<u8, 243> kPacked = [] {
            std::array<u8, 243> table{};
            for (u32 t = 256; t-- > 0;) {  // The lowest match wins, which leaves the unstored high bits 0
                const auto d = UnpackTrits(t);
                table[d[0] + 3 * d[1] + 9 * d[2] + 27 * d[3] + 81 * d[4]] = static_cast<u8>(t);
            }
            return table;
        }();
        constexpr std::array<u32, 5> kDigitBits{2, 2, 1, 2, 1};
        u32 pos = kFirstEndpointBit;
        for (u32 first = 0; first < 8; first += 5) {
            const auto digit = [&](u32 i) -> u32 { return first + i < 8 ? codes[first + i] >> bits : 0; };
            u32 packed = kPacked[digit(0) + 3 * digit(1) + 9 * digit(2) + 27 * digit(3) + 81 * digit(4)];
            for (u32 i = 0; i < 5 && first + i < 8; ++i) {
                w.Put(pos, codes[first + i], bits);
                w.Put(pos + bits, packed, kDigitBits[i]);
                packed >>= kDigitBits[i];
                pos += bits + kDigitBits[i];
            }
        }
    }
};

const TritRange& Range48() {
    static const TritRange range(4);
    return range;
}

const TritRange& Range192() {
    static const TritRange range(6);
    return range;
}

u32 RgbSum(const Texel& c) { return u32{c[0]} + c[1] + c[2]; }

void PutHeader(BitWriter& w, u32 mode, u32 endpoints) {
    w.Put(0, mode, 11);
    w.Put(13, endpoints, 4);
}

// `weights` run from 0 (e0) to `max_weight` (e1), in 2 or 3 bits. ASTC expects the brighter
// endpoint second and otherwise reads the pair as a different encoding.
void WriteSinglePlane(Texel e0, Texel e1, std::array<u8, 16> weights, u32 weight_bits, u8* out) {
    const u32 max_weight = (1u << weight_bits) - 1;
    const bool has_alpha = e0[3] != 255 || e1[3] != 255;
    const bool narrow = has_alpha && weight_bits == 3;  // 8 full endpoint bytes don't fit then
    std::array<u8, 8> codes{};
    if (narrow) {
        for (u32 c = 0; c < 4; ++c) {
            e0[c] = Range192().value[Range192().nearest[e0[c]]];
            e1[c] = Range192().value[Range192().nearest[e1[c]]];
        }
    }
    if (RgbSum(e1) < RgbSum(e0)) {
        std::swap(e0, e1);
        for (u8& weight : weights) weight = static_cast<u8>(max_weight - weight);
    }

    BitWriter w;
    PutHeader(w, weight_bits == 3 ? kModeWeights8 : kModeWeights4, has_alpha ? kEndpointsRgba : kEndpointsRgb);
    for (u32 c = 0; c < (has_alpha ? 4u : 3u); ++c) {
        if (narrow) {
            codes[c * 2] = Range192().nearest[e0[c]];
            codes[c * 2 + 1] = Range192().nearest[e1[c]];
        } else {
            w.Put(kFirstEndpointBit + c * 16, e0[c], 8);
            w.Put(kFirstEndpointBit + c * 16 + 8, e1[c], 8);
        }
    }
    if (narrow) Range192().Put(w, codes);
    for (u32 i = 0; i < 16; ++i) w.PutWeight(i, weights[i], weight_bits);
    w.Store(out);
}

// Alpha gets its own weights, so it doesn't have to follow the color
void WriteDualPlane(Texel e0, Texel e1, std::array<u8, 16> color_weights, const std::array<u8, 16>& alpha_weights,
                    u8* out) {
    const TritRange& range = Range48();
    for (u32 c = 0; c < 4; ++c) {
        e0[c] = range.value[range.nearest[e0[c]]];
        e1[c] = range.value[range.nearest[e1[c]]];
    }
    std::array<u8, 16> alpha = alpha_weights;
    if (RgbSum(e1) < RgbSum(e0)) {
        std::swap(e0, e1);
        for (u8& weight : color_weights) weight = static_cast<u8>(3 - weight);
        for (u8& weight : alpha) weight = static_cast<u8>(3 - weight);
    }

    BitWriter w;
    PutHeader(w, kModeWeights4DualPlane, kEndpointsRgba);
    std::array<u8, 8> codes{};
    for (u32 c = 0; c < 4; ++c) {
        codes[c * 2] = range.nearest[e0[c]];
        codes[c * 2 + 1] = range.nearest[e1[c]];
    }
    range.Put(w, codes);
    for (u32 i = 0; i < 16; ++i) {
        w.PutWeight(i * 2, color_weights[i], 2);
        w.PutWeight(i * 2 + 1, alpha[i], 2);
    }
    w.Put(128 - 64 - 2, 3, 2);  // The second set of weights is for alpha
    w.Store(out);
}

// Fits a line through the first `channels` channels and places every texel on it
template <u32 channels>
void FitLine(const Block& px, u32 max_weight, Texel& e0, Texel& e1, std::array<u8, 16>& weights) {
    std::array<f32, channels> mean{};
    std::array<f32, channels> lo{};
    std::array<f32, channels> hi{};
    lo.fill(255.0f);
    for (const Texel& t : px) {
        for (u32 c = 0; c < channels; ++c) {
            mean[c] += t[c] / 16.0f;
            lo[c] = std::min(lo[c], static_cast<f32>(t[c]));
            hi[c] = std::max(hi[c], static_cast<f32>(t[c]));
        }
    }
    std::array<std::array<f32, channels>, channels> cov{};
    for (const Texel& t : px) {
        for (u32 a = 0; a < channels; ++a) {
            for (u32 b = a; b < channels; ++b) cov[a][b] += (t[a] - mean[a]) * (t[b] - mean[b]);
        }
    }
    for (u32 a = 1; a < channels; ++a) {
        for (u32 b = 0; b < a; ++b) cov[a][b] = cov[b][a];
    }

    // Power iteration, starting from the channel that varies most so the start is never orthogonal
    u32 widest = 0;
    for (u32 c = 1; c < channels; ++c) {
        if (cov[c][c] > cov[widest][widest]) widest = c;
    }
    std::array<f32, channels> axis = cov[widest];
    for (u32 pass = 0; pass < 4; ++pass) {
        std::array<f32, channels> next{};
        f32 largest = 0.0f;
        for (u32 a = 0; a < channels; ++a) {
            for (u32 b = 0; b < channels; ++b) next[a] += cov[a][b] * axis[b];
            largest = std::max(largest, std::fabs(next[a]));
        }
        if (largest <= 0.0f) break;
        for (u32 c = 0; c < channels; ++c) axis[c] = next[c] / largest;
    }
    f32 length2 = 0.0f;
    for (f32 v : axis) length2 += v * v;
    if (length2 <= 0.0f) {
        for (u32 c = 0; c < channels; ++c) e0[c] = e1[c] = px[0][c];
        weights.fill(0);
        return;
    }

    std::array<f32, 16> along{};
    f32 first = 1e9f;
    f32 last = -1e9f;
    for (u32 i = 0; i < 16; ++i) {
        for (u32 c = 0; c < channels; ++c) along[i] += (px[i][c] - mean[c]) * axis[c];
        along[i] /= length2;
        first = std::min(first, along[i]);
        last = std::max(last, along[i]);
    }
    for (u32 c = 0; c < channels; ++c) {
        const auto at = [&](f32 d) { return static_cast<u8>(std::clamp(mean[c] + axis[c] * d, lo[c], hi[c]) + 0.5f); };
        e0[c] = at(first);
        e1[c] = at(last);
    }
    const f32 scale = last > first ? static_cast<f32>(max_weight) / (last - first) : 0.0f;
    for (u32 i = 0; i < 16; ++i) weights[i] = static_cast<u8>((along[i] - first) * scale + 0.5f);
}

void EncodeTexels(const Block& px, u8* out) {
    u8 alpha_min = 255;
    u8 alpha_max = 0;
    for (const Texel& t : px) {
        alpha_min = std::min(alpha_min, t[3]);
        alpha_max = std::max(alpha_max, t[3]);
    }
    Texel e0{0, 0, 0, alpha_min};
    Texel e1{0, 0, 0, alpha_max};
    std::array<u8, 16> weights{};
    if (alpha_min == alpha_max) {
        FitLine<3>(px, 7, e0, e1, weights);
        WriteSinglePlane(e0, e1, weights, 3, out);
        return;
    }

    // One line through all four channels is more precise if alpha follows the color
    FitLine<4>(px, 7, e0, e1, weights);
    u32 error = 0;
    for (u32 i = 0; i < 16; ++i) {
        for (u32 c = 0; c < 4; ++c) {
            const int at = (e0[c] * (7 - weights[i]) + e1[c] * weights[i] + 3) / 7;
            error += static_cast<u32>((at - px[i][c]) * (at - px[i][c]));
        }
    }
    // Separate weights have 4 steps instead of 8, which costs about this much
    u32 separate_error = 0;
    for (u32 c = 0; c < 4; ++c) separate_error += static_cast<u32>((e1[c] - e0[c]) * (e1[c] - e0[c])) * 16 / (12 * 9);
    if (error <= separate_error) {
        WriteSinglePlane(e0, e1, weights, 3, out);
        return;
    }
    FitLine<3>(px, 3, e0, e1, weights);
    e0[3] = alpha_min;
    e1[3] = alpha_max;
    std::array<u8, 16> alpha{};
    const u32 range = alpha_max - alpha_min;
    for (u32 i = 0; i < 16; ++i) alpha[i] = static_cast<u8>(((px[i][3] - alpha_min) * 3 + range / 2) / range);
    WriteDualPlane(e0, e1, weights, alpha, out);
}

struct ColorBlock {
    Texel c0;
    Texel c1;
    u32 indices;
    bool four_colors;
};

ColorBlock ReadColorBlock(const u8* src, bool always_four_colors) {
    const u32 raw0 = src[0] | (src[1] << 8);
    const u32 raw1 = src[2] | (src[3] << 8);
    const auto expand = [](u32 c) {
        const u32 r = c >> 11;
        const u32 g = (c >> 5) & 0x3F;
        const u32 b = c & 0x1F;
        return Texel{static_cast<u8>((r << 3) | (r >> 2)), static_cast<u8>((g << 2) | (g >> 4)),
                     static_cast<u8>((b << 3) | (b >> 2)), 255};
    };
    ColorBlock block{expand(raw0), expand(raw1), 0, always_four_colors || raw0 > raw1};
    std::memcpy(&block.indices, src + 4, 4);
    return block;
}

// BC1's four colors sit where ASTC's 2-bit weights do, so the block carries over directly
std::array<u8, 16> FourColorWeights(u32 indices) {
    constexpr std::array<u8, 4> kWeight{0, 3, 1, 2};
    std::array<u8, 16> weights{};
    for (u32 i = 0; i < 16; ++i) weights[i] = kWeight[(indices >> (i * 2)) & 3];
    return weights;
}

void UnpackColors(const ColorBlock& block, Block& px) {
    std::array<Texel, 4> palette{block.c0, block.c1, Texel{0, 0, 0, 255}, Texel{0, 0, 0, 0}};
    for (u32 c = 0; c < 3; ++c) {
        const u32 a = block.c0[c];
        const u32 b = block.c1[c];
        palette[2][c] = static_cast<u8>(block.four_colors ? (2 * a + b + 1) / 3 : (a + b + 1) / 2);
        palette[3][c] = static_cast<u8>(block.four_colors ? (a + 2 * b + 1) / 3 : 0);
    }
    if (block.four_colors) palette[3][3] = 255;
    for (u32 i = 0; i < 16; ++i) px[i] = palette[(block.indices >> (i * 2)) & 3];
}

template <typename T>
std::array<T, 16> UnpackChannel(const u8* src) {
    const int a = static_cast<T>(src[0]);
    const int b = static_cast<T>(src[1]);
    std::array<int, 8> palette{a, b};
    const int steps = a > b ? 7 : 5;
    for (int i = 1; i < steps; ++i) {
        const int sum = (steps - i) * a + i * b;
        palette[static_cast<std::size_t>(i) + 1] = (sum + (sum < 0 ? -steps / 2 : steps / 2)) / steps;
    }
    if (steps == 5) {
        palette[6] = std::is_signed_v<T> ? -127 : 0;
        palette[7] = std::is_signed_v<T> ? 127 : 255;
    }
    u64 indices = 0;
    std::memcpy(&indices, src + 2, 6);
    std::array<T, 16> out{};
    for (u32 i = 0; i < 16; ++i) out[i] = static_cast<T>(palette[(indices >> (i * 3)) & 7]);
    return out;
}

// Alpha of a BC2 or BC3 block in front of its color
void TranscodeAlphaBlock(const u8* src, const std::array<u8, 16>& alpha, u8* out) {
    const ColorBlock color = ReadColorBlock(src + 8, true);
    const auto [lo, hi] = std::minmax_element(alpha.begin(), alpha.end());
    Texel e0 = color.c0;
    Texel e1 = color.c1;
    e0[3] = *lo;
    e1[3] = *hi;
    if (*lo == *hi) {
        WriteSinglePlane(e0, e1, FourColorWeights(color.indices), 2, out);
        return;
    }
    std::array<u8, 16> alpha_weights{};
    const u32 range = *hi - *lo;
    for (u32 i = 0; i < 16; ++i) alpha_weights[i] = static_cast<u8>(((alpha[i] - *lo) * 3 + range / 2) / range);
    WriteDualPlane(e0, e1, FourColorWeights(color.indices), alpha_weights, out);
}

constexpr u32 kIdentitySwizzle = 2 | (3 << 3) | (4 << 6) | (5 << 9);

Texel Swizzle(u32 swizzle, const Texel& t) {
    const std::array<u8, 6> source{0, 255, t[0], t[1], t[2], t[3]};
    Texel out{};
    for (u32 c = 0; c < 4; ++c) {
        const u32 select = (swizzle >> (c * 3)) & 7;
        out[c] = select < source.size() ? source[select] : 0;
    }
    return out;
}

void TranscodeBlock(const u8* src, BcSourceFormat format, u32 swizzle, u8* out) {
    Block px{};
    switch (format) {
    case BcSourceFormat::Bc1: {
        const ColorBlock color = ReadColorBlock(src, false);
        if (color.four_colors) {
            WriteSinglePlane(color.c0, color.c1, FourColorWeights(color.indices), 2, out);
            return;
        }
        UnpackColors(color, px);
        break;
    }
    case BcSourceFormat::Bc2: {
        std::array<u8, 16> alpha{};
        for (u32 i = 0; i < 16; ++i) alpha[i] = static_cast<u8>(((src[i / 2] >> ((i & 1) * 4)) & 0xF) * 17);
        TranscodeAlphaBlock(src, alpha, out);
        return;
    }
    case BcSourceFormat::Bc3:
        TranscodeAlphaBlock(src, UnpackChannel<u8>(src), out);
        return;
    case BcSourceFormat::Bc4: {
        // All components depend on one value, so its extremes are the endpoints
        const auto red = UnpackChannel<u8>(src);
        const auto [lo, hi] = std::minmax_element(red.begin(), red.end());
        const u32 range = std::max(1, *hi - *lo);
        std::array<u8, 16> weights{};
        for (u32 i = 0; i < 16; ++i) weights[i] = static_cast<u8>(((red[i] - *lo) * 7 + range / 2) / range);
        const u32 select = swizzle != 0 ? swizzle : kIdentitySwizzle;
        WriteSinglePlane(Swizzle(select, {*lo, 0, 0, 255}), Swizzle(select, {*hi, 0, 0, 255}), weights, 3, out);
        return;
    }
    case BcSourceFormat::Bc7: {
        std::array<bc7decomp::color_rgba, 16> decoded{};
        if (bc7decomp::unpack_bc7(src, decoded.data())) std::memcpy(px.data(), decoded.data(), sizeof(px));
        break;
    }
    }
    if (swizzle != 0) {
        for (Texel& t : px) t = Swizzle(swizzle, t);
    }
    EncodeTexels(px, out);
}

}  // namespace

u32 TranscodeBcToAstc4x4(const u8* src, u32 src_row_bytes, u32 blocks_x, u32 blocks_y, BcSourceFormat format,
                         u32 swizzle, u8* out, u32 out_cap) {
    const u32 block_bytes = format == BcSourceFormat::Bc1 || format == BcSourceFormat::Bc4 ? 8 : 16;
    const u64 needed = u64{blocks_x} * blocks_y * 16;
    if (!src || !out || needed == 0 || needed > out_cap || src_row_bytes < blocks_x * block_bytes) return 0;
    for (u32 y = 0; y < blocks_y; ++y) {
        const u8* row = src + static_cast<std::size_t>(y) * src_row_bytes;
        for (u32 x = 0; x < blocks_x; ++x) {
            TranscodeBlock(row + static_cast<std::size_t>(x) * block_bytes, format, swizzle, out);
            out += 16;
        }
    }
    return static_cast<u32>(needed);
}

u32 UnpackBc4Or5(const u8* src, u32 src_row_bytes, u32 blocks_x, u32 blocks_y, u32 channels, bool is_signed,
                 u8* out, u32 out_cap) {
    const u64 needed = u64{blocks_x} * blocks_y * 16 * channels;
    if (!src || !out || channels < 1 || channels > 2 || needed == 0 || needed > out_cap ||
        src_row_bytes < blocks_x * channels * 8) {
        return 0;
    }
    const std::size_t out_row = static_cast<std::size_t>(blocks_x) * 4 * channels;
    for (u32 y = 0; y < blocks_y; ++y) {
        for (u32 x = 0; x < blocks_x; ++x) {
            for (u32 c = 0; c < channels; ++c) {
                const u8* block = src + static_cast<std::size_t>(y) * src_row_bytes + (x * channels + c) * 8;
                std::array<u8, 16> values{};
                if (is_signed) {
                    const auto s = UnpackChannel<i8>(block);
                    std::memcpy(values.data(), s.data(), 16);
                } else {
                    values = UnpackChannel<u8>(block);
                }
                for (u32 i = 0; i < 16; ++i) {
                    out[(y * 4 + i / 4) * out_row + (x * 4 + i % 4) * channels + c] = values[i];
                }
            }
        }
    }
    return static_cast<u32>(needed);
}

}  // namespace wasmnx::gpu
