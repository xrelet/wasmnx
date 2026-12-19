#include "audio/dsp_internal.hpp"

#ifdef __wasm_simd128__
#include <wasm_simd128.h>
#endif

namespace wasmnx::audio::detail {

u64 WaveBytes(wire::Format format, u32 channels, u32 end) {
    const u64 samples = u64{end} * channels;
    switch (format) {
    case wire::Format::PcmInt8: return samples;
    case wire::Format::PcmInt16: return samples * 2;
    case wire::Format::PcmFloat: return samples * 4;
    case wire::Format::Adpcm:
        return (u64{end} / 14) * 8 + (end % 14 ? 1 + (end % 14 + 1) / 2 : 0);
    }
    return 0;
}

void Cursor::Consume() {
    valid &= ~(1u << index);
    index = (index + 1) % wire::WaveCount;
    offset = loops = 0;
    ++status.consumed;
}

namespace {

using Coefficients = std::array<i16, 16>;

template <class T>
Result ReadPcm(GuestMemory memory, VAddr address, u32 channels, u32 start, u32 count,
               Scratch& scratch, u32 destination) {
    constexpr u32 Chunk = 128;
    std::array<T, Chunk * wire::MaxChannels> interleaved;
    address += u64{start} * channels * sizeof(T);
    while (count) {
        const u32 frames = std::min(count, Chunk);
        const u32 bytes = frames * channels * sizeof(T);
        if (!memory.read(memory.context, address, interleaved.data(), bytes)) return NoMemoryPool;
        for (u32 c = 0; c < channels; ++c) {
            for (u32 i = 0; i < frames; ++i) {
                const T raw = interleaved[i * channels + c];
                float& out = scratch.input[c][destination + i];
                if constexpr (std::is_same_v<T, float>) out = Clamp(raw);
                else out = raw * (sizeof(T) == 1 ? 1.0f / 128 : 1.0f / 32768);
            }
        }
        count -= frames;
        destination += frames;
        address += bytes;
    }
    return ResultSuccess;
}

// GC-ADPCM uses a predictor/scale byte and fourteen signed high-nibble-first
// residuals per 8-byte frame. A final partial frame need not be padded.
Result ReadAdpcm(GuestMemory memory, const wire::WaveBuffer& wave, u32 start, u32 count,
                 const Coefficients& coefficients, wire::AdpcmContext& ctx, float* out) {
    while (count) {
        const u32 first = start % 14;
        const u32 n = std::min(count, 14 - first);
        u8 frame[8];
        if (!memory.read(memory.context, wave.address + u64{start / 14} * 8, frame,
                         1 + (first + n + 1) / 2)) return NoMemoryPool;
        if (!first || !wave.context) ctx.predictor_scale = frame[0];
        const u32 predictor = static_cast<u8>(ctx.predictor_scale) >> 4;
        if (predictor >= 8) return InvalidUpdate;
        const i64 scale = 1 << (ctx.predictor_scale & 15);
        for (u32 i = first; i < first + n; ++i) {
            const u8 pair = frame[1 + i / 2];
            const int nibble = (i & 1) ? pair & 15 : pair >> 4;
            const int residual = nibble < 8 ? nibble : nibble - 16;
            const i64 prediction = i64{coefficients[2 * predictor]} * ctx.history0 +
                                   i64{coefficients[2 * predictor + 1]} * ctx.history1;
            const i64 value = residual * scale + ((prediction + 1024) >> 11);
            ctx.history1 = ctx.history0;
            ctx.history0 = static_cast<i16>(std::clamp<i64>(value, -32768, 32767));
            *out++ = ctx.history0 * (1.0f / 32768);
        }
        start += n;
        count -= n;
    }
    return ResultSuccess;
}

Result Pull(const wire::Voice& voice, GuestMemory memory, const Coefficients& coefficients,
            Cursor& cursor, Scratch& scratch, u32 destination, u32 count) {
    while (count && (cursor.valid & (1u << cursor.index))) {
        const auto& wave = voice.waves[cursor.index];
        const bool subloop = cursor.loops && wave.loop_end;
        const u32 start = (subloop ? wave.loop_start : wave.start) + cursor.offset;
        const u32 end = subloop ? wave.loop_end : wave.end;
        const u32 n = std::min(count, end - start);
        Result result = InvalidUpdate;
        switch (voice.format) {
        case wire::Format::PcmInt8:
            result = ReadPcm<i8>(memory, wave.address, voice.channels, start, n, scratch, destination);
            break;
        case wire::Format::PcmInt16:
            result = ReadPcm<i16>(memory, wave.address, voice.channels, start, n, scratch, destination);
            break;
        case wire::Format::PcmFloat:
            result = ReadPcm<float>(memory, wave.address, voice.channels, start, n, scratch, destination);
            break;
        case wire::Format::Adpcm:
            if (!cursor.offset && wave.context &&
                !memory.read(memory.context, wave.context, &cursor.adpcm, sizeof(cursor.adpcm))) return NoMemoryPool;
            result = ReadAdpcm(memory, wave, start, n, coefficients, cursor.adpcm,
                               scratch.input[0].data() + destination);
            break;
        }
        if (result.IsFailure()) return result;
        count -= n;
        destination += n;
        cursor.offset += n;
        cursor.status.played_samples += n;
        if (start + n == end) {
            if (wave.looping && (wave.loop_count < 0 || cursor.loops < u32(wave.loop_count))) {
                cursor.offset = 0;
                // Infinite loops only need to distinguish the first pass.
                cursor.loops = wave.loop_count < 0 ? 1 : cursor.loops + 1;
                if (voice.decoding_flags & 1) cursor.status.played_samples = 0;
            } else {
                if (wave.end_of_stream) cursor.status.played_samples = 0;
                cursor.Consume();
            }
        }
    }
    for (u32 c = 0; c < voice.channels; ++c) {
        std::fill_n(scratch.input[c].begin() + destination, count, 0.0f);
    }
    return ResultSuccess;
}

// Interpolate four independent sample positions per vector. WASM SIMD lacks
// gather, so gather the taps by lane and vectorize the polynomial itself.
void Resample(const float* in, Block& out, double phase, double step, bool cubic) {
#ifdef __wasm_simd128__
    static_assert(FrameSamples % 4 == 0);
    for (u32 i = 0; i < FrameSamples; i += 4) {
        u32 index[4];
        float fraction[4];
        for (u32 j = 0; j < 4; ++j) {
            const double x = (phase + (i + j) * step) / OutputRate;
            index[j] = static_cast<u32>(x);
            fraction[j] = static_cast<float>(x - index[j]);
        }
        const auto gather = [&](const float* p) {
            return wasm_f32x4_make(p[index[0]], p[index[1]], p[index[2]], p[index[3]]);
        };
        const auto t = wasm_v128_load(fraction);
        const auto a = gather(in);
        const auto b = gather(in + 1);
        const auto delta = wasm_f32x4_sub(b, a);
        auto slope = delta;
        if (cubic) {
            const auto half = wasm_f32x4_splat(0.5f);
            const auto m0 = wasm_f32x4_mul(half, wasm_f32x4_sub(b, gather(in - 1)));
            const auto m1 = wasm_f32x4_mul(half, wasm_f32x4_sub(gather(in + 2), a));
            const auto c2 = wasm_f32x4_sub(wasm_f32x4_mul(wasm_f32x4_splat(3), delta),
                                          wasm_f32x4_add(wasm_f32x4_add(m0, m0), m1));
            const auto c3 = wasm_f32x4_sub(wasm_f32x4_add(m0, m1), wasm_f32x4_add(delta, delta));
            slope = wasm_f32x4_add(m0, wasm_f32x4_mul(t, wasm_f32x4_add(c2, wasm_f32x4_mul(t, c3))));
        }
        wasm_v128_store(out.data() + i, wasm_f32x4_add(a, wasm_f32x4_mul(t, slope)));
    }
#else
    for (u32 i = 0; i < FrameSamples; ++i) {
        const double x = (phase + i * step) / OutputRate;
        const auto index = static_cast<u32>(x);
        const float t = static_cast<float>(x - index);
        const float* p = in + index;
        const float delta = p[1] - p[0];
        float slope = delta;
        if (cubic) {
            const float m0 = (p[1] - p[-1]) * 0.5f, m1 = (p[2] - p[0]) * 0.5f;
            slope = m0 + t * (3 * delta - (2 * m0 + m1) + t * (m0 + m1 - 2 * delta));
        }
        out[i] = p[0] + t * slope;
    }
#endif
}

}  // namespace

Result Decode(VoiceState& voice, GuestMemory memory, Scratch& scratch) {
    const auto& p = voice.param;
    Coefficients coefficients{};
    if (p.format == wire::Format::Adpcm &&
        !memory.read(memory.context, p.coefficients, coefficients.data(), sizeof(coefficients))) return NoMemoryPool;
    const bool bypass = p.decoding_flags & 2;
    const double phase = bypass ? 0 : voice.phase;
    const double step = bypass ? OutputRate : static_cast<double>(p.sample_rate) * p.pitch;
    const double end = phase + step * FrameSamples;
    const u32 consumed = static_cast<u32>(end / OutputRate);
    const bool direct = phase == 0 && step == OutputRate;
    const bool cubic = p.quality == 1;

    Cursor next = voice.cursor;
    auto result = Pull(p, memory, coefficients, next, scratch, 1, consumed);
    if (result.IsFailure()) return result;
    if (!direct) {
        // Lookahead must not advance guest-visible counts or ADPCM history.
        Cursor preview = next;
        const u32 last = static_cast<u32>((phase + (FrameSamples - 1) * step) / OutputRate);
        const u32 needed = last + (cubic ? 3 : 2);
        if (needed > consumed) {
            result = Pull(p, memory, coefficients, preview, scratch, consumed + 1, needed - consumed);
            if (result.IsFailure()) return result;
        }
    }
    for (u32 c = 0; c < p.channels; ++c) {
        auto& input = scratch.input[c];
        input[0] = voice.previous[c];
        if (direct) std::copy_n(input.begin() + 1, FrameSamples, scratch.channels[c].begin());
        else Resample(input.data() + 1, scratch.channels[c], phase, step, cubic);
        voice.previous[c] = input[consumed];
    }
    voice.cursor = next;
    voice.phase = end - consumed * OutputRate;
    return ResultSuccess;
}

}  // namespace wasmnx::audio::detail
