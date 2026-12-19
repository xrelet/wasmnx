#include "audio/dsp_internal.hpp"

namespace wasmnx::audio::detail {

namespace {

constexpr float FromQ14(u32 gain) { return static_cast<float>(gain) / 16384; }

bool ValidChannels(u32 count) {
    return count == 1 || count == 2 || count == 4 || count == 6;
}

template <class T>
bool CheckChannels(T& p, u32 buffers, u32 revision) {
    if (!ValidChannels(p.channels) || !ValidChannels(p.max_channels) || p.channels > p.max_channels)
        return false;
    for (u32 i = 0; i < p.channels; ++i) {
        if (p.input[i] >= buffers || p.output[i] >= buffers) return false;
    }
    // REV11 standardized the order to L, R, C, LFE, SL, SR.
    if (revision < Revision(11) && p.channels == 6) {
        for (u32 i = 2; i < 4; ++i) {
            std::swap(p.input[i], p.input[i + 2]);
            std::swap(p.output[i], p.output[i + 2]);
        }
    }
    return true;
}

template <class T>
void Bypass(const T& p, std::span<Block> mix) {
    for (u32 i = 0; i < FrameSamples; ++i) {
        float values[wire::MaxBuffers];
        for (u32 c = 0; c < p.channels; ++c) values[c] = mix[p.input[c]][i];
        for (u32 c = 0; c < p.channels; ++c) mix[p.output[c]][i] = values[c];
    }
}

using Channels = std::array<float, wire::MaxChannels>;

Channels Spread(const Channels& taps, u32 count, float spread) {
    Channels result = taps;
    if (count < 2 || spread == 0) return result;
    for (u32 c = 0; c < count; ++c) {
        float neighbors;
        if (count == 2) {
            neighbors = taps[1 - c];
        } else if (count == 4) {
            neighbors = (taps[c ^ 1] + taps[c ^ 2]) * 0.5f;
        } else {
            // Centre feeds L/R, surrounds feed their front and opposite surround.
            constexpr u8 Adjacent[6][2] = {{2, 4}, {2, 5}, {0, 1}, {3, 3}, {0, 5}, {1, 4}};
            neighbors = (taps[Adjacent[c][0]] + taps[Adjacent[c][1]]) * 0.5f;
        }
        result[c] += spread * (neighbors - taps[c]);
    }
    return result;
}

void Delay(const wire::Delay& p, EffectState& state, std::span<Block> mix) {
    const float low_pass = 0.95f * FromQ14(p.low_pass);
    const float feedback = FromQ14(p.feedback);
    const float spread = FromQ14(p.spread);
    const float in = FromQ14(p.in_gain), wet = FromQ14(p.out_gain), dry = FromQ14(p.dry_gain);
    for (u32 i = 0; i < FrameSamples; ++i) {
        Channels input{}, taps{};
        for (u32 c = 0; c < p.channels; ++c) {
            input[c] = mix[p.input[c]][i];
            taps[c] = state.line[state.position + c];
        }
        const auto distributed = Spread(taps, p.channels, spread);
        for (u32 c = 0; c < p.channels; ++c) {
            const bool isolated = p.channels == 1 || (p.channels == 6 && c == 3);
            const float delayed = distributed[c] * feedback * (isolated ? 1.0f : 0.98f);
            const float value = input[c] * in + delayed;
            state.filter[c] = Clean(value + low_pass * (state.filter[c] - value));
            state.line[state.position + c] = state.filter[c];
            mix[p.output[c]][i] = input[c] * dry + taps[c] * wet;
        }
        state.position += p.channels;
        if (state.position == state.line.size()) state.position = 0;
    }
}

void Limit(const wire::LightLimiter& p, EffectState& state, std::span<Block> mix) {
    for (u32 i = 0; i < FrameSamples; ++i) {
        Channels input{};
        for (u32 c = 0; c < p.channels; ++c) input[c] = mix[p.input[c]][i] * p.in_gain;
        for (u32 c = 0; c < p.channels; ++c) {
            const float peak = std::abs(input[c]);
            auto& detector = state.filter[c];
            detector += (peak > detector ? p.attack : p.release) * (peak - detector);
            const float target = detector > p.threshold ? p.threshold / detector : 1;
            auto& gain = state.gain[c];
            gain += (gain > target ? p.attack : p.release) * (target - gain);
            float sample = input[c];
            if (p.delay_samples) std::swap(sample, state.line[state.position + c]);
            mix[p.output[c]][i] = sample * gain * p.out_gain;
            if (p.statistics_enabled) {
                auto& stats = state.statistics;
                stats.peak[c] = std::max(stats.peak[c], peak);
                stats.minimum[c] = std::min(stats.minimum[c], gain);
            }
        }
        state.position += p.channels;
        if (state.position >= state.line.size()) state.position = 0;
    }
}

struct AuxInfo {
    u32 read, write, lost, total;
};

// Guest and DSP own separate cache lines at offsets 0 and 0x40. PCM follows
// the two headers, in blocks of signed 32-bit samples at PCM16 amplitude.
bool TransferAux(const wire::Aux& p, bool enabled, bool send, std::span<Block> mix, GuestMemory memory) {
    const VAddr header = send ? p.send_info : p.return_info;
    AuxInfo cpu{}, dsp{};
    if (!memory.read(memory.context, header, &cpu, sizeof(cpu)) ||
        !memory.read(memory.context, header + 0x40, &dsp, sizeof(dsp))) return false;
    if (!enabled) {
        dsp.read = dsp.write = dsp.total = 0;
    } else {
        u32& offset = send ? dsp.write : dsp.read;
        if (offset >= p.capacity) return false;
        for (u32 c = 0; c < p.channels; ++c) {
            std::array<i32, FrameSamples> samples;
            if (send) {
                for (u32 i = 0; i < FrameSamples; ++i) {
                    const double pcm = double(Clean(mix[p.input[c]][i])) * 32768;
                    samples[i] = static_cast<i32>(std::clamp(pcm, -2147483648.0, 2147483647.0));
                }
            }
            u32 done = 0;
            while (done < FrameSamples) {
                const u32 n = std::min(FrameSamples - done, p.capacity - offset);
                const VAddr addr = header + 0x80 + u64{offset} * sizeof(i32);
                const bool ok = send ? memory.write(memory.context, addr, samples.data() + done, n * sizeof(i32))
                                     : memory.read(memory.context, addr, samples.data() + done, n * sizeof(i32));
                if (!ok) return false;
                done += n;
                offset = (offset + n) % p.capacity;
            }
            if (!send) {
                for (u32 i = 0; i < FrameSamples; ++i)
                    mix[p.output[c]][i] = static_cast<float>(samples[i]) / 32768;
            }
        }
        const auto increment = [&](u32 value, u32 base) {
            const u32 updated = value + FrameSamples * p.channels;
            return updated - base < value - base ? base - 1 : updated;
        };
        if (dsp.total - cpu.total >= p.capacity) dsp.lost = increment(dsp.lost, cpu.lost);
        dsp.total = increment(dsp.total, cpu.total);
    }
    return memory.write(memory.context, header + 0x40, &dsp, sizeof(dsp));
}

}  // namespace

Result ParseEffect(const wire::Effect& input, const Graph& graph, u32 revision, Effect& effect) {
    effect = {};
    if (input.type == wire::EffectType::None || input.mix == wire::NoMix) return ResultSuccess;
    if (input.mix >= graph.mixes.size() || !graph.mixes[input.mix].param.used ||
        input.enabled > 1 || input.is_new > 1) return InvalidUpdate;
    const u32 buffers = graph.mixes[input.mix].param.buffer_count;
    effect.mix = input.mix;
    effect.order = input.order;
    effect.enabled = input.enabled;
    effect.reset = input.is_new;
    switch (input.type) {
    case wire::EffectType::BufferMixer: {
        const auto p = Parameters<wire::BufferMixer>(input.parameters);
        if (p.count > wire::MaxBuffers) return InvalidUpdate;
        for (u32 i = 0; i < p.count; ++i) {
            if (p.input[i] >= buffers || p.output[i] >= buffers || !GainValid(p.gains[i])) return InvalidUpdate;
        }
        effect.data = p;
        break;
    }
    case wire::EffectType::Aux: {
        const auto p = Parameters<wire::Aux>(input.parameters);
        if (!p.channels || p.channels > wire::MaxBuffers || p.capacity < FrameSamples * p.channels)
            return InvalidUpdate;
        for (u32 i = 0; i < p.channels; ++i) {
            if (p.input[i] >= buffers || p.output[i] >= buffers) return InvalidUpdate;
        }
        const u64 size = 0x80 + u64{p.capacity} * sizeof(i32);
        if (!graph.Mapped(p.send_info, size) || !graph.Mapped(p.return_info, size)) return NoMemoryPool;
        effect.data = p;
        break;
    }
    case wire::EffectType::Delay: {
        auto p = Parameters<wire::Delay>(input.parameters);
        if (!CheckChannels(p, buffers, revision) || p.ms > p.max_ms || p.ms > 10000 ||
            p.in_gain > 16384 || p.feedback > 16384 || p.dry_gain > 16384 ||
            p.out_gain > 16384 || p.spread > 16384 || p.low_pass > 16384) return InvalidUpdate;
        effect.delay_samples = std::max(1u, p.ms * (OutputRate / 1000));
        effect.channels = p.channels;
        effect.data = p;
        break;
    }
    case wire::EffectType::LightLimiter: {
        auto p = Parameters<wire::LightLimiter>(input.parameters);
        if (!CheckChannels(p, buffers, revision) || !(p.attack >= 0 && p.attack <= 1) ||
            !(p.release >= 0 && p.release <= 1) || !(p.threshold >= 0 && p.threshold <= 1) ||
            !GainValid(p.in_gain) || !GainValid(p.out_gain) || p.delay_samples > p.max_delay_samples ||
            p.delay_samples > OutputRate || p.statistics_enabled > 1 || p.reset_statistics > 1)
            return InvalidUpdate;
        effect.delay_samples = p.delay_samples;
        effect.channels = p.channels;
        effect.data = p;
        break;
    }
    default:
        return NotSupported;
    }
    return ResultSuccess;
}

bool ProcessEffect(const Effect& effect, EffectState& state, std::span<Block> mix, GuestMemory memory) {
    if (const auto* mixer = std::get_if<wire::BufferMixer>(&effect.data)) {
        if (effect.enabled) {
            for (u32 i = 0; i < mixer->count; ++i)
                Mix(mix[mixer->output[i]], mix[mixer->input[i]], mixer->gains[i], mixer->gains[i]);
        }
    } else if (const auto* delay = std::get_if<wire::Delay>(&effect.data)) {
        if (effect.enabled) Delay(*delay, state, mix);
        else Bypass(*delay, mix);
    } else if (const auto* limiter = std::get_if<wire::LightLimiter>(&effect.data)) {
        if (effect.enabled) Limit(*limiter, state, mix);
        else Bypass(*limiter, mix);
    } else if (const auto* aux = std::get_if<wire::Aux>(&effect.data)) {
        if (!effect.enabled) Bypass(*aux, mix);
        return TransferAux(*aux, effect.enabled, true, mix, memory) &&
               TransferAux(*aux, effect.enabled, false, mix, memory);
    }
    return true;
}

}  // namespace wasmnx::audio::detail
