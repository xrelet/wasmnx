#include "audio/dsp_internal.hpp"

namespace wasmnx::audio {

using namespace detail;

// Each splitter destination routes one source channel. Count parallel edges
// individually so a stereo pair feeding a shared submix is a single DAG.
Result Graph::Sort() {
    std::vector<std::vector<u32>> edges(mixes.size());
    std::vector<u32> incoming(mixes.size());
    const auto active = [&](u32 id) { return id < mixes.size() && mixes[id].param.used; };
    // A route into an unused mix is silent: that mix has no buffers to add to.
    const auto route = [&](u32 source, u32 mix, u32 splitter) {
        auto connect = [&](u32 target) {
            if (source != wire::NoMix && active(target)) {
                edges[source].push_back(target);
                ++incoming[target];
            }
        };
        if (mix != wire::NoMix) {
            if (mix >= mixes.size()) return false;
            connect(mix);
        } else if (splitter != wire::NoSplitter) {
            if (splitter >= splitters.size()) return false;
            for (u32 id : splitters[splitter]) {
                const u32 target = destinations[id].mix;
                if (target != wire::NoMix) connect(target);
            }
        }
        return true;
    };
    for (const auto& v : voices) {
        if (v.param.used && !route(wire::NoMix, v.param.mix, v.param.splitter)) return InvalidUpdate;
    }
    for (u32 id = 1; id < mixes.size(); ++id) {
        const auto& m = mixes[id].param;
        if (m.used && !route(id, m.destination, m.splitter)) return InvalidUpdate;
    }

    order.clear();
    u32 count = 0;
    for (u32 id = 0; id < mixes.size(); ++id) {
        if (!active(id)) continue;
        ++count;
        if (!incoming[id]) order.push_back(id);
    }
    for (std::size_t next = 0; next < order.size(); ++next) {
        for (u32 target : edges[order[next]]) {
            if (!--incoming[target]) order.push_back(target);
        }
    }
    return order.size() == count ? ResultSuccess : CycleDetected;
}

AudioRendererDsp::AudioRendererDsp() = default;
AudioRendererDsp::~AudioRendererDsp() = default;

u32 AudioRendererDsp::OutputSize() const {
    return state_ ? state_->output_header.total_size : 0;
}

Result AudioRendererDsp::RequestUpdateAudioRenderer(std::span<const u8> input, std::span<u8> output) {
    return state_ ? state_->Update(input, output) : InvalidUpdate;
}

void AudioRendererDsp::WriteStatus(std::span<u8> output) const {
    if (state_ && output.size() >= OutputSize()) state_->WriteStatus(output.first(OutputSize()));
}

Result AudioRendererDsp::RenderFrame(StereoFrame& output) {
    output.fill(0);
    return state_ ? state_->Render(output) : InvalidUpdate;
}

Result AudioRendererDsp::RenderFrame(SharedAudioRing& ring) {
    if (!state_) return InvalidUpdate;
    StereoFrame output;
    const auto result = RenderFrame(output);
    if (!ring.TryWrite(output) && result.IsSuccess()) return InsufficientBuffer;
    return result;
}

std::span<Block> AudioRendererDsp::State::Buffers(u32 mix) {
    const auto& m = graph.mixes[mix];
    return std::span(buffers).subspan(m.offset, m.param.buffer_count);
}

namespace {

void Send(const Block& source, Route& route, std::span<Block> destination) {
    for (u32 i = 0; i < destination.size(); ++i) {
        Mix(destination[i], source, route.previous[i], route.gains[i]);
    }
    route.initialized = true;
}

}  // namespace

void AudioRendererDsp::State::RouteSplit(u32 splitter, u32 channel, u32 channels, const Block& source) {
    if (splitter == wire::NoSplitter) return;
    const auto& ids = graph.splitters[splitter];
    for (u32 i = channel; i < ids.size(); i += channels) {
        auto& dest = graph.destinations[ids[i]];
        if (dest.mix == wire::NoMix) continue;
        Block filtered = source;
        Filter(filtered, dest.filters, dest.history);
        Send(filtered, dest.route, Buffers(dest.mix));
    }
}

Result AudioRendererDsp::State::Render(StereoFrame& output) {
    Result result = ResultSuccess;
    for (auto& buffer : buffers) buffer.fill(0);
    for (auto& voice : graph.voices) {
        const auto& p = voice.param;
        if (!p.used || p.play != wire::Play::Start || !voice.cursor.valid) continue;
        if (const auto decoded = Decode(voice, memory, scratch); decoded.IsFailure()) {
            result = decoded;
            continue;
        }
        for (u32 c = 0; c < p.channels; ++c) {
            auto& channel = scratch.channels[c];
            Filter(channel, voice.filters, voice.history[c]);
            Gain(channel, voice.last_volume, p.volume);
            if (p.mix != wire::NoMix) {
                Send(channel, graph.resources[p.resources[c]], Buffers(p.mix));
            } else {
                RouteSplit(p.splitter, c, p.channels, channel);
            }
        }
        voice.last_volume = p.volume;
    }
    for (u32 id : graph.order) {
        auto& mix = graph.mixes[id];
        const auto& p = mix.param;
        auto source = Buffers(id);
        for (u32 effect : mix.effects) {
            if (!ProcessEffect(graph.effects[effect], effects[effect], source, memory)) result = NoMemoryPool;
        }
        for (u32 c = 0; c < p.buffer_count; ++c) {
            Gain(source[c], p.volume, p.volume);
            if (id == 0) continue;
            if (p.destination == wire::NoMix) {
                RouteSplit(p.splitter, c, p.buffer_count, source[c]);
            } else {
                auto dest = Buffers(p.destination);
                for (u32 j = 0; j < dest.size(); ++j) {
                    const float gain = p.gains[c][j];
                    Mix(dest[j], source[c], gain, gain);
                }
            }
        }
    }
    for (auto& resource : graph.resources) resource.previous = resource.gains;
    for (auto& dest : graph.destinations) dest.route.previous = dest.route.gains;
    for (auto& sink : graph.sinks) {
        if (!Output(sink, Buffers(0), memory, output)) result = NoMemoryPool;
    }
    for (auto& sample : output) sample = Clamp(sample);
    ++frames;
    return result;
}

}  // namespace wasmnx::audio
