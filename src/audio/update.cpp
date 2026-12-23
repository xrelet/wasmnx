#include "audio/dsp_internal.hpp"
#include "common/abi.hpp"

namespace wasmnx::audio {

using namespace detail;

namespace {

using Bytes = std::span<const u8>;

class Reader {
public:
    explicit Reader(Bytes data) : remaining_(data) {}

    template <class T>
    bool Read(T& value) {
        static_assert(std::is_trivially_copyable_v<T>);
        if (remaining_.size() < sizeof(T)) return false;
        std::memcpy(&value, remaining_.data(), sizeof(T));
        remaining_ = remaining_.subspan(sizeof(T));
        return true;
    }

    bool Skip(std::size_t n) {
        if (remaining_.size() < n) return false;
        remaining_ = remaining_.subspan(n);
        return true;
    }

    std::size_t Left() const { return remaining_.size(); }

private:
    Bytes remaining_;
};

bool ValidRange(VAddr address, u64 size) {
    return address && address < abi::kVaSize && size && size <= abi::kVaSize - address;
}

bool ValidConfig(const AudioRendererParameterInternal& p) {
    // Limit allocations before computing any byte counts from guest data.
    return (p.sample_rate == OutputRate || p.sample_rate == 32000) &&
           p.sample_count == p.sample_rate / 200 &&
           p.mix_buffer_count && p.mix_buffer_count <= 1024 && p.sub_mix_count <= 256 &&
           p.voice_count <= 1024 && p.effect_count <= 256 && p.sink_count <= 32 &&
           p.splitter_count <= 1024 && p.destination_count <= 4096 &&
           (p.splitter_count == 0) == (p.destination_count == 0) &&
           (p.revision >= Revision(2) || !p.splitter_count) &&
           p.voice_drop_enabled <= 1 && p.rendering_device <= 1 && p.execution_mode <= 1;
}

u64 TotalSize(const UpdateDataHeader& h) {
    return sizeof(h) + u64{h.behavior_size} + h.memory_pools_size + h.voices_size +
           h.voice_resources_size + h.effects_size + h.mixes_size + h.sinks_size +
           h.performance_size + h.splitter_size + h.render_info_size;
}

bool ValidHeader(const UpdateDataHeader& h, const AudioRendererParameterInternal& config,
                 std::size_t size) {
    const std::size_t voice_sz =
        config.revision >= Revision(15) ? sizeof(wire::VoiceV2) : sizeof(wire::Voice);
    return h.revision == config.revision && h.total_size <= size && TotalSize(h) == h.total_size &&
           h.behavior_size == sizeof(wire::Behavior) && !h.render_info_size &&
           h.memory_pools_size == (config.effect_count + 4 * config.voice_count) * sizeof(wire::MemoryPool) &&
           h.voice_resources_size == config.voice_count * sizeof(wire::ChannelResource) &&
           h.voices_size == config.voice_count * voice_sz &&
           h.effects_size == config.effect_count * sizeof(wire::Effect) &&
           h.sinks_size == config.sink_count * sizeof(wire::Sink) && h.performance_size == 0x10 &&
           (config.splitter_count ? h.splitter_size >= sizeof(wire::SplitterHeader) : !h.splitter_size);
}

Result ReadPools(Reader& reader, Graph& graph) {
    for (auto& current : graph.pools) {
        wire::MemoryPool pool{};
        if (!reader.Read(pool) || pool.state > wire::PoolState::Released) return InvalidUpdate;
        if (pool.state != wire::PoolState::RequestAttach && pool.state != wire::PoolState::RequestDetach)
            continue;
        if (!ValidRange(pool.address, pool.size) || ((pool.address | pool.size) & abi::kPageMask))
            return InvalidUpdate;
        if (pool.state == wire::PoolState::RequestAttach) {
            pool.state = wire::PoolState::Attached;
            current = pool;
        } else {
            if (pool.address != current.address || pool.size != current.size) return InvalidUpdate;
            current = {};
            current.state = wire::PoolState::Detached;
        }
    }
    return ResultSuccess;
}

bool ValidFilters(const Filters& filters) {
    return filters[0].enabled <= 1 && filters[1].enabled <= 1;
}

Result CheckWave(wire::WaveBuffer& w, const wire::Voice& voice, const Graph& graph, u32 revision) {
    if (w.looping > 1 || w.end_of_stream > 1 || w.start >= w.end ||
        WaveBytes(voice.format, voice.channels, w.end) > w.size) return InvalidUpdate;
    if (!graph.Mapped(w.address, w.size)) return NoMemoryPool;
    if (revision < Revision(8)) {
        w.loop_count = -1;
        w.loop_start = w.loop_end = 0;
    }
    if (w.looping && (w.loop_count < -1 || ((w.loop_start || w.loop_end) &&
        (w.loop_start >= w.loop_end || WaveBytes(voice.format, voice.channels, w.loop_end) > w.size))))
        return InvalidUpdate;
    if (revision < Revision(2)) w.context = 0;
    if (voice.format == wire::Format::Adpcm && w.context) {
        if (w.context_size < sizeof(wire::AdpcmContext)) return InvalidUpdate;
        if (!graph.Mapped(w.context, w.context_size)) return NoMemoryPool;
    }
    return ResultSuccess;
}

Result UpdateVoice(VoiceState& voice, wire::Voice& p, const Filters& filters, Graph& graph, u32 revision) {
    if (!p.used) {
        voice = {};
        return ResultSuccess;
    }
    if (revision < Revision(2)) p.splitter = wire::NoSplitter;
    if (revision < Revision(5)) p.decoding_flags = p.flush = 0;
    if (revision < Revision(8)) p.quality = 0;
    if (p.used != 1 || p.is_new > 1 || p.play > wire::Play::Pause || p.quality > 2 ||
        !p.channels || p.channels > wire::MaxChannels || !p.sample_rate || p.sample_rate > 384000 ||
        !(p.pitch > 0 && double(p.pitch) * p.sample_rate <= OutputRate * MaxStep) ||
        !GainValid(p.volume) || !ValidFilters(filters) || (p.decoding_flags & ~3u) ||
        p.wave_count > wire::WaveCount || p.wave_index >= wire::WaveCount || p.flush > wire::WaveCount)
        return InvalidUpdate;
    if (!WaveBytes(p.format, p.channels, 1)) return NotSupported;
    if (p.format == wire::Format::Adpcm) {
        if (p.channels != 1 || p.coefficient_size < 16 * sizeof(i16)) return InvalidUpdate;
        if (!graph.Mapped(p.coefficients, p.coefficient_size)) return NoMemoryPool;
    }
    const bool fresh = p.is_new || !voice.param.used;
    if (fresh) {
        voice = {};
        voice.last_volume = p.volume;
    } else if (p.channels != voice.param.channels || p.format != voice.param.format) {
        return InvalidUpdate;
    }
    for (u32 c = 0; c < p.channels; ++c) {
        if (p.resources[c] >= graph.resources.size()) return InvalidUpdate;
        auto& resource = graph.resources[p.resources[c]];
        if (fresh || !resource.initialized) resource.previous = resource.gains;
    }
    auto& cursor = voice.cursor;
    // A client may submit more data in the same update that acknowledges an
    // already drained queue. Walk in FIFO order and skip its stale sent slots.
    // A sent slot behind a pending one cannot have drained: its packet was
    // rejected, so queue it now.
    bool pending = false;
    for (u32 distance = 0; distance < wire::WaveCount; ++distance) {
        const u32 i = (p.wave_index + distance) % wire::WaveCount;
        auto& wave = p.waves[i];
        if (cursor.valid & (1u << i)) {
            // The DSP owns a submitted slot until it is consumed or flushed.
            wave = voice.param.waves[i];
            pending = true;
        } else {
            if (distance >= p.wave_count) continue;
            if (wave.sent > 1) return InvalidUpdate;
            if (wave.sent && !pending) continue;
            pending = true;
            if (!cursor.valid) cursor.index = i;
            cursor.valid |= 1u << i;
        }
        Result result = CheckWave(wave, p, graph, revision);
        if (result.IsFailure()) return result;
    }
    // Queued slots must be contiguous, including across slot 3 -> 0.
    const u32 queued = static_cast<u32>(std::popcount(cursor.valid));
    for (u32 n = 0; n < queued; ++n) {
        if (!(cursor.valid & (1u << ((cursor.index + n) % wire::WaveCount)))) return InvalidUpdate;
    }
    if (p.flush || p.play == wire::Play::Stop) {
        const u32 flush = p.play == wire::Play::Stop ? wire::WaveCount : p.flush;
        for (u32 i = 0; i < flush && (cursor.valid & (1u << cursor.index)); ++i) cursor.Consume();
        if (p.play == wire::Play::Stop) {
            cursor.valid = 0;
            cursor.status.played_samples = 0;
        }
        cursor.adpcm = {};
        voice.phase = 0;
        voice.previous = {};
        voice.history = {};
    }
    voice.param = p;
    voice.filters = filters;
    return ResultSuccess;
}

bool ReadSplitters(Reader& reader, Graph& graph, u32 revision) {
    if (graph.splitters.empty()) return reader.Left() == 0;
    wire::SplitterHeader h{};
    if (!reader.Read(h) || h.magic != h.Magic || h.count > graph.splitters.size() ||
        h.destinations > graph.destinations.size()) return false;
    std::vector<bool> changed(graph.splitters.size());
    u32 links = 0;
    for (u32 i = 0; i < h.count; ++i) {
        wire::Splitter p{};
        if (!reader.Read(p) || p.magic != p.Magic || p.id >= graph.splitters.size() || changed[p.id] ||
            p.count > graph.destinations.size() - links) return false;
        changed[p.id] = true;
        links += p.count;
        auto& ids = graph.splitters[p.id];
        ids.clear();
        const auto limit = revision < Revision(5) ? graph.destinations.size() / graph.splitters.size() : p.count;
        for (u32 j = 0; j < p.count; ++j) {
            u32 id;
            if (!reader.Read(id) || id >= graph.destinations.size()) return false;
            if (j < limit) ids.push_back(id);
        }
        if (!reader.Skip(12)) return false;
    }
    std::vector<bool> linked(graph.destinations.size());
    for (const auto& ids : graph.splitters) {
        for (u32 id : ids) {
            if (linked[id]) return false;
            linked[id] = true;
        }
    }
    changed.assign(graph.destinations.size(), false);
    for (u32 i = 0; i < h.destinations; ++i) {
        wire::SplitterDestination p{};
        Filters filters{};
        u8 used;
        if (!reader.Read(p) || p.magic != p.Magic || p.id >= graph.destinations.size() || changed[p.id])
            return false;
        changed[p.id] = true;
        const bool v2b = revision >= Revision(15);
        const bool extended = revision >= Revision(12);
        if (v2b) {
            std::array<wire::BiquadFilterParameter2, 2> f2{};
            if (!reader.Read(f2)) return false;
            filters = {ToFloatFilter(f2[0]), ToFloatFilter(f2[1])};
            if (!ValidFilters(filters)) return false;
        } else if (extended) {
            std::array<wire::BiquadFilterParameter, 2> f1{};
            if (!reader.Read(f1)) return false;
            filters = {ToFloatFilter(f1[0]), ToFloatFilter(f1[1])};
            if (!ValidFilters(filters)) return false;
        }
        u8 reset_prev = 0;
        if (!reader.Read(used) || used > 1) return false;
        if (extended) {
            if (!reader.Read(reset_prev) || !reader.Skip(10)) return false;
        } else {
            if (!reader.Skip(3)) return false;
        }
        auto& dest = graph.destinations[p.id];
        if (!used || p.destination == wire::NoMix || p.destination == wire::NoSplitter) {
            dest = {};
            continue;
        }
        if (p.destination >= graph.mixes.size() || !std::ranges::all_of(p.mix, GainValid)) return false;
        if (dest.mix != p.destination) dest = {};
        dest.mix = p.destination;
        dest.filters = filters;
        dest.route.gains = p.mix;
        if (!dest.route.initialized || (revision >= Revision(13) && reset_prev != 0)) {
            dest.route.previous = p.mix;
        }
    }
    return reader.Left() < 16;
}

bool ReadMixes(Reader& reader, Graph& graph, const AudioRendererParameterInternal& config) {
    const bool partial = config.revision >= Revision(7);
    u32 count = static_cast<u32>(graph.mixes.size());
    if (partial) {
        wire::MixUpdate header{};
        if (!reader.Read(header) || header.count > count) return false;
        count = header.count;
    }
    if (reader.Left() != count * sizeof(wire::Mix)) return false;
    std::vector<bool> seen(graph.mixes.size());
    for (u32 i = 0; i < count; ++i) {
        wire::Mix p{};
        if (!reader.Read(p) || p.used > 1) return false;
        const u32 id = partial ? p.id : i;
        if (id >= graph.mixes.size() || seen[id]) return false;
        seen[id] = true;
        if (!p.used) {
            graph.mixes[id] = {};
            continue;
        }
        if (p.id != id || !p.buffer_count || p.buffer_count > wire::MaxBuffers ||
            !GainValid(p.volume) || (p.sample_rate != 32000 && p.sample_rate != OutputRate)) return false;
        if (config.revision < Revision(2)) p.splitter = wire::NoSplitter;
        for (u32 row = 0; row < p.buffer_count; ++row) {
            if (!std::ranges::all_of(p.gains[row], GainValid)) return false;
        }
        graph.mixes[id].param = p;
    }
    u32 offset = 0;
    for (auto& mix : graph.mixes) {
        mix.effects.clear();
        mix.offset = offset;
        offset += mix.param.buffer_count;
    }
    return offset <= config.mix_buffer_count;
}

Result ReadSink(const wire::Sink& p, const Graph& graph, Sink& sink) {
    if (!p.used) {
        sink = {};
        return ResultSuccess;
    }
    const auto valid = [&](const auto& data) {
        return p.used == 1 && data.count && data.count <= wire::MaxChannels &&
               std::all_of(data.input, data.input + data.count,
                           [&](u8 index) { return index < graph.mixes[0].param.buffer_count; });
    };
    if (p.type == wire::SinkType::Device) {
        const auto device = Parameters<wire::Device>(p.parameters);
        if (!valid(device) || device.custom_downmix > 1 ||
            (device.custom_downmix && !std::ranges::all_of(device.downmix, GainValid))) return InvalidUpdate;
        sink = {device, 0};
    } else if (p.type == wire::SinkType::Circular) {
        const auto circular = Parameters<wire::Circular>(p.parameters);
        if (!valid(circular) || circular.format != wire::Format::PcmInt16 ||
            circular.size < FrameSamples * 2 * circular.count || circular.size % 2) return InvalidUpdate;
        if (!graph.Mapped(circular.address, circular.size)) return NoMemoryPool;
        auto* old = std::get_if<wire::Circular>(&sink.data);
        if (!old || old->address != circular.address || old->size != circular.size) sink.offset = 0;
        sink.data = circular;
    } else {
        return NotSupported;
    }
    return ResultSuccess;
}

}  // namespace

bool Graph::Mapped(VAddr address, u64 size) const {
    if (!ValidRange(address, size)) return false;
    return force_mapping || std::ranges::any_of(pools, [&](const auto& pool) {
        return pool.state == wire::PoolState::Attached && address >= pool.address &&
               size <= pool.size && address - pool.address <= pool.size - size;
    });
}

Result AudioRendererDsp::Initialize(std::span<const u8> parameters, GuestMemory memory) {
    AudioRendererParameterInternal config{};
    if (parameters.size() != sizeof(config) || !memory.read || !memory.write) return InvalidUpdate;
    std::memcpy(&config, parameters.data(), sizeof(config));
    if ((config.revision & 0x00ffffff) != (Revision(0) & 0x00ffffff) ||
        config.revision < Revision(1) || config.revision > Revision(20)) return NotSupported;
    if (!ValidConfig(config)) return InvalidUpdate;
    auto state = std::make_unique<State>();
    state->config = config;
    state->memory = memory;
    auto& graph = state->graph;
    const u32 pools = 4 * config.voice_count + config.effect_count;
    graph.pools.resize(pools);
    graph.voices.resize(config.voice_count);
    graph.resources.resize(config.voice_count);
    graph.effects.resize(config.effect_count);
    graph.splitters.resize(config.splitter_count);
    graph.destinations.resize(config.destination_count);
    graph.mixes.resize(config.sub_mix_count + 1);
    graph.sinks.resize(config.sink_count);
    state->effects.resize(config.effect_count);
    state->buffers.resize(config.mix_buffer_count);

    auto& h = state->output_header;
    h.revision = config.revision;
    h.memory_pools_size = pools * 0x10;
    h.voices_size = config.voice_count * sizeof(wire::VoiceStatus);
    h.effects_size = config.effect_count * (config.revision >= Revision(9) ? 0x90 : 0x10);
    h.sinks_size = config.sink_count * 0x20;
    h.performance_size = 0x10;
    h.behavior_size = 0xb0;
    h.render_info_size = config.revision >= Revision(5) ? 0x10 : 0;
    h.total_size = static_cast<u32>(TotalSize(h));
    state_ = std::move(state);
    return ResultSuccess;
}

Result AudioRendererDsp::State::Update(Bytes input, std::span<u8> output) {
    Reader reader(input);
    UpdateDataHeader h{};
    wire::Behavior behavior{};
    if (!reader.Read(h) || !ValidHeader(h, config, input.size()) ||
        !reader.Read(behavior) || behavior.revision != config.revision || (behavior.flags & ~1ull))
        return InvalidUpdate;
    if (output.size() < output_header.total_size) return InsufficientBuffer;

    // CPU-side descriptors are staged together. Never partially apply a packet
    // (for example, a pool detach followed by a cyclic dirty mix update).
    Graph next = graph;
    next.force_mapping = behavior.flags & 1;
    auto result = ReadPools(reader, next);
    if (result.IsFailure()) return result;
    // Horizon serializes resources before voices despite the header field order.
    for (auto& resource : next.resources) {
        wire::ChannelResource p{};
        if (!reader.Read(p) || p.used > 1 || !std::ranges::all_of(p.mix, GainValid)) return InvalidUpdate;
        resource.gains = p.mix;
        if (!resource.initialized) resource.previous = p.mix;
    }
    for (auto& voice : next.voices) {
        wire::Voice p{};
        Filters filters{};
        if (config.revision >= Revision(15)) {
            wire::VoiceV2 p2{};
            if (!reader.Read(p2)) return InvalidUpdate;
            p.id = p2.id;
            p.node = p2.node;
            p.is_new = p2.is_new;
            p.used = p2.used;
            p.play = p2.play;
            p.format = p2.format;
            p.sample_rate = p2.sample_rate;
            p.priority = p2.priority;
            p.sorting_order = p2.sorting_order;
            p.channels = p2.channels;
            p.pitch = p2.pitch;
            p.volume = p2.volume;
            p.wave_count = p2.wave_count;
            p.wave_index = p2.wave_index;
            p.coefficients = p2.coefficients;
            p.coefficient_size = p2.coefficient_size;
            p.mix = p2.mix;
            p.splitter = p2.splitter;
            p.waves = p2.waves;
            p.resources = p2.resources;
            p.reset_drop = p2.reset_drop;
            p.flush = p2.flush;
            p.decoding_flags = p2.decoding_flags;
            p.quality = p2.quality;
            filters = {ToFloatFilter(p2.filters[0]), ToFloatFilter(p2.filters[1])};
        } else {
            if (!reader.Read(p)) return InvalidUpdate;
            filters = {ToFloatFilter(p.filters[0]), ToFloatFilter(p.filters[1])};
        }
        result = UpdateVoice(voice, p, filters, next, config.revision);
        if (result.IsFailure()) return result;
    }

    // Effects address the updated mixes, which follow effects in the packet.
    const auto offset = input.size() - reader.Left();
    Reader effect_reader(input.subspan(offset, h.effects_size));
    Reader split_reader(input.subspan(offset + h.effects_size, h.splitter_size));
    Reader mix_reader(input.subspan(offset + h.effects_size + h.splitter_size, h.mixes_size));
    if (h.splitter_size % 16 || !ReadSplitters(split_reader, next, config.revision) ||
        !ReadMixes(mix_reader, next, config)) return InvalidUpdate;
    result = next.Sort();
    if (result.IsFailure()) return result;

    u64 line_samples = 0;
    for (u32 i = 0; i < config.effect_count; ++i) {
        wire::Effect p{};
        if (!effect_reader.Read(p)) return InvalidUpdate;
        auto& effect = next.effects[i];
        // Games may set an effect up before its mix or buffers are ready. That
        // only silences the effect, so voices in the same packet still apply.
        if (ParseEffect(p, next, config.revision, effect).IsFailure()) effect = {};
        if (std::holds_alternative<std::monostate>(effect.data)) continue;
        next.mixes[effect.mix].effects.push_back(i);
        line_samples += u64{effect.delay_samples} * effect.channels;
    }
    if (line_samples > 8 * 1024 * 1024) return InsufficientBuffer;
    for (auto& mix : next.mixes) {
        std::stable_sort(mix.effects.begin(), mix.effects.end(), [&](u32 a, u32 b) {
            return next.effects[a].order < next.effects[b].order;
        });
    }
    Reader sinks(input.subspan(h.total_size - h.performance_size - h.sinks_size, h.sinks_size));
    for (auto& sink : next.sinks) {
        wire::Sink p{};
        if (!sinks.Read(p)) return InvalidUpdate;
        result = ReadSink(p, next, sink);
        if (result.IsFailure()) return result;
    }

    for (u32 i = 0; i < config.effect_count; ++i) {
        const auto& effect = next.effects[i];
        const auto& old = graph.effects[i];
        if (effect.reset || effect.data.index() != old.data.index() || effect.channels != old.channels ||
            effect.delay_samples != old.delay_samples || effect.mix != old.mix) {
            effects[i] = {};
            effects[i].line.resize(effect.delay_samples * effect.channels);
        }
        if (const auto* limiter = std::get_if<wire::LightLimiter>(&effect.data);
            limiter && limiter->reset_statistics) effects[i].statistics = {};
    }
    graph = std::move(next);
    WriteStatus(output.first(output_header.total_size));
    return ResultSuccess;
}

void AudioRendererDsp::State::WriteStatus(std::span<u8> output) const {
    std::ranges::fill(output, u8{});
    std::memcpy(output.data(), &output_header, sizeof(output_header));
    u8* dst = output.data() + sizeof(output_header);
    for (const auto& pool : graph.pools) {
        std::memcpy(dst, &pool.state, sizeof(pool.state));
        dst += 0x10;
    }
    for (const auto& voice : graph.voices) {
        std::memcpy(dst, &voice.cursor.status, sizeof(wire::VoiceStatus));
        dst += sizeof(wire::VoiceStatus);
    }
    for (u32 i = 0; i < config.effect_count; ++i) {
        const auto& effect = graph.effects[i];
        dst[0] = effect.enabled ? 3 : 4;
        if (config.revision >= Revision(9)) {
            if (const auto* limiter = std::get_if<wire::LightLimiter>(&effect.data);
                limiter && limiter->statistics_enabled) {
                std::memcpy(dst + 0x10, &effects[i].statistics, sizeof(LimiterStatistics));
            }
            dst += 0x80;
        }
        dst += 0x10;
    }
    for (const auto& sink : graph.sinks) {
        std::memcpy(dst, &sink.offset, sizeof(sink.offset));
        dst += 0x20;
    }
    // Empty performance history and zero behavior errors precede renderer info.
    dst += output_header.performance_size + output_header.behavior_size;
    if (output_header.render_info_size) std::memcpy(dst, &frames, sizeof(frames));
}

}  // namespace wasmnx::audio
