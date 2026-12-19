#pragma once

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <numbers>

#include "audio/audren_dsp.hpp"

namespace audio_test {

using namespace wasmnx;
using namespace wasmnx::audio;
using namespace wasmnx::audio::wire;

#ifdef __EMSCRIPTEN__
static_assert(sizeof(void*) == 8);
#if !defined(__wasm_simd128__) || !defined(__wasm_atomics__) || !defined(__wasm_relaxed_simd__)
#error Audio tests need memory64, SIMD128, relaxed SIMD and shared-memory atomics
#endif
#endif

#define CHECK(expression) do { if (!(expression)) { \
    std::fprintf(stderr, "%s:%d: %s failed\n", __FILE__, __LINE__, #expression); \
    std::abort(); \
} } while (false)

inline void Near(float actual, double expected, double tolerance = 1e-6) {
    if (!(std::abs(actual - expected) <= tolerance)) {
        std::fprintf(stderr, "expected %.9f, got %.9f (tolerance %.9f)\n", expected, actual, tolerance);
        std::abort();
    }
}

using Packet = std::vector<u8>;
constexpr VAddr Base = 0x400000000ull;
constexpr u32 PoolSize = 0x20000;

struct Memory {
    Packet bytes = Packet(PoolSize);

    bool ReadBytes(VAddr a, void* dst, u64 n) const {
        if (a < Base || n > bytes.size() || a - Base > bytes.size() - n) return false;
        std::memcpy(dst, bytes.data() + (a - Base), n);
        return true;
    }

    bool WriteBytes(VAddr a, const void* src, u64 n) {
        if (a < Base || n > bytes.size() || a - Base > bytes.size() - n) return false;
        std::memcpy(bytes.data() + (a - Base), src, n);
        return true;
    }

    template <class T>
    void Put(VAddr a, const T& value) {
        static_assert(std::is_trivially_copyable_v<T>);
        CHECK(WriteBytes(a, &value, sizeof(value)));
    }

    template <class T>
    T Get(VAddr a) const {
        T result;
        CHECK(ReadBytes(a, &result, sizeof(result)));
        return result;
    }
};

template <class T>
std::span<const u8> Bytes(const T& value) {
    static_assert(std::is_trivially_copyable_v<T>);
    return {reinterpret_cast<const u8*>(&value), sizeof(T)};
}

template <class T>
void Append(Packet& packet, const T& value) {
    const auto data = Bytes(value);
    packet.insert(packet.end(), data.begin(), data.end());
}

template <class T>
T Read(const Packet& packet, u32 offset = 0) {
    T value;
    CHECK(offset + sizeof(value) <= packet.size());
    std::memcpy(&value, packet.data() + offset, sizeof(value));
    return value;
}

template <class T>
void Store(Packet& packet, u32 offset, const T& value) {
    CHECK(offset + sizeof(value) <= packet.size());
    std::memcpy(packet.data() + offset, &value, sizeof(value));
}

template <class Record, class Data>
void SetParameters(Record& record, const Data& data) {
    CHECK(sizeof(data) <= record.parameters.size());
    std::memcpy(record.parameters.data(), &data, sizeof(data));
}

struct Fixture {
    Memory memory;
    AudioRendererDsp dsp;
    AudioRendererParameterInternal config{};
    std::vector<MemoryPool> pools;
    std::vector<Voice> voices;
    std::vector<ChannelResource> resources;
    std::vector<Mix> mixes;
    std::vector<Effect> effects;
    std::vector<Sink> sinks;
    Packet splitter, output;

    explicit Fixture(u32 rev = 12, u32 channels = 1, u32 submixes = 0, u32 fx = 0, u32 devices = 1)
        : pools(4 * channels + fx), voices(channels), resources(channels), mixes(submixes + 1),
          effects(fx), sinks(devices) {
        config.revision = Revision(rev);
        config.sample_rate = 48000;
        config.sample_count = 240;
        config.voice_count = channels;
        config.mix_buffer_count = 2 * (submixes + 1);
        config.sub_mix_count = submixes;
        config.sink_count = devices;
        config.effect_count = fx;
        pools[0] = {Base, PoolSize, PoolState::RequestAttach, {}};
        for (u32 i = 0; i < channels; ++i) {
            resources[i].id = i;
            resources[i].used = 1;
            resources[i].mix[0] = resources[i].mix[1] = 1;
        }
        for (u32 i = 0; i <= submixes; ++i) {
            auto& m = mixes[i];
            m.id = i;
            m.used = m.dirty = 1;
            m.buffer_count = 2;
            m.sample_rate = 48000;
            m.volume = 1;
            m.destination = i ? 0 : NoMix;
            m.splitter = NoSplitter;
            m.gains[0][0] = m.gains[1][1] = 1;
        }
        if (devices) {
            Device device{};
            device.count = 2;
            device.input[1] = 1;
            sinks[0].type = SinkType::Device;
            sinks[0].used = 1;
            sinks[0].magic = 0xcafe;
            SetParameters(sinks[0], device);
        }
    }

    Voice& Source(u32 id, Format format, VAddr address, u64 size, u32 end) {
        auto& v = voices.at(id);
        v.id = id;
        v.used = v.is_new = 1;
        v.channels = v.wave_count = 1;
        v.pitch = v.volume = 1;
        v.resources[0] = id;
        v.sample_rate = 48000;
        v.splitter = NoSplitter;
        v.format = format;
        v.waves[0].address = address;
        v.waves[0].size = size;
        v.waves[0].end = end;
        return v;
    }

    Voice& Constant(i16 value, u32 id = 0) {
        const auto address = Base + id * 32;
        memory.Put(address, value);
        auto& v = Source(id, Format::PcmInt16, address, sizeof(value), 1);
        v.waves[0].looping = 1;
        v.waves[0].loop_count = -1;
        return v;
    }

    template <class T>
    void SetEffect(u32 index, EffectType type, const T& data) {
        auto& effect = effects.at(index);
        effect.type = type;
        effect.enabled = effect.is_new = 1;
        effect.order = index;
        SetParameters(effect, data);
    }

    // Specify section lengths independently from the renderer. The guest
    // declaration order differs from both its input and its output order.
    Packet Input() const {
        UpdateDataHeader h{};
        h.revision = config.revision;
        h.behavior_size = 0x10;
        h.memory_pools_size = pools.size() * 0x20;
        h.voice_resources_size = resources.size() * 0x70;
        h.voices_size = voices.size() * 0x170;
        h.effects_size = effects.size() * 0xc0;
        h.splitter_size = splitter.size();
        h.mixes_size = mixes.size() * 0x930;
        h.sinks_size = sinks.size() * 0x140;
        h.performance_size = 0x10;
        Packet packet(0x40);
        Append(packet, Behavior{config.revision, 0, 0});
        for (const auto& pool : pools) Append(packet, pool);
        for (const auto& resource : resources) Append(packet, resource);
        for (const auto& voice : voices) Append(packet, voice);
        for (const auto& effect : effects) Append(packet, effect);
        packet.insert(packet.end(), splitter.begin(), splitter.end());
        if (config.revision >= Revision(7)) {
            Append(packet, MixUpdate{0, static_cast<u32>(mixes.size()), {}});
            h.mixes_size += 0x20;
        }
        for (const auto& mix : mixes) Append(packet, mix);
        for (const auto& sink : sinks) Append(packet, sink);
        packet.resize(packet.size() + 0x10);
        h.total_size = packet.size();
        Store(packet, 0, h);
        return packet;
    }

    void Open() {
        CHECK(dsp.Initialize(Bytes(config), GuestMemory::Bind(memory)).IsSuccess());
        output.resize(dsp.OutputSize());
    }

    void Update() {
        if (output.empty()) Open();
        const auto result = dsp.RequestUpdateAudioRenderer(Input(), output);
        if (result.IsFailure()) std::fprintf(stderr, "update failed with description %u\n", result.Description());
        CHECK(result.IsSuccess());
        for (auto& v : voices) {
            v.is_new = v.flush = 0;
            for (auto& wave : v.waves) if (wave.size) wave.sent = 1;
        }
        for (auto& p : pools) if (p.state == PoolState::RequestAttach) p.state = PoolState::Attached;
        for (auto& e : effects) e.is_new = 0;
    }

    VoiceStatus Status(u32 id = 0) const {
        return Read<VoiceStatus>(output, 0x40 + pools.size() * 0x10 + id * 0x10);
    }

    StereoFrame Render() {
        StereoFrame result;
        CHECK(dsp.RenderFrame(result).IsSuccess());
        return result;
    }
};

}  // namespace audio_test
