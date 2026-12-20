#pragma once

#include <algorithm>
#include <cmath>
#include <cstring>
#include <type_traits>
#include <variant>

#include "audio/audren_dsp.hpp"

namespace wasmnx::audio::detail {

struct FloatFilter {
    u8 enabled{};
    float a0{}, a1{}, a2{}, b1{}, b2{};
};

using Block = std::array<float, FrameSamples>;
using Filters = std::array<FloatFilter, 2>;
constexpr u32 MaxStep = 16;

inline FloatFilter ToFloatFilter(const wire::BiquadFilterParameter& p) {
    constexpr float kScale = 1.0f / 16384.0f;
    return FloatFilter{
        p.enabled,
        p.numerator[0] * kScale,
        p.numerator[1] * kScale,
        p.numerator[2] * kScale,
        p.denominator[0] * kScale,
        p.denominator[1] * kScale,
    };
}

inline FloatFilter ToFloatFilter(const wire::BiquadFilterParameter2& p) {
    return FloatFilter{
        p.enabled,
        p.numerator[0],
        p.numerator[1],
        p.numerator[2],
        p.denominator[0],
        p.denominator[1],
    };
}

template <class T, std::size_t N>
T Parameters(const std::array<u8, N>& bytes) {
    static_assert(sizeof(T) <= N && std::is_trivially_copyable_v<T>);
    T result;
    std::memcpy(&result, bytes.data(), sizeof(T));
    return result;
}

inline bool GainValid(float value) { return std::abs(value) <= 128.0f; }
inline float Clean(float value) { return std::isfinite(value) ? value : 0.0f; }
inline float Clamp(float value) { return std::clamp(Clean(value), -1.0f, 1.0f); }

struct FilterHistory {
    float x1{}, x2{}, y1{}, y2{};
};
using Histories = std::array<FilterHistory, 2>;

void Filter(Block& samples, const Filters& filters, Histories& history);
void Gain(Block& samples, float start, float end);
void Mix(Block& destination, const Block& source, float start, float end);

struct Cursor {
    u32 index{}, valid{}, offset{}, loops{};
    wire::VoiceStatus status{};
    wire::AdpcmContext adpcm{};

    void Consume();
};

struct VoiceState {
    wire::Voice param{};
    Filters filters{};
    Cursor cursor{};
    double phase{};  // fractional source sample in units of 1 / OutputRate
    float last_volume{};
    std::array<float, wire::MaxChannels> previous{};
    std::array<Histories, wire::MaxChannels> history{};
};

struct Scratch {
    // One past sample and two samples of lookahead for Catmull-Rom interpolation.
    std::array<std::array<float, FrameSamples * MaxStep + 4>, wire::MaxChannels> input{};
    std::array<Block, wire::MaxChannels> channels{};
};

Result Decode(VoiceState& voice, GuestMemory memory, Scratch& scratch);
u64 WaveBytes(wire::Format format, u32 channels, u32 end);

struct Route {
    wire::Gains gains{}, previous{};
    bool initialized{};
};

struct Destination {
    u32 mix{wire::NoMix};
    Route route;
    Filters filters{};
    Histories history{};
};

struct MixState {
    wire::Mix param{};
    u32 offset{};
    std::vector<u32> effects;
};

struct Effect {
    u32 mix{}, order{};
    bool enabled{}, reset{};
    std::variant<std::monostate, wire::BufferMixer, wire::Aux, wire::Delay, wire::LightLimiter> data;
    u32 delay_samples{}, channels{};
};

struct LimiterStatistics {
    std::array<float, wire::MaxChannels> peak{};
    std::array<float, wire::MaxChannels> minimum{1, 1, 1, 1, 1, 1};
};

struct EffectState {
    std::vector<float> line;
    u32 position{};
    std::array<float, wire::MaxChannels> filter{};
    std::array<float, wire::MaxChannels> gain{1, 1, 1, 1, 1, 1};
    LimiterStatistics statistics;
};

struct Sink {
    std::variant<std::monostate, wire::Device, wire::Circular> data;
    u32 offset{};
};

struct Graph {
    std::vector<wire::MemoryPool> pools;
    std::vector<VoiceState> voices;
    std::vector<Route> resources;
    std::vector<Effect> effects;
    std::vector<std::vector<u32>> splitters;
    std::vector<Destination> destinations;
    std::vector<MixState> mixes;
    std::vector<u32> order;
    std::vector<Sink> sinks;
    bool force_mapping{};

    bool Mapped(VAddr address, u64 size) const;
    Result Sort();
};

Result ParseEffect(const wire::Effect& input, const Graph& graph, u32 revision, Effect& effect);
bool ProcessEffect(const Effect& effect, EffectState& state, std::span<Block> mix, GuestMemory memory);
bool Output(Sink& sink, std::span<Block> mix, GuestMemory memory, StereoFrame& output);

}  // namespace wasmnx::audio::detail

namespace wasmnx::audio {

struct AudioRendererDsp::State {
    AudioRendererParameterInternal config{};
    GuestMemory memory{};
    UpdateDataHeader output_header{};
    detail::Graph graph;
    // Large, persistent working buffers are never copied during a packet update.
    std::vector<detail::EffectState> effects;
    std::vector<detail::Block> buffers;
    detail::Scratch scratch;
    u64 frames{};

    Result Update(std::span<const u8> input, std::span<u8> output);
    void WriteStatus(std::span<u8> output) const;
    Result Render(StereoFrame& output);
    std::span<detail::Block> Buffers(u32 mix);
    void RouteSplit(u32 splitter, u32 channel, u32 channels, const detail::Block& source);
};

}  // namespace wasmnx::audio
