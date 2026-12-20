#pragma once

#include <array>
#include <bit>
#include <cstddef>

#include "common/types.hpp"

namespace wasmnx::audio {

// The revision is a little-endian REV0 word plus the revision in the high byte.
// In particular, revision 10 is "REV:", not a five-character string.
constexpr u32 Revision(u32 number) { return 0x30564552u + (number << 24); }

struct AudioRendererParameterInternal {
    u32 sample_rate, sample_count, mix_buffer_count, sub_mix_count;
    u32 voice_count, sink_count, effect_count, performance_frames;
    u8 voice_drop_enabled, reserved, rendering_device, execution_mode;
    u32 splitter_count, destination_count, external_context_size, revision;
};

struct UpdateDataHeader {
    u32 revision, behavior_size, memory_pools_size, voices_size, voice_resources_size;
    u32 effects_size, mixes_size, sinks_size, performance_size, splitter_size, render_info_size;
    u32 reserved[4], total_size;
};

static_assert(std::endian::native == std::endian::little);
static_assert(sizeof(AudioRendererParameterInternal) == 0x34);
static_assert(offsetof(AudioRendererParameterInternal, revision) == 0x30);
static_assert(sizeof(UpdateDataHeader) == 0x40);

// Wire records have natural alignment in local storage. Always copy them from
// the IPC packet, whose base and variable-length sections may be unaligned.
namespace wire {

constexpr u32 NoMix = 0x7fffffffu;
constexpr u32 NoSplitter = 0xffffffffu;
constexpr u32 MaxChannels = 6;
constexpr u32 MaxBuffers = 24;
constexpr u32 WaveCount = 4;
using Gains = std::array<float, MaxBuffers>;

enum class Format : u8 { PcmInt8 = 1, PcmInt16 = 2, PcmFloat = 5, Adpcm = 6 };
enum class Play : u8 { Start, Stop, Pause };
enum class PoolState : u32 { Invalid, New, RequestDetach, Detached, RequestAttach, Attached, Released };
enum class EffectType : u8 { None, BufferMixer, Aux, Delay, Reverb, Reverb3d, Biquad, LightLimiter };
enum class SinkType : u8 { None, Device, Circular };

struct Behavior {
    u32 revision, padding;
    u64 flags;
};

struct MemoryPool {
    VAddr address;
    u64 size;
    PoolState state;
    u32 reserved[3];
};

struct ChannelResource {
    u32 id;
    Gains mix;
    u8 used, reserved[11];
};

struct BiquadFilterParameter {
    u8 enabled, reserved;
    i16 numerator[3], denominator[2];  // signed Q14
};

struct BiquadFilterParameter2 {
    u8 enabled, reserved[3];
    float numerator[3], denominator[2];
};

struct AdpcmContext {
    i16 predictor_scale, history0, history1;
};

struct WaveBuffer {
    VAddr address;
    u64 size;
    u32 start, end;  // sample frames, exclusive end
    u8 looping, end_of_stream, sent, reserved;
    i32 loop_count;
    VAddr context;
    u64 context_size;
    u32 loop_start, loop_end;
};

struct Voice {
    u32 id, node;
    u8 is_new, used;
    Play play;
    Format format;
    u32 sample_rate, priority, sorting_order, channels;
    float pitch, volume;
    std::array<BiquadFilterParameter, 2> filters;
    u32 wave_count, wave_index, reserved;
    VAddr coefficients;
    u64 coefficient_size;
    u32 mix, splitter;
    std::array<WaveBuffer, WaveCount> waves;
    std::array<u32, MaxChannels> resources;
    u8 reset_drop, flush;
    u16 padding, decoding_flags;
    u8 quality, reserved2[17];
};

struct VoiceV2 {
    u32 id, node;
    u8 is_new, used;
    Play play;
    Format format;
    u32 sample_rate, priority, sorting_order, channels;
    float pitch, volume;
    std::array<BiquadFilterParameter2, 2> filters;
    u32 wave_count, wave_index, reserved;
    VAddr coefficients;
    u64 coefficient_size;
    u32 mix, splitter;
    std::array<WaveBuffer, WaveCount> waves;
    std::array<u32, MaxChannels> resources;
    u8 reset_drop, flush;
    u16 padding;
    u8 decoding_flags, reserved3, quality, reserved4;
    u32 external_context, external_context_size, reserved5, reserved6;
};

struct VoiceStatus {
    u64 played_samples;
    u32 consumed;
    u8 dropped, reserved[3];
};

struct MixUpdate {
    u32 magic, count, reserved[6];
};

struct Mix {
    float volume;
    u32 sample_rate, buffer_count;
    u8 used, dirty;
    u16 padding;
    u32 id, effect_count, node, reserved[2];
    std::array<Gains, MaxBuffers> gains;
    u32 destination, splitter, reserved2;
};

struct SplitterHeader {
    static constexpr u32 Magic = 0x48444e53;
    u32 magic, count, destinations, reserved[5];
};

struct Splitter {
    static constexpr u32 Magic = 0x49444e53;
    u32 magic, id, sample_rate, count;  // followed by count u32 ids and 12 padding bytes
};

struct SplitterDestination {
    static constexpr u32 Magic = 0x44444e53;
    u32 magic, id;
    Gains mix;
    u32 destination;
};

struct Effect {
    EffectType type;
    u8 is_new, enabled, reserved;
    u32 mix;
    VAddr work_buffer;
    u64 work_size;
    u32 order, padding;
    std::array<u8, 0xa0> parameters;
};

struct BufferMixer {
    u8 input[MaxBuffers], output[MaxBuffers];
    Gains gains;
    u32 count;
};

struct Aux {
    u8 input[MaxBuffers], output[MaxBuffers];
    u32 channels, sample_rate, capacity, max_channels;
    VAddr send_info, send_storage, return_info, return_storage;
    u32 sample_size, total_sample_count, sample_count;
};

struct Delay {
    u8 input[MaxChannels], output[MaxChannels];
    u16 max_channels, channels;
    u32 max_ms, ms, sample_rate, in_gain, feedback, out_gain, dry_gain, spread, low_pass;
    u8 state;
};

struct LightLimiter {
    u8 input[MaxChannels], output[MaxChannels];
    u16 max_channels, channels;
    u32 sample_rate, max_lookahead, attack_time, release_time, lookahead;
    float attack, release, threshold, in_gain, out_gain;
    u32 delay_samples, max_delay_samples;
    u8 state, statistics_enabled, reset_statistics, reserved;
};

struct Sink {
    SinkType type;
    u8 used;
    u16 magic;
    u32 node, reserved[6];
    std::array<u8, 0x120> parameters;
};

struct Device {
    u8 name[256];
    u32 count;
    u8 input[MaxChannels], reserved, custom_downmix;
    float downmix[4];
};

struct Circular {
    VAddr address;
    u32 size, count, sample_count, read_offset;
    Format format;
    u8 reserved[3], input[MaxChannels], padding[2];
};

static_assert(sizeof(Behavior) == 0x10 && sizeof(MemoryPool) == 0x20);
static_assert(sizeof(ChannelResource) == 0x70 && sizeof(BiquadFilterParameter) == 0xc &&
              sizeof(BiquadFilterParameter2) == 0x18);
static_assert(sizeof(AdpcmContext) == 6 && sizeof(WaveBuffer) == 0x38);
static_assert(sizeof(Voice) == 0x170 && offsetof(Voice, waves) == 0x60);
static_assert(sizeof(VoiceV2) == 0x188 && offsetof(VoiceV2, waves) == 0x78 &&
              offsetof(VoiceV2, decoding_flags) == 0x174);
static_assert(offsetof(Voice, decoding_flags) == 0x15c && sizeof(VoiceStatus) == 0x10);
static_assert(sizeof(Mix) == 0x930 && offsetof(Mix, gains) == 0x24);
static_assert(sizeof(SplitterDestination) == 0x6c);
static_assert(sizeof(Effect) == 0xc0 && offsetof(Effect, parameters) == 0x20);
static_assert(sizeof(BufferMixer) == 0x94 && offsetof(Aux, send_info) == 0x40);
static_assert(offsetof(Delay, state) == 0x34 && sizeof(LightLimiter) == 0x44);
static_assert(sizeof(Sink) == 0x140 && sizeof(Device) == 0x11c);
static_assert(offsetof(Circular, input) == 0x1c);

}  // namespace wire
}  // namespace wasmnx::audio
