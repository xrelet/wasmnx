#include "audio/dsp_internal.hpp"

namespace wasmnx::audio::detail {

namespace {

void Downmix(const wire::Device& device, std::span<Block> mix, StereoFrame& output) {
    constexpr float Default[] = {1, 0.707f, 0.251f, 0.707f};
    const auto* gain = device.custom_downmix ? device.downmix : Default;
    for (u32 i = 0; i < FrameSamples; ++i) {
        const auto channel = [&](u32 c) { return mix[device.input[c]][i]; };
        for (u32 side = 0; side < 2; ++side) {
            float sample = channel(device.count == 1 ? 0 : side);
            if (device.count > 2) {
                sample *= gain[0];
                if (device.count != 4) sample += channel(2) * gain[1];
                if (device.count == 6) sample += channel(3) * gain[2];
                if (device.count >= 4) sample += channel(device.count - 2 + side) * gain[3];
            }
            output[2 * i + side] += sample;
        }
    }
}

bool Capture(const wire::Circular& p, u32& offset, std::span<Block> mix, GuestMemory memory) {
    // Circular sinks are planar PCM16, unlike the interleaved device ring.
    std::array<i16, FrameSamples> channel;
    for (u32 c = 0; c < p.count; ++c) {
        for (u32 i = 0; i < FrameSamples; ++i) {
            const float sample = Clamp(mix[p.input[c]][i]) * 32768;
            channel[i] = static_cast<i16>(std::min(32767.0f, std::round(sample)));
        }
        const u32 first = std::min<u32>(sizeof(channel), p.size - offset);
        if (!memory.write(memory.context, p.address + offset, channel.data(), first)) return false;
        if (first < sizeof(channel) &&
            !memory.write(memory.context, p.address, channel.data() + first / 2, sizeof(channel) - first))
            return false;
        offset = static_cast<u32>((offset + sizeof(channel)) % p.size);
    }
    return true;
}

}  // namespace

bool Output(Sink& sink, std::span<Block> mix, GuestMemory memory, StereoFrame& output) {
    if (const auto* device = std::get_if<wire::Device>(&sink.data)) Downmix(*device, mix, output);
    if (const auto* circular = std::get_if<wire::Circular>(&sink.data))
        return Capture(*circular, sink.offset, mix, memory);
    return true;
}

}  // namespace wasmnx::audio::detail
