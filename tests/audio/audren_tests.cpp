#include "fixture.hpp"

#include <thread>

namespace audio_test {

void Revisions() {
    for (u32 revision = 1; revision <= 12; ++revision) {
        Fixture f(revision, 1, 0, 1);
        f.Constant(4096);
        f.Open();
        auto packet = f.Input();
        // Exercise an unaligned IPC buffer and the actual byte values of REV10..12.
        CHECK(packet[0] == 'R' && packet[1] == 'E' && packet[2] == 'V' && packet[3] == '0' + revision);
        CHECK(Read<u32>(packet, 0x3c) == packet.size());
        CHECK(Read<u32>(packet, 0x18) == (revision >= 7 ? 0x950u : 0x930u));
        constexpr u32 VoiceOffset = 0x40 + 0x10 + 5 * 0x20 + 0x70;
        CHECK(packet[VoiceOffset + 11] == 2);
        CHECK(Read<VAddr>(packet, VoiceOffset + 0x60) == Base);
        packet.insert(packet.begin(), 0xaa);
        CHECK(f.dsp.RequestUpdateAudioRenderer(std::span(packet).subspan(1), f.output).IsSuccess());
        const auto h = Read<UpdateDataHeader>(f.output);
        CHECK(h.revision == Revision(revision) && h.total_size == f.output.size());
        CHECK(h.effects_size == (revision >= 9 ? 0x90u : 0x10u));
        CHECK(h.render_info_size == (revision >= 5 ? 0x10u : 0u));
        CHECK(h.memory_pools_size == 0x50 && h.voices_size == 0x10 && h.behavior_size == 0xb0);
        CHECK(h.total_size == 0x180 + h.effects_size + h.render_info_size);
        CHECK(Read<u32>(f.output, 0x40) == 5);
        for (auto sample : f.Render()) Near(sample, 0.125);
        f.voices[0].is_new = 0;
        f.voices[0].waves[0].sent = 1;
        f.Update();
        CHECK(f.Status().played_samples == 240);
        if (revision >= 5) CHECK(Read<u64>(f.output, h.total_size - 16) == 1);
    }
}

void SineAndTransport() {
    Fixture f;
    std::array<i16, 720> pcm;
    for (u32 i = 0; i < pcm.size(); ++i)
        pcm[i] = static_cast<i16>(std::round(26000 * std::sin(i * 2 * std::numbers::pi * 440 / 48000)));
    // PCM starts at an odd address and crosses a guest page.
    f.memory.Put(Base + 4093, pcm);
    auto& v = f.Source(0, Format::PcmInt16, Base + 4093, sizeof(pcm), pcm.size());
    f.Update();
    const auto first = f.Render();
    for (u32 i = 0; i < FrameSamples; ++i) {
        Near(first[2 * i], pcm[i] / 32768.0);
        Near(first[2 * i + 1], first[2 * i]);
    }
    v.play = Play::Pause;
    f.Update();
    for (float sample : f.Render()) Near(sample, 0);
    v.play = Play::Start;
    f.Update();
    CHECK(f.Status().played_samples == 240);
    const auto second = f.Render();
    for (u32 i = 0; i < FrameSamples; ++i) Near(second[2 * i], pcm[i + 240] / 32768.0);
    v.play = Play::Stop;
    f.Update();
    for (float sample : f.Render()) Near(sample, 0);
    f.Update();
    CHECK(f.Status().consumed == 1 && f.Status().played_samples == 0);
}

void QueueAndLoops() {
    Fixture f;
    const i8 pcm[] = {16, 32, -64, 127, -128};
    f.memory.Put(Base, pcm);
    auto& v = f.Source(0, Format::PcmInt8, Base, sizeof(pcm), 5);
    v.wave_index = 3;
    v.wave_count = 2;
    auto& first = v.waves[3];
    first = v.waves[0];
    first.end = 4;
    first.looping = 1;
    first.loop_start = 1;
    first.loop_end = 3;
    first.loop_count = 2;
    v.waves[0].start = 4;
    v.waves[0].end_of_stream = 1;
    f.Update();
    const auto frame = f.Render();
    const i8 expected[] = {16, 32, -64, 127, 32, -64, 32, -64, -128};
    for (u32 i = 0; i < FrameSamples; ++i) Near(frame[2 * i], i < 9 ? expected[i] / 128.0 : 0);
    f.Update();
    CHECK(f.Status().consumed == 2 && f.Status().played_samples == 0);
    for (auto sample : f.Render()) Near(sample, 0);  // sent slots are not requeued

    v.wave_index = 1;
    v.waves[1] = first;
    v.waves[1].sent = 0;
    v.waves[1].loop_count = -1;
    v.waves[2] = v.waves[0];
    v.waves[2].sent = 0;
    v.flush = 1;
    f.Update();
    Near(f.Render()[0], -1);
    f.Update();
    CHECK(f.Status().consumed == 4);

    // The guest has not yet retired slot 2 when it appends slot 3.
    v.wave_index = 2;
    v.wave_count = 2;
    v.waves[3].sent = 0;
    f.Update();
    Near(f.Render()[0], 0.125);
    f.Update();
    CHECK(f.Status().consumed == 5);
}

void Adpcm() {
    Fixture f;
    const u8 encoded[10] = {0x11, 0x12, 0xf8, 0, 0, 0, 0, 0, 0x0f, 0x78};
    const i16 coefficients[16] = {0, 0, 2048, -1024};
    f.memory.Put(Base, encoded);
    f.memory.Put(Base + 32, coefficients);
    f.memory.Put(Base + 64, AdpcmContext{0, 10, 4});
    auto& v = f.Source(0, Format::Adpcm, Base, sizeof(encoded), 16);
    v.coefficients = Base + 32;
    v.coefficient_size = sizeof(coefficients);
    v.waves[0].context = Base + 64;
    v.waves[0].context_size = 6;
    f.Update();
    const auto frame = f.Render();
    // predictor 1, scale 2, both history taps, negative nibbles, then saturation
    const int expected[] = {10, 9, 2, -18, -19, -10, 0, 5, 5, 3, 1, 0, 0, 0, 32767, -32768};
    for (u32 i = 0; i < 16; ++i) Near(frame[2 * i], expected[i] / 32768.0);
    Near(frame[32], 0);
    f.Update();
    CHECK(f.Status().consumed == 1 && f.Status().played_samples == 16);
}

void Resampling() {
    for (u32 quality : {0, 1}) {
        Fixture f;
        constexpr double Frequency = 440;
        std::array<float, 1200> pcm;
        for (u32 i = 0; i < pcm.size(); ++i)
            pcm[i] = static_cast<float>(std::sin(i * 2 * std::numbers::pi * Frequency / 44100));
        f.memory.Put(Base, pcm);
        auto& v = f.Source(0, Format::PcmFloat, Base, sizeof(pcm), pcm.size());
        v.sample_rate = 44100;
        v.quality = quality;
        f.Update();
        for (u32 j = 0; j < 4; ++j) {
            const auto frame = f.Render();
            for (u32 i = 0; i < FrameSamples; ++i) {
                const u32 n = j * FrameSamples + i;
                if (quality == 1 && n == 1) continue;  // no pre-roll before sample zero
                const auto expected = std::sin(n * 2 * std::numbers::pi * Frequency / 48000);
                Near(frame[i * 2], expected, quality == 1 ? 5e-6 : 5e-4);
            }
            f.Update();
            CHECK(f.Status().played_samples == (j + 1) * 441 / 2);
        }
    }

    Fixture f;
    const i16 pcm[4] = {0, 8192, 16384, 24576};
    f.memory.Put(Base, pcm);
    auto& v = f.Source(0, Format::PcmInt16, Base, sizeof(pcm), 2);
    v.sample_rate = 24000;
    v.wave_count = 2;
    v.waves[1] = v.waves[0];
    v.waves[1].start = 2;
    v.waves[1].end = 4;
    f.Update();
    const auto frame = f.Render();
    for (u32 i = 0; i < 7; ++i) Near(frame[2 * i], i * 0.125);
    f.Update();
    CHECK(f.Status().consumed == 2);
}

void MultiVoiceAndRamp() {
    Fixture f(12, 2);
    f.Constant(8192);
    auto& second = f.Constant(16384, 1);
    f.resources[1].mix[1] = -0.5f;
    f.Update();
    auto frame = f.Render();
    Near(frame[0], 0.75);
    Near(frame[1], 0);
    second.volume = 0;
    f.resources[0].mix[1] = 0;
    f.mixes.clear();  // revision 7+ can omit unchanged mixes
    f.Update();
    frame = f.Render();
    for (u32 i = 0; i < FrameSamples; ++i) {
        const double t = i / 240.0;
        Near(frame[2 * i], 0.75 - 0.5 * t);
        Near(frame[2 * i + 1], 0);
    }
    frame = f.Render();
    Near(frame[0], 0.25);
    Near(frame[1], 0);
}

void StereoAndFilters() {
    Fixture f(12, 2);
    const float samples[] = {0.5f, -0.25f, 0.0f, 0.25f};
    f.memory.Put(Base, samples);
    auto& v = f.Source(0, Format::PcmFloat, Base, sizeof(samples), 2);
    v.channels = 2;
    v.resources[1] = 1;
    v.filters[0] = {1, 0, {8192, 0, 0}, {8192, 0}};
    v.filters[1] = {1, 0, {16384, 4096, 0}, {0, 0}};
    f.resources[0].mix[1] = f.resources[1].mix[0] = 0;
    f.Update();
    auto frame = f.Render();
    Near(frame[0], 0.25);
    Near(frame[1], -0.125);
    Near(frame[2], 0.1875);
    Near(frame[3], 0.03125);
    Near(frame[4], 0.09375);
    f.Update();
    CHECK(f.Status().played_samples == 2);
}

void RoutingAndCycles() {
    Fixture f(12, 1, 2);
    f.Constant(16384).mix = 1;
    auto& upstream = f.mixes[1];
    upstream.destination = 2;
    upstream.gains[0][0] = 0;
    upstream.gains[1][0] = -1;
    upstream.volume = 0.5f;
    f.mixes[2].volume = 0.25f;
    f.Update();
    const auto frame = f.Render();
    Near(frame[0], -0.0625);
    Near(frame[1], 0.0625);

    f.mixes = {f.mixes[2]};
    f.mixes[0].destination = 1;
    f.voices[0].volume = 0;
    const auto original = f.output;
    CHECK(f.dsp.RequestUpdateAudioRenderer(f.Input(), f.output) == CycleDetected);
    CHECK(f.output == original);
    CHECK(f.Render() == frame);

    f.mixes[0].destination = 0;
    f.mixes[0].volume = 1;
    f.voices[0].volume = 1;
    f.Update();
    CHECK(f.Status().played_samples == 480);
    Near(f.Render()[0], -0.25);
}

void Splitters() {
    for (u32 rev : {2, 5, 11, 12}) {
        Fixture f(rev, 1, 1);
        f.config.splitter_count = 1;
        f.config.destination_count = 2;
        auto& v = f.Constant(16384);
        v.mix = NoMix;
        v.splitter = 0;
        f.mixes[1].volume = 0.5f;
        auto& packet = f.splitter;
        Append(packet, SplitterHeader{SplitterHeader::Magic, 1, 2, {}});
        Append(packet, Splitter{Splitter::Magic, 0, 48000, 2});
        Append(packet, 1u);
        Append(packet, 0u);
        packet.resize(packet.size() + 12);
        for (u32 i = 0; i < 2; ++i) {
            SplitterDestination dest{SplitterDestination::Magic, i, {}, i};
            dest.mix[i] = 0.75f;
            Append(packet, dest);
            if (rev >= 12) {
                Append(packet, BiquadFilterParameter{1, 0, {8192, 0, 0}, {}});
                Append(packet, BiquadFilterParameter{});
            }
            Append(packet, 1u);
            if (rev >= 12) Append(packet, u64{0});
        }
        packet.resize((packet.size() + 15) & ~std::size_t{15});
        f.Update();
        const auto frame = f.Render();
        Near(frame[0], rev == 12 ? 0.1875 : 0.375);
        Near(frame[1], frame[0] * 0.5);

        packet[0] = 0;
        CHECK(f.dsp.RequestUpdateAudioRenderer(f.Input(), f.output) == InvalidUpdate);
        packet.clear();
        Append(packet, SplitterHeader{SplitterHeader::Magic, 0, 0, {}});
        f.Update();
        CHECK(f.Render() == frame);
        f.mixes[1].destination = NoMix;
        f.mixes[1].splitter = 0;
        CHECK(f.dsp.RequestUpdateAudioRenderer(f.Input(), f.output) == CycleDetected);
    }
}

void DelayAndMixer() {
    Fixture f(12, 1, 0, 2);
    f.memory.Put(Base, i16{16384});
    f.Source(0, Format::PcmInt16, Base, 2, 1);
    f.resources[0].mix[1] = 0;
    BufferMixer mixer{};
    mixer.output[0] = 1;
    mixer.gains[0] = 0.5f;
    mixer.count = 1;
    f.SetEffect(0, EffectType::BufferMixer, mixer);
    f.effects[0].order = 1;
    Delay delay{};
    delay.channels = delay.max_channels = 1;
    delay.ms = delay.max_ms = 5;
    delay.sample_rate = 48000 * 16384;
    delay.in_gain = delay.out_gain = 16384;
    delay.feedback = 8192;
    f.SetEffect(1, EffectType::Delay, delay);
    f.effects[1].order = 0;
    f.Update();
    for (float sample : f.Render()) Near(sample, 0);
    f.Update();  // do not lose the delayed impulse when parameters are resent
    const auto frame = f.Render();
    Near(frame[0], 0.5);
    Near(frame[1], 0.25);
    for (u32 i = 2; i < frame.size(); ++i) Near(frame[i], 0);
    Near(f.Render()[0], 0.25);
    f.effects[1].is_new = 1;
    f.Update();
    Near(f.Render()[0], 0);
}

void Limiter() {
    Fixture f(9, 1, 0, 1);
    f.Constant(24576);
    LightLimiter limiter{};
    limiter.channels = limiter.max_channels = 1;
    limiter.input[0] = limiter.output[0] = 1;
    limiter.attack = limiter.release = 1;
    limiter.in_gain = limiter.out_gain = 1;
    limiter.threshold = 0.375f;
    limiter.delay_samples = limiter.max_delay_samples = 2;
    limiter.statistics_enabled = 1;
    f.SetEffect(0, EffectType::LightLimiter, limiter);
    f.Update();
    const auto frame = f.Render();
    Near(frame[0], 0.75);
    Near(frame[1], 0);
    Near(frame[3], 0);
    Near(frame[5], 0.375);
    f.Update();
    constexpr u32 StatusOffset = 0x40 + 5 * 0x10 + 0x10;
    CHECK(f.output[StatusOffset] == 3);
    Near(Read<float>(f.output, StatusOffset + 0x10), 0.75);
    Near(Read<float>(f.output, StatusOffset + 0x28), 0.5);
    limiter.reset_statistics = 1;
    SetParameters(f.effects[0], limiter);
    f.effects[0].enabled = 0;
    f.Update();
    CHECK(f.output[StatusOffset] == 4);
    Near(Read<float>(f.output, StatusOffset + 0x10), 0);
    Near(Read<float>(f.output, StatusOffset + 0x28), 1);
    Near(f.Render()[1], 0.75);
}

void AuxAndCapture() {
    Fixture f(12, 1, 0, 1, 2);
    f.Constant(8192);
    Aux aux{};
    aux.channels = aux.max_channels = 1;
    aux.output[0] = 1;
    aux.capacity = 256;
    aux.send_info = Base + 4096;
    aux.return_info = Base + 8192;
    f.memory.Put(aux.send_info + 0x44, 250u);
    f.memory.Put(aux.return_info + 0x40, 252u);
    f.memory.Put(aux.return_info + 0x80 + 252 * 4, i32{-16384});
    f.memory.Put(aux.return_info + 0x80, i32{12288});
    f.SetEffect(0, EffectType::Aux, aux);
    Circular circular{};
    circular.address = Base + 12288;
    circular.count = 2;
    circular.input[1] = 1;
    circular.size = 1024;
    circular.sample_count = 240;
    circular.format = Format::PcmInt16;
    f.sinks[1].type = SinkType::Circular;
    f.sinks[1].used = 1;
    SetParameters(f.sinks[1], circular);
    f.Update();
    const auto frame = f.Render();
    Near(frame[0], 0.25);
    Near(frame[1], -0.5);
    Near(frame[9], 0.375);
    CHECK(f.memory.Get<u32>(aux.send_info + 0x44) == 234);
    CHECK(f.memory.Get<u32>(aux.return_info + 0x40) == 236);
    CHECK(f.memory.Get<u32>(aux.return_info + 0x4c) == 240);
    CHECK(f.memory.Get<i32>(aux.send_info + 0x80) == 8192);
    CHECK(f.memory.Get<i32>(aux.send_info + 0x80 + 255 * 4) == 8192);
    CHECK(f.memory.Get<i16>(circular.address) == 8192);
    CHECK(f.memory.Get<i16>(circular.address + 480) == -16384);
    f.effects[0].enabled = 0;
    f.Update();
    Near(f.Render()[1], 0.25);
    CHECK(f.memory.Get<u32>(aux.send_info + 0x44) == 0);
    CHECK(f.memory.Get<i16>(circular.address + 480) == 8192);
}

void InvalidPackets() {
    Fixture f;
    std::array<i16, 480> pcm;
    for (u32 i = 0; i < pcm.size(); ++i) pcm[i] = static_cast<i16>(i);
    f.memory.Put(Base, pcm);
    auto& v = f.Source(0, Format::PcmInt16, Base, sizeof(pcm), pcm.size());
    const auto memory = GuestMemory::Bind(f.memory);
    CHECK(f.dsp.Initialize(Bytes(f.config).first(0x33), memory) == InvalidUpdate);
    for (u32 invalid : {Revision(0), Revision(21), 0x31000000u}) {
        auto config = f.config;
        config.revision = invalid;
        CHECK(f.dsp.Initialize(Bytes(config), memory) == NotSupported);
    }
    auto config = f.config;
    config.voice_count = 0xffffffffu;
    CHECK(f.dsp.Initialize(Bytes(config), memory) == InvalidUpdate);
    f.Update();
    const auto initial = f.output;
    Near(f.Render()[0], 0);
    const auto good = f.Input();
    CHECK(f.dsp.RequestUpdateAudioRenderer(good, std::span(f.output).first(f.output.size() - 1)) ==
          InsufficientBuffer);
    for (u32 length = 0; length < good.size(); ++length)
        CHECK(f.dsp.RequestUpdateAudioRenderer(std::span(good).first(length), f.output) == InvalidUpdate);
    for (u32 offset : {0, 4, 8, 12, 16, 20, 24, 28, 32, 36, 40, 60, 64}) {
        auto packet = good;
        Store(packet, offset, 0xffffffffu);
        CHECK(f.dsp.RequestUpdateAudioRenderer(packet, f.output) == InvalidUpdate);
    }

    v.is_new = 1;
    v.waves[0].sent = 0;
    v.waves[0].end = 481;
    CHECK(f.dsp.RequestUpdateAudioRenderer(f.Input(), f.output) == InvalidUpdate);
    v.waves[0].end = 480;
    v.waves[0].address = ~u64{0};
    CHECK(f.dsp.RequestUpdateAudioRenderer(f.Input(), f.output) == NoMemoryPool);
    v.waves[0].address = Base;
    v.pitch = std::numeric_limits<float>::quiet_NaN();
    CHECK(f.dsp.RequestUpdateAudioRenderer(f.Input(), f.output) == InvalidUpdate);
    v.pitch = 1;
    f.mixes[0].buffer_count = 25;
    CHECK(f.dsp.RequestUpdateAudioRenderer(f.Input(), f.output) == InvalidUpdate);
    f.mixes[0].buffer_count = 2;
    f.pools[0].state = PoolState::RequestDetach;
    CHECK(f.dsp.RequestUpdateAudioRenderer(f.Input(), f.output) == NoMemoryPool);
    CHECK(f.output == initial);
    Near(f.Render()[0], 240 / 32768.0);
    v.used = 0;
    f.Update();
    CHECK(Read<u32>(f.output, 0x40) == 3);
}

void EarlyRoutes() {
    // An effect and a voice may refer to a submix the game has not set up yet.
    Fixture f(12, 2, 1, 1);
    f.Constant(8192);
    f.Constant(16384, 1).mix = 1;
    f.mixes[1].used = 0;
    f.effects[0].type = EffectType::Delay;
    f.effects[0].enabled = 1;
    f.effects[0].mix = 1;
    f.Update();
    Near(f.Render()[0], 0.25);
    f.Update();
    CHECK(f.Status().played_samples == 240);
}

void RejectedUpdateKeepsStream() {
    Fixture f;
    std::array<i16, 240> chunk;
    for (u32 i = 0; i < 4; ++i) {
        chunk.fill(static_cast<i16>(4096 * (i + 1)));
        f.memory.Put(Base + i * sizeof(chunk), chunk);
    }
    auto& v = f.Source(0, Format::PcmInt16, Base, sizeof(chunk), 240);
    v.wave_count = 2;
    for (u32 i = 1; i < 4; ++i) {
        v.waves[i] = v.waves[0];
        v.waves[i].address = Base + i * sizeof(chunk);
    }
    f.Update();
    // The packet that submits the third chunk is rejected as a whole.
    v.is_new = 0;
    v.waves[0].sent = v.waves[1].sent = 1;
    v.wave_count = 3;
    v.pitch = 0;
    CHECK(f.dsp.RequestUpdateAudioRenderer(f.Input(), f.output) == InvalidUpdate);
    f.dsp.WriteStatus(f.output);
    CHECK(f.Status().consumed == 0);
    Near(f.Render()[0], 0.125);
    f.dsp.WriteStatus(f.output);
    CHECK(f.Status().consumed == 1);
    // The game marks that chunk as sent, and it still plays in order.
    v.pitch = 1;
    v.waves[2].sent = 1;
    v.wave_index = 1;
    f.Update();
    for (u32 i = 1; i < 4; ++i) {
        Near(f.Render()[0], 0.125 * (i + 1));
        f.Update();
        CHECK(f.Status().consumed == i + 1);
    }
}

void GuestMemoryFailures() {
    Fixture f;
    f.Constant(4096);
    f.Update();
    f.memory.bytes.clear();
    StereoFrame frame;
    CHECK(f.dsp.RenderFrame(frame) == NoMemoryPool);
    for (auto sample : frame) Near(sample, 0);
    f.memory.bytes.resize(PoolSize);
    f.memory.Put(Base, i16{-16384});
    f.Update();
    CHECK(f.Status().played_samples == 0);
    Near(f.Render()[0], -0.5);

    // Force mapping skips the pool lookup, never the guest memory callback.
    Fixture force;
    force.Constant(1024);
    force.Open();
    force.pools[0] = {};
    auto input = force.Input();
    CHECK(force.dsp.RequestUpdateAudioRenderer(input, force.output) == NoMemoryPool);
    Store(input, 0x48, u64{1});
    CHECK(force.dsp.RequestUpdateAudioRenderer(input, force.output).IsSuccess());
    Near(force.Render()[0], 0.03125);
}

void RingWrap() {
    SharedAudioRing ring;
    CHECK(ring.capacity == 8192);
    std::vector<float> full(2 * (ring.Capacity - 1));
    for (u32 i = 0; i < full.size(); ++i) full[i] = static_cast<float>(i);
    CHECK(!ring.TryWrite(std::span(full).first(3)));
    CHECK(ring.TryWrite(full));
    CHECK(!ring.TryWrite(std::span(full).first(2)));
    std::vector<float> drain(full.size() - 4);
    CHECK(ring.Read(drain) == ring.Capacity - 3);
    CHECK(std::equal(drain.begin(), drain.end(), full.begin()));
    StereoFrame input;
    for (u32 i = 0; i < input.size(); ++i) input[i] = -float(i + 1);
    CHECK(ring.TryWrite(input));
    CHECK(ring.write == 239 && ring.read == 8189);
    std::array<float, 512> received;
    received.fill(1);
    CHECK(ring.Read(received) == 242);
    CHECK(std::equal(full.end() - 4, full.end(), received.begin()));
    CHECK(std::equal(input.begin(), input.end(), received.begin() + 4));
    for (u32 i = 484; i < received.size(); ++i) Near(received[i], 0);
    CHECK(ring.underruns == 1 && ring.read == ring.write);

    Fixture f;
    f.Constant(16384);
    f.Update();
    CHECK(f.dsp.RenderFrame(ring).IsSuccess());
    std::array<float, 256> quantum;
    CHECK(ring.Read(quantum) == 128);
    for (float sample : quantum) Near(sample, 0.5);
    CHECK(ring.Read(quantum) == 112);
    for (u32 i = 0; i < quantum.size(); ++i) Near(quantum[i], i < 224 ? 0.5 : 0);
    CHECK(ring.TryWrite(full));
    CHECK(f.dsp.RenderFrame(ring) == InsufficientBuffer);
    f.Update();
    CHECK(f.Status().played_samples == 480);
}

void RingConcurrency() {
    SharedAudioRing ring;
    constexpr u32 Total = 1000 * FrameSamples;
    std::thread producer([&] {
        StereoFrame frame;
        for (u32 i = 0; i < Total; i += FrameSamples) {
            for (u32 j = 0; j < FrameSamples; ++j) {
                frame[2 * j] = static_cast<float>(i + j);
                frame[2 * j + 1] = -frame[2 * j];
            }
            while (!ring.TryWrite(frame)) std::this_thread::yield();
        }
    });
    std::array<float, 256> quantum;
    u32 next = 0;
    while (next < Total) {
        const auto count = ring.Read(quantum);
        if (!count) std::this_thread::yield();
        for (u32 j = 0; j < count; ++j) {
            Near(quantum[2 * j], next);
            Near(quantum[2 * j + 1], -double(next));
            ++next;
        }
    }
    producer.join();
}

void AdpcmContinuity() {
    Fixture f;
    std::array<u8, 8 * 32> data;
    data.fill(0x11); // +1 residual
    for (u32 i = 0; i < data.size(); i += 8) data[i] = 0;
    const i16 coefficients[16] = {2048, 0}; // previous sample + residual
    f.memory.Put(Base, data);
    f.memory.Put(Base + 512, coefficients);
    auto& v = f.Source(0, Format::Adpcm, Base, data.size(), 14 * 32);
    v.coefficients = Base + 512;
    v.coefficient_size = sizeof(coefficients);
    v.sample_rate = 44100;
    v.quality = 1;
    f.Update();
    StereoFrame frame;
    f.memory.Put(Base + 8, u8{0x80}); // invalid predictor must not consume any samples
    CHECK(f.dsp.RenderFrame(frame) == InvalidUpdate);
    for (auto sample : frame) Near(sample, 0);
    f.memory.Put(Base + 8, u8{0});
    f.Update();
    CHECK(f.Status().played_samples == 0);
    for (u32 j = 0; j < 2; ++j) {
        frame = f.Render();
        for (u32 i = 0; i < FrameSamples; ++i) {
            const double n = (i + j * 240) * 44100.0 / 48000;
            Near(frame[2 * i], (n + 1) / 32768, 1e-7);
        }
        f.Update();
    }
    CHECK(f.Status().played_samples == 441);
}

void PitchAndBypass() {
    Fixture f;
    const i16 samples[] = {0, 4096, 8192, 12288, 16384, 20480, 24576};
    f.memory.Put(Base, samples);
    auto& v = f.Source(0, Format::PcmInt16, Base, sizeof(samples), 7);
    v.waves[0].looping = 1;
    v.waves[0].loop_count = -1;
    v.pitch = 2;
    v.decoding_flags = 1;
    f.Update();
    const auto fast = f.Render();
    for (u32 i = 0; i < FrameSamples; ++i) Near(fast[i * 2], (i * 2 % 7) * 0.125);
    v.decoding_flags = 2;
    f.Update();
    CHECK(f.Status().played_samples == 480 % 7);
    const auto bypass = f.Render();
    for (u32 i = 0; i < FrameSamples; ++i) Near(bypass[i * 2], ((480 + i) % 7) * 0.125);
    f.Update();
    CHECK(f.Status().played_samples == 480 % 7 + 240);
}

void SurroundOutput() {
    Fixture f(12, 6);
    f.config.mix_buffer_count = f.mixes[0].buffer_count = 6;
    const float samples[] = {0.25f, -0.5f, 0.125f, 0.5f, -0.25f, 0.25f};
    f.memory.Put(Base, samples);
    auto& v = f.Source(0, Format::PcmFloat, Base, sizeof(samples), 1);
    v.channels = 6;
    Device device{};
    device.count = 6;
    for (u32 c = 0; c < 6; ++c) {
        v.resources[c] = device.input[c] = c;
        f.resources[c].mix.fill(0);
        f.resources[c].mix[c] = 1;
    }
    SetParameters(f.sinks[0], device);
    f.Update();
    const auto out = f.Render();
    Near(out[0], 0.25 + 0.707 * (0.125 - 0.25) + 0.251 * 0.5);
    Near(out[1], -0.5 + 0.707 * (0.125 + 0.25) + 0.251 * 0.5);
}

}  // namespace audio_test

int main() {
    using namespace audio_test;
    std::puts("Revisions");
    Revisions();
    std::puts("SineAndTransport");
    SineAndTransport();
    std::puts("QueueAndLoops");
    QueueAndLoops();
    std::puts("Adpcm");
    Adpcm();
    std::puts("Resampling");
    Resampling();
    std::puts("MultiVoiceAndRamp");
    MultiVoiceAndRamp();
    std::puts("StereoAndFilters");
    StereoAndFilters();
    std::puts("RoutingAndCycles");
    RoutingAndCycles();
    std::puts("Splitters");
    Splitters();
    std::puts("DelayAndMixer");
    DelayAndMixer();
    std::puts("Limiter");
    Limiter();
    std::puts("AuxAndCapture");
    AuxAndCapture();
    std::puts("InvalidPackets");
    InvalidPackets();
    std::puts("EarlyRoutes");
    EarlyRoutes();
    std::puts("RejectedUpdateKeepsStream");
    RejectedUpdateKeepsStream();
    std::puts("GuestMemoryFailures");
    GuestMemoryFailures();
    std::puts("RingWrap");
    RingWrap();
    std::puts("RingConcurrency");
    RingConcurrency();
    std::puts("AdpcmContinuity");
    AdpcmContinuity();
    std::puts("PitchAndBypass");
    PitchAndBypass();
    std::puts("SurroundOutput");
    SurroundOutput();
    std::puts("All audren DSP tests passed");
}
