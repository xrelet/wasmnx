#pragma once

#include <memory>

#include "audio/audren_parameters.hpp"
#include "audio/shared_audio_ring.hpp"

namespace wasmnx::audio {

inline constexpr u32 OutputRate = 48000;
inline constexpr u32 FrameSamples = 240;
using StereoFrame = std::array<float, FrameSamples * 2>;

inline constexpr Result InvalidUpdate{153, 41};
inline constexpr Result NoMemoryPool{153, 42};
inline constexpr Result CycleDetected{153, 43};
inline constexpr Result InsufficientBuffer{153, 4};
inline constexpr Result NotSupported{153, 513};

// Non-owning adapter for the runtime's page-aware guest memory. Callbacks
// must reject inaccessible ranges and remain valid for the renderer lifetime.
struct GuestMemory {
    void* context;
    bool (*read)(void*, VAddr, void*, u64);
    bool (*write)(void*, VAddr, const void*, u64);

    template <class T>
    static GuestMemory Bind(T& memory) {
        return {&memory,
                [](void* m, VAddr a, void* p, u64 n) { return static_cast<T*>(m)->ReadBytes(a, p, n); },
                [](void* m, VAddr a, const void* p, u64 n) { return static_cast<T*>(m)->WriteBytes(a, p, n); }};
    }
};

// One instance per audren:u session. Serialize calls on the renderer thread.
// Only the consumer of SharedAudioRing runs concurrently.
class AudioRendererDsp {
public:
    AudioRendererDsp();
    ~AudioRendererDsp();

    [[nodiscard]] Result Initialize(std::span<const u8> parameters, GuestMemory memory);
    [[nodiscard]] u32 OutputSize() const;
    // Status describes completed frames. Malformed updates leave the last
    // valid graph, playback cursors and output packet untouched.
    [[nodiscard]] Result RequestUpdateAudioRenderer(std::span<const u8> input, std::span<u8> output);
    // Writes the status of the last valid update, for replying to a rejected one.
    void WriteStatus(std::span<u8> output) const;
    // Render one 5 ms frame. A failure silences only the voice or effect that
    // caused it: the frame is still valid and every other voice has advanced.
    // The ring overload drops a whole frame and returns InsufficientBuffer on
    // overflow, while the guest audio clock keeps running.
    [[nodiscard]] Result RenderFrame(StereoFrame& output);
    [[nodiscard]] Result RenderFrame(SharedAudioRing& ring);

private:
    struct State;
    std::unique_ptr<State> state_;
};

}  // namespace wasmnx::audio
