#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>

#include "common/types.hpp"

namespace wasmnx::audio {

// Matches audren_sink.ts. Expose the first 16 bytes as Int32Array and the
// sample region as Float32Array. Both counters index stereo frames modulo
// capacity. One slot stays empty to distinguish full from empty.
struct SharedAudioRing {
    static constexpr u32 Capacity = 8192;
    static constexpr u32 Mask = Capacity - 1;
    std::atomic<u32> read{0};
    std::atomic<u32> write{0};
    const u32 capacity = Capacity;
    std::atomic<u32> underruns{0};
    std::array<float, Capacity * 2> samples{};

    // Single producer. Never overwrite unread frames or publish partial blocks.
    bool TryWrite(std::span<const float> stereo) {
        if (stereo.size() % 2 || stereo.size() > Mask * 2) return false;
        const u32 frames = static_cast<u32>(stereo.size() / 2);
        const u32 start = write.load(std::memory_order_relaxed) & Mask;
        const u32 free = (read.load(std::memory_order_acquire) - start - 1) & Mask;
        if (frames > free) return false;
        const u32 first = std::min(frames, Capacity - start) * 2;
        std::copy_n(stereo.begin(), first, samples.begin() + start * 2);
        std::copy(stereo.begin() + first, stereo.end(), samples.begin());
        write.store((start + frames) & Mask, std::memory_order_release);
        return true;
    }

    // Single consumer. Return the number of frames actually consumed.
    u32 Read(std::span<float> stereo) {
        const u32 start = read.load(std::memory_order_relaxed) & Mask;
        const u32 available = (write.load(std::memory_order_acquire) - start) & Mask;
        const u32 frames = static_cast<u32>(std::min<std::size_t>(available, stereo.size() / 2));
        if (frames < stereo.size() / 2) underruns.fetch_add(1, std::memory_order_relaxed);
        const u32 first = std::min(frames, Capacity - start) * 2;
        std::copy_n(samples.begin() + start * 2, first, stereo.begin());
        std::copy_n(samples.begin(), frames * 2 - first, stereo.begin() + first);
        read.store((start + frames) & Mask, std::memory_order_release);
        std::fill(stereo.begin() + frames * 2, stereo.end(), 0.0f);
        return frames;
    }
};

static_assert(std::atomic<u32>::is_always_lock_free && std::has_single_bit(SharedAudioRing::Capacity));
static_assert(offsetof(SharedAudioRing, read) == 0 && offsetof(SharedAudioRing, write) == 4);
static_assert(offsetof(SharedAudioRing, capacity) == 8 && offsetof(SharedAudioRing, underruns) == 12);
static_assert(offsetof(SharedAudioRing, samples) == 16);

}  // namespace wasmnx::audio
