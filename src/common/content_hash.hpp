#pragma once

#include "common/types.hpp"

#include <array>
#include <bit>
#include <cstddef>
#include <cstring>

namespace wasmnx {

// Hashes guest data to tell whether it changed. Feeding the same bytes in differently sized pieces gives
// different results, so split a range the same way every time.
class ContentHash {
public:
    void Add(const u8* data, std::size_t size) {
        std::array<u64, 4> lanes{hash_, hash_ ^ kPrime, hash_ + kPrime, ~hash_};
        std::size_t pos = 0;
        for (; pos + 32 <= size; pos += 32) {
            std::array<u64, 4> words;
            std::memcpy(words.data(), data + pos, sizeof(words));
            for (std::size_t i = 0; i < lanes.size(); ++i) lanes[i] = Mix(lanes[i], words[i]);
        }
        u64 h = size;
        for (const u64 lane : lanes) h = Mix(h, lane ^ (lane >> 32));
        for (; pos + 8 <= size; pos += 8) {
            u64 word = 0;
            std::memcpy(&word, data + pos, sizeof(word));
            h = Mix(h, word);
        }
        if (pos < size) {
            u64 word = 0;
            std::memcpy(&word, data + pos, size - pos);
            h = Mix(h, word);
        }
        hash_ = h ^ (h >> 29);
    }

    u64 Value() const { return hash_; }

private:
    static constexpr u64 kPrime = 0x9E3779B185EBCA87ULL;

    // The rotation carries changes in the top bits down again, where the multiply can spread them.
    static u64 Mix(u64 h, u64 word) { return (std::rotl(h, 23) ^ word) * kPrime; }

    u64 hash_ = 0xcbf29ce484222325ULL;
};

}  // namespace wasmnx
