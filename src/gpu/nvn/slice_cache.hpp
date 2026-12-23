#pragma once

#include "common/types.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <set>
#include <unordered_map>
#include <utility>

namespace wasmnx::gpu {

// Remembers which slices of a memory pool the host buffer already holds. Slices may overlap, and
// games bind thousands per frame, so finding the ones a write touches must not visit all of them.
class SliceCache {
public:
    struct Entry {
        u64 submit_seq = 0;
        u64 content_hash = 0;
        u64 flush_epoch = 0;
    };

    static constexpr std::size_t kMaxEntries = 32768;
    // Entries unused for this many submits make room first.
    static constexpr u64 kKeepSubmits = 256;

    Entry* Find(u64 offset, u64 size) {
        const auto it = entries_.find(Key{offset, size});
        return it != entries_.end() ? &it->second : nullptr;
    }

    // Records a slice that was just uploaded and forgets every other slice it overlaps.
    void Store(u64 offset, u64 size, const Entry& entry) {
        if (size == 0) return;
        const Key key{offset, size};
        Invalidate(offset, size, &key);
        if (Entry* known = Find(offset, size)) {
            *known = entry;
            return;
        }
        if (entries_.size() >= kMaxEntries) MakeRoom(entry.submit_seq);
        entries_.emplace(key, entry);
        by_size_[SizeClass(size)].emplace(offset, size);
    }

    void Invalidate(u64 offset, u64 size) { Invalidate(offset, size, nullptr); }

    std::size_t Size() const { return entries_.size(); }

private:
    using Key = std::pair<u64, u64>;  // offset, size

    struct KeyHash {
        std::size_t operator()(const Key& k) const noexcept {
            std::size_t h = std::hash<u64>{}(k.first);
            h ^= std::hash<u64>{}(k.second) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
            return h;
        }
    };

    static std::size_t SizeClass(u64 size) { return static_cast<std::size_t>(std::bit_width(size) - 1); }

    void Invalidate(u64 offset, u64 size, const Key* keep) {
        if (size == 0) return;
        const u64 end = offset + size;
        for (std::size_t c = 0; c < by_size_.size(); ++c) {
            auto& slices = by_size_[c];
            if (slices.empty()) continue;
            // Every slice in this class is shorter than `longest`, so none that starts earlier reaches us.
            const u64 longest = c >= 63 ? ~0ULL : (2ULL << c);
            const u64 first = offset > longest ? offset - longest : 0;
            for (auto it = slices.lower_bound(Key{first, 0}); it != slices.end() && it->first < end;) {
                if (it->first + it->second <= offset || (keep && *it == *keep)) {
                    ++it;
                    continue;
                }
                entries_.erase(*it);
                it = slices.erase(it);
            }
        }
    }

    void MakeRoom(u64 submit_seq) {
        for (auto it = entries_.begin(); it != entries_.end();) {
            if (it->second.submit_seq + kKeepSubmits >= submit_seq) {
                ++it;
                continue;
            }
            by_size_[SizeClass(it->first.second)].erase(it->first);
            it = entries_.erase(it);
        }
        if (entries_.size() < kMaxEntries) return;
        entries_.clear();
        for (auto& slices : by_size_) slices.clear();
    }

    std::unordered_map<Key, Entry, KeyHash> entries_;
    std::array<std::set<Key>, 64> by_size_;
};

}  // namespace wasmnx::gpu
