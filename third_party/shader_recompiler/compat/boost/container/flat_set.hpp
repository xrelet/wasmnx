// WasmNX: zero-dependency C++20 stand-in for the yuzu header of the same name.
// SPDX-License-Identifier: GPL-2.0-or-later
#pragma once

#include <algorithm>
#include <functional>
#include <utility>
#include <vector>

namespace boost::container {
/// Sorted-vector set with the subset of boost::container::flat_set's API the recompiler uses.
template <typename Key, typename Compare = std::less<Key>, typename Sequence = std::vector<Key>>
class flat_set {
public:
    using value_type = Key;
    using key_type = Key;
    using size_type = typename Sequence::size_type;
    using iterator = typename Sequence::const_iterator;
    using const_iterator = typename Sequence::const_iterator;

    flat_set() = default;

    std::pair<iterator, bool> insert(const Key& key) {
        const auto it{std::lower_bound(data.begin(), data.end(), key, comp)};
        if (it != data.end() && !comp(key, *it)) {
            return {it, false};
        }
        return {data.insert(it, key), true};
    }

    template <typename... Args>
    std::pair<iterator, bool> emplace(Args&&... args) {
        return insert(Key(std::forward<Args>(args)...));
    }

    [[nodiscard]] const_iterator find(const Key& key) const {
        const auto it{std::lower_bound(data.begin(), data.end(), key, comp)};
        return it != data.end() && !comp(key, *it) ? it : data.end();
    }

    [[nodiscard]] bool contains(const Key& key) const {
        return find(key) != data.end();
    }

    [[nodiscard]] size_type count(const Key& key) const {
        return contains(key) ? 1 : 0;
    }

    iterator erase(const_iterator it) {
        return data.erase(it);
    }

    size_type erase(const Key& key) {
        const auto it{find(key)};
        if (it == data.end()) {
            return 0;
        }
        data.erase(it);
        return 1;
    }

    [[nodiscard]] size_type index_of(const_iterator it) const noexcept {
        return static_cast<size_type>(it - data.begin());
    }

    void reserve(size_type n) {
        data.reserve(n);
    }

    void clear() noexcept {
        data.clear();
    }

    [[nodiscard]] bool empty() const noexcept {
        return data.empty();
    }
    [[nodiscard]] size_type size() const noexcept {
        return data.size();
    }
    [[nodiscard]] const_iterator begin() const noexcept {
        return data.begin();
    }
    [[nodiscard]] const_iterator end() const noexcept {
        return data.end();
    }
    [[nodiscard]] const_iterator cbegin() const noexcept {
        return data.cbegin();
    }
    [[nodiscard]] const_iterator cend() const noexcept {
        return data.cend();
    }

private:
    Sequence data;
    [[no_unique_address]] Compare comp{};
};
} // namespace boost::container
