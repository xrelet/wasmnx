// WasmNX: zero-dependency C++20 stand-in for the yuzu header of the same name.
// SPDX-License-Identifier: GPL-2.0-or-later
#pragma once

#include <cstddef>
#include <functional>
#include <iterator>
#include <set>

#include <boost/intrusive/list.hpp>

// Ordered intrusive set built on std::set of element pointers. Elements are ordered with
// operator< on the element type and looked up by key through a caller-supplied comparator that
// accepts (key, element) and (element, key), as boost::intrusive::set::find(key, comp) does.
namespace boost::intrusive {
template <typename... Options>
struct set_base_hook {};

template <typename T, typename... Options>
class set {
    template <typename Key, typename Compare>
    struct Lookup {
        const Key& key;
        Compare& comp;
    };

    struct PtrLess {
        using is_transparent = void;

        bool operator()(const T* a, const T* b) const {
            return *a < *b;
        }
        template <typename Key, typename Compare>
        bool operator()(const T* a, Lookup<Key, Compare> b) const {
            return b.comp(*a, b.key);
        }
        template <typename Key, typename Compare>
        bool operator()(Lookup<Key, Compare> a, const T* b) const {
            return a.comp(a.key, *b);
        }
    };
    using Storage = std::set<T*, PtrLess>;

    template <typename BaseIt, bool Const>
    class iter {
    public:
        using iterator_category = std::bidirectional_iterator_tag;
        using value_type = T;
        using difference_type = std::ptrdiff_t;
        using pointer = std::conditional_t<Const, const T*, T*>;
        using reference = std::conditional_t<Const, const T&, T&>;

        iter() = default;
        explicit iter(BaseIt it_) : it{it_} {}

        reference operator*() const {
            return **it;
        }
        pointer operator->() const {
            return *it;
        }
        iter& operator++() {
            ++it;
            return *this;
        }
        iter operator++(int) {
            iter old{*this};
            ++it;
            return old;
        }
        iter& operator--() {
            --it;
            return *this;
        }
        iter operator--(int) {
            iter old{*this};
            --it;
            return old;
        }
        friend bool operator==(const iter& a, const iter& b) {
            return a.it == b.it;
        }
        BaseIt base() const {
            return it;
        }

    private:
        BaseIt it{};
    };

public:
    using value_type = T;
    using size_type = std::size_t;
    using iterator = iter<typename Storage::iterator, false>;
    using const_iterator = iter<typename Storage::const_iterator, true>;
    using reverse_iterator = std::reverse_iterator<iterator>;
    using const_reverse_iterator = std::reverse_iterator<const_iterator>;

    set() = default;
    set(const set&) = delete;
    set& operator=(const set&) = delete;
    set(set&&) noexcept = default;
    set& operator=(set&&) noexcept = default;

    std::pair<iterator, bool> insert(T& value) {
        const auto [it, inserted]{storage.insert(&value)};
        return {iterator{it}, inserted};
    }
    iterator insert(const_iterator hint, T& value) {
        return iterator{storage.insert(hint.base(), &value)};
    }
    iterator insert(iterator hint, T& value) {
        return iterator{storage.insert(hint.base(), &value)};
    }

    template <typename Key, typename KeyCompare>
    [[nodiscard]] iterator lower_bound(const Key& key, KeyCompare comp) {
        return iterator{storage.lower_bound(Lookup{key, comp})};
    }

    template <typename Key, typename KeyCompare>
    [[nodiscard]] iterator upper_bound(const Key& key, KeyCompare comp) {
        return iterator{storage.upper_bound(Lookup{key, comp})};
    }

    template <typename Key, typename KeyCompare>
    [[nodiscard]] iterator find(const Key& key, KeyCompare comp) {
        return iterator{storage.find(Lookup{key, comp})};
    }

    iterator erase(const_iterator it) {
        return iterator{storage.erase(it.base())};
    }
    iterator erase(iterator it) {
        return iterator{storage.erase(it.base())};
    }

    [[nodiscard]] iterator iterator_to(T& value) {
        return iterator{storage.find(&value)};
    }

    [[nodiscard]] bool empty() const noexcept {
        return storage.empty();
    }
    [[nodiscard]] size_type size() const noexcept {
        return storage.size();
    }
    void clear() noexcept {
        storage.clear();
    }

    [[nodiscard]] iterator begin() noexcept {
        return iterator{storage.begin()};
    }
    [[nodiscard]] const_iterator begin() const noexcept {
        return const_iterator{storage.begin()};
    }
    [[nodiscard]] iterator end() noexcept {
        return iterator{storage.end()};
    }
    [[nodiscard]] const_iterator end() const noexcept {
        return const_iterator{storage.end()};
    }
    [[nodiscard]] reverse_iterator rbegin() noexcept {
        return reverse_iterator{end()};
    }
    [[nodiscard]] reverse_iterator rend() noexcept {
        return reverse_iterator{begin()};
    }
    [[nodiscard]] const_reverse_iterator rbegin() const noexcept {
        return const_reverse_iterator{end()};
    }
    [[nodiscard]] const_reverse_iterator rend() const noexcept {
        return const_reverse_iterator{begin()};
    }

private:
    Storage storage;
};
} // namespace boost::intrusive
