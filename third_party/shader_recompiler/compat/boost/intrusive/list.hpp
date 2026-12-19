// WasmNX: zero-dependency C++20 stand-in for the yuzu header of the same name.
// SPDX-License-Identifier: GPL-2.0-or-later
#pragma once

#include <cstddef>
#include <iterator>
#include <type_traits>
#include <utility>

// Minimal intrusive doubly linked list covering the boost::intrusive::list API used by the
// recompiler: elements derive from list_base_hook<...> and are linked without allocation.
namespace boost::intrusive {
enum link_mode_type { normal_link, safe_link, auto_unlink };

template <link_mode_type>
struct link_mode {};
template <typename>
struct base_hook {};
template <bool>
struct constant_time_size {};
template <typename>
struct tag {};

namespace detail {
struct list_node {
    list_node* prev{nullptr};
    list_node* next{nullptr};
};
} // namespace detail

template <typename... Options>
struct list_base_hook : detail::list_node {
    [[nodiscard]] bool is_linked() const noexcept {
        return next != nullptr;
    }
    void unlink() noexcept {
        if (next != nullptr) {
            prev->next = next;
            next->prev = prev;
            prev = next = nullptr;
        }
    }
};

template <typename T, typename... Options>
class list {
    using node = detail::list_node;

    static T* to_value(node* n) noexcept {
        return static_cast<T*>(n);
    }
    static node* to_node(T& value) noexcept {
        return static_cast<node*>(&value);
    }
    static node* to_node(const T& value) noexcept {
        return const_cast<node*>(static_cast<const node*>(&value));
    }

    template <bool Const>
    class iter {
    public:
        using iterator_category = std::bidirectional_iterator_tag;
        using value_type = T;
        using difference_type = std::ptrdiff_t;
        using pointer = std::conditional_t<Const, const T*, T*>;
        using reference = std::conditional_t<Const, const T&, T&>;

        iter() = default;
        explicit iter(node* n) noexcept : current{n} {}
        iter& operator=(T* value) noexcept {
            current = value;
            return *this;
        }
        template <bool C = Const, typename = std::enable_if_t<C>>
        iter(const iter<false>& other) noexcept : current{other.current} {}

        reference operator*() const noexcept {
            return *to_value(current);
        }
        pointer operator->() const noexcept {
            return to_value(current);
        }
        iter& operator++() noexcept {
            current = current->next;
            return *this;
        }
        iter operator++(int) noexcept {
            iter old{*this};
            ++*this;
            return old;
        }
        iter& operator--() noexcept {
            current = current->prev;
            return *this;
        }
        iter operator--(int) noexcept {
            iter old{*this};
            --*this;
            return old;
        }
        friend bool operator==(const iter& a, const iter& b) noexcept {
            return a.current == b.current;
        }
        [[nodiscard]] node* pointed_node() const noexcept {
            return current;
        }

    private:
        friend class list;
        template <bool>
        friend class iter;
        node* current{nullptr};
    };

public:
    using value_type = T;
    using reference = T&;
    using const_reference = const T&;
    using size_type = std::size_t;
    using difference_type = std::ptrdiff_t;
    using iterator = iter<false>;
    using const_iterator = iter<true>;
    using reverse_iterator = std::reverse_iterator<iterator>;
    using const_reverse_iterator = std::reverse_iterator<const_iterator>;

    list() noexcept {
        root.prev = root.next = &root;
    }
    list(const list&) = delete;
    list& operator=(const list&) = delete;
    list(list&& other) noexcept : list() {
        take(other);
    }
    list& operator=(list&& other) noexcept {
        if (this != &other) {
            clear();
            take(other);
        }
        return *this;
    }
    // Nodes belong to object pools. A normal_link tree can outlive its children.
    ~list() = default;

    [[nodiscard]] static iterator s_iterator_to(T& value) noexcept {
        return iterator{to_node(value)};
    }
    [[nodiscard]] static const_iterator s_iterator_to(const T& value) noexcept {
        return const_iterator{to_node(value)};
    }
    [[nodiscard]] iterator iterator_to(T& value) noexcept {
        return s_iterator_to(value);
    }
    [[nodiscard]] const_iterator iterator_to(const T& value) const noexcept {
        return s_iterator_to(value);
    }

    [[nodiscard]] iterator begin() noexcept {
        return iterator{root.next};
    }
    [[nodiscard]] const_iterator begin() const noexcept {
        return const_iterator{root.next};
    }
    [[nodiscard]] iterator end() noexcept {
        return iterator{&root};
    }
    [[nodiscard]] const_iterator end() const noexcept {
        return const_iterator{const_cast<node*>(&root)};
    }
    [[nodiscard]] const_iterator cbegin() const noexcept {
        return begin();
    }
    [[nodiscard]] const_iterator cend() const noexcept {
        return end();
    }
    [[nodiscard]] reverse_iterator rbegin() noexcept {
        return reverse_iterator{end()};
    }
    [[nodiscard]] const_reverse_iterator rbegin() const noexcept {
        return const_reverse_iterator{end()};
    }
    [[nodiscard]] reverse_iterator rend() noexcept {
        return reverse_iterator{begin()};
    }
    [[nodiscard]] const_reverse_iterator rend() const noexcept {
        return const_reverse_iterator{begin()};
    }
    [[nodiscard]] const_reverse_iterator crbegin() const noexcept {
        return rbegin();
    }
    [[nodiscard]] const_reverse_iterator crend() const noexcept {
        return rend();
    }

    [[nodiscard]] bool empty() const noexcept {
        return root.next == &root;
    }
    [[nodiscard]] size_type size() const noexcept {
        size_type n{0};
        for (const node* it = root.next; it != &root; it = it->next) {
            ++n;
        }
        return n;
    }

    [[nodiscard]] T& front() noexcept {
        return *to_value(root.next);
    }
    [[nodiscard]] const T& front() const noexcept {
        return *to_value(root.next);
    }
    [[nodiscard]] T& back() noexcept {
        return *to_value(root.prev);
    }
    [[nodiscard]] const T& back() const noexcept {
        return *to_value(root.prev);
    }

    iterator insert(const_iterator pos, T& value) noexcept {
        node* const n{to_node(value)};
        node* const at{pos.current};
        n->next = at;
        n->prev = at->prev;
        at->prev->next = n;
        at->prev = n;
        return iterator{n};
    }
    void push_back(T& value) noexcept {
        insert(end(), value);
    }
    void push_front(T& value) noexcept {
        insert(begin(), value);
    }

    iterator erase(const_iterator pos) noexcept {
        node* const n{pos.current};
        node* const next{n->next};
        n->prev->next = next;
        next->prev = n->prev;
        n->prev = n->next = nullptr;
        return iterator{next};
    }
    iterator erase(const_iterator first, const_iterator last) noexcept {
        while (first != last) {
            first = erase(first);
        }
        return iterator{last.current};
    }
    void pop_back() noexcept {
        erase(const_iterator{root.prev});
    }
    void pop_front() noexcept {
        erase(const_iterator{root.next});
    }
    void clear() noexcept {
        erase(begin(), end());
    }

    /// Moves [first, last) from other (which may be *this) in front of pos.
    void splice(const_iterator pos, list& /*other*/, const_iterator first,
                const_iterator last) noexcept {
        if (first == last) {
            return;
        }
        node* const f{first.current};
        node* const l{last.current->prev};
        node* const at{pos.current};
        // Detach [f, l].
        f->prev->next = l->next;
        l->next->prev = f->prev;
        // Link before at.
        f->prev = at->prev;
        l->next = at;
        at->prev->next = f;
        at->prev = l;
    }
    void splice(const_iterator pos, list& other) noexcept {
        splice(pos, other, other.begin(), other.end());
    }
    void splice(const_iterator pos, list& other, const_iterator it) noexcept {
        splice(pos, other, it, std::next(it));
    }

private:
    void take(list& other) noexcept {
        if (other.empty()) {
            return;
        }
        root.next = other.root.next;
        root.prev = other.root.prev;
        root.next->prev = &root;
        root.prev->next = &root;
        other.root.prev = other.root.next = &other.root;
    }

    node root;
};
} // namespace boost::intrusive
