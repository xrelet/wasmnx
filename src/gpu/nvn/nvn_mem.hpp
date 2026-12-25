#pragma once

#include <cstddef>
#include <cstring>
#include <string>
#include <vector>

#include "common/types.hpp"

namespace wasmnx::gpu {

// Memory access callback interface bridging NVN HLE to either Horizon 35-bit PageTable RAM
// or a flat linear memory buffer (for standalone tests and WASM64 direct access).
struct GuestMemCallbacks {
    void* user_data = nullptr;
    bool (*read_fn)(void* user_data, VAddr va, void* dst, size_t size) = nullptr;
    bool (*write_fn)(void* user_data, VAddr va, const void* src, size_t size) = nullptr;
    PAddr (*translate_fn)(void* user_data, VAddr va) = nullptr;
    // Optional: hashes guest memory in place, page by page
    bool (*hash_fn)(void* user_data, VAddr va, u64 size, u64& out) = nullptr;

    bool ReadBytes(VAddr va, void* dst, size_t size) const {
        if (size == 0) return true;
        if (va == 0 || !read_fn) return false;
        return read_fn(user_data, va, dst, size);
    }

    bool WriteBytes(VAddr va, const void* src, size_t size) const {
        if (size == 0) return true;
        if (va == 0 || !write_fn) return false;
        return write_fn(user_data, va, src, size);
    }

    bool HashBytes(VAddr va, u64 size, u64& out) const {
        return va != 0 && hash_fn && hash_fn(user_data, va, size, out);
    }

    PAddr Translate(VAddr va) const {
        if (va == 0) return 0;
        return translate_fn ? translate_fn(user_data, va) : va;
    }

    template <typename T>
    T Read(VAddr va) const {
        T val{};
        ReadBytes(va, &val, sizeof(T));
        return val;
    }

    template <typename T>
    void Write(VAddr va, const T& val) const {
        WriteBytes(va, &val, sizeof(T));
    }

    void WriteZeroes(VAddr va, size_t size) const {
        if (va == 0 || size == 0) return;
        u8 zeros[256]{};
        size_t off = 0;
        while (off < size) {
            const size_t chunk = (size - off) < sizeof(zeros) ? (size - off) : sizeof(zeros);
            WriteBytes(va + off, zeros, chunk);
            off += chunk;
        }
    }

    std::string ReadCString(VAddr va, size_t max_len = 512) const {
        std::string s;
        if (va == 0) return s;
        s.reserve(64);
        for (size_t i = 0; i < max_len; ++i) {
            char c = 0;
            if (!ReadBytes(va + i, &c, 1) || c == '\0') break;
            s.push_back(c);
        }
        return s;
    }
};

// Simple flat guest RAM helper backed by a byte vector (useful for tests & standalone execution)
class FlatGuestMemory {
public:
    explicit FlatGuestMemory(size_t size_bytes, VAddr base_va = 0x10000ULL)
        : ram_(size_bytes, 0), base_va_(base_va) {}

    u8* Data() { return ram_.data(); }
    const u8* Data() const { return ram_.data(); }
    size_t Size() const { return ram_.size(); }
    VAddr BaseVa() const { return base_va_; }

    GuestMemCallbacks Callbacks() {
        GuestMemCallbacks cb;
        cb.user_data = this;
        cb.read_fn = &FlatGuestMemory::ReadThunk;
        cb.write_fn = &FlatGuestMemory::WriteThunk;
        cb.translate_fn = &FlatGuestMemory::TranslateThunk;
        return cb;
    }

private:
    static bool ReadThunk(void* ud, VAddr va, void* dst, size_t size) {
        auto* self = static_cast<FlatGuestMemory*>(ud);
        if (va < self->base_va_) return false;
        const size_t off = static_cast<size_t>(va - self->base_va_);
        if (off > self->ram_.size() || size > self->ram_.size() - off) return false;
        std::memcpy(dst, self->ram_.data() + off, size);
        return true;
    }

    static bool WriteThunk(void* ud, VAddr va, const void* src, size_t size) {
        auto* self = static_cast<FlatGuestMemory*>(ud);
        if (va < self->base_va_) return false;
        const size_t off = static_cast<size_t>(va - self->base_va_);
        if (off > self->ram_.size() || size > self->ram_.size() - off) return false;
        std::memcpy(self->ram_.data() + off, src, size);
        return true;
    }

    static PAddr TranslateThunk(void* ud, VAddr va) {
        auto* self = static_cast<FlatGuestMemory*>(ud);
        if (va < self->base_va_) return 0;
        const PAddr off = va - self->base_va_;
        return off < self->ram_.size() ? off : 0;
    }

    std::vector<u8> ram_;
    VAddr base_va_;
};

}  // namespace wasmnx::gpu
