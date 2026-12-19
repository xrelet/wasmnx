#pragma once

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <vector>

#include "common/types.hpp"
#include "runtime/fs/crypto.hpp"

namespace wasmnx::runtime::fs {

class IStorage {
public:
    virtual ~IStorage() = default;
    virtual u64 GetSize() const = 0;
    virtual std::size_t Read(u64 offset, void* dst, std::size_t size) const = 0;

    std::vector<u8> ReadAll() const {
        u64 sz = GetSize();
        std::vector<u8> buf(static_cast<std::size_t>(sz));
        if (sz > 0) {
            std::size_t n = Read(0, buf.data(), buf.size());
            buf.resize(n);
        }
        return buf;
    }

    template <typename T>
    bool ReadObject(u64 offset, T& out) const {
        return Read(offset, &out, sizeof(T)) == sizeof(T);
    }
};

class MemoryStorage final : public IStorage {
public:
    explicit MemoryStorage(std::vector<u8> data) : owned_(std::move(data)), ptr_(owned_.data()), size_(owned_.size()) {}
    MemoryStorage(const u8* data, std::size_t size) : ptr_(data), size_(size) {}

    u64 GetSize() const override { return size_; }

    std::size_t Read(u64 offset, void* dst, std::size_t size) const override {
        if (offset >= size_ || size == 0) return 0;
        std::size_t avail = static_cast<std::size_t>(std::min<u64>(size, size_ - offset));
        std::memcpy(dst, ptr_ + offset, avail);
        return avail;
    }

private:
    std::vector<u8> owned_;
    const u8* ptr_ = nullptr;
    u64 size_ = 0;
};

class FileStorage final : public IStorage {
public:
    static std::shared_ptr<FileStorage> Open(const std::string& path) {
        std::FILE* f = std::fopen(path.c_str(), "rb");
        if (!f) return nullptr;
        if (fseeko(f, 0, SEEK_END) != 0) {
            std::fclose(f);
            return nullptr;
        }
        off_t sz = ftello(f);
        if (sz < 0) {
            std::fclose(f);
            return nullptr;
        }
        return std::shared_ptr<FileStorage>(new FileStorage(f, static_cast<u64>(sz)));
    }

    ~FileStorage() override {
        if (file_) std::fclose(file_);
    }

    u64 GetSize() const override { return size_; }

    std::size_t Read(u64 offset, void* dst, std::size_t size) const override {
        if (!file_ || offset >= size_ || size == 0) return 0;
        std::size_t to_read = static_cast<std::size_t>(std::min<u64>(size, size_ - offset));
        std::lock_guard lock(mutex_);
        if (fseeko(file_, static_cast<off_t>(offset), SEEK_SET) != 0) return 0;
        return std::fread(dst, 1, to_read, file_);
    }

private:
    FileStorage(std::FILE* f, u64 sz) : file_(f), size_(sz) {}

    std::FILE* file_ = nullptr;
    u64 size_ = 0;
    mutable std::mutex mutex_;
};

class SubStorage final : public IStorage {
public:
    SubStorage(std::shared_ptr<IStorage> base, u64 base_offset, u64 size)
        : base_(std::move(base)), base_offset_(base_offset), size_(size) {}

    u64 GetSize() const override { return size_; }

    std::size_t Read(u64 offset, void* dst, std::size_t size) const override {
        if (!base_ || offset >= size_ || size == 0) return 0;
        std::size_t to_read = static_cast<std::size_t>(std::min<u64>(size, size_ - offset));
        return base_->Read(base_offset_ + offset, dst, to_read);
    }

private:
    std::shared_ptr<IStorage> base_;
    u64 base_offset_ = 0;
    u64 size_ = 0;
};

class AesCtrStorage final : public IStorage {
public:
    // counter_base_offset is the absolute offset in the NCA where offset 0 of `base` begins.
    AesCtrStorage(std::shared_ptr<IStorage> base, Key128 key, u64 upper_iv, u64 counter_base_offset)
        : base_(std::move(base)), key_(key), upper_iv_(upper_iv), counter_base_offset_(counter_base_offset) {}

    u64 GetSize() const override { return base_ ? base_->GetSize() : 0; }

    std::size_t Read(u64 offset, void* dst, std::size_t size) const override {
        if (!base_ || size == 0) return 0;
        std::size_t n = base_->Read(offset, dst, size);
        if (n > 0) {
            u8* out = static_cast<u8*>(dst);
            Aes128CtrCryptSection(key_, upper_iv_, counter_base_offset_ + offset, out, out, n);
        }
        return n;
    }

private:
    std::shared_ptr<IStorage> base_;
    Key128 key_{};
    u64 upper_iv_ = 0;
    u64 counter_base_offset_ = 0;
};

class AesXtsStorage final : public IStorage {
public:
    AesXtsStorage(std::shared_ptr<IStorage> base, Key128 data_key, Key128 tweak_key,
                  u64 first_sector = 0, std::size_t sector_size = 0x200)
        : base_(std::move(base)),
          data_key_(data_key),
          tweak_key_(tweak_key),
          first_sector_(first_sector),
          sector_size_(sector_size) {}

    u64 GetSize() const override { return base_ ? base_->GetSize() : 0; }

    std::size_t Read(u64 offset, void* dst, std::size_t size) const override {
        if (!base_ || size == 0 || offset >= GetSize()) return 0;
        std::size_t want = static_cast<std::size_t>(std::min<u64>(size, GetSize() - offset));
        u64 aligned_start = (offset / sector_size_) * sector_size_;
        u64 aligned_end = ((offset + want + sector_size_ - 1) / sector_size_) * sector_size_;
        std::size_t total = static_cast<std::size_t>(aligned_end - aligned_start);

        std::vector<u8> tmp(total, 0);
        std::size_t got = base_->Read(aligned_start, tmp.data(), total);
        if (got == 0) return 0;

        u64 start_sector = first_sector_ + (aligned_start / sector_size_);
        std::size_t dec_len = (got / 16) * 16;
        Aes128XtsDecrypt(data_key_, tweak_key_, start_sector, sector_size_, tmp.data(), tmp.data(), dec_len);

        std::size_t skip = static_cast<std::size_t>(offset - aligned_start);
        if (skip >= got) return 0;
        std::size_t copy_len = std::min(want, got - skip);
        std::memcpy(dst, tmp.data() + skip, copy_len);
        return copy_len;
    }

private:
    std::shared_ptr<IStorage> base_;
    Key128 data_key_{};
    Key128 tweak_key_{};
    u64 first_sector_ = 0;
    std::size_t sector_size_ = 0x200;
};

}  // namespace wasmnx::runtime::fs
