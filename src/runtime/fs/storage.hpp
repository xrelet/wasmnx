#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <unordered_map>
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

// Owns a malloc()-allocated buffer directly (calls std::free in destructor) so WASM/JS
// callers can hand off large archives without a second full-size memcpy inside C++.
class OwnedMallocStorage final : public IStorage {
public:
    OwnedMallocStorage(void* ptr, std::size_t size)
        : ptr_(static_cast<u8*>(ptr)), size_(static_cast<u64>(size)) {}
    ~OwnedMallocStorage() override {
        if (ptr_) {
            std::free(ptr_);
            ptr_ = nullptr;
        }
    }
    OwnedMallocStorage(const OwnedMallocStorage&) = delete;
    OwnedMallocStorage& operator=(const OwnedMallocStorage&) = delete;

    u64 GetSize() const override { return size_; }

    std::size_t Read(u64 offset, void* dst, std::size_t size) const override {
        if (!ptr_ || offset >= size_ || size == 0) return 0;
        std::size_t avail = static_cast<std::size_t>(std::min<u64>(size, size_ - offset));
        std::memcpy(dst, ptr_ + offset, avail);
        return avail;
    }

private:
    u8* ptr_ = nullptr;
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
        : base_(std::move(base)), aes_(key), upper_iv_(upper_iv), counter_base_offset_(counter_base_offset) {}

    u64 GetSize() const override { return base_ ? base_->GetSize() : 0; }

    std::size_t Read(u64 offset, void* dst, std::size_t size) const override {
        if (!base_ || size == 0) return 0;
        std::size_t n = base_->Read(offset, dst, size);
        if (n > 0) {
            u8* out = static_cast<u8*>(dst);
            aes_.CtrCryptSection(upper_iv_, counter_base_offset_ + offset, out, out, n);
        }
        return n;
    }

private:
    std::shared_ptr<IStorage> base_;
    Aes128 aes_;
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

struct PendingBlobRead {
    bool active = false;
    u32 blob_id = 0;
    u64 offset = 0;  // aligned to the coordinator's block size
    u32 length = 0;  // <= block size (clamped to blob total size)
    u64 keep_since = 0;  // blocks used after this cache clock are needed by the same read
};

// Coordinates on-demand host reads for large browser File/Blob-backed NSPs.
// Holds a bounded LRU block cache (32 blocks of 1 MiB by default) and per-thread pending read
// entries so concurrent multi-core threads never clobber one another's RomFS misses.
class BlobReadCoordinator {
public:
    static constexpr u64 kDefaultBlockSize = 1ULL << 20;
    static constexpr std::size_t kDefaultMaxCachedBlocks = 32;
    static constexpr u32 kGlobalThreadOwner = 0xFFFFFFFFu;

    explicit BlobReadCoordinator(u64 block_size = kDefaultBlockSize,
                                 std::size_t max_cached_blocks = kDefaultMaxCachedBlocks)
        : block_size_(block_size), max_cached_blocks_(max_cached_blocks) {}

    u64 BlockSize() const { return block_size_; }

    static void SetCurrentRequestThread(u32 thread_id) { tls_owner_thread_ = thread_id; }
    static u32 CurrentRequestThread() { return tls_owner_thread_; }

    struct ScopedRequestThread {
        u32 prev_ = kGlobalThreadOwner;
        explicit ScopedRequestThread(u32 thread_id) : prev_(tls_owner_thread_) {
            tls_owner_thread_ = thread_id;
        }
        ~ScopedRequestThread() { tls_owner_thread_ = prev_; }
    };

    bool HasPendingRead() const {
        std::lock_guard lock(mutex_);
        return !pending_by_thread_.empty();
    }

    bool HasPendingReadForThread(u32 thread_id) const {
        std::lock_guard lock(mutex_);
        auto it = pending_by_thread_.find(thread_id);
        return it != pending_by_thread_.end() && it->second.active;
    }

    bool HasPendingReadForCurrentThread() const {
        return HasPendingReadForThread(tls_owner_thread_);
    }

    PendingBlobRead Pending() const {
        std::lock_guard lock(mutex_);
        auto it = pending_by_thread_.find(tls_owner_thread_);
        if (it != pending_by_thread_.end() && it->second.active) {
            return it->second;
        }
        if (!pending_by_thread_.empty()) {
            return pending_by_thread_.begin()->second;
        }
        return {};
    }

    PendingBlobRead PendingForThread(u32 thread_id) const {
        std::lock_guard lock(mutex_);
        auto it = pending_by_thread_.find(thread_id);
        return (it != pending_by_thread_.end()) ? it->second : PendingBlobRead{};
    }

    // Starts a new attempt at a request, which may consist of several reads.
    void ClearPending() {
        std::lock_guard lock(mutex_);
        pending_by_thread_.erase(tls_owner_thread_);
        attempt_start_[tls_owner_thread_] = lru_clock_;
    }

    u64 CacheClock() const {
        std::lock_guard lock(mutex_);
        return lru_clock_;
    }

    void ClearPendingForThread(u32 thread_id) {
        std::lock_guard lock(mutex_);
        pending_by_thread_.erase(thread_id);
    }

    void RequestBlock(u32 blob_id, u64 aligned_offset, u32 length, u64 read_start) {
        std::lock_guard lock(mutex_);
        auto& slot = pending_by_thread_[tls_owner_thread_];
        if (slot.active) return;
        slot.active = true;
        slot.blob_id = blob_id;
        slot.offset = aligned_offset;
        slot.length = length;
        const auto attempt = attempt_start_.find(tls_owner_thread_);
        slot.keep_since = attempt != attempt_start_.end() ? std::min(attempt->second, read_start) : read_start;
    }

    u8* StagingBuffer(std::size_t size) {
        std::lock_guard lock(mutex_);
        if (staging_.size() < size) {
            staging_.resize(size);
        }
        return staging_.data();
    }

    bool FeedChunkFromStaging(u32 blob_id, u64 aligned_offset, u32 actual_size) {
        std::lock_guard lock(mutex_);
        if ((aligned_offset % block_size_) != 0 ||
            actual_size > staging_.size() ||
            actual_size > block_size_) {
            return false;
        }
        InsertBlockLocked(blob_id, aligned_offset / block_size_, staging_.data(), actual_size);
        ClearLoaderPendingLocked(blob_id, aligned_offset);
        return true;
    }

    bool FeedChunk(u32 blob_id, u64 aligned_offset, const u8* data, u32 actual_size) {
        std::lock_guard lock(mutex_);
        if ((aligned_offset % block_size_) != 0 ||
            (!data && actual_size > 0) ||
            actual_size > block_size_) {
            return false;
        }
        InsertBlockLocked(blob_id, aligned_offset / block_size_, data, actual_size);
        ClearLoaderPendingLocked(blob_id, aligned_offset);
        return true;
    }

    bool TryReadCachedBlock(u32 blob_id, u64 block_index, std::size_t in_block_offset,
                            void* dst, std::size_t len, std::size_t& out_copied) {
        std::lock_guard lock(mutex_);
        auto it = cache_.find(BlockKey{blob_id, block_index});
        if (it == cache_.end()) {
            return false;
        }
        it->second.last_used = ++lru_clock_;
        const auto& bytes = it->second.data;
        if (in_block_offset >= bytes.size()) {
            out_copied = 0;
            return true;
        }
        const std::size_t avail = std::min(len, bytes.size() - in_block_offset);
        if (avail > 0) {
            std::memcpy(dst, bytes.data() + in_block_offset, avail);
        }
        out_copied = avail;
        return true;
    }

    void ClearCache() {
        std::lock_guard lock(mutex_);
        cache_.clear();
        pending_by_thread_.clear();
        staging_.clear();
        staging_.shrink_to_fit();
        lru_clock_ = 0;
    }

private:
    // A guest thread's request stays pending until that thread retries it. Another thread may have
    // asked for the same block, and without its request it would take the empty read for the result.
    void ClearLoaderPendingLocked(u32 blob_id, u64 aligned_offset) {
        const auto it = pending_by_thread_.find(kGlobalThreadOwner);
        if (it == pending_by_thread_.end()) return;
        if (it->second.blob_id == blob_id && it->second.offset == aligned_offset) {
            pending_by_thread_.erase(it);
        }
    }

    struct BlockKey {
        u32 blob_id = 0;
        u64 block_index = 0;
        bool operator==(const BlockKey& other) const = default;
    };

    struct BlockKeyHash {
        std::size_t operator()(const BlockKey& k) const noexcept {
            const std::size_t h1 = std::hash<u32>{}(k.blob_id);
            const std::size_t h2 = std::hash<u64>{}(k.block_index);
            return h2 ^ (h1 * static_cast<std::size_t>(0x9E3779B97F4A7C15ULL) +
                         static_cast<std::size_t>(0x9E3779B9ULL) + (h2 << 6) + (h2 >> 2));
        }
    };

    struct CachedBlock {
        std::vector<u8> data;
        u64 last_used = 0;
    };

    void InsertBlockLocked(u32 blob_id, u64 block_index, const u8* data, u32 actual_size) {
        const BlockKey key{blob_id, block_index};
        auto it = cache_.find(key);
        if (it != cache_.end()) {
            if (actual_size > 0 && data) {
                it->second.data.assign(data, data + actual_size);
            } else {
                it->second.data.clear();
            }
            it->second.last_used = ++lru_clock_;
            return;
        }
        // A read larger than the cache has to find all its blocks when it is retried, so the
        // cache may grow past its limit until that read is done.
        u64 keep_since = lru_clock_;
        for (const auto& [thread, pending] : pending_by_thread_) {
            if (pending.active) keep_since = std::min(keep_since, pending.keep_since);
        }
        while (cache_.size() >= max_cached_blocks_) {
            auto victim = cache_.begin();
            for (auto cur = cache_.begin(); cur != cache_.end(); ++cur) {
                if (cur->second.last_used < victim->second.last_used) {
                    victim = cur;
                }
            }
            if (victim->second.last_used > keep_since) break;
            cache_.erase(victim);
        }
        CachedBlock blk;
        if (actual_size > 0 && data) {
            blk.data.assign(data, data + actual_size);
        }
        blk.last_used = ++lru_clock_;
        cache_.emplace(key, std::move(blk));
    }

    inline static thread_local u32 tls_owner_thread_ = kGlobalThreadOwner;
    mutable std::mutex mutex_;
    std::unordered_map<u32, PendingBlobRead> pending_by_thread_;
    std::unordered_map<u32, u64> attempt_start_;
    std::unordered_map<BlockKey, CachedBlock, BlockKeyHash> cache_;
    std::vector<u8> staging_;
    u64 lru_clock_ = 0;
    const u64 block_size_;
    const std::size_t max_cached_blocks_;
};

class PagedBlobStorage final : public IStorage {
public:
    PagedBlobStorage(std::shared_ptr<BlobReadCoordinator> coord, u32 blob_id, u64 total_size)
        : coord_(std::move(coord)), blob_id_(blob_id), total_size_(total_size) {}

    u64 GetSize() const override { return total_size_; }

    std::size_t Read(u64 offset, void* dst, std::size_t size) const override {
        if (!coord_ || !dst || offset >= total_size_ || size == 0) return 0;
        if (coord_->HasPendingReadForCurrentThread()) return 0;

        const std::size_t to_read = static_cast<std::size_t>(std::min<u64>(size, total_size_ - offset));
        const u64 block_size = coord_->BlockSize();
        const u64 read_start = coord_->CacheClock();
        u8* out = static_cast<u8*>(dst);
        std::size_t copied = 0;

        while (copied < to_read) {
            const u64 cur_off = offset + copied;
            const u64 block_idx = cur_off / block_size;
            const std::size_t in_block = static_cast<std::size_t>(cur_off % block_size);
            const std::size_t chunk = std::min<std::size_t>(
                to_read - copied,
                static_cast<std::size_t>(block_size) - in_block);

            std::size_t got = 0;
            if (!coord_->TryReadCachedBlock(blob_id_, block_idx, in_block, out + copied, chunk, got)) {
                const u64 block_off = block_idx * block_size;
                const u32 block_len = static_cast<u32>(
                    std::min<u64>(block_size, total_size_ - block_off));
                coord_->RequestBlock(blob_id_, block_off, block_len, read_start);
                return 0;
            }
            copied += got;
            if (got < chunk) {
                break;
            }
        }
        return copied;
    }

private:
    std::shared_ptr<BlobReadCoordinator> coord_;
    u32 blob_id_ = 0;
    u64 total_size_ = 0;
};

}  // namespace wasmnx::runtime::fs
