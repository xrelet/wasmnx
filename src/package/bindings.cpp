#include <algorithm>
#include <list>
#include <memory>
#include <string>
#include <vector>

#include <emscripten/bind.h>
#include <emscripten/val.h>

#include "package/package_builder.hpp"

namespace {

using emscripten::val;
using namespace wasmnx;
using runtime::fs::IStorage;

constexpr u64 kChunkBytes = 2ULL << 20;
constexpr std::size_t kCachedChunks = 12;

/** Reads a File through a synchronous JS callback, a large chunk at a time. */
class FileSource final : public IStorage {
public:
    FileSource(val read, u64 size) : read_(std::move(read)), size_(size) {}

    std::size_t Read(u64 offset, void* buffer, std::size_t size) const override {
        if (offset >= size_) return 0;
        size = std::min<u64>(size, size_ - offset);
        auto* out = static_cast<u8*>(buffer);
        std::size_t done = 0;
        while (done < size) {
            const u64 at = offset + done;
            const auto& chunk = Load(at / kChunkBytes);
            const std::size_t skip = at % kChunkBytes;
            if (skip >= chunk.size()) break;
            const std::size_t count = std::min(size - done, chunk.size() - skip);
            std::copy_n(chunk.data() + skip, count, out + done);
            done += count;
        }
        return done;
    }

    u64 GetSize() const override { return size_; }

private:
    struct Chunk {
        u64 index;
        std::vector<u8> bytes;
    };

    const std::vector<u8>& Load(u64 index) const {
        const auto hit = std::find_if(chunks_.begin(), chunks_.end(), [index](const Chunk& c) { return c.index == index; });
        if (hit != chunks_.end()) {
            chunks_.splice(chunks_.begin(), chunks_, hit);
            return chunks_.front().bytes;
        }
        const u64 start = index * kChunkBytes;
        const val bytes = read_(static_cast<double>(start), static_cast<double>(std::min(size_, start + kChunkBytes)));
        if (chunks_.size() >= kCachedChunks) chunks_.pop_back();
        chunks_.push_front({index, emscripten::convertJSArrayToNumberVector<u8>(bytes)});
        return chunks_.front().bytes;
    }

    val read_;
    u64 size_;
    mutable std::list<Chunk> chunks_;
};

class PackageJob {
public:
    explicit PackageJob(val write)
        : builder_(keys_, [write](u64 offset, std::vector<u8> bytes) {
              write(static_cast<double>(offset), val(emscripten::typed_memory_view(bytes.size(), bytes.data())));
          }) {}

    void AddProdKeys(const std::string& text) { keys_.LoadProdKeysText(text); }
    void AddTitleKeys(const std::string& text) { keys_.LoadTitleKeysText(text); }

    bool Begin(val read_base, double base_size, val read_update, double update_size) {
        auto base = std::make_shared<FileSource>(read_base, static_cast<u64>(base_size));
        std::shared_ptr<IStorage> update;
        if (!read_update.isNull()) update = std::make_shared<FileSource>(read_update, static_cast<u64>(update_size));
        return builder_.Begin(std::move(base), std::move(update));
    }

    bool Step() { return builder_.Step(); }
    std::string Error() const { return builder_.Error(); }
    double ProcessedBytes() const { return static_cast<double>(builder_.ProcessedBytes()); }
    double TotalBytes() const { return static_cast<double>(builder_.TotalBytes()); }
    double OutputBytes() const { return static_cast<double>(builder_.OutputBytes()); }

private:
    runtime::fs::KeyStore keys_;
    package::PackageBuilder builder_;
};

}  // namespace

EMSCRIPTEN_BINDINGS(wasmnx_package) {
    emscripten::class_<PackageJob>("PackageJob")
        .constructor<val>()
        .function("addProdKeys", &PackageJob::AddProdKeys)
        .function("addTitleKeys", &PackageJob::AddTitleKeys)
        .function("begin", &PackageJob::Begin)
        .function("step", &PackageJob::Step)
        .function("error", &PackageJob::Error)
        .function("processedBytes", &PackageJob::ProcessedBytes)
        .function("totalBytes", &PackageJob::TotalBytes)
        .function("outputBytes", &PackageJob::OutputBytes);
}
