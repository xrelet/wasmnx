#pragma once

#include <deque>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "runtime/fs/keystore.hpp"
#include "runtime/fs/nca.hpp"
#include "runtime/fs/pfs0.hpp"
#include "runtime/fs/storage.hpp"

namespace wasmnx::package {

/** Receives the finished parts of the output, which do not arrive in file order. */
using PackageSink = std::function<void(u64 offset, std::vector<u8> bytes)>;

/**
 * Folds an update into its base game and writes the result as one NSP. Data the update replaced is
 * left out, and the rest is compressed in the console's own LZ4 storage format.
 *
 * Contents stay encrypted with the keys of the game they came from. Rebuilt contents cannot carry
 * the original signature, so the result is for emulators only.
 */
class PackageBuilder {
public:
    PackageBuilder(runtime::fs::KeyStore& keys, PackageSink sink);
    ~PackageBuilder();

    /** `update` may be null, which only compresses the base game. */
    bool Begin(std::shared_ptr<runtime::fs::IStorage> base,
               std::shared_ptr<runtime::fs::IStorage> update);

    /** Does a few megabytes of work. Returns false when finished or failed. */
    bool Step();

    bool Failed() const { return !error_.empty(); }
    const std::string& Error() const { return error_; }
    u64 ProcessedBytes() const { return processed_; }
    u64 TotalBytes() const { return total_; }
    /** Final file size, known once every step is done. */
    u64 OutputBytes() const { return cursor_; }

private:
    struct Content;
    struct Source;
    struct NcaBuild;
    using Job = std::function<bool()>;  // true when done

    bool OpenSource(Source& out, std::shared_ptr<runtime::fs::IStorage> storage);
    bool Plan();
    bool PlanContent(const Content& active, const Content* replaced);
    void PlanCopy(const Content& content);
    bool PlanRebuild(const Content& active, const Content* replaced);
    bool PlanSection(const std::shared_ptr<NcaBuild>& build, int index, const runtime::fs::Nca& from,
                     const runtime::fs::Nca* base);
    void PlanRawSection(const std::shared_ptr<NcaBuild>& build, int index,
                        std::shared_ptr<runtime::fs::IStorage> data);
    void PlanCompressedSection(const std::shared_ptr<NcaBuild>& build, int index,
                               std::shared_ptr<runtime::fs::IStorage> data);
    void PlanMeta();
    void PlanTickets();
    void PlanFile(const std::string& name, std::vector<u8> bytes);
    void FinishNca(NcaBuild& build, const std::string& suffix);
    void WriteContainerHeader();

    bool Fail(std::string message);
    void Emit(u64 offset, std::vector<u8> bytes);

    runtime::fs::KeyStore& keys_;
    PackageSink sink_;
    std::unique_ptr<Source> base_;
    std::unique_ptr<Source> update_;
    std::deque<Job> jobs_;

    struct OutputFile {
        std::string name;
        u64 offset = 0;
        u64 size = 0;
    };
    std::vector<OutputFile> files_;
    std::vector<u8> content_records_;
    u16 content_count_ = 0;
    std::size_t header_size_ = 0;

    u64 cursor_ = 0;
    u64 processed_ = 0;
    u64 total_ = 0;
    std::string error_;
};

}  // namespace wasmnx::package
