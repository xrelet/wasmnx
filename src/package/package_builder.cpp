#include "package/package_builder.hpp"

#include <algorithm>
#include <array>
#include <cstring>
#include <limits>
#include <string_view>

#include "loader/nso.hpp"

namespace wasmnx::package {

using namespace runtime::fs;

namespace {

constexpr u64 kSectionAlignment = 0x4000;
constexpr u64 kSectorSize = Nca::kSectorSize;
constexpr u64 kHashBlockSize = 0x4000;
constexpr std::size_t kHashSize = sizeof(Sha256Digest);
constexpr int kHashLevels = 5;  // the data itself is the sixth level

constexpr std::size_t kCompressionBlock = 0x10000;
constexpr u64 kCompressedAlignment = 0x10;
constexpr u8 kStored = 0;
constexpr u8 kZeroed = 1;
constexpr u8 kLz4 = 3;
constexpr u32 kBucketTreeMagic = 0x52544B42u;  // "BKTR"
constexpr std::size_t kBucketNodeSize = 0x4000;
constexpr std::size_t kBucketNodeHeaderSize = 0x10;
constexpr std::size_t kCompressionEntrySize = 0x18;
constexpr std::size_t kEntriesPerNode = (kBucketNodeSize - kBucketNodeHeaderSize) / kCompressionEntrySize;
constexpr std::size_t kOffsetsPerNode = (kBucketNodeSize - kBucketNodeHeaderSize) / sizeof(u64);

// Updates only fit the original game, so files made here are marked
constexpr std::string_view kMarkerName = "combined.txt";
constexpr std::string_view kMarkerText =
    "This file was made by WasmNX. Later updates need the original game file.\n";

constexpr u64 kStepBytes = 4ULL << 20;

constexpr u8 kMetaApplication = 0x80;
constexpr u8 kMetaPatch = 0x81;
constexpr std::size_t kMetaHeaderSize = 0x20;
constexpr std::size_t kMetaExtendedSize = 0x10;
constexpr std::size_t kMetaRecordSize = 0x38;
constexpr std::size_t kMetaDigestSize = 0x20;
constexpr u8 kContentMeta = 0;
constexpr u8 kContentDeltaFragment = 6;

// NCA header fields
constexpr std::size_t kNcaMagic = 0x200;
constexpr std::size_t kNcaDistribution = 0x204;
constexpr std::size_t kNcaSize = 0x208;
constexpr std::size_t kNcaProgramId = 0x210;
constexpr std::size_t kNcaFsEntries = 0x240;
constexpr std::size_t kNcaFsHashes = 0x280;
constexpr std::size_t kNcaFsHeaders = 0x400;
constexpr std::size_t kNcaFsHeaderSize = 0x200;

// Fields of a section's filesystem header
constexpr std::size_t kFsEncryption = 0x04;
constexpr std::size_t kFsMetaHashType = 0x05;
constexpr std::size_t kFsHashInfo = 0x08;
constexpr std::size_t kFsPatchInfo = 0x100;
constexpr std::size_t kFsPatchInfoSize = 0x40;
constexpr std::size_t kFsUpperIv = 0x140;
constexpr std::size_t kFsSparseInfo = 0x148;
constexpr std::size_t kFsSparseInfoSize = 0x30;
constexpr std::size_t kFsCompressionInfo = 0x178;
constexpr std::size_t kFsMetaHashInfo = 0x1A0;
constexpr std::size_t kFsMetaHashInfoSize = 0x30;

template <typename T>
T Load(const u8* p) {
    T value{};
    std::memcpy(&value, p, sizeof(T));
    return value;
}

template <typename T>
void Store(u8* p, T value) {
    std::memcpy(p, &value, sizeof(T));
}

template <typename T>
void Append(std::vector<u8>& out, T value) {
    const std::size_t at = out.size();
    out.resize(at + sizeof(T));
    Store(out.data() + at, value);
}

constexpr u64 AlignUp(u64 value, u64 alignment) {
    return (value + alignment - 1) / alignment * alignment;
}

std::string Hex(const u8* bytes, std::size_t size) {
    static constexpr char kDigits[] = "0123456789abcdef";
    std::string out;
    out.reserve(size * 2);
    for (std::size_t i = 0; i < size; ++i) {
        out += kDigits[bytes[i] >> 4];
        out += kDigits[bytes[i] & 0xF];
    }
    return out;
}

void StoreU48(u8* p, u64 value) {
    for (int i = 0; i < 6; ++i) p[i] = static_cast<u8>(value >> (8 * i));
}

// Hash of a block that may end early, which counts as padded with zeros
Sha256Digest HashPaddedBlock(const u8* data, std::size_t size) {
    static constexpr std::array<u8, kHashBlockSize> kZeros{};
    Sha256 sha;
    sha.Update(data, size);
    if (size < kHashBlockSize) sha.Update(kZeros.data(), kHashBlockSize - size);
    return sha.Final();
}

std::vector<u8> HashBlocks(const std::vector<u8>& data) {
    std::vector<u8> out;
    for (std::size_t at = 0; at < data.size(); at += kHashBlockSize) {
        const auto digest = HashPaddedBlock(data.data() + at, std::min<std::size_t>(kHashBlockSize, data.size() - at));
        out.insert(out.end(), digest.begin(), digest.end());
    }
    return out;
}

u64 HashLevelSize(u64 child_size) {
    return AlignUp(AlignUp(child_size, kHashBlockSize) / kHashBlockSize * kHashSize, kHashBlockSize);
}

struct CompressionEntry {
    u64 virtual_offset = 0;
    u64 physical_offset = 0;
    u8 type = kStored;
    u32 physical_size = 0;
};

u64 CompressionTableSize(u64 entry_count) {
    return (1 + AlignUp(entry_count, kEntriesPerNode) / kEntriesPerNode) * kBucketNodeSize;
}

std::vector<u8> BuildCompressionTable(const std::vector<CompressionEntry>& entries, u64 virtual_size) {
    std::vector<u8> table(CompressionTableSize(entries.size()));
    const std::size_t sets = (entries.size() + kEntriesPerNode - 1) / kEntriesPerNode;
    Store<u32>(table.data() + 4, static_cast<u32>(sets));
    Store<u64>(table.data() + 8, virtual_size);
    for (std::size_t set = 0; set < sets; ++set) {
        const std::size_t first = set * kEntriesPerNode;
        const std::size_t end = std::min(entries.size(), first + kEntriesPerNode);
        Store<u64>(table.data() + kBucketNodeHeaderSize + set * sizeof(u64), entries[first].virtual_offset);

        u8* node = table.data() + (1 + set) * kBucketNodeSize;
        Store<u32>(node, static_cast<u32>(set));
        Store<u32>(node + 4, static_cast<u32>(end - first));
        Store<u64>(node + 8, end < entries.size() ? entries[end].virtual_offset : virtual_size);
        for (std::size_t i = first; i < end; ++i) {
            u8* out = node + kBucketNodeHeaderSize + (i - first) * kCompressionEntrySize;
            Store<u64>(out, entries[i].virtual_offset);
            Store<u64>(out + 8, entries[i].physical_offset);
            out[16] = entries[i].type;
            Store<u32>(out + 20, entries[i].physical_size);
        }
    }
    return table;
}

bool HasPatchSections(const Nca& nca) {
    for (int i = 0; i < 4; ++i) {
        const auto& section = nca.Section(i);
        if (section.present && (section.has_bktr_indirect || section.has_bktr_aes_ctr_ex)) return true;
    }
    return false;
}

bool HasSparseSections(const Nca& nca) {
    for (int i = 0; i < 4; ++i) {
        if (!nca.Section(i).present) continue;
        const u8* fs = nca.DecryptedHeader().data() + kNcaFsHeaders + i * kNcaFsHeaderSize;
        if (Load<u64>(fs + kFsSparseInfo + 8) != 0) return true;
    }
    return false;
}

}  // namespace

struct PackageBuilder::Content {
    std::string file_name;
    std::array<u8, kMetaRecordSize> record{};
    std::shared_ptr<IStorage> storage;
    Nca nca;

    u8 Type() const { return record[0x36]; }
    u8 IdOffset() const { return record[0x37]; }
};

struct PackageBuilder::Source {
    Pfs0 container;
    std::vector<u8> meta;
    Nca meta_nca;
    std::vector<std::unique_ptr<Content>> contents;

    u64 TitleId() const { return Load<u64>(meta.data()); }
    u32 Version() const { return Load<u32>(meta.data() + 8); }
    u8 MetaType() const { return meta[0x0C]; }
    // The extended header of games and updates starts with a title id, then the required firmware
    u32 RequiredFirmware() const {
        return meta.size() >= kMetaHeaderSize + 12 ? Load<u32>(meta.data() + kMetaHeaderSize + 8) : 0;
    }
};

struct PackageBuilder::NcaBuild {
    Nca::Header header{};
    Key128 key{};
    std::array<u8, kMetaRecordSize> record{};
    u64 start = 0;  // in the output file
    u64 size = Nca::kHeaderSize;

    u8* FsHeader(int index) { return header.data() + kNcaFsHeaders + index * kNcaFsHeaderSize; }

    u64 AlignSection() {
        size = AlignUp(size, kSectionAlignment);
        return size;
    }

    void SetSection(int index, u64 offset, u64 end) {
        u8* entry = header.data() + kNcaFsEntries + index * 0x10;
        Store<u32>(entry, static_cast<u32>(offset / kSectorSize));
        Store<u32>(entry + 4, static_cast<u32>(end / kSectorSize));
    }

    void Encrypt(int index, u64 offset, std::vector<u8>& bytes) {
        const u8* fs = FsHeader(index);
        if (fs[kFsEncryption] == static_cast<u8>(NcaEncryptionType::None)) return;
        Aes128CtrCryptSection(key, Load<u64>(fs + kFsUpperIv), offset, bytes.data(), bytes.data(), bytes.size());
    }
};

PackageBuilder::PackageBuilder(KeyStore& keys, PackageSink sink) : keys_(keys), sink_(std::move(sink)) {}
PackageBuilder::~PackageBuilder() = default;

bool PackageBuilder::Fail(std::string message) {
    if (error_.empty()) error_ = std::move(message);
    return false;
}

void PackageBuilder::Emit(u64 offset, std::vector<u8> bytes) {
    if (!bytes.empty()) sink_(offset, std::move(bytes));
}

bool PackageBuilder::OpenSource(Source& out, std::shared_ptr<IStorage> storage) {
    if (!out.container.Open(std::move(storage))) return Fail("The file is not an NSP or XCI.");
    const auto& entries = out.container.Entries();
    for (const auto& entry : entries) {
        if (entry.name.ends_with(".ncz")) return Fail("NSZ and XCZ files are not supported.");
        if (entry.name.ends_with(".tik")) keys_.ParseAndAddTicket(out.container.OpenFile(entry)->ReadAll());
    }

    // The container can hold several titles. The newest game or update in it counts.
    for (const auto& entry : entries) {
        if (!entry.name.ends_with(".cnmt.nca")) continue;
        Nca nca;
        Pfs0 files;
        if (!nca.Open(out.container.OpenFile(entry), keys_) || !nca.OpenExeFs(files)) continue;
        for (const auto& file : files.Entries()) {
            if (!file.name.ends_with(".cnmt")) continue;
            auto meta = files.OpenFile(file)->ReadAll();
            if (meta.size() < kMetaHeaderSize) continue;
            const u8 type = meta[0x0C];
            if (type != kMetaApplication && type != kMetaPatch) continue;
            const auto rank = [](const std::vector<u8>& m) { return std::pair(m[0x0C], Load<u32>(m.data() + 8)); };
            const bool wanted_type = (&out == base_.get()) == (type == kMetaApplication);
            if (!wanted_type || (!out.meta.empty() && rank(out.meta) >= rank(meta))) continue;
            out.meta = std::move(meta);
            out.meta_nca = nca;
        }
    }
    if (out.meta.empty()) {
        if (&out == base_.get()) return Fail("No base game was found, or prod.keys is too old to read it.");
        return Fail("No update was found, or prod.keys is too old to read it.");
    }

    const u16 extended_size = Load<u16>(out.meta.data() + 0x0E);
    const u16 count = Load<u16>(out.meta.data() + 0x10);
    if (out.meta.size() < kMetaHeaderSize + extended_size + count * kMetaRecordSize) {
        return Fail("The list of contents is damaged.");
    }
    for (u16 i = 0; i < count; ++i) {
        auto content = std::make_unique<Content>();
        std::memcpy(content->record.data(),
                    out.meta.data() + kMetaHeaderSize + extended_size + i * kMetaRecordSize, kMetaRecordSize);
        // Fragments only serve to patch an installed older update
        if (content->Type() == kContentDeltaFragment || content->Type() == kContentMeta) continue;
        content->file_name = Hex(content->record.data() + 0x20, 16) + ".nca";
        content->storage = out.container.OpenFile(content->file_name);
        if (!content->storage) return Fail("The file is incomplete: a part of the game is missing.");
        if (!content->nca.Open(content->storage, keys_)) return Fail("prod.keys is too old to read this file.");
        if (!content->nca.HasCtrKey()) {
            return Fail("The key for this game is missing. Add a title.keys file that contains it.");
        }
        out.contents.push_back(std::move(content));
    }
    return true;
}

bool PackageBuilder::Begin(std::shared_ptr<IStorage> base, std::shared_ptr<IStorage> update) {
    if (!keys_.HasHeaderKey()) return Fail("Add prod.keys first.");
    base_ = std::make_unique<Source>();
    if (!OpenSource(*base_, base)) return false;
    if (base_->container.FindEntry(kMarkerName)) {
        return Fail("This file is already combined. Use the original game file to add an update.");
    }
    update_ = std::make_unique<Source>();
    if (!OpenSource(*update_, update ? update : base)) {
        if (update) return false;
        // Some files hold a game together with its update. This one doesn't.
        update_.reset();
        error_.clear();
    }
    if (update_) {
        if ((update_->TitleId() & ~0xFFFULL) != (base_->TitleId() & ~0xFFFULL)) {
            return Fail("The update belongs to a different game.");
        }
    }
    return Plan();
}

bool PackageBuilder::Plan() {
    const Source& active = update_ ? *update_ : *base_;

    PlanTickets();
    for (const auto& content : active.contents) {
        const Content* replaced = nullptr;
        if (update_) {
            for (const auto& old : base_->contents) {
                if (old->Type() == content->Type() && old->IdOffset() == content->IdOffset()) replaced = old.get();
            }
        }
        if (!PlanContent(*content, replaced)) return false;
    }
    PlanMeta();
    PlanFile(std::string(kMarkerName), std::vector<u8>(kMarkerText.begin(), kMarkerText.end()));

    // Every name has a known length, so the space for the header can be set aside now
    std::size_t names = 0;
    for (const auto& file : files_) names += file.name.size() + 1;
    header_size_ = AlignUp(0x10 + files_.size() * 0x18 + names, 0x20);
    cursor_ = AlignUp(header_size_, kSectionAlignment);
    jobs_.push_back([this] {
        WriteContainerHeader();
        return true;
    });
    return true;
}

bool PackageBuilder::Step() {
    const u64 start = processed_;
    while (!Failed() && !jobs_.empty() && processed_ - start < kStepBytes) {
        if (jobs_.front()()) jobs_.pop_front();
    }
    return !Failed() && !jobs_.empty();
}

bool PackageBuilder::PlanContent(const Content& active, const Content* replaced) {
    const bool patched = HasPatchSections(active.nca);
    const bool program = active.nca.ContentType() == NcaContentType::Program;
    if (patched && !replaced) return Fail("The update does not fit this version of the base game.");
    if (HasSparseSections(active.nca) || (patched && HasSparseSections(replaced->nca))) {
        return Fail("This game stores its data in a way that can't be combined yet.");
    }
    if (patched || program) return PlanRebuild(active, replaced);
    PlanCopy(active);
    return true;
}

void PackageBuilder::PlanCopy(const Content& content) {
    const std::size_t index = files_.size();
    files_.push_back({content.file_name});
    total_ += content.storage->GetSize();

    jobs_.push_back([this, &content, index, at = u64{0}]() mutable {
        OutputFile& file = files_[index];
        const u64 size = content.storage->GetSize();
        if (at == 0) {
            cursor_ = AlignUp(cursor_, kSectorSize);
            file.offset = cursor_;
            file.size = size;
            content_records_.insert(content_records_.end(), content.record.begin(), content.record.end());
            ++content_count_;
        }
        std::vector<u8> bytes(std::min<u64>(kStepBytes, size - at));
        if (content.storage->Read(at, bytes.data(), bytes.size()) != bytes.size()) return Fail("The file could not be read.");
        const u64 offset = file.offset + at;
        at += bytes.size();
        processed_ += bytes.size();
        Emit(offset, std::move(bytes));
        if (at < size) return false;
        cursor_ = file.offset + size;
        return true;
    });
}

bool PackageBuilder::PlanRebuild(const Content& active, const Content* replaced) {
    auto build = std::make_shared<NcaBuild>();
    build->header = active.nca.DecryptedHeader();
    build->key = active.nca.CtrKey();
    build->record = active.record;

    u8* header = build->header.data();
    std::memset(header, 0, kNcaMagic);  // signatures
    Store<u32>(header + kNcaMagic, Nca::kNca3Magic);
    header[kNcaDistribution] = 0;
    if (replaced) Store<u64>(header + kNcaProgramId, replaced->nca.ProgramId());
    std::memset(header + kNcaFsEntries, 0, 0x40);
    std::memset(header + kNcaFsHashes, 0, 0x80);
    std::memset(header + kNcaFsHeaders, 0, 4 * kNcaFsHeaderSize);

    jobs_.push_back([this, build] {
        cursor_ = AlignUp(cursor_, kSectorSize);
        build->start = cursor_;
        return true;
    });

    const Nca* base = replaced ? &replaced->nca : nullptr;
    // Compressed sections go last, because their size isn't known before they are done
    for (const bool compressed : {false, true}) {
        for (int i = 0; i < 4; ++i) {
            // The boot logo only comes with the base game
            const bool in_active = active.nca.Section(i).present;
            const Nca* from = in_active ? &active.nca : base;
            if (!from || !from->Section(i).present) continue;
            if (!in_active && from->Section(i).encryption_type != NcaEncryptionType::None) continue;
            const auto& section = from->Section(i);
            const bool compress = section.fs_type == NcaFsType::RomFs && !section.has_compression &&
                                  active.nca.ContentType() == NcaContentType::Program;
            if (compress != compressed) continue;
            if (!PlanSection(build, i, *from, base)) return false;
        }
    }

    const std::size_t index = files_.size();
    files_.push_back({std::string(32, '0') + ".nca"});
    jobs_.push_back([this, build, index] {
        FinishNca(*build, ".nca");
        files_[index] = files_.back();
        files_.pop_back();
        content_records_.insert(content_records_.end(), build->record.begin(), build->record.end());
        ++content_count_;
        return true;
    });
    return true;
}

bool PackageBuilder::PlanSection(const std::shared_ptr<NcaBuild>& build, int index, const Nca& from,
                                 const Nca* base) {
    const auto& section = from.Section(index);
    u8* fs = build->FsHeader(index);
    std::memcpy(fs, from.DecryptedHeader().data() + kNcaFsHeaders + index * kNcaFsHeaderSize, kNcaFsHeaderSize);
    std::memset(fs + kFsPatchInfo, 0, kFsPatchInfoSize);
    std::memset(fs + kFsSparseInfo, 0, kFsSparseInfoSize);
    std::memset(fs + kFsMetaHashInfo, 0, kFsMetaHashInfoSize);
    fs[kFsMetaHashType] = 0;
    if (section.encryption_type != NcaEncryptionType::None) {
        fs[kFsEncryption] = static_cast<u8>(NcaEncryptionType::AesCtr);
        // The same key must not be used twice for the same counter, also not in the original file
        Store<u64>(fs + kFsUpperIv, (static_cast<u64>(0x77617300u + index) << 32) | 1u);
    }

    const bool compress = section.fs_type == NcaFsType::RomFs && !section.has_compression &&
                          from.ContentType() == NcaContentType::Program;
    auto data = compress ? from.OpenFsSection(index, base) : from.OpenRawSection(index, base);
    if (!data) return Fail("A part of the game could not be read.");
    total_ += data->GetSize();
    if (compress) {
        PlanCompressedSection(build, index, std::move(data));
    } else {
        PlanRawSection(build, index, std::move(data));
    }
    return true;
}

// Patched sections come out with their original hashes, so they can be written as they are
void PackageBuilder::PlanRawSection(const std::shared_ptr<NcaBuild>& build, int index,
                                    std::shared_ptr<IStorage> data) {
    jobs_.push_back([this, build, index, data, at = u64{0}, offset = u64{0}]() mutable {
        const u64 size = data->GetSize();
        if (at == 0) offset = build->AlignSection();
        std::vector<u8> bytes(std::min<u64>(kStepBytes, size - at));
        if (data->Read(at, bytes.data(), bytes.size()) != bytes.size()) return Fail("The file could not be read.");
        at += bytes.size();
        processed_ += bytes.size();
        const u64 position = offset + at - bytes.size();
        if (at == size) bytes.resize(AlignUp(bytes.size(), kSectorSize));
        build->Encrypt(index, position, bytes);
        build->size = position + bytes.size();
        Emit(build->start + position, std::move(bytes));
        if (at < size) return false;
        build->SetSection(index, offset, build->size);
        return true;
    });
}

void PackageBuilder::PlanCompressedSection(const std::shared_ptr<NcaBuild>& build, int index,
                                           std::shared_ptr<IStorage> data) {
    struct State {
        u64 section = 0;      // section start in the NCA
        u64 data_offset = 0;  // data start in the section
        std::array<u64, kHashLevels> level_offsets{};
        u64 read = 0;
        u64 written = 0;           // bytes that already left `pending`
        std::vector<u8> pending;   // output that does not fill a hash block yet
        std::vector<u8> hashes;    // one per block of data
        std::vector<CompressionEntry> entries;
    };
    auto state = std::make_shared<State>();
    const u64 size = data->GetSize();

    const auto flush = [this, build, index, state](bool last) {
        const std::size_t count = last ? state->pending.size() : state->pending.size() / kHashBlockSize * kHashBlockSize;
        if (count == 0) return;
        std::vector<u8> bytes(state->pending.begin(), state->pending.begin() + static_cast<std::ptrdiff_t>(count));
        state->pending.erase(state->pending.begin(), state->pending.begin() + static_cast<std::ptrdiff_t>(count));
        const auto hashes = HashBlocks(bytes);
        state->hashes.insert(state->hashes.end(), hashes.begin(), hashes.end());
        const u64 position = state->section + state->data_offset + state->written;
        state->written += count;
        if (last) bytes.resize(AlignUp(bytes.size(), kSectorSize));
        build->Encrypt(index, position, bytes);
        build->size = position + bytes.size();
        Emit(build->start + position, std::move(bytes));
    };

    jobs_.push_back([build, state, size] {
        state->section = build->AlignSection();
        // The hashes come first, so there has to be room for the case that nothing gets smaller
        u64 child = size + CompressionTableSize(size / kCompressionBlock + 1) + kCompressedAlignment;
        std::array<u64, kHashLevels> sizes{};
        for (int level = kHashLevels - 1; level >= 0; --level) {
            sizes[level] = HashLevelSize(child);
            child = sizes[level];
        }
        u64 offset = 0;
        for (int level = 0; level < kHashLevels; ++level) {
            state->level_offsets[level] = offset;
            offset += sizes[level];
        }
        state->data_offset = offset;
        return true;
    });

    jobs_.push_back([this, data, state, size, flush] {
        std::vector<u8> block(std::min<u64>(kStepBytes, size - state->read));
        if (data->Read(state->read, block.data(), block.size()) != block.size()) return Fail("The file could not be read.");
        for (std::size_t at = 0; at < block.size(); at += kCompressionBlock) {
            const std::span<const u8> raw(block.data() + at, std::min(kCompressionBlock, block.size() - at));
            CompressionEntry entry;
            entry.virtual_offset = state->read + at;
            entry.physical_offset = state->written + state->pending.size();
            entry.physical_size = static_cast<u32>(raw.size());

            std::vector<u8> packed;
            if (std::all_of(raw.begin(), raw.end(), [](u8 b) { return b == 0; })) {
                entry.type = kZeroed;
                entry.physical_size = 0;
            } else {
                packed = loader::Lz4Compress(raw);
                // Small gains are not worth unpacking the block on every read
                if (packed.size() < raw.size() / 16 * 15) {
                    entry.type = kLz4;
                    entry.physical_size = static_cast<u32>(packed.size());
                } else {
                    packed.assign(raw.begin(), raw.end());
                }
            }

            CompressionEntry* previous = state->entries.empty() ? nullptr : &state->entries.back();
            const bool continues = previous && previous->type == entry.type && entry.type != kLz4 &&
                                   previous->physical_size <= std::numeric_limits<u32>::max() - entry.physical_size &&
                                   (entry.type == kZeroed ||
                                    previous->physical_offset + previous->physical_size == entry.physical_offset);
            if (continues) {
                previous->physical_size += entry.physical_size;
            } else {
                state->entries.push_back(entry);
            }
            state->pending.insert(state->pending.end(), packed.begin(), packed.end());
            state->pending.resize(AlignUp(state->written + state->pending.size(), kCompressedAlignment) - state->written);
        }
        state->read += block.size();
        processed_ += block.size();
        flush(false);
        return state->read == size;
    });

    jobs_.push_back([this, build, index, state, size, flush] {
        const u64 table_offset = state->written + state->pending.size();
        const auto table = BuildCompressionTable(state->entries, size);
        state->pending.insert(state->pending.end(), table.begin(), table.end());
        flush(true);
        const u64 data_size = state->written;
        build->SetSection(index, state->section, build->size);

        u8* fs = build->FsHeader(index);
        u8* info = fs + kFsCompressionInfo;
        std::memset(info, 0, 0x28);
        Store<u64>(info, table_offset);
        Store<u64>(info + 8, table.size());
        Store<u32>(info + 0x10, kBucketTreeMagic);
        Store<u32>(info + 0x14, 1);
        Store<u32>(info + 0x18, static_cast<u32>(state->entries.size()));

        // Salt, layer count and hash sizes stay as they were in the original
        u8* levels = fs + kFsHashInfo + 0x10;
        const auto set_level = [levels](int level, u64 offset, u64 level_size) {
            Store<u64>(levels + level * 0x18, offset);
            Store<u64>(levels + level * 0x18 + 8, level_size);
            Store<u32>(levels + level * 0x18 + 16, 14);  // log2 of the block size
        };
        set_level(kHashLevels, state->data_offset, data_size);
        std::vector<u8> level_hashes = std::move(state->hashes);
        for (int level = kHashLevels - 1; level >= 0; --level) {
            level_hashes.resize(AlignUp(level_hashes.size(), kHashBlockSize));
            set_level(level, state->level_offsets[level], level_hashes.size());
            auto parent = HashBlocks(level_hashes);
            const u64 position = state->section + state->level_offsets[level];
            build->Encrypt(index, position, level_hashes);
            Emit(build->start + position, std::move(level_hashes));
            level_hashes = std::move(parent);
        }
        std::memcpy(fs + kFsHashInfo + 0xC0, level_hashes.data(), kHashSize);
        return true;
    });
}

// Completes the header, adds the file to the container and moves on to the space behind it. The id
// is the hash of the header, which covers all data through the hashes in it.
void PackageBuilder::FinishNca(NcaBuild& build, const std::string& suffix) {
    u8* header = build.header.data();
    Store<u64>(header + kNcaSize, build.size);
    for (int i = 0; i < 4; ++i) {
        if (Load<u32>(header + kNcaFsEntries + i * 0x10 + 4) == 0) continue;
        const auto digest = Sha256::Hash(build.FsHeader(i), kNcaFsHeaderSize);
        std::memcpy(header + kNcaFsHashes + i * kHashSize, digest.data(), kHashSize);
    }

    const Key256 header_key = keys_.GetHeaderKey();
    Key128 data_key{};
    Key128 tweak_key{};
    std::memcpy(data_key.data(), header_key.data(), data_key.size());
    std::memcpy(tweak_key.data(), header_key.data() + data_key.size(), tweak_key.size());
    std::vector<u8> encrypted(build.header.size());
    Aes128XtsEncrypt(data_key, tweak_key, 0, kSectorSize, header, encrypted.data(), encrypted.size());

    const auto digest = Sha256::Hash(encrypted.data(), encrypted.size());
    std::memcpy(build.record.data(), digest.data(), digest.size());
    std::memcpy(build.record.data() + 0x20, digest.data(), 16);
    StoreU48(build.record.data() + 0x30, build.size);

    files_.push_back({Hex(digest.data(), 16) + suffix, build.start, build.size});
    Emit(build.start, std::move(encrypted));
    cursor_ = build.start + build.size;
}

void PackageBuilder::PlanTickets() {
    for (const Source* source : {base_.get(), update_.get()}) {
        if (!source) continue;
        for (const auto& entry : source->container.Entries()) {
            if (!entry.name.ends_with(".tik") && !entry.name.ends_with(".cert")) continue;
            const std::string rights_id = entry.name.substr(0, entry.name.find('.'));
            const Source& active = update_ ? *update_ : *base_;
            const bool used = std::any_of(active.contents.begin(), active.contents.end(), [&](const auto& content) {
                return content->nca.HasRightsId() && Hex(content->nca.RightsId().data(), 16) == rights_id;
            });
            if (!used) continue;
            PlanFile(entry.name, source->container.OpenFile(entry)->ReadAll());
        }
    }
}

void PackageBuilder::PlanFile(const std::string& name, std::vector<u8> bytes) {
    const std::size_t index = files_.size();
    files_.push_back({name});
    jobs_.push_back([this, index, bytes = std::move(bytes)] {
        cursor_ = AlignUp(cursor_, kSectorSize);
        files_[index].offset = cursor_;
        files_[index].size = bytes.size();
        cursor_ += bytes.size();
        Emit(files_[index].offset, bytes);
        return true;
    });
}

void PackageBuilder::PlanMeta() {
    const std::size_t index = files_.size();
    files_.push_back({std::string(32, '0') + ".cnmt.nca"});
    jobs_.push_back([this, index] {
        const Source& active = update_ ? *update_ : *base_;
        const u64 title_id = base_->TitleId();

        // The combined file is a base game with the version of its update
        std::vector<u8> meta;
        Append<u64>(meta, title_id);
        Append<u32>(meta, active.Version());
        meta.push_back(kMetaApplication);
        meta.push_back(0);
        Append<u16>(meta, kMetaExtendedSize);
        Append<u16>(meta, content_count_);
        meta.resize(kMetaHeaderSize);
        Append<u64>(meta, title_id + 0x800);
        Append<u32>(meta, active.RequiredFirmware());
        meta.resize(kMetaHeaderSize + kMetaExtendedSize);
        meta.insert(meta.end(), content_records_.begin(), content_records_.end());
        meta.resize(meta.size() + kMetaDigestSize);

        std::string name = "Application_";
        for (int shift = 60; shift >= 0; shift -= 4) name += "0123456789abcdef"[(title_id >> shift) & 0xF];
        name += ".cnmt";
        std::vector<u8> files;
        const u32 names_size = static_cast<u32>(AlignUp(0x28 + name.size() + 1, 0x20) - 0x28);
        Append<u32>(files, 0x30534650u);  // "PFS0"
        Append<u32>(files, 1);
        Append<u32>(files, names_size);
        Append<u32>(files, 0);
        Append<u64>(files, 0);
        Append<u64>(files, meta.size());
        Append<u64>(files, 0);
        files.insert(files.end(), name.begin(), name.end());
        files.resize(0x28 + names_size);
        files.insert(files.end(), meta.begin(), meta.end());

        constexpr u32 kBlock = 0x1000;
        std::vector<u8> hashes;
        for (std::size_t at = 0; at < files.size(); at += kBlock) {
            const auto digest = Sha256::Hash(files.data() + at, std::min<std::size_t>(kBlock, files.size() - at));
            hashes.insert(hashes.end(), digest.begin(), digest.end());
        }
        const auto master = Sha256::Hash(hashes.data(), hashes.size());

        NcaBuild build;
        build.header = active.meta_nca.DecryptedHeader();
        build.key = active.meta_nca.CtrKey();
        u8* header = build.header.data();
        std::memset(header, 0, kNcaMagic);
        Store<u32>(header + kNcaMagic, Nca::kNca3Magic);
        header[kNcaDistribution] = 0;
        Store<u64>(header + kNcaProgramId, title_id);
        std::memset(header + kNcaFsEntries, 0, 0x40);
        std::memset(header + kNcaFsHashes, 0, 0x80);
        std::memset(header + kNcaFsHeaders, 0, 4 * kNcaFsHeaderSize);

        u8* fs = build.FsHeader(0);
        Store<u16>(fs, 2);
        fs[2] = static_cast<u8>(NcaFsType::PartitionFs);
        fs[3] = static_cast<u8>(NcaHashType::HierarchicalSha256);
        fs[kFsEncryption] = static_cast<u8>(NcaEncryptionType::AesCtr);
        const u64 data_offset = AlignUp(hashes.size(), kSectorSize);
        u8* info = fs + kFsHashInfo;
        std::memcpy(info, master.data(), master.size());
        Store<u32>(info + 0x20, kBlock);
        Store<u32>(info + 0x24, 2);
        Store<u64>(info + 0x30, hashes.size());
        Store<u64>(info + 0x38, data_offset);
        Store<u64>(info + 0x40, files.size());
        Store<u64>(fs + kFsUpperIv, (static_cast<u64>(0x77617300u) << 32) | 1u);

        std::vector<u8> section = std::move(hashes);
        section.resize(data_offset);
        section.insert(section.end(), files.begin(), files.end());
        section.resize(AlignUp(section.size(), kSectorSize));

        cursor_ = AlignUp(cursor_, kSectorSize);
        build.start = cursor_;
        const u64 offset = build.AlignSection();
        build.size = offset + section.size();
        build.SetSection(0, offset, build.size);
        build.Encrypt(0, offset, section);
        Emit(build.start + offset, std::move(section));
        FinishNca(build, ".cnmt.nca");
        files_[index] = files_.back();
        files_.pop_back();
        return true;
    });
}

void PackageBuilder::WriteContainerHeader() {
    std::vector<u8> header;
    std::string names;
    for (const auto& file : files_) names += file.name + '\0';
    names.resize(header_size_ - 0x10 - files_.size() * 0x18);
    Append<u32>(header, 0x30534650u);  // "PFS0"
    Append<u32>(header, static_cast<u32>(files_.size()));
    Append<u32>(header, static_cast<u32>(names.size()));
    Append<u32>(header, 0);
    std::size_t name_offset = 0;
    for (const auto& file : files_) {
        Append<u64>(header, file.offset - header_size_);
        Append<u64>(header, file.size);
        Append<u32>(header, static_cast<u32>(name_offset));
        Append<u32>(header, 0);
        name_offset += file.name.size() + 1;
    }
    header.insert(header.end(), names.begin(), names.end());
    Emit(0, std::move(header));
}

static_assert(kHashBlockSize % kSectorSize == 0);
static_assert(kOffsetsPerNode * kEntriesPerNode * kCompressionBlock > (64ULL << 30));

}  // namespace wasmnx::package
