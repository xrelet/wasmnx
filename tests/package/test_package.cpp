#include "package/package_builder.hpp"

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "runtime/fs/nsp.hpp"

using namespace wasmnx;
using namespace wasmnx::runtime::fs;

namespace {

int g_failures = 0;

#define CHECK(expr)                                                      \
    do {                                                                 \
        if (!(expr)) {                                                   \
            std::fprintf(stderr, "FAIL [line %d]: %s\n", __LINE__, #expr); \
            ++g_failures;                                                \
        }                                                                \
    } while (0)

constexpr u64 kTitle = 0x0100AAAA00000000ULL;
constexpr u32 kUpdateVersion = 0x20000;
constexpr std::size_t kNode = 0x4000;
constexpr u64 kDataOffset = 0x14000;  // of the RomFS in its section, behind five hash levels

using Bytes = std::vector<u8>;
using Files = std::vector<std::pair<std::string, Bytes>>;

template <typename T>
void Put(Bytes& out, std::size_t at, T value) {
    if (out.size() < at + sizeof(T)) out.resize(at + sizeof(T));
    std::memcpy(out.data() + at, &value, sizeof(T));
}

Bytes Pfs(const Files& files) {
    std::string names;
    Bytes out;
    Bytes body;
    Put<u32>(out, 0, 0x30534650u);
    Put<u32>(out, 4, static_cast<u32>(files.size()));
    for (std::size_t i = 0; i < files.size(); ++i) {
        Put<u64>(out, 0x10 + i * 0x18, body.size());
        Put<u64>(out, 0x18 + i * 0x18, files[i].second.size());
        Put<u64>(out, 0x20 + i * 0x18, names.size());
        names += files[i].first + '\0';
        body.insert(body.end(), files[i].second.begin(), files[i].second.end());
    }
    Put<u32>(out, 8, static_cast<u32>(names.size()));
    Put<u32>(out, 12, 0);
    out.insert(out.end(), names.begin(), names.end());
    out.insert(out.end(), body.begin(), body.end());
    return out;
}

struct Section {
    Bytes data;
    bool partition = false;
    u64 fs_size = 0;
    u64 indirect_offset = 0;
};

// An NCA with a plain header, whose sections are encrypted with an all-zero key area
Bytes MakeNca(const KeyStore& keys, NcaContentType type, u64 title, std::vector<Section> sections) {
    Bytes out(0x4000);
    Put<u32>(out, 0x200, Nca::kNca3Magic);
    out[0x205] = static_cast<u8>(type);
    Put<u64>(out, 0x210, title);
    Key128 key{};
    const Key128 area{};
    Aes128EcbDecrypt(*keys.GetKeyAreaKey(0, 0), area.data(), key.data(), key.size());

    for (std::size_t i = 0; i < sections.size(); ++i) {
        auto& [data, partition, fs_size, indirect_offset] = sections[i];
        data.resize((data.size() + 0x1FF) / 0x200 * 0x200);
        const u64 offset = out.size();
        const std::size_t fs = 0x400 + i * 0x200;
        out[fs + 2] = static_cast<u8>(partition ? NcaFsType::PartitionFs : NcaFsType::RomFs);
        out[fs + 3] = static_cast<u8>(partition ? NcaHashType::HierarchicalSha256 : NcaHashType::HierarchicalIntegrity);
        out[fs + 4] = static_cast<u8>(NcaEncryptionType::AesCtr);
        if (partition) {
            Put<u32>(out, fs + 0x2C, 1);
            Put<u64>(out, fs + 0x38, fs_size);
        } else {
            Put<u32>(out, fs + 0x08, 0x43465649u);  // "IVFC"
            Put<u32>(out, fs + 0x14, 7);
            Put<u64>(out, fs + 0x18 + 5 * 0x18, kDataOffset);
            Put<u64>(out, fs + 0x20 + 5 * 0x18, fs_size);
        }
        if (indirect_offset != 0) {
            Put<u64>(out, fs + 0x100, indirect_offset);
            Put<u64>(out, fs + 0x108, 2 * kNode);
            Put<u32>(out, fs + 0x110, 0x52544B42u);
            Put<u32>(out, fs + 0x114, 1);
            Put<u32>(out, fs + 0x118, 2);
        }
        const u64 iv = i + 1;
        Put<u64>(out, fs + 0x140, iv);
        Aes128CtrCryptSection(key, iv, offset, data.data(), data.data(), data.size());
        out.insert(out.end(), data.begin(), data.end());
        Put<u32>(out, 0x240 + i * 0x10, static_cast<u32>(offset / 0x200));
        Put<u32>(out, 0x244 + i * 0x10, static_cast<u32>(out.size() / 0x200));
        out.resize((out.size() + 0x3FFF) / 0x4000 * 0x4000);
    }
    Put<u64>(out, 0x208, out.size());
    return out;
}

Section PartitionSection(const Files& files) {
    Section section;
    section.data = Pfs(files);
    section.partition = true;
    section.fs_size = section.data.size();
    return section;
}

Section RomFsSection(const Bytes& romfs) {
    Section section;
    section.data.resize(kDataOffset);
    section.data.insert(section.data.end(), romfs.begin(), romfs.end());
    section.fs_size = romfs.size();
    return section;
}

// Takes everything up to `split` from the base game and the rest from the patch
Section PatchSection(u64 split, const Bytes& patch) {
    Section section;
    section.data = patch;
    section.data.resize((patch.size() + 0x3FFF) / 0x4000 * 0x4000);
    section.indirect_offset = section.data.size();
    section.fs_size = split + patch.size();
    Bytes table(2 * kNode);
    const u64 end = kDataOffset + section.fs_size;
    Put<u32>(table, 4, 1);
    Put<u64>(table, 8, end);
    Put<u32>(table, kNode + 4, 2);
    Put<u64>(table, kNode + 8, end);
    Put<u64>(table, kNode + 0x10 + 20, kDataOffset + split);
    Put<u32>(table, kNode + 0x10 + 36, 1);
    section.data.insert(section.data.end(), table.begin(), table.end());
    return section;
}

struct ContentFile {
    u8 id;
    u8 type;
    Bytes nca;
    bool shipped = true;
};

Bytes MakePackage(const KeyStore& keys, u8 meta_type, u64 title, u32 version, const std::vector<ContentFile>& contents) {
    Bytes meta(0x30);
    Put<u64>(meta, 0, title);
    Put<u32>(meta, 8, version);
    meta[0x0C] = meta_type;
    Put<u16>(meta, 0x0E, 0x10);
    Put<u16>(meta, 0x10, static_cast<u16>(contents.size()));
    Files files;
    for (const auto& content : contents) {
        std::array<u8, 0x38> record{};
        std::fill_n(record.begin() + 0x20, 16, content.id);
        record[0x36] = content.type;
        meta.insert(meta.end(), record.begin(), record.end());
        if (!content.shipped) continue;
        char id[3];
        std::snprintf(id, sizeof(id), "%02x", content.id);
        std::string name;
        for (int i = 0; i < 16; ++i) name += id;
        files.emplace_back(name + ".nca", content.nca);
    }
    meta.resize(meta.size() + 0x20);
    files.emplace_back("m.cnmt.nca",
                       MakeNca(keys, NcaContentType::Meta, title, {PartitionSection({{"Title.cnmt", meta}})}));
    return Pfs(files);
}

Bytes Noise(std::size_t size, u32 seed) {
    Bytes out(size);
    for (auto& byte : out) {
        seed = seed * 1664525u + 1013904223u;
        byte = static_cast<u8>(seed >> 24);
    }
    return out;
}

struct Result {
    bool ok = false;
    std::string error;
    Bytes file;
};

Result Combine(KeyStore& keys, const Bytes& base, const Bytes* update) {
    Result result;
    package::PackageBuilder builder(keys, [&](u64 offset, Bytes bytes) {
        if (result.file.size() < offset + bytes.size()) result.file.resize(offset + bytes.size());
        std::copy(bytes.begin(), bytes.end(), result.file.begin() + static_cast<std::ptrdiff_t>(offset));
    });
    result.ok = builder.Begin(std::make_shared<MemoryStorage>(base),
                              update ? std::make_shared<MemoryStorage>(*update) : nullptr);
    while (result.ok && builder.Step()) {}
    result.ok = result.ok && !builder.Failed();
    result.error = builder.Error();
    if (result.ok) {
        CHECK(builder.ProcessedBytes() == builder.TotalBytes());
        CHECK(builder.OutputBytes() == result.file.size());
    }
    return result;
}

bool HashTreeIsValid(const Nca& nca, int index) {
    const u8* fs = nca.DecryptedHeader().data() + 0x400 + index * 0x200;
    const auto header_hash = Sha256::Hash(fs, 0x200);
    if (std::memcmp(header_hash.data(), nca.DecryptedHeader().data() + 0x280 + index * 0x20, 0x20) != 0) return false;
    const auto raw = nca.OpenRawSection(index);
    Bytes hashes(fs + 0xC8, fs + 0xE8);
    for (int level = 0; level < 6; ++level) {
        u64 offset = 0;
        u64 size = 0;
        std::memcpy(&offset, fs + 0x18 + level * 0x18, 8);
        std::memcpy(&size, fs + 0x20 + level * 0x18, 8);
        Bytes data((size + 0x3FFF) / 0x4000 * 0x4000);
        if (raw->Read(offset, data.data(), size) != size) return false;
        for (std::size_t at = 0; at < data.size(); at += 0x4000) {
            const auto hash = Sha256::Hash(data.data() + at, 0x4000);
            const std::size_t slot = at / 0x4000 * 0x20;
            if (slot + 0x20 > hashes.size() || std::memcmp(hash.data(), hashes.data() + slot, 0x20) != 0) return false;
        }
        hashes = std::move(data);
    }
    return true;
}

}  // namespace

int main() {
    KeyStore keys;
    CHECK(keys.LoadProdKeysText("header_key = " + std::string(64, '3') + "\nkey_area_key_application_00 = " +
                                std::string(32, '7') + "\n"));

    // Text that shrinks, an empty stretch, and noise that doesn't shrink
    Bytes base_romfs(300000, 'a');
    base_romfs.resize(700000);
    const auto base_noise = Noise(500001, 1);
    base_romfs.insert(base_romfs.end(), base_noise.begin(), base_noise.end());
    const u64 split = 900000 / 16 * 16;
    const auto patch = Noise(200123, 2);
    Bytes merged(base_romfs.begin(), base_romfs.begin() + static_cast<std::ptrdiff_t>(split));
    merged.insert(merged.end(), patch.begin(), patch.end());

    const auto control = MakeNca(keys, NcaContentType::Control, kTitle, {RomFsSection(Noise(5000, 3))});
    const Bytes old_code(3000, 1);
    const Bytes new_code(4000, 2);
    const auto base = MakePackage(
        keys, 0x80, kTitle, 0,
        {{0x11, 1, MakeNca(keys, NcaContentType::Program, kTitle, {PartitionSection({{"main", old_code}}), RomFsSection(base_romfs)})},
         {0x12, 3, control}});
    const auto program_patch = MakeNca(keys, NcaContentType::Program, kTitle + 0x800,
                                       {PartitionSection({{"main", new_code}}), PatchSection(split, patch)});
    const auto update = MakePackage(keys, 0x81, kTitle + 0x800, kUpdateVersion,
                                    {{0x21, 1, program_patch}, {0x22, 3, control}, {0x23, 6, {}, false}});

    const auto check_package = [&](const Bytes& file, const Bytes& code, const Bytes& romfs_bytes, u32 version) {
        NspPackage package;
        CHECK(package.Open(std::make_shared<MemoryStorage>(file), keys));
        CHECK(package.BaseContentMetaType() == 0x80);
        CHECK(package.BaseMetaTitleId() == kTitle);
        CHECK(!package.IsBaseUpdateOnly());
        const auto romfs = package.OpenRomFsStorage();
        CHECK(romfs && romfs->ReadAll() == romfs_bytes);
        Pfs0 exefs;
        CHECK(package.BaseProgramNca()->OpenExeFs(exefs));
        CHECK(exefs.OpenFile("main")->ReadAll() == code);
        CHECK(package.BaseProgramNca()->ProgramId() == kTitle);
        CHECK(HashTreeIsValid(*package.BaseProgramNca(), 1));

        int contents = 0;
        for (const auto& entry : package.Container().Entries()) {
            if (!entry.name.ends_with(".nca")) continue;
            Nca nca;
            CHECK(nca.Open(package.Container().OpenFile(entry), keys));
            CHECK(nca.ContentSize() == entry.size);
            ++contents;
            if (!entry.name.ends_with(".cnmt.nca")) continue;
            Pfs0 meta_files;
            CHECK(nca.OpenExeFs(meta_files));
            const auto meta = meta_files.OpenFile(meta_files.Entries().front())->ReadAll();
            u32 stored = 0;
            std::memcpy(&stored, meta.data() + 8, 4);
            CHECK(stored == version);
        }
        CHECK(contents == 3);
    };

    const auto combined = Combine(keys, base, &update);
    CHECK(combined.ok);
    check_package(combined.file, new_code, merged, kUpdateVersion);
    CHECK(combined.file.size() < base.size());

    // A file that already holds both parts gives the same result
    Files both;
    for (const auto* part : {&base, &update}) {
        Pfs0 container;
        CHECK(container.Open(std::make_shared<MemoryStorage>(*part)));
        for (const auto& entry : container.Entries()) {
            const std::string prefix = entry.name == "m.cnmt.nca" && part == &update ? "u" : "";
            both.emplace_back(prefix + entry.name, container.OpenFile(entry)->ReadAll());
        }
    }
    const auto bundle = Combine(keys, Pfs(both), nullptr);
    CHECK(bundle.ok);
    check_package(bundle.file, new_code, merged, kUpdateVersion);

    const auto alone = Combine(keys, base, nullptr);
    CHECK(alone.ok);
    check_package(alone.file, old_code, base_romfs, 0);
    CHECK(alone.file.size() < base.size());

    CHECK(!Combine(keys, combined.file, &update).ok);
    CHECK(!Combine(keys, update, nullptr).ok);
    CHECK(!Combine(keys, base, &base).ok);
    const auto other = MakePackage(keys, 0x81, kTitle + 0x10800, 1, {{0x21, 1, program_patch}});
    CHECK(Combine(keys, base, &other).error == "The update belongs to a different game.");
    Bytes damaged = base;
    damaged.resize(damaged.size() / 2);
    CHECK(!Combine(keys, damaged, &update).ok);

    if (g_failures == 0) std::puts("package tests passed");
    return g_failures == 0 ? 0 : 1;
}
