#include "runtime/fs/pfs0.hpp"

#include <cstring>

#include "common/nso_format.hpp"

namespace wasmnx::runtime::fs {

namespace {

struct Pfs0HeaderRaw {
    u32 magic;
    u32 file_count;
    u32 string_table_size;
    u32 reserved;
};
static_assert(sizeof(Pfs0HeaderRaw) == 16);

struct Pfs0FileEntryRaw {
    u64 offset;
    u64 size;
    u32 name_offset;
    u32 reserved;
};
static_assert(sizeof(Pfs0FileEntryRaw) == 24);

struct Hfs0FileEntryRaw {
    u64 offset;
    u64 size;
    u32 name_offset;
    u32 hash_size;
    u64 padding;
    u8 hash[32];
};
static_assert(sizeof(Hfs0FileEntryRaw) == 64);

constexpr u32 kHfs0Magic = 0x30534648u;  // "HFS0"

}  // namespace

bool Pfs0::Open(std::shared_ptr<IStorage> storage) {
    open_ = false;
    entries_.clear();
    storage_ = std::move(storage);
    if (!storage_ || storage_->GetSize() < sizeof(Pfs0HeaderRaw)) return false;

    Pfs0HeaderRaw hdr{};
    if (!storage_->ReadObject(0, hdr)) return false;

    bool is_hfs0 = false;
    if (hdr.magic == kPfs0Magic) {
        is_hfs0 = false;
    } else if (hdr.magic == kHfs0Magic) {
        is_hfs0 = true;
    } else {
        return false;
    }

    if (hdr.file_count > 65536 || hdr.string_table_size > 16 * 1024 * 1024) {
        return false;
    }

    const std::size_t entry_size = is_hfs0 ? sizeof(Hfs0FileEntryRaw) : sizeof(Pfs0FileEntryRaw);
    const u64 entries_off = sizeof(Pfs0HeaderRaw);
    const u64 strtab_off = entries_off + static_cast<u64>(hdr.file_count) * entry_size;
    data_offset_ = strtab_off + hdr.string_table_size;
    if (data_offset_ > storage_->GetSize()) return false;

    std::vector<u8> raw_entries(static_cast<std::size_t>(hdr.file_count) * entry_size);
    if (!raw_entries.empty() && storage_->Read(entries_off, raw_entries.data(), raw_entries.size()) != raw_entries.size()) {
        return false;
    }

    std::vector<char> strtab(hdr.string_table_size);
    if (!strtab.empty() && storage_->Read(strtab_off, strtab.data(), strtab.size()) != strtab.size()) {
        return false;
    }

    entries_.reserve(hdr.file_count);
    for (u32 i = 0; i < hdr.file_count; ++i) {
        u64 f_off = 0, f_sz = 0;
        u32 name_off = 0;
        if (is_hfs0) {
            Hfs0FileEntryRaw e{};
            std::memcpy(&e, raw_entries.data() + i * sizeof(Hfs0FileEntryRaw), sizeof(e));
            f_off = e.offset;
            f_sz = e.size;
            name_off = e.name_offset;
        } else {
            Pfs0FileEntryRaw e{};
            std::memcpy(&e, raw_entries.data() + i * sizeof(Pfs0FileEntryRaw), sizeof(e));
            f_off = e.offset;
            f_sz = e.size;
            name_off = e.name_offset;
        }

        std::string name;
        if (name_off < strtab.size()) {
            const char* s = strtab.data() + name_off;
            std::size_t max_n = strtab.size() - name_off;
            std::size_t len = 0;
            while (len < max_n && s[len] != '\0') ++len;
            name.assign(s, len);
        }

        entries_.push_back(Pfs0Entry{std::move(name), f_off, f_sz});
    }

    open_ = true;
    return true;
}

const Pfs0Entry* Pfs0::FindEntry(std::string_view name) const {
    for (const auto& e : entries_) {
        if (e.name == name) return &e;
    }
    return nullptr;
}

std::shared_ptr<IStorage> Pfs0::OpenFile(std::string_view name) const {
    const Pfs0Entry* e = FindEntry(name);
    if (!e) return nullptr;
    return OpenFile(*e);
}

std::shared_ptr<IStorage> Pfs0::OpenFile(const Pfs0Entry& entry) const {
    if (!open_ || !storage_) return nullptr;
    if (data_offset_ + entry.offset > storage_->GetSize()) return nullptr;
    u64 max_sz = storage_->GetSize() - (data_offset_ + entry.offset);
    return std::make_shared<SubStorage>(storage_, data_offset_ + entry.offset, std::min(entry.size, max_sz));
}

}  // namespace wasmnx::runtime::fs
