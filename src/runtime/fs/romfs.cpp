#include "runtime/fs/romfs.hpp"

#include <cstring>

namespace wasmnx::runtime::fs {

namespace {

struct RomFsHeaderRaw {
    i64 header_size;
    i64 dir_bucket_offset;
    i64 dir_bucket_size;
    i64 dir_entry_offset;
    i64 dir_entry_size;
    i64 file_bucket_offset;
    i64 file_bucket_size;
    i64 file_entry_offset;
    i64 file_entry_size;
    i64 body_offset;
};
static_assert(sizeof(RomFsHeaderRaw) == 0x50);

template <typename T>
T LoadLE(const u8* p) {
    T v{};
    std::memcpy(&v, p, sizeof(T));
    return v;
}

}  // namespace

bool RomFs::Open(std::shared_ptr<IStorage> storage) {
    open_ = false;
    dir_entries_.clear();
    file_entries_.clear();
    storage_ = std::move(storage);
    if (!storage_ || storage_->GetSize() < sizeof(RomFsHeaderRaw)) return false;

    RomFsHeaderRaw hdr{};
    if (!storage_->ReadObject(0, hdr)) return false;
    if (hdr.header_size != static_cast<i64>(sizeof(RomFsHeaderRaw))) return false;
    if (hdr.dir_entry_offset < 0 || hdr.dir_entry_size < 0 ||
        hdr.file_entry_offset < 0 || hdr.file_entry_size < 0 ||
        hdr.body_offset < 0) {
        return false;
    }

    const u64 total = storage_->GetSize();
    if (static_cast<u64>(hdr.dir_entry_offset) + static_cast<u64>(hdr.dir_entry_size) > total ||
        static_cast<u64>(hdr.file_entry_offset) + static_cast<u64>(hdr.file_entry_size) > total) {
        return false;
    }

    body_offset_ = static_cast<u64>(hdr.body_offset);
    dir_entries_.resize(static_cast<std::size_t>(hdr.dir_entry_size));
    if (!dir_entries_.empty() &&
        storage_->Read(static_cast<u64>(hdr.dir_entry_offset), dir_entries_.data(), dir_entries_.size()) != dir_entries_.size()) {
        dir_entries_.clear();
        return false;
    }

    file_entries_.resize(static_cast<std::size_t>(hdr.file_entry_size));
    if (!file_entries_.empty() &&
        storage_->Read(static_cast<u64>(hdr.file_entry_offset), file_entries_.data(), file_entries_.size()) != file_entries_.size()) {
        dir_entries_.clear();
        file_entries_.clear();
        return false;
    }

    open_ = true;
    return true;
}

bool RomFs::ReadDirAt(u32 pos, RomFsDirEntry& out) const {
    if (pos == kInvalidPos || static_cast<std::size_t>(pos) + 24 > dir_entries_.size()) {
        return false;
    }
    const u8* p = dir_entries_.data() + pos;
    out.parent = LoadLE<u32>(p + 0);
    out.sibling = LoadLE<u32>(p + 4);
    out.first_child_dir = LoadLE<u32>(p + 8);
    out.first_file = LoadLE<u32>(p + 12);
    out.hash_next = LoadLE<u32>(p + 16);
    u32 name_size = LoadLE<u32>(p + 20);
    if (static_cast<std::size_t>(pos) + 24 + name_size > dir_entries_.size()) {
        return false;
    }
    out.name.assign(reinterpret_cast<const char*>(p + 24), name_size);
    return true;
}

bool RomFs::ReadFileAt(u32 pos, RomFsFileEntry& out) const {
    if (pos == kInvalidPos || static_cast<std::size_t>(pos) + 32 > file_entries_.size()) {
        return false;
    }
    const u8* p = file_entries_.data() + pos;
    out.parent = LoadLE<u32>(p + 0);
    out.sibling = LoadLE<u32>(p + 4);
    out.offset = LoadLE<u64>(p + 8);
    out.size = LoadLE<u64>(p + 16);
    out.hash_next = LoadLE<u32>(p + 24);
    u32 name_size = LoadLE<u32>(p + 28);
    if (static_cast<std::size_t>(pos) + 32 + name_size > file_entries_.size()) {
        return false;
    }
    out.name.assign(reinterpret_cast<const char*>(p + 32), name_size);
    return true;
}

std::vector<std::string_view> RomFs::SplitPath(std::string_view path) {
    std::vector<std::string_view> parts;
    std::size_t i = 0;
    while (i < path.size()) {
        while (i < path.size() && (path[i] == '/' || path[i] == '\\')) ++i;
        if (i >= path.size()) break;
        std::size_t j = i;
        while (j < path.size() && path[j] != '/' && path[j] != '\\') ++j;
        std::string_view comp = path.substr(i, j - i);
        if (!comp.empty() && comp != ".") {
            parts.push_back(comp);
        }
        i = j;
    }
    return parts;
}

std::optional<RomFsDirEntry> RomFs::FindDirectory(std::string_view path, u32* out_pos) const {
    if (!open_) return std::nullopt;
    RomFsDirEntry cur{};
    u32 cur_pos = 0;  // root dir is always at offset 0
    if (!ReadDirAt(cur_pos, cur)) return std::nullopt;

    auto parts = SplitPath(path);
    for (std::string_view comp : parts) {
        u32 child = cur.first_child_dir;
        bool found = false;
        while (child != kInvalidPos) {
            RomFsDirEntry entry{};
            if (!ReadDirAt(child, entry)) return std::nullopt;
            if (entry.name == comp) {
                cur = std::move(entry);
                cur_pos = child;
                found = true;
                break;
            }
            child = entry.sibling;
        }
        if (!found) return std::nullopt;
    }
    if (out_pos) *out_pos = cur_pos;
    return cur;
}

std::optional<RomFsFileEntry> RomFs::FindFile(std::string_view path) const {
    if (!open_) return std::nullopt;
    auto parts = SplitPath(path);
    if (parts.empty()) return std::nullopt;

    RomFsDirEntry cur{};
    if (!ReadDirAt(0, cur)) return std::nullopt;

    for (std::size_t i = 0; i + 1 < parts.size(); ++i) {
        u32 child = cur.first_child_dir;
        bool found = false;
        while (child != kInvalidPos) {
            RomFsDirEntry entry{};
            if (!ReadDirAt(child, entry)) return std::nullopt;
            if (entry.name == parts[i]) {
                cur = std::move(entry);
                found = true;
                break;
            }
            child = entry.sibling;
        }
        if (!found) return std::nullopt;
    }

    u32 file_pos = cur.first_file;
    while (file_pos != kInvalidPos) {
        RomFsFileEntry f{};
        if (!ReadFileAt(file_pos, f)) return std::nullopt;
        if (f.name == parts.back()) {
            return f;
        }
        file_pos = f.sibling;
    }
    return std::nullopt;
}

bool RomFs::ListDirectory(std::string_view path, std::vector<RomFsListItem>& out_items) const {
    out_items.clear();
    auto dir = FindDirectory(path);
    if (!dir) return false;

    u32 dpos = dir->first_child_dir;
    while (dpos != kInvalidPos) {
        RomFsDirEntry d{};
        if (!ReadDirAt(dpos, d)) break;
        out_items.push_back(RomFsListItem{std::move(d.name), true, 0});
        dpos = d.sibling;
    }

    u32 fpos = dir->first_file;
    while (fpos != kInvalidPos) {
        RomFsFileEntry f{};
        if (!ReadFileAt(fpos, f)) break;
        out_items.push_back(RomFsListItem{std::move(f.name), false, f.size});
        fpos = f.sibling;
    }
    return true;
}

std::shared_ptr<IStorage> RomFs::OpenFile(std::string_view path) const {
    auto f = FindFile(path);
    if (!f || !storage_) return nullptr;
    return std::make_shared<SubStorage>(storage_, body_offset_ + f->offset, f->size);
}

std::size_t RomFs::ReadFile(const RomFsFileEntry& entry, u64 offset, void* dst, std::size_t size) const {
    if (!open_ || !storage_ || offset >= entry.size || size == 0) return 0;
    std::size_t to_read = static_cast<std::size_t>(std::min<u64>(size, entry.size - offset));
    return storage_->Read(body_offset_ + entry.offset + offset, dst, to_read);
}

}  // namespace wasmnx::runtime::fs
