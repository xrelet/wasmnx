#pragma once

#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "common/types.hpp"
#include "runtime/fs/storage.hpp"

namespace wasmnx::runtime::fs {

struct RomFsDirEntry {
    u32 parent = 0xFFFFFFFFu;
    u32 sibling = 0xFFFFFFFFu;
    u32 first_child_dir = 0xFFFFFFFFu;
    u32 first_file = 0xFFFFFFFFu;
    u32 hash_next = 0xFFFFFFFFu;
    std::string name;
};

struct RomFsFileEntry {
    u32 parent = 0xFFFFFFFFu;
    u32 sibling = 0xFFFFFFFFu;
    u64 offset = 0;  // relative to body_offset
    u64 size = 0;
    u32 hash_next = 0xFFFFFFFFu;
    std::string name;
};

struct RomFsListItem {
    std::string name;
    bool is_directory = false;
    u64 size = 0;
};

class RomFs {
public:
    static constexpr u32 kInvalidPos = 0xFFFFFFFFu;

    bool Open(std::shared_ptr<IStorage> storage);

    bool IsOpen() const { return open_; }
    std::shared_ptr<IStorage> BaseStorage() const { return storage_; }

    // Path normalization: accepts "/", "/dir/file", "dir/file"
    std::optional<RomFsDirEntry> FindDirectory(std::string_view path, u32* out_pos = nullptr) const;
    std::optional<RomFsFileEntry> FindFile(std::string_view path) const;

    bool ListDirectory(std::string_view path, std::vector<RomFsListItem>& out_items) const;
    std::shared_ptr<IStorage> OpenFile(std::string_view path) const;
    std::size_t ReadFile(const RomFsFileEntry& entry, u64 offset, void* dst, std::size_t size) const;

private:
    bool ReadDirAt(u32 pos, RomFsDirEntry& out) const;
    bool ReadFileAt(u32 pos, RomFsFileEntry& out) const;
    void BuildPathIndices();
    static std::string NormalizePath(std::string_view path);
    static std::vector<std::string_view> SplitPath(std::string_view path);

    bool open_ = false;
    std::shared_ptr<IStorage> storage_;
    u64 body_offset_ = 0;
    std::vector<u8> dir_entries_;
    std::vector<u8> file_entries_;
    std::unordered_map<std::string, u32> dir_index_;
    std::unordered_map<std::string, u32> file_index_;
};

}  // namespace wasmnx::runtime::fs
