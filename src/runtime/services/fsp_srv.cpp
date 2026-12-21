#include "runtime/services/services.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>

namespace wasmnx::runtime {

namespace {

// Switch nn::fs::DirectoryEntry (0x310 bytes)
struct FsDirectoryEntry {
    char name[0x301]{};
    u8 pad0[3]{};
    u8 type = 0;  // 0 = Directory, 1 = File
    u8 pad1[3]{};
    i64 file_size = 0;
};
static_assert(sizeof(FsDirectoryEntry) == 0x310);

// ============================================================================
// IStorage wrapper over fs::IStorage
// ============================================================================
class StorageService final : public IService {
public:
    explicit StorageService(std::shared_ptr<fs::IStorage> storage) : storage_(std::move(storage)) {}
    const char* Name() const override { return "IStorage"; }

    Result HandleCommand(IpcContext& ctx) override {
        switch (ctx.req.command_id) {
            case 0: {  // Read(i64 offset, i64 size, OutBuffer dst)
                i64 offset = ctx.req.ReadArgOr<i64>(0);
                i64 size = ctx.req.ReadArgOr<i64>(8);
                if (offset < 0 || size < 0) return fs_result::kInvalidOffset;
                u64 out_cap = ctx.OutBufferSize(0);
                u64 to_read = std::min<u64>(static_cast<u64>(size), out_cap);
                if (to_read == 0) return svc_result::kSuccess;
                if (!storage_) return fs_result::kInvalidOffset;
                const u64 storage_size = storage_->GetSize();
                if (storage_size == 0 || static_cast<u64>(offset) >= storage_size) {
                    return fs_result::kInvalidOffset;
                }
                to_read = std::min<u64>(to_read, storage_size - static_cast<u64>(offset));
                if (!ctx.req.recv_buffers.empty()) {
                    const VAddr out_va = ctx.req.recv_buffers[0].address;
                    if (out_va != 0) {
                        constexpr std::size_t kChunkSize = 1ULL << 20;  // 1 MiB
                        constexpr std::size_t kStackBufSize = 4096;
                        alignas(16) u8 stack_buf[kStackBufSize];
                        std::vector<u8> heap_buf;
                        u8* tmp_ptr = stack_buf;
                        std::size_t tmp_cap = kStackBufSize;
                        if (to_read > kStackBufSize) {
                            heap_buf.resize(static_cast<std::size_t>(std::min<u64>(to_read, kChunkSize)));
                            tmp_ptr = heap_buf.data();
                            tmp_cap = heap_buf.size();
                        }
                        u64 done = std::min<u64>(ctx.kernel.CurrentPendingReadProgress(), to_read);
                        while (done < to_read) {
                            const std::size_t chunk = static_cast<std::size_t>(
                                std::min<u64>(to_read - done, tmp_cap));
                            const std::size_t got = storage_->Read(
                                static_cast<u64>(offset) + done, tmp_ptr, chunk);
                            if (ctx.kernel.HasPendingBlobRead()) {
                                ctx.kernel.SetCurrentPendingReadProgress(done);
                                return svc_result::kSuccess;
                            }
                            if (got == 0) {
                                return fs_result::kDataCorrupted;
                            }
                            ctx.memory.WriteBytes(out_va + done, tmp_ptr, got);
                            done += got;
                            if (got < chunk) {
                                break;
                            }
                        }
                    }
                }
                return svc_result::kSuccess;
            }
            case 1:  // Write
                return fs_result::kUnsupportedOperation;
            case 2:  // Flush
                return svc_result::kSuccess;
            case 3:  // SetSize
                return fs_result::kUnsupportedOperation;
            case 4: {  // GetSize -> i64
                i64 sz = storage_ ? static_cast<i64>(storage_->GetSize()) : 0;
                ctx.resp.Push<i64>(sz);
                return svc_result::kSuccess;
            }
            case 5: {  // OperateRange -> QueryRangeInfo (0x40 bytes zeroed)
                ctx.resp.PushZero(0x40);
                return svc_result::kSuccess;
            }
            case 10:  // BatchRead (FW 23.0.0+ IStorageForBatchRead)
                return fs_result::kUnsupportedOperation;
            default:
                return sf_result::kUnknownCommandId;
        }
    }

private:
    std::shared_ptr<fs::IStorage> storage_;
};

// ============================================================================
// IDirectory (generic list-backed)
// ============================================================================
class DirectoryService final : public IService {
public:
    explicit DirectoryService(std::vector<FsDirectoryEntry> entries) : entries_(std::move(entries)) {}
    const char* Name() const override { return "IDirectory"; }

    Result HandleCommand(IpcContext& ctx) override {
        switch (ctx.req.command_id) {
            case 0: {  // Read -> out i64 entries_read, OutBuffer<FsDirectoryEntry>
                u64 cap_bytes = ctx.OutBufferSize(0);
                std::size_t max_entries = static_cast<std::size_t>(cap_bytes / sizeof(FsDirectoryEntry));
                std::size_t avail = (cursor_ < entries_.size()) ? (entries_.size() - cursor_) : 0;
                std::size_t count = std::min(max_entries, avail);
                if (count > 0) {
                    ctx.WriteOutBuffer(entries_.data() + cursor_, count * sizeof(FsDirectoryEntry), 0);
                    cursor_ += count;
                }
                ctx.resp.Push<i64>(static_cast<i64>(count));
                return svc_result::kSuccess;
            }
            case 1: {  // GetEntryCount -> out i64
                ctx.resp.Push<i64>(static_cast<i64>(entries_.size()));
                return svc_result::kSuccess;
            }
            default:
                return sf_result::kUnknownCommandId;
        }
    }

private:
    std::vector<FsDirectoryEntry> entries_;
    std::size_t cursor_ = 0;
};

// ============================================================================
// IFile for RomFS (read-only)
// ============================================================================
class RomFsFileService final : public IService {
public:
    explicit RomFsFileService(std::shared_ptr<fs::IStorage> storage) : storage_(std::move(storage)) {}
    const char* Name() const override { return "IFile(RomFS)"; }

    Result HandleCommand(IpcContext& ctx) override {
        switch (ctx.req.command_id) {
            case 0: {  // Read(u32 option, pad4, i64 offset, i64 size) -> out i64 bytes_read
                // Switch CMIF IFile::Read arg order: option(u32 @ 0), offset(i64 @ 8), size(i64 @ 16)
                i64 offset = ctx.req.ReadArgOr<i64>(8);
                i64 size = ctx.req.ReadArgOr<i64>(16);
                if (offset < 0 || size < 0) return fs_result::kInvalidOffset;
                u64 to_read = std::min<u64>(static_cast<u64>(size), ctx.OutBufferSize(0));
                u64 done = 0;
                if (to_read > 0 && storage_ && !ctx.req.recv_buffers.empty()) {
                    const VAddr out_va = ctx.req.recv_buffers[0].address;
                    if (out_va != 0) {
                        constexpr std::size_t kChunkSize = 1ULL << 20;  // 1 MiB
                        constexpr std::size_t kStackBufSize = 4096;
                        alignas(16) u8 stack_buf[kStackBufSize];
                        std::vector<u8> heap_buf;
                        u8* tmp_ptr = stack_buf;
                        std::size_t tmp_cap = kStackBufSize;
                        if (to_read > kStackBufSize) {
                            heap_buf.resize(static_cast<std::size_t>(std::min<u64>(to_read, kChunkSize)));
                            tmp_ptr = heap_buf.data();
                            tmp_cap = heap_buf.size();
                        }
                        done = std::min<u64>(ctx.kernel.CurrentPendingReadProgress(), to_read);
                        while (done < to_read) {
                            const std::size_t chunk = static_cast<std::size_t>(
                                std::min<u64>(to_read - done, tmp_cap));
                            const std::size_t got = storage_->Read(
                                static_cast<u64>(offset) + done, tmp_ptr, chunk);
                            if (ctx.kernel.HasPendingBlobRead()) {
                                ctx.kernel.SetCurrentPendingReadProgress(done);
                                return svc_result::kSuccess;
                            }
                            if (got > 0) {
                                ctx.memory.WriteBytes(out_va + done, tmp_ptr, got);
                                done += got;
                            }
                            if (got < chunk) {
                                break;
                            }
                        }
                    }
                }
                ctx.resp.Push<i64>(static_cast<i64>(done));
                return svc_result::kSuccess;
            }
            case 1: return fs_result::kUnsupportedOperation;
            case 2: return svc_result::kSuccess;  // Flush
            case 3: return fs_result::kUnsupportedOperation;
            case 4: {  // GetSize
                ctx.resp.Push<i64>(storage_ ? static_cast<i64>(storage_->GetSize()) : 0);
                return svc_result::kSuccess;
            }
            case 5: {  // OperateRange
                ctx.resp.PushZero(0x40);
                return svc_result::kSuccess;
            }
            default:
                return sf_result::kUnknownCommandId;
        }
    }

private:
    std::shared_ptr<fs::IStorage> storage_;
};

// ============================================================================
// IFileSystem for RomFS (read-only)
// ============================================================================
class RomFsFileSystemService final : public IService {
public:
    explicit RomFsFileSystemService(std::shared_ptr<fs::RomFs> romfs) : romfs_(std::move(romfs)) {}
    const char* Name() const override { return "IFileSystem(RomFS)"; }

    Result HandleCommand(IpcContext& ctx) override {
        switch (ctx.req.command_id) {
            case 7: {  // GetEntryType -> u32 (0=dir, 1=file)
                if (!romfs_) return fs_result::kPathNotFound;
                std::string path = ctx.ReadInPath(0);
                if (romfs_->FindDirectory(path).has_value()) {
                    ctx.resp.Push<u32>(0);
                    return svc_result::kSuccess;
                }
                if (romfs_->FindFile(path).has_value()) {
                    ctx.resp.Push<u32>(1);
                    return svc_result::kSuccess;
                }
                return fs_result::kPathNotFound;
            }
            case 8: {  // OpenFile
                if (!romfs_) return fs_result::kPathNotFound;
                std::string path = ctx.ReadInPath(0);
                auto st = romfs_->OpenFile(path);
                if (!st) return fs_result::kPathNotFound;
                return ctx.PushInterface(std::make_shared<RomFsFileService>(std::move(st)));
            }
            case 9: {  // OpenDirectory(u32 filter_flags)
                if (!romfs_) return fs_result::kPathNotFound;
                std::string path = ctx.ReadInPath(0);
                u32 mode = ctx.req.ReadArgOr<u32>(0, 3);
                std::vector<fs::RomFsListItem> items;
                if (!romfs_->ListDirectory(path, items)) return fs_result::kPathNotFound;
                std::vector<FsDirectoryEntry> entries;
                for (const auto& it : items) {
                    if (it.is_directory && (mode & 1u) == 0) continue;
                    if (!it.is_directory && (mode & 2u) == 0) continue;
                    FsDirectoryEntry e{};
                    std::size_t n = std::min<std::size_t>(it.name.size(), sizeof(e.name) - 1);
                    std::memcpy(e.name, it.name.data(), n);
                    e.type = it.is_directory ? 0 : 1;
                    e.file_size = static_cast<i64>(it.size);
                    entries.push_back(e);
                }
                return ctx.PushInterface(std::make_shared<DirectoryService>(std::move(entries)));
            }
            case 10:  // Commit
                return svc_result::kSuccess;
            case 11:  // GetFreeSpaceSize
                ctx.resp.Push<i64>(0);
                return svc_result::kSuccess;
            case 12:  // GetTotalSpaceSize
                ctx.resp.Push<i64>(romfs_ && romfs_->BaseStorage() ? static_cast<i64>(romfs_->BaseStorage()->GetSize()) : 0);
                return svc_result::kSuccess;
            default:
                return fs_result::kUnsupportedOperation;
        }
    }

private:
    std::shared_ptr<fs::RomFs> romfs_;
};

// ============================================================================
// IFile & IFileSystem for in-memory VirtualFileSystem (SaveData / SD Card)
// ============================================================================
class VirtualFileService final : public IService {
public:
    VirtualFileService(std::shared_ptr<VirtualFileSystem> vfs, std::string path)
        : vfs_(std::move(vfs)), path_(std::move(path)) {}
    const char* Name() const override { return "IFile(Virtual)"; }

    Result HandleCommand(IpcContext& ctx) override {
        std::lock_guard lock(vfs_->mutex);
        auto it = vfs_->files.find(path_);
        if (it == vfs_->files.end()) return fs_result::kPathNotFound;
        auto& data = it->second;

        switch (ctx.req.command_id) {
            case 0: {  // Read
                i64 offset = ctx.req.ReadArgOr<i64>(8);
                i64 size = ctx.req.ReadArgOr<i64>(16);
                if (offset < 0 || size < 0) return fs_result::kInvalidOffset;
                u64 to_read = std::min<u64>(static_cast<u64>(size), ctx.OutBufferSize(0));
                u64 avail = (static_cast<u64>(offset) < data.size()) ? (data.size() - static_cast<u64>(offset)) : 0;
                u64 n = std::min(to_read, avail);
                if (n > 0) {
                    ctx.WriteOutBuffer(data.data() + offset, static_cast<std::size_t>(n), 0);
                }
                ctx.resp.Push<i64>(static_cast<i64>(n));
                return svc_result::kSuccess;
            }
            case 1: {  // Write(u32 option @ 0, i64 offset @ 8, i64 size @ 16)
                i64 offset = ctx.req.ReadArgOr<i64>(8);
                i64 size = ctx.req.ReadArgOr<i64>(16);
                if (offset < 0 || size < 0) return fs_result::kInvalidOffset;
                auto in = ctx.ReadInBuffer(0);
                u64 n = std::min<u64>(static_cast<u64>(size), in.size());
                if (static_cast<u64>(offset) + n > data.size()) {
                    data.resize(static_cast<std::size_t>(static_cast<u64>(offset) + n), 0);
                }
                if (n > 0) {
                    std::memcpy(data.data() + offset, in.data(), static_cast<std::size_t>(n));
                }
                vfs_->MarkDirty(false);
                return svc_result::kSuccess;
            }
            case 2:  // Flush
                vfs_->MarkDirty(true);
                return svc_result::kSuccess;
            case 3: {  // SetSize
                i64 sz = ctx.req.ReadArgOr<i64>(0);
                if (sz < 0) return fs_result::kInvalidSize;
                data.resize(static_cast<std::size_t>(sz), 0);
                vfs_->MarkDirty(false);
                return svc_result::kSuccess;
            }
            case 4: {  // GetSize
                ctx.resp.Push<i64>(static_cast<i64>(data.size()));
                return svc_result::kSuccess;
            }
            case 5: {  // OperateRange
                ctx.resp.PushZero(0x40);
                return svc_result::kSuccess;
            }
            default:
                return sf_result::kUnknownCommandId;
        }
    }

private:
    std::shared_ptr<VirtualFileSystem> vfs_;
    std::string path_;
};

class VirtualFileSystemService final : public IService {
public:
    explicit VirtualFileSystemService(std::shared_ptr<VirtualFileSystem> vfs,
                                      std::string root_prefix = {})
        : vfs_(std::move(vfs)),
          root_prefix_(root_prefix.empty() ? std::string() : VirtualFileSystem::NormalizePath(root_prefix)) {
        if (!root_prefix_.empty() && root_prefix_ != "/") {
            std::lock_guard lock(vfs_->mutex);
            vfs_->EnsureParentDirsLocked(root_prefix_);
            vfs_->dirs[root_prefix_] = true;
        }
    }
    const char* Name() const override { return "IFileSystem(Virtual)"; }

    Result HandleCommand(IpcContext& ctx) override {
        std::lock_guard lock(vfs_->mutex);
        switch (ctx.req.command_id) {
            case 0: {  // CreateFile(u32 option @ 0, pad, i64 size @ 8)
                std::string path = ResolvePath(ctx.ReadInPath(0));
                i64 size = ctx.req.ReadArgOr<i64>(8);
                if (size < 0) return fs_result::kInvalidSize;
                if (vfs_->files.count(path) || vfs_->dirs.count(path)) return fs_result::kPathAlreadyExists;
                vfs_->EnsureParentDirsLocked(path);
                vfs_->files[path] = std::vector<u8>(static_cast<std::size_t>(size), 0);
                vfs_->MarkDirty(false);
                return svc_result::kSuccess;
            }
            case 1: {  // DeleteFile
                std::string path = ResolvePath(ctx.ReadInPath(0));
                if (!vfs_->files.erase(path)) return fs_result::kPathNotFound;
                vfs_->MarkDirty(false);
                return svc_result::kSuccess;
            }
            case 2: {  // CreateDirectory
                std::string path = ResolvePath(ctx.ReadInPath(0));
                if (vfs_->dirs.count(path) || vfs_->files.count(path)) return fs_result::kPathAlreadyExists;
                vfs_->EnsureParentDirsLocked(path);
                vfs_->dirs[path] = true;
                vfs_->MarkDirty(false);
                return svc_result::kSuccess;
            }
            case 3:  // DeleteDirectory
            case 4: {  // DeleteDirectoryRecursively
                std::string path = ResolvePath(ctx.ReadInPath(0));
                if (!vfs_->dirs.count(path)) return fs_result::kPathNotFound;
                const std::string protected_root = root_prefix_.empty() ? std::string("/") : root_prefix_;
                std::string prefix = (path == "/") ? "/" : (path + "/");
                for (auto it = vfs_->files.begin(); it != vfs_->files.end();) {
                    if (it->first.rfind(prefix, 0) == 0 && !IsHiddenNamespaceEntry(path, it->first)) {
                        it = vfs_->files.erase(it);
                    } else {
                        ++it;
                    }
                }
                for (auto it = vfs_->dirs.begin(); it != vfs_->dirs.end();) {
                    if (it->first != "/" && it->first != protected_root &&
                        (it->first == path ||
                         (it->first.rfind(prefix, 0) == 0 && !IsHiddenNamespaceEntry(path, it->first)))) {
                        it = vfs_->dirs.erase(it);
                    } else {
                        ++it;
                    }
                }
                vfs_->MarkDirty(false);
                return svc_result::kSuccess;
            }
            case 5: {  // RenameFile
                std::string src = ResolvePath(ctx.ReadInPath(0));
                std::string dst = ResolvePath(ctx.ReadInPath(1));
                auto it = vfs_->files.find(src);
                if (it == vfs_->files.end()) return fs_result::kPathNotFound;
                if (src != dst) {
                    vfs_->EnsureParentDirsLocked(dst);
                    vfs_->files[dst] = std::move(it->second);
                    vfs_->files.erase(it);
                    vfs_->MarkDirty(false);
                }
                return svc_result::kSuccess;
            }
            case 6: {  // RenameDirectory (recursive move of directory + all children)
                std::string src = ResolvePath(ctx.ReadInPath(0));
                std::string dst = ResolvePath(ctx.ReadInPath(1));
                if (!vfs_->dirs.count(src)) return fs_result::kPathNotFound;
                if (src == dst) return svc_result::kSuccess;
                if (vfs_->dirs.count(dst) || vfs_->files.count(dst)) return fs_result::kPathAlreadyExists;
                const std::string src_prefix = (src == "/") ? "/" : (src + "/");
                if (dst.rfind(src_prefix, 0) == 0) return fs_result::kInvalidArgument;

                std::vector<std::string> moved_dirs;
                for (auto it = vfs_->dirs.begin(); it != vfs_->dirs.end();) {
                    if (it->first == src || it->first.rfind(src_prefix, 0) == 0) {
                        std::string suffix = it->first.substr(src.size());
                        moved_dirs.push_back(VirtualFileSystem::NormalizePath(dst + suffix));
                        it = vfs_->dirs.erase(it);
                    } else {
                        ++it;
                    }
                }
                std::vector<std::pair<std::string, std::vector<u8>>> moved_files;
                for (auto it = vfs_->files.begin(); it != vfs_->files.end();) {
                    if (it->first.rfind(src_prefix, 0) == 0) {
                        std::string suffix = it->first.substr(src.size());
                        moved_files.emplace_back(VirtualFileSystem::NormalizePath(dst + suffix),
                                                 std::move(it->second));
                        it = vfs_->files.erase(it);
                    } else {
                        ++it;
                    }
                }
                vfs_->EnsureParentDirsLocked(dst);
                vfs_->dirs[dst] = true;
                for (auto& d : moved_dirs) {
                    vfs_->EnsureParentDirsLocked(d);
                    vfs_->dirs[std::move(d)] = true;
                }
                for (auto& [f, payload] : moved_files) {
                    vfs_->EnsureParentDirsLocked(f);
                    vfs_->files[std::move(f)] = std::move(payload);
                }
                vfs_->MarkDirty(false);
                return svc_result::kSuccess;
            }
            case 7: {  // GetEntryType -> u32 (0=dir, 1=file)
                std::string path = ResolvePath(ctx.ReadInPath(0));
                if (vfs_->dirs.count(path)) {
                    ctx.resp.Push<u32>(0);
                    return svc_result::kSuccess;
                }
                if (vfs_->files.count(path)) {
                    ctx.resp.Push<u32>(1);
                    return svc_result::kSuccess;
                }
                return fs_result::kPathNotFound;
            }
            case 8: {  // OpenFile
                std::string path = ResolvePath(ctx.ReadInPath(0));
                if (!vfs_->files.count(path)) return fs_result::kPathNotFound;
                return ctx.PushInterface(std::make_shared<VirtualFileService>(vfs_, path));
            }
            case 9: {  // OpenDirectory
                std::string path = ResolvePath(ctx.ReadInPath(0));
                u32 mode = ctx.req.ReadArgOr<u32>(0, 3);
                if (!vfs_->dirs.count(path)) return fs_result::kPathNotFound;
                std::string prefix = (path == "/") ? "/" : (path + "/");
                std::vector<FsDirectoryEntry> entries;
                if (mode & 1u) {
                    for (const auto& [d, _] : vfs_->dirs) {
                        if (d == path || d.rfind(prefix, 0) != 0) continue;
                        if (IsHiddenNamespaceEntry(path, d)) continue;
                        std::string rel = d.substr(prefix.size());
                        if (rel.find('/') != std::string::npos) continue;
                        FsDirectoryEntry e{};
                        std::memcpy(e.name, rel.data(), std::min<std::size_t>(rel.size(), sizeof(e.name) - 1));
                        e.type = 0;
                        entries.push_back(e);
                    }
                }
                if (mode & 2u) {
                    for (const auto& [f, bytes] : vfs_->files) {
                        if (f.rfind(prefix, 0) != 0) continue;
                        if (IsHiddenNamespaceEntry(path, f)) continue;
                        std::string rel = f.substr(prefix.size());
                        if (rel.find('/') != std::string::npos) continue;
                        FsDirectoryEntry e{};
                        std::memcpy(e.name, rel.data(), std::min<std::size_t>(rel.size(), sizeof(e.name) - 1));
                        e.type = 1;
                        e.file_size = static_cast<i64>(bytes.size());
                        entries.push_back(e);
                    }
                }
                return ctx.PushInterface(std::make_shared<DirectoryService>(std::move(entries)));
            }
            case 10:  // Commit
                vfs_->MarkDirty(true);
                return svc_result::kSuccess;
            case 11:  // GetFreeSpaceSize (256 MiB)
                ctx.resp.Push<i64>(256LL * 1024 * 1024);
                return svc_result::kSuccess;
            case 12:  // GetTotalSpaceSize (512 MiB)
                ctx.resp.Push<i64>(512LL * 1024 * 1024);
                return svc_result::kSuccess;
            case 13: {  // CleanDirectoryRecursively (delete all children, keep target dir)
                std::string path = ResolvePath(ctx.ReadInPath(0));
                if (!vfs_->dirs.count(path)) return fs_result::kPathNotFound;
                std::string prefix = (path == "/") ? "/" : (path + "/");
                bool erased = false;
                for (auto it = vfs_->files.begin(); it != vfs_->files.end();) {
                    if (it->first.rfind(prefix, 0) == 0 && !IsHiddenNamespaceEntry(path, it->first)) {
                        it = vfs_->files.erase(it);
                        erased = true;
                    } else {
                        ++it;
                    }
                }
                for (auto it = vfs_->dirs.begin(); it != vfs_->dirs.end();) {
                    if (it->first != path && it->first != "/" &&
                        it->first.rfind(prefix, 0) == 0 && !IsHiddenNamespaceEntry(path, it->first)) {
                        it = vfs_->dirs.erase(it);
                        erased = true;
                    } else {
                        ++it;
                    }
                }
                if (erased) vfs_->MarkDirty(false);
                return svc_result::kSuccess;
            }
            case 14: {  // GetFileTimeStampRaw (0x20 bytes)
                std::string path = ResolvePath(ctx.ReadInPath(0));
                if (!vfs_->files.count(path) && !vfs_->dirs.count(path)) {
                    return fs_result::kPathNotFound;
                }
                ctx.resp.PushZero(0x20);
                return svc_result::kSuccess;
            }
            case 16: {  // GetFileSystemAttribute (0xC0 bytes)
                ctx.resp.PushZero(0xC0);
                return svc_result::kSuccess;
            }
            default:
                return svc_result::kSuccess;
        }
    }

private:
    std::string ResolvePath(std::string_view raw) const {
        std::string norm = VirtualFileSystem::NormalizePath(raw);
        if (root_prefix_.empty() || root_prefix_ == "/") {
            return norm;
        }
        if (norm == "/") {
            return root_prefix_;
        }
        return root_prefix_ + norm;
    }

    bool IsHiddenNamespaceEntry(const std::string& parent_dir, const std::string& entry) const {
        if (!root_prefix_.empty() || parent_dir != "/") return false;
        return entry.rfind("/__", 0) == 0;
    }

    std::shared_ptr<VirtualFileSystem> vfs_;
    std::string root_prefix_;
};

class MultiCommitManagerService final : public IService {
public:
    explicit MultiCommitManagerService(std::shared_ptr<VirtualFileSystem> save_fs)
        : save_fs_(std::move(save_fs)) {}
    const char* Name() const override { return "IMultiCommitManager"; }
    Result HandleCommand(IpcContext& ctx) override {
        if (ctx.req.command_id == 1 && save_fs_) {  // Commit
            save_fs_->MarkDirty(true);
        }
        return svc_result::kSuccess;
    }

private:
    std::shared_ptr<VirtualFileSystem> save_fs_;
};

struct FsSaveDataInfo {
    u64 save_id_unknown = 0;
    u8 space = 1;  // User
    u8 type = 1;   // Account
    u8 pad0[6]{};
    std::array<u8, 16> user_id{};
    u64 save_id = 0;
    u64 title_id = 0;
    u64 save_image_size = 0;
    u16 index = 0;
    u8 rank = 0;
    u8 pad1[0x25]{};
};
static_assert(sizeof(FsSaveDataInfo) == 0x60);

class SaveDataInfoReaderService final : public IService {
public:
    SaveDataInfoReaderService(HorizonServices& services, u64 active_program_id) {
        auto vfs = services.SaveDataFs();
        if (vfs && active_program_id != 0) {
            std::lock_guard lock(vfs->mutex);
            u64 total_bytes = 0;
            bool has_account_files = false;
            for (const auto& [path, data] : vfs->files) {
                if (path.rfind("/__", 0) == 0) continue;
                has_account_files = true;
                total_bytes += data.size();
            }
            if (has_account_files) {
                FsSaveDataInfo info{};
                info.save_id_unknown = 1;
                info.space = 1;  // User
                info.type = 1;   // Account
                auto active_uid = services.ActiveUserId();
                info.user_id = HorizonServices::IsZeroUid(active_uid) ? services.DefaultUserId() : active_uid;
                info.save_id = 0;
                info.title_id = active_program_id;
                info.save_image_size = std::max<u64>(total_bytes, 0x4000ULL);
                entries_.push_back(info);
            }
        }
    }
    const char* Name() const override { return "ISaveDataInfoReader"; }

    Result HandleCommand(IpcContext& ctx) override {
        switch (ctx.req.command_id) {
            case 0: {  // ReadSaveDataInfo -> (i64 count, OutBuf SaveDataInfo[0x60])
                u64 cap_bytes = ctx.OutBufferSize(0);
                std::size_t max_entries = static_cast<std::size_t>(cap_bytes / sizeof(FsSaveDataInfo));
                std::size_t avail = (cursor_ < entries_.size()) ? (entries_.size() - cursor_) : 0;
                std::size_t count = std::min(max_entries, avail);
                if (count > 0) {
                    ctx.WriteOutBuffer(entries_.data() + cursor_, count * sizeof(FsSaveDataInfo), 0);
                    cursor_ += count;
                }
                ctx.resp.Push<i64>(static_cast<i64>(count));
                return svc_result::kSuccess;
            }
            default:
                return svc_result::kSuccess;
        }
    }

private:
    std::vector<FsSaveDataInfo> entries_;
    std::size_t cursor_ = 0;
};

class EventNotifierService final : public IService {
public:
    EventNotifierService() : ev_(KEventPair::Create(false)) {}
    const char* Name() const override { return "IEventNotifier"; }

    Result HandleCommand(IpcContext& ctx) override {
        switch (ctx.req.command_id) {
            case 0:  // GetEventHandle -> CopyHandle
                return ctx.PushCopyHandle(ev_.readable);
            default:
                return sf_result::kUnknownCommandId;
        }
    }

private:
    KEventPair ev_;
};

// ============================================================================
// fsp-srv (IFileSystemProxy)
// ============================================================================
class FspSrvService final : public IService {
public:
    explicit FspSrvService(HorizonServices& services) : services_(services) {}
    const char* Name() const override { return "fsp-srv"; }

    Result HandleCommand(IpcContext& ctx) override {
        auto try_open_sysdata_fs = [&](u64 program_id, u32 fs_type) -> std::shared_ptr<IService> {
            const bool is_sysdata = (program_id >= 0x0100000000000800ULL &&
                                     program_id <= 0x0100000000000FFFULL);
            if (is_sysdata || fs_type == 3u || fs_type == 6u) {
                if (auto sys_st = services_.OpenSystemDataRomFs(program_id)) {
                    auto rfs = std::make_shared<fs::RomFs>();
                    if (rfs->Open(sys_st)) {
                        return std::make_shared<RomFsFileSystemService>(std::move(rfs));
                    }
                }
            }
            return nullptr;
        };

        switch (ctx.req.command_id) {
            case 1:  // SetCurrentProcess
                return svc_result::kSuccess;
            case 7: {  // OpenFileSystemWithPatch(u32 fs_type @ 0, u64 program_id @ 8)
                const u32 fs_type = ctx.req.ReadArgOr<u32>(0, 0);
                const u64 program_id = ctx.req.ReadArgOr<u64>(8, 0);
                if (auto fs_svc = try_open_sysdata_fs(program_id, fs_type)) {
                    return ctx.PushInterface(std::move(fs_svc));
                }
                if (services_.MountedRomFs()) {
                    return ctx.PushInterface(std::make_shared<RomFsFileSystemService>(services_.MountedRomFs()));
                }
                return ctx.PushInterface(std::make_shared<VirtualFileSystemService>(services_.SdCardFs()));
            }
            case 8:     // OpenFileSystemWithIdObsolete(u64 program_id @ 0, u32 fs_type @ 8)
            case 10: {  // OpenFileSystemWithId(u64 program_id @ 0, u32 fs_type @ 8)
                const u64 program_id = ctx.req.ReadArgOr<u64>(0, 0);
                const u32 fs_type = ctx.req.ReadArgOr<u32>(8, 0);
                if (auto fs_svc = try_open_sysdata_fs(program_id, fs_type)) {
                    return ctx.PushInterface(std::move(fs_svc));
                }
                return ctx.PushInterface(std::make_shared<VirtualFileSystemService>(services_.SdCardFs()));
            }
            case 11:  // OpenBisFileSystem
            case 17:  // OpenHostFileSystem
            case 18:  // OpenSdCardFileSystem
            case 36:  // OpenHostFileSystemWithOption
                return ctx.PushInterface(std::make_shared<VirtualFileSystemService>(services_.SdCardFs()));
            case 9:    // OpenDataFileSystemByCurrentProcess (legacy)
            case 204:  // OpenDataFileSystemWithProgramIndex
                return ctx.PushInterface(std::make_shared<RomFsFileSystemService>(services_.MountedRomFs()));
            case 22:  // CreateSaveDataFileSystem
            case 23:  // CreateSaveDataFileSystemBySystemSaveDataId
            case 32:  // ExtendSaveDataFileSystem
            case 35:  // CreateSaveDataFileSystemWithHashSalt
            case 37:  // CreateSaveDataFileSystemWithCreationInfo2
                return svc_result::kSuccess;
            case 51:  // OpenSaveDataFileSystem(u8 space_id @ 0, SaveDataAttribute attr @ 8)
            case 52:  // OpenSaveDataFileSystemBySystemSaveDataId
            case 53:  // OpenReadOnlySaveDataFileSystem
            case 64: {  // OpenSaveDataInternalStorageFileSystem
                std::string ns_prefix;
                if (ctx.req.raw_data.size() >= 0x48) {
                    const u64 sys_save_id = ctx.req.ReadArgOr<u64>(8 + 0x18, 0);
                    const u8 save_type = ctx.req.ReadArgOr<u8>(8 + 0x20, 1);
                    const u16 save_index = ctx.req.ReadArgOr<u16>(8 + 0x22, 0);
                    char buf[48];
                    if (ctx.req.command_id == 52 || save_type == 0) {  // System
                        std::snprintf(buf, sizeof(buf), "/__sys_%016llx",
                                      static_cast<unsigned long long>(sys_save_id));
                        ns_prefix = buf;
                    } else if (save_type == 2) {  // Bcat
                        ns_prefix = "/__bcat";
                    } else if (save_type == 3) {  // Device
                        ns_prefix = "/__device";
                    } else if (save_type == 4) {  // Temporary
                        ns_prefix = "/__temp";
                    } else if (save_type == 5) {  // Cache
                        std::snprintf(buf, sizeof(buf), "/__cache_%u", static_cast<unsigned>(save_index));
                        ns_prefix = buf;
                    } else if (save_type == 6) {  // SystemBcat
                        ns_prefix = "/__sysbcat";
                    }
                    // save_type == 1 (Account) uses empty prefix (clean root `/`)
                }
                return ctx.PushInterface(std::make_shared<VirtualFileSystemService>(
                    services_.SaveDataFs(), std::move(ns_prefix)));
            }
            case 60:  // OpenSaveDataInfoReader
            case 61:  // OpenSaveDataInfoReaderBySaveDataSpaceId
            case 62:  // OpenSaveDataInfoReaderOnlyCacheStorage
            case 65:  // OpenSaveDataInfoReaderWithFilter
                return ctx.PushInterface(std::make_shared<SaveDataInfoReaderService>(
                    services_, ctx.kernel.Process().ProgramId()));
            case 200:  // OpenDataStorageByCurrentProcess -> RomFS IStorage
            case 203:  // OpenPatchDataStorageByCurrentProcess
            case 205:  // OpenDataStorageWithProgramIndex
            case 210:  // OpenDataStorageByCurrentProcessForBatchRead (FW 23.0.0+)
            case 212:  // OpenDataStorageWithProgramIndexForBatchRead (FW 23.0.0+)
            case 213:  // OpenDataStorageByPathForBatchRead (FW 23.0.0+)
                return ctx.PushInterface(std::make_shared<StorageService>(services_.RomFsStorage()));
            case 201:  // OpenDataStorageByProgramId(u64 program_id)
            case 211: { // OpenDataStorageByProgramIdForBatchRead(u64 program_id)
                u64 pid = ctx.req.ReadArgOr<u64>(0, 0);
                if (pid != 0 && pid != ctx.kernel.Process().ProgramId()) {
                    if (auto sys_st = services_.OpenSystemDataRomFs(pid)) {
                        return ctx.PushInterface(std::make_shared<StorageService>(std::move(sys_st)));
                    }
                }
                return ctx.PushInterface(std::make_shared<StorageService>(services_.RomFsStorage()));
            }
            case 202: {  // OpenDataStorageByDataId(u8 storage_id @ 0, u64 data_id @ 8)
                u64 data_id = ctx.req.ReadArgOr<u64>(8, 0);
                if (data_id != 0) {
                    if (auto sys_st = services_.OpenSystemDataRomFs(data_id)) {
                        if (ctx.kernel.TraceIpcEnabled()) {
                            char b[96];
                            std::snprintf(b, sizeof(b), "[fsp-srv] OpenDataStorageByDataId(0x%016llx) -> mounted (%llu B)",
                                          static_cast<unsigned long long>(data_id),
                                          static_cast<unsigned long long>(sys_st->GetSize()));
                            ctx.kernel.AppendLog(b);
                        }
                        return ctx.PushInterface(std::make_shared<StorageService>(std::move(sys_st)));
                    }
                    if (ctx.kernel.TraceIpcEnabled()) {
                        char b[96];
                        std::snprintf(b, sizeof(b), "[fsp-srv] OpenDataStorageByDataId(0x%016llx) -> NOT FOUND",
                                      static_cast<unsigned long long>(data_id));
                        ctx.kernel.AppendLog(b);
                    }
                    return fs_result::kPathNotFound;
                }
                return ctx.PushInterface(std::make_shared<StorageService>(services_.RomFsStorage()));
            }
            case 510:  // OpenSystemDataUpdateEventNotifier -> IEventNotifier
                return ctx.PushInterface(std::make_shared<EventNotifierService>());
            case 601:  // QuerySaveDataTotalSize
                ctx.resp.Push<i64>(16LL * 1024 * 1024);
                return svc_result::kSuccess;
            case 612:  // GetFreeSpaceSizeForSaveData
                ctx.resp.Push<i64>(256LL * 1024 * 1024);
                return svc_result::kSuccess;
            case 631:  // IsSdCardAccessible
                ctx.resp.Push<u8>(1);
                return svc_result::kSuccess;
            case 1004:  // SetGlobalAccessLogMode
                access_log_mode_ = ctx.req.ReadArgOr<u32>(0);
                return svc_result::kSuccess;
            case 1005:  // GetGlobalAccessLogMode
                ctx.resp.Push<u32>(access_log_mode_);
                return svc_result::kSuccess;
            case 1006:  // OutputAccessLogToSdCard
            case 1016:  // FlushAccessLogOnSdCard
            case 1017:  // OutputApplicationInfoAccessLog
                return svc_result::kSuccess;
            case 1011:  // GetProgramIndexForAccessLog
                ctx.resp.Push<i32>(0);
                ctx.resp.Push<i32>(1);
                return svc_result::kSuccess;
            case 1200:  // OpenMultiCommitManager
                return ctx.PushInterface(std::make_shared<MultiCommitManagerService>(services_.SaveDataFs()));
            default:
                return svc_result::kSuccess;
        }
    }

private:
    HorizonServices& services_;
    u32 access_log_mode_ = 0;
};

}  // namespace

void RegisterFspSrvService(HorizonKernel& kernel, HorizonServices& services) {
    kernel.RegisterService("fsp-srv", [&services]() {
        return std::make_shared<FspSrvService>(services);
    });
}

}  // namespace wasmnx::runtime
