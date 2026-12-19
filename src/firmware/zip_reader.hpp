#pragma once

#include <cstddef>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "common/types.hpp"
#include "runtime/fs/storage.hpp"

namespace wasmnx::firmware {

struct ZipEntry {
    std::string name;
    u16 compression_method = 0;  // 0 = Stored, 8 = Deflate
    u32 crc32 = 0;
    u64 compressed_size = 0;
    u64 uncompressed_size = 0;
    u64 local_header_offset = 0;
    bool is_directory = false;
};

// Pure C++20 RFC 1951 raw DEFLATE decompressor (zero external dependencies).
bool InflateRaw(std::span<const u8> compressed, std::vector<u8>& out, std::size_t expected_size = 0);

// Inflates at most `max_bytes` from a raw DEFLATE stream (for fast header peeking without inflating the full payload).
bool InflateRawPrefix(std::span<const u8> compressed, std::size_t max_bytes, std::vector<u8>& out);

// IEEE 802.3 CRC-32 (matching ZIP entry CRC-32).
u32 ComputeCrc32(std::span<const u8> data);

// Pure C++20 in-memory / IStorage ZIP reader supporting Stored (0) and Deflate (8),
// plus ZIP64 EOCD and extra fields.
class ZipReader {
public:
    static constexpr u16 kMethodStored  = 0;
    static constexpr u16 kMethodDeflate = 8;

    // Non-owning view over an in-memory ZIP buffer (caller must keep buffer alive).
    bool Open(std::span<const u8> data);

    // Opens a ZIP backed by any IStorage (MemoryStorage, FileStorage, SubStorage, etc.).
    bool Open(std::shared_ptr<runtime::fs::IStorage> storage);

    bool IsOpen() const { return open_; }
    const std::vector<ZipEntry>& Entries() const { return entries_; }
    const ZipEntry* FindEntry(std::string_view name) const;

    // Decompresses (or copies if Stored) the entry into `out` and verifies size + CRC-32.
    bool ExtractEntry(const ZipEntry& entry, std::vector<u8>& out) const;

    // Extracts up to `max_bytes` from the start of the entry (no CRC-32 check; stops inflating early for Deflate).
    bool ExtractEntryPrefix(const ZipEntry& entry, std::size_t max_bytes, std::vector<u8>& out) const;

    // Returns a zero-copy SubStorage for Stored entries, or an inflated MemoryStorage for Deflate entries.
    std::shared_ptr<runtime::fs::IStorage> OpenEntryStorage(const ZipEntry& entry) const;

private:
    bool ResolveDataOffset(const ZipEntry& entry, u64& out_data_offset) const;

    bool open_ = false;
    std::shared_ptr<runtime::fs::IStorage> storage_;
    std::vector<ZipEntry> entries_;
};

}  // namespace wasmnx::firmware
