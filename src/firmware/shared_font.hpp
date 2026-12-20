#pragma once

#include <array>
#include <cstddef>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "common/types.hpp"

namespace wasmnx::firmware {

enum class SharedFontType : u32 {
    Standard                  = 0,
    ChineseSimplified         = 1,
    ExtendedChineseSimplified = 2,
    ChineseTraditional        = 3,
    Korean                    = 4,
    NintendoExtension         = 5,
    NintendoExtension2        = 6,
    Count                     = 7,
};

struct SharedFontEntry {
    SharedFontType type = SharedFontType::Standard;
    u64 source_program_id = 0;
    std::string filename;
    u32 header_offset = 0;         // Offset of the 8-byte decoded BFTTF header in SharedMemory
    u32 shared_memory_offset = 0;  // Offset of decoded TTF data (header_offset + 8), for pl:u GetSharedMemoryAddressOffset
    u32 size = 0;                  // Decoded TTF size in bytes, for pl:u GetSize
    u32 xor_key = 0;               // Little-endian XOR key used to decode BFTTF
    bool loaded = false;
};

// Decodes Nintendo Switch BFTTF shared fonts and packs all 6 application SharedFonts
// into the exact 0x1100000-byte Horizon `pl:u` SharedMemory layout.
class SharedFontPacker {
public:
    static constexpr std::size_t kSharedMemorySize = 0x1100000;  // 17 MiB
    static constexpr std::size_t kBfttfHeaderSize  = 8;
    static constexpr u32 kBfttfDecodedMagic        = 0x18029A7Fu;  // LE bytes: 7F 9A 02 18
    static constexpr u32 kBfttfKeySwitchV1         = 0x06186249u;  // LE key (BE: 0x49621806, magic BE: 0x36F81A1E)
    static constexpr u32 kBfttfKeySwitchV2         = 0x028501A6u;  // LE key (BE: 0xA6018502)
    static constexpr std::size_t kFontCount        = static_cast<std::size_t>(SharedFontType::Count);

    static bool IsValidTrueTypeMagic(std::span<const u8> ttf);
    static const char* FontTypeName(SharedFontType type);

    // Decodes a BFTTF blob into raw TrueType/OpenType bytes.
    // Optionally outputs the LE XOR key used and the raw 4-byte encrypted size word from header[4..7].
    static bool DecodeBfttf(std::span<const u8> bfttf, std::vector<u8>& out_ttf,
                            u32* out_used_key = nullptr, u32* out_raw_size_word = nullptr);

    void Reset();

    // Decodes and stages a BFTTF font for the specified SharedFontType slot.
    bool AddBfttfFont(SharedFontType type, std::span<const u8> bfttf,
                      u64 source_program_id = 0, std::string filename = {});

    // Packs all staged fonts into the 0x1100000-byte SharedMemory image and builds the offset/size table.
    // Set `release_staged` to true to free the temporary staged font copies immediately after packing.
    bool Pack(bool release_staged = false);

    bool IsPacked() const { return packed_; }
    const std::vector<u8>& SharedMemory() const { return shared_memory_; }
    std::size_t UsedBytes() const { return used_bytes_; }

    const SharedFontEntry& Entry(SharedFontType type) const {
        return entries_[static_cast<std::size_t>(type)];
    }

    const std::array<SharedFontEntry, kFontCount>& Entries() const { return entries_; }

    bool IsLoaded(SharedFontType type) const {
        return static_cast<std::size_t>(type) < kFontCount &&
               entries_[static_cast<std::size_t>(type)].loaded;
    }

    std::size_t LoadedCount() const;
    bool HasAllFonts() const { return LoadedCount() == kFontCount; }

    // Returns a view of the decoded TrueType bytes inside the packed SharedMemory image.
    std::span<const u8> GetFontData(SharedFontType type) const;

    // Returns font types, offsets, and sizes in Horizon pl:u language priority order.
    // Returns true if all 6 fonts are loaded.
    bool GetFontsInOrderOfPriority(std::string_view language_code,
                                   std::array<u32, kFontCount>& out_types,
                                   std::array<u32, kFontCount>& out_offsets,
                                   std::array<u32, kFontCount>& out_sizes,
                                   u32& out_count) const;

private:
    struct StagedFont {
        bool present = false;
        u64 source_program_id = 0;
        std::string filename;
        u32 xor_key = 0;
        u32 raw_size_word = 0;
        std::vector<u8> ttf_data;
    };

    std::array<StagedFont, kFontCount> staged_{};
    std::array<SharedFontEntry, kFontCount> entries_{};
    std::vector<u8> shared_memory_;
    std::size_t used_bytes_ = 0;
    bool packed_ = false;
};

}  // namespace wasmnx::firmware
