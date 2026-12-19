#pragma once

#include <array>
#include "common/types.hpp"

namespace wasmnx {

// NSO0 binary header (Nintendo Switch Executable)
struct NsoSegmentHeader {
    u32 file_offset;
    u32 memory_offset;
    u32 decompressed_size;
};

struct NsoHeader {
    u32 magic;  // "NSO0" = 0x304F534E
    u32 version;
    u32 reserved0;
    u32 flags;  // bit 0: text compressed, 1: ro compressed, 2: data compressed, 3..5: check hashes
    NsoSegmentHeader text;
    u32 module_name_offset;
    NsoSegmentHeader ro;
    u32 module_name_size;
    NsoSegmentHeader data;
    u32 bss_size;
    std::array<u8, 0x20> build_id;
    u32 text_compressed_size;
    u32 ro_compressed_size;
    u32 data_compressed_size;
    std::array<u8, 0x1C> reserved1;
    u32 api_info_offset;
    u32 api_info_size;
    u32 dynstr_offset;
    u32 dynstr_size;
    u32 dynsym_offset;
    u32 dynsym_size;
    std::array<u8, 0x20> text_hash;
    std::array<u8, 0x20> ro_hash;
    std::array<u8, 0x20> data_hash;
};
static_assert(sizeof(NsoHeader) == 0x100);

inline constexpr u32 kNsoMagic  = 0x304F534Eu;  // "NSO0"
inline constexpr u32 kMod0Magic = 0x30444F4Du;  // "MOD0"
inline constexpr u32 kPfs0Magic = 0x30534650u;  // "PFS0"

struct Mod0Header {
    u32 magic;  // "MOD0"
    i32 dynamic_offset;
    i32 bss_start_offset;
    i32 bss_end_offset;
    i32 eh_frame_hdr_start_offset;
    i32 eh_frame_hdr_end_offset;
    i32 runtime_module_offset;
};
static_assert(sizeof(Mod0Header) == 0x1C);

// Standard 64-bit ELF dynamic/symbol/relocation structures (little-endian)
struct Elf64Dyn {
    i64 d_tag;
    u64 d_val;
};

struct Elf64Sym {
    u32 st_name;
    u8  st_info;
    u8  st_other;
    u16 st_shndx;
    u64 st_value;
    u64 st_size;
};

struct Elf64Rela {
    u64 r_offset;
    u64 r_info;
    i64 r_addend;
};

inline constexpr i64 kDtNull      = 0;
inline constexpr i64 kDtPltRelSz  = 2;
inline constexpr i64 kDtHash      = 4;
inline constexpr i64 kDtStrTab    = 5;
inline constexpr i64 kDtSymTab    = 6;
inline constexpr i64 kDtRela      = 7;
inline constexpr i64 kDtRelaSz    = 8;
inline constexpr i64 kDtRelaEnt   = 9;
inline constexpr i64 kDtStrSz     = 10;
inline constexpr i64 kDtSymEnt    = 11;
inline constexpr i64 kDtInit      = 12;
inline constexpr i64 kDtFini      = 13;
inline constexpr i64 kDtJmpRel    = 23;
inline constexpr i64 kDtInitArray = 25;
inline constexpr i64 kDtInitArraySz = 27;
inline constexpr i64 kDtGnuHash   = 0x6ffffef5;

// AArch64 relocation types
inline constexpr u32 kRAarch64Abs64     = 257;
inline constexpr u32 kRAarch64GlobDat   = 1025;
inline constexpr u32 kRAarch64JumpSlot  = 1026;
inline constexpr u32 kRAarch64Relative  = 1027;

}  // namespace wasmnx
