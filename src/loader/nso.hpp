#pragma once

#include <array>
#include <optional>
#include <span>
#include <string>
#include <unordered_map>
#include <vector>

#include "common/nso_format.hpp"
#include "common/types.hpp"

namespace wasmnx::loader {

// Symbol extracted from NSO/ELF .dynsym or .symtab
struct Symbol {
    std::string name;
    u64 offset = 0;      // Module-relative offset (0 for undefined imports)
    u64 size = 0;
    u8 type = 0;         // ELF STT_* (2 = STT_FUNC)
    u8 bind = 0;         // ELF STB_* (0 = LOCAL, 1 = GLOBAL, 2 = WEAK)
    u16 shndx = 0;       // 0 = SHN_UNDEF (imported)
    u32 index = 0;

    bool IsDefined() const { return shndx != 0; }
    bool IsFunction() const { return type == 2; }  // STT_FUNC
};

// Relocation extracted from .rela.dyn or .rela.plt
struct Relocation {
    u64 offset = 0;      // Module-relative offset to patch
    u32 type = 0;        // R_AARCH64_*
    u32 sym_index = 0;
    i64 addend = 0;
    bool is_plt = false;
};

// Function frame record extracted from .eh_frame_hdr / .eh_frame FDEs
struct EhFde {
    u64 start_offset = 0;  // Module-relative start offset
    u64 size = 0;          // Function size in bytes (0 if only known from .eh_frame_hdr table)
    u64 lsda_offset = 0;   // Module-relative exception table (0 if the function catches nothing)
};

// Address the C++ unwinder resumes a function at to catch an exception or run cleanup code
struct LandingPad {
    u64 offset = 0;  // Module-relative offset
    u64 size = 0;    // Bytes up to the end of the function
};

// Loaded and parsed module image (from NSO0, ELF64, or raw AArch64 code)
struct LoadedModule {
    std::string module_name;
    std::array<u8, 0x20> build_id{};

    // Contiguous loaded image starting at module offset 0 (.text, .rodata, .data; excludes huge .bss)
    std::vector<u8> image;
    u64 virtual_size = 0;  // Full page-aligned virtual size including .bss

    // Segment layout (module-relative offsets)
    u64 text_offset = 0;
    u64 text_size = 0;
    u64 ro_offset = 0;
    u64 ro_size = 0;
    u64 data_offset = 0;
    u64 data_size = 0;
    u64 bss_offset = 0;
    u64 bss_size = 0;

    // Parsed dynamic metadata
    bool has_mod0 = false;
    u64 mod0_offset = 0;
    u64 dynamic_offset = 0;
    u64 init_offset = 0;
    u64 fini_offset = 0;
    std::vector<u64> init_array;

    // Symbols, relocations, and unwind FDEs
    std::vector<Symbol> symbols;
    std::unordered_map<std::string, u32> symbol_by_name;
    std::vector<Relocation> relocations;
    std::vector<u64> relr_code_targets;  // .text code targets decoded from ELF DT_RELR
    std::vector<EhFde> eh_fdes;

    // Well-known Nintendo Switch NVN entry symbols (module-relative offset if defined)
    std::optional<u64> nvn_bootstrap_loader_offset;
    std::optional<u64> nvn_private0_offset;
    bool imports_nvn_bootstrap_loader = false;
    bool imports_nvn_private0 = false;
    bool static_nvn_detected = false;
    std::optional<u32> nvn_api_major_hint;
    std::optional<u32> nvn_api_minor_hint;

    const Symbol* FindSymbol(std::string_view name) const;
};

// Detect statically-linked/stripped nvnBootstrapLoader in a LoadedModule by scanning
// .rodata for "nvnDeviceGetProcAddress\0" (and secondary "nvnDeviceInitialize\0") and
// matching .text callers passing the string in X0 to a valid AArch64 BL target.
bool DetectStaticNvnBootstrap(LoadedModule& mod);

// Raw LZ4 block decompression (NSO0 segment format, zero external dependencies).
// Returns true on success and exact size match (if exact_size is true).
bool Lz4Decompress(std::span<const u8> src, std::span<u8> dst, size_t* out_written = nullptr);

// Raw LZ4 block compression (compatible with NSO0 / Lz4Decompress).
std::vector<u8> Lz4Compress(std::span<const u8> src);

// Parse a Nintendo Switch NSO0 (or auto-detected NRO0) executable into a LoadedModule.
bool ParseNso(std::span<const u8> nso_bytes, LoadedModule& out, std::string* err = nullptr);

// Parse a Nintendo Switch NRO0 dynamic module into a LoadedModule.
bool ParseNro(std::span<const u8> nro_bytes, LoadedModule& out, std::string* err = nullptr);

// Parse a 64-bit little-endian AArch64 ELF (ET_EXEC / ET_DYN / ET_REL with PT_LOAD or .text/.rodata/.data)
// into a LoadedModule (used by CLI & AArch64 clang test suite).
bool ParseElf64(std::span<const u8> elf_bytes, LoadedModule& out, std::string* err = nullptr);

// Wrap a raw buffer of AArch64 machine code as a LoadedModule (text at offset 0).
LoadedModule LoadRawCode(std::span<const u8> code, std::string name = "raw");

// Pack a LoadedModule into a valid NSO0 binary (optionally LZ4-compressing segments).
std::vector<u8> BuildNso(const LoadedModule& mod, bool compress = true);

// Landing pads listed in the exception table of `fde` (may contain duplicates)
std::vector<LandingPad> ReadLandingPads(std::span<const u8> image, const EhFde& fde);

}  // namespace wasmnx::loader
