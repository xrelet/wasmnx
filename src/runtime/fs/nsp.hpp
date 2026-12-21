#pragma once

#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "common/nso_format.hpp"
#include "common/types.hpp"
#include "runtime/fs/keystore.hpp"
#include "runtime/fs/nca.hpp"
#include "runtime/fs/pfs0.hpp"
#include "runtime/fs/romfs.hpp"
#include "runtime/fs/storage.hpp"

namespace wasmnx::runtime::fs {

struct NsoSymbolInfo {
    std::string name;
    u64 value = 0;   // offset in module image (0 if undefined import)
    u64 size = 0;
    u8 info = 0;
    u16 shndx = 0;
    bool is_defined() const { return shndx != 0; }
};

struct LoadedNso {
    std::string name;
    NsoHeader header{};
    std::vector<u8> text;
    std::vector<u8> ro;
    std::vector<u8> data;
    u32 bss_size = 0;
    std::vector<NsoSymbolInfo> symbols;

    const NsoSymbolInfo* FindSymbol(std::string_view sym_name) const;
};

// Pure portable LZ4 raw block decompressor (for NSO0 compressed segments and LZ4 Frame blocks)
bool DecompressLz4Block(const u8* src, std::size_t src_size, u8* dst, std::size_t dst_size);
bool DecompressLz4BlockPartial(const u8* src, std::size_t src_size, u8* dst, std::size_t dst_cap,
                               std::size_t& out_written);

// Parse & decompress an NSO0 binary and extract its dynsym/dynstr table
bool ParseNso(std::string_view name, std::span<const u8> raw_nso, LoadedNso& out_nso);

// High-level NSP package loader (supports Base NSP + optional Update/Patch NSP)
class NspPackage {
public:
    bool Open(std::shared_ptr<IStorage> storage, KeyStore& keys);
    bool OpenFile(const std::string& path, KeyStore& keys);

    // Optional: layer a patch/update NSP over this base NSP (updates ExeFS & BKTR RomFS)
    bool ApplyUpdate(std::shared_ptr<IStorage> update_storage, KeyStore& keys);
    bool ApplyUpdateFile(const std::string& update_path, KeyStore& keys);

    bool IsOpen() const { return open_; }
    u64 ProgramId() const;
    u8 BaseContentMetaType() const { return base_meta_type_; }
    u64 BaseMetaTitleId() const { return base_meta_title_id_; }
    bool IsBaseUpdateOnly() const;
    bool IsBaseDlcOnly() const;

    const Pfs0& Container() const { return pfs0_; }
    const Nca* BaseProgramNca() const { return base_program_nca_.get(); }
    const Nca* ActiveProgramNca() const { return patch_program_nca_ ? patch_program_nca_.get() : base_program_nca_.get(); }

    // Open active ExeFS (from update NCA if applied, else base NCA)
    bool OpenExeFs(Pfs0& out_exefs) const;

    // Load & decompress all NSOs in canonical Switch load order: rtld, main, subsdk0..9, sdk
    bool LoadExeFsNsos(std::vector<LoadedNso>& out_nsos) const;

    // Open active RomFS (handles BKTR patching automatically when update is applied)
    bool OpenRomFs(RomFs& out_romfs) const;
    std::shared_ptr<IStorage> OpenRomFsStorage() const;

private:
    static std::unique_ptr<Nca> FindProgramNca(const Pfs0& container, KeyStore& keys,
                                               std::unique_ptr<Nca>* out_bundled_patch = nullptr);
    static void InspectContentMeta(const Pfs0& container, KeyStore& keys, u8& out_meta_type, u64& out_title_id);

    bool open_ = false;
    u8 base_meta_type_ = 0;
    u64 base_meta_title_id_ = 0;
    Pfs0 pfs0_;
    Pfs0 update_pfs0_;
    std::unique_ptr<Nca> base_program_nca_;
    std::unique_ptr<Nca> patch_program_nca_;
};

}  // namespace wasmnx::runtime::fs
