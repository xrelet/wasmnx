#pragma once

#include <array>
#include <memory>
#include <optional>
#include <vector>

#include "common/types.hpp"
#include "runtime/fs/crypto.hpp"
#include "runtime/fs/keystore.hpp"
#include "runtime/fs/pfs0.hpp"
#include "runtime/fs/romfs.hpp"
#include "runtime/fs/storage.hpp"

namespace wasmnx::runtime::fs {

enum class NcaContentType : u8 {
    Program    = 0,
    Meta       = 1,
    Control    = 2,
    Manual     = 3,
    Data       = 4,
    PublicData = 5,
};

enum class NcaFsType : u8 {
    RomFs       = 0,
    PartitionFs = 1,
};

enum class NcaHashType : u8 {
    Auto                      = 0,
    None                      = 1,
    HierarchicalSha256        = 2,
    HierarchicalIntegrity     = 3,
};

enum class NcaEncryptionType : u8 {
    Auto                  = 0,
    None                  = 1,
    AesXts                = 2,
    AesCtr                = 3,
    AesCtrEx              = 4,
    AesCtrSkipLayerHash   = 5,
    AesCtrExSkipLayerHash = 6,
};

struct NcaFsInfo {
    u32 start_sector = 0;
    u32 end_sector = 0;
    u32 hash_sectors = 0;
    u32 reserved = 0;
};

struct NcaSectionSummary {
    bool present = false;
    u64 offset = 0;
    u64 size = 0;
    NcaFsType fs_type = NcaFsType::RomFs;
    NcaHashType hash_type = NcaHashType::None;
    NcaEncryptionType encryption_type = NcaEncryptionType::None;
    u64 fs_data_offset = 0;  // relative to section start (after hash/IVFC layers)
    u64 fs_data_size = 0;
    u64 aes_ctr_upper_iv = 0;
    bool has_bktr_indirect = false;
    bool has_bktr_aes_ctr_ex = false;
    u64 indirect_offset = 0;
    u64 indirect_size = 0;
    std::array<u8, 16> indirect_header{};
    u64 aes_ctr_ex_offset = 0;
    u64 aes_ctr_ex_size = 0;
    std::array<u8, 16> aes_ctr_ex_header{};
    bool has_compression = false;
    u64 compression_offset = 0;
    u64 compression_size = 0;
    std::array<u8, 16> compression_header{};
};

class Nca {
public:
    static constexpr u32 kNca3Magic = 0x3341434Eu;  // "NCA3"
    static constexpr u32 kNca2Magic = 0x3241434Eu;  // "NCA2"
    static constexpr u64 kSectorSize = 0x200;

    bool Open(std::shared_ptr<IStorage> storage, const KeyStore& keys);

    bool IsOpen() const { return open_; }
    NcaContentType ContentType() const { return content_type_; }
    u64 ProgramId() const { return program_id_; }
    u64 ContentSize() const { return content_size_; }
    u8 KeyGeneration() const { return key_generation_; }
    bool HasRightsId() const { return has_rights_id_; }
    const Key128& RightsId() const { return rights_id_; }
    bool HasCtrKey() const { return has_ctr_key_; }
    const Key128& CtrKey() const { return ctr_key_; }

    static constexpr std::size_t kHeaderSize = 0xC00;
    using Header = std::array<u8, kHeaderSize>;
    const Header& DecryptedHeader() const { return header_; }

    // True if this NCA is a Patch/Update NCA (TitleID ends in 0x800 or contains BKTR patch sections)
    bool IsPatch() const {
        if ((program_id_ & 0xFFFULL) == 0x800ULL) return true;
        for (const auto& s : sections_) {
            if (s.present && (s.has_bktr_indirect || s.has_bktr_aes_ctr_ex)) return true;
        }
        return false;
    }

    // True if this NCA belongs to DLC / Add-On Content (low 12 bits neither 0x000 nor 0x800)
    bool IsDlc() const {
        const u64 low12 = program_id_ & 0xFFFULL;
        return program_id_ != 0 && low12 != 0ULL && low12 != 0x800ULL;
    }

    const NcaSectionSummary& Section(int idx) const { return sections_[idx]; }

    // Open raw decrypted section storage (before IVFC / HierarchicalSha256 stripping)
    std::shared_ptr<IStorage> OpenRawSection(int idx, const Nca* base_nca = nullptr) const;

    // Open inner filesystem payload (PFS0 for ExeFS, RomFS storage for RomFS)
    std::shared_ptr<IStorage> OpenFsSection(int idx, const Nca* base_nca = nullptr) const;

    // Convenience: find and open ExeFS (PartitionFs) or RomFS section
    int FindSectionByType(NcaFsType type) const;
    bool OpenExeFs(Pfs0& out_exefs) const;
    bool OpenLogoPfs0(Pfs0& out_logo) const;
    bool OpenRomFs(RomFs& out_romfs, const Nca* base_nca = nullptr) const;
    std::shared_ptr<IStorage> OpenRomFsStorage(const Nca* base_nca = nullptr) const;

private:
    bool open_ = false;
    std::shared_ptr<IStorage> storage_;
    Header header_{};

    NcaContentType content_type_ = NcaContentType::Program;
    u64 program_id_ = 0;
    u64 content_size_ = 0;
    u8 key_generation_ = 0;
    u8 key_index_ = 0;
    bool has_rights_id_ = false;
    Key128 rights_id_{};

    bool has_ctr_key_ = false;
    Key128 ctr_key_{};
    Key128 xts_key0_{};
    Key128 xts_key1_{};

    std::array<NcaSectionSummary, 4> sections_{};
};

}  // namespace wasmnx::runtime::fs
