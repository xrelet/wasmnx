#pragma once

#include <array>
#include <cstddef>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#include "common/types.hpp"
#include "firmware/shared_font.hpp"
#include "firmware/timezone.hpp"
#include "firmware/zip_reader.hpp"
#include "runtime/fs/keystore.hpp"
#include "runtime/fs/nsp.hpp"
#include "runtime/fs/romfs.hpp"
#include "runtime/fs/storage.hpp"

namespace wasmnx::firmware {

// Exact 0x100-byte binary format of SystemVersion (0100000000000809:/file)
// matching Horizon OS `set:sys` GetFirmwareVersion / GetFirmwareVersion2.
struct SystemVersionRaw {
    u8 major = 0;
    u8 minor = 0;
    u8 micro = 0;
    u8 pad0 = 0;
    u8 revision_major = 0;
    u8 revision_minor = 0;
    u8 pad1[2]{};
    char platform[0x20]{};
    char version_hash[0x40]{};
    char display_version[0x18]{};
    char display_title[0x80]{};
};
static_assert(sizeof(SystemVersionRaw) == 0x100);

struct SystemVersion {
    u8 major = 0;
    u8 minor = 0;
    u8 micro = 0;
    u8 revision_major = 0;
    u8 revision_minor = 0;
    std::string platform;
    std::string version_hash;
    std::string display_version;
    std::string display_title;
    SystemVersionRaw raw{};
};

struct StringHash {
    using is_transparent = void;
    std::size_t operator()(std::string_view sv) const noexcept {
        return std::hash<std::string_view>{}(sv);
    }
    std::size_t operator()(const std::string& s) const noexcept {
        return std::hash<std::string_view>{}(s);
    }
};

struct TimeZoneDatabase {
    std::string version;
    std::vector<std::string> location_names;
    std::unordered_map<std::string, std::vector<u8>, StringHash, std::equal_to<>> zoneinfo;

    bool Empty() const { return zoneinfo.empty(); }
    bool Contains(std::string_view location_name) const;
    const std::vector<u8>* GetRawTzif(std::string_view location_name) const;
    bool ParseRule(std::string_view location_name, TimeZoneRule& out_rule) const;
};

struct FirmwareAppletInfo {
    u64 program_id = 0;
    std::string name;        // From main.npdm (e.g., "qlaunch", "swkbd", "miiEdit", "playerSelect")
    std::string nca_entry;   // ZIP entry filename
    u64 nca_size = 0;
    bool has_romfs = false;
};

struct FirmwareAppletPackage {
    u64 program_id = 0;
    std::string name;
    std::vector<u8> npdm_bytes;
    std::vector<runtime::fs::LoadedNso> nsos;   // Canonical load order: rtld, main, subsdk0..9, sdk
    std::vector<std::pair<std::string, std::vector<u8>>> raw_nsos; // Raw NSO0 bytes for AOT recompilation
    std::shared_ptr<runtime::fs::IStorage> romfs_storage;
};

// Scans a Switch Firmware.*.zip archive in memory (or via IStorage/file),
// decrypts SystemData NCAs using KeyStore, extracts SystemVersion,
// TimeZoneBinary, and all 6 SharedFonts packed into the 0x1100000 pl:u image,
// and indexes System Applet Program NCAs (0100000000001000..1FFF) for on-demand extraction.
class FirmwarePackage {
public:
    static constexpr u64 kSystemVersionProgramId   = 0x0100000000000809ULL;
    static constexpr u64 kTimeZoneBinaryProgramId  = 0x010000000000080EULL;
    static constexpr u64 kFontNintendoExtensionId  = 0x0100000000000810ULL;
    static constexpr u64 kFontStandardId           = 0x0100000000000811ULL;
    static constexpr u64 kFontKoreanId             = 0x0100000000000812ULL;
    static constexpr u64 kFontChineseTraditionalId = 0x0100000000000813ULL;
    static constexpr u64 kFontChineseSimplifiedId  = 0x0100000000000814ULL;
    static constexpr u64 kFontBfcpxId              = 0x0100000000000815ULL;
    static constexpr u64 kSystemUpdateId           = 0x0100000000000816ULL;
    static constexpr u64 kBrowserCoreDllId         = 0x010000000000085DULL;
    static constexpr u64 kSystemAppletIdMin        = 0x0100000000001000ULL;
    static constexpr u64 kSystemAppletIdMax        = 0x0100000000001FFFULL;

    void Reset();

    // Primary in-memory loader (works identically in browser WASM64 and native CLI).
    // Note: retains a non-owning view over `zip_bytes`; caller must keep buffer alive
    // if calling LoadApplet() later (or use LoadFromZipStorage / LoadFromZipFile).
    bool LoadFromZipMemory(std::span<const u8> zip_bytes, const runtime::fs::KeyStore& keys);

    // Storage-backed loader (zero-copy for Stored ZIP entries on FileStorage or MemoryStorage).
    bool LoadFromZipStorage(std::shared_ptr<runtime::fs::IStorage> zip_storage,
                            const runtime::fs::KeyStore& keys);

    // Resumable loader for storage whose data may still have to be fetched. `data_pending` tells
    // whether a read had to wait; after NeedsData, supply the data and call StepLoad again.
    enum class LoadStep { Failed, Done, NeedsData };
    void BeginLoad(std::shared_ptr<runtime::fs::IStorage> zip_storage, std::function<bool()> data_pending);
    LoadStep StepLoad(const runtime::fs::KeyStore& keys);

    // Convenience native file loader.
    bool LoadFromZipFile(const std::string& zip_path, const runtime::fs::KeyStore& keys);

    bool HasSystemVersion() const { return has_system_version_; }
    const SystemVersion& GetSystemVersion() const { return system_version_; }

    bool HasTimeZoneBinary() const { return has_timezone_binary_; }
    const TimeZoneDatabase& TimeZones() const { return timezones_; }

    const SharedFontPacker& SharedFonts() const { return shared_fonts_; }
    bool HasAllSharedFonts() const { return shared_fonts_.IsPacked() && shared_fonts_.HasAllFonts(); }

    const std::vector<FirmwareAppletInfo>& Applets() const { return applets_; }
    const std::string& BrowserCoreDllEntry() const { return browser_core_dll_entry_; }
    struct SystemDataEntryInfo {
        std::string nca_entry;
        u64 nca_size = 0;
    };
    const std::unordered_map<u64, SystemDataEntryInfo>& SystemDataEntries() const {
        return system_data_entries_;
    }
    const FirmwareAppletInfo* FindApplet(u64 program_id) const;
    bool LoadApplet(u64 program_id, const runtime::fs::KeyStore& keys, FirmwareAppletPackage& out) const;

    // On-demand decryption & RomFS mount for any SystemData NCA (e.g. 0100000000000800..0830)
    // served via fsp-srv OpenDataStorageByDataId.
    bool HasSystemData(u64 data_id) const;
    std::vector<u64> SystemDataIds() const;
    std::shared_ptr<runtime::fs::IStorage> OpenSystemDataRomFs(
        u64 data_id, const runtime::fs::KeyStore& keys) const;

    // Minimal synthetic SystemData RomFS fallback for profanity filters (NgWord / NgWord2)
    // when a firmware archive is absent or omits a specific SystemData NCA.
    static std::shared_ptr<runtime::fs::IStorage> BuildSyntheticSystemDataRomFs(u64 data_id);

    std::size_t ScannedNcaCount() const { return scanned_nca_count_; }
    std::size_t DecryptedNcaCount() const { return decrypted_nca_count_; }
    const std::string& LastError() const { return last_error_; }

private:
    struct ScanState {
        std::shared_ptr<runtime::fs::IStorage> zip_storage;
        std::function<bool()> data_pending;
        std::size_t next_entry = 0;
        u64 read_through = 0;
        bool any_font_added = false;
        bool any_applet_decrypted = false;
        bool has_missing_key_gen = false;
        u8 highest_missing_key_gen = 0;
    };

    bool DataPending() const { return scan_.data_pending && scan_.data_pending(); }
    bool ReadThrough(const runtime::fs::IStorage& storage);
    bool ScanEntry(const ZipEntry& entry, const runtime::fs::KeyStore& keys);
    bool FinishLoad();
    bool ExtractSystemVersion(const runtime::fs::RomFs& romfs);
    bool ExtractTimeZoneBinary(const runtime::fs::RomFs& romfs);
    bool ExtractSharedFonts(u64 program_id, const runtime::fs::RomFs& romfs);

    bool has_system_version_ = false;
    SystemVersion system_version_{};

    bool has_timezone_binary_ = false;
    TimeZoneDatabase timezones_{};

    SharedFontPacker shared_fonts_{};

    ZipReader zip_reader_{};
    std::vector<FirmwareAppletInfo> applets_;
    std::string browser_core_dll_entry_;
    u64 browser_core_dll_nca_size_ = 0;
    std::unordered_map<u64, SystemDataEntryInfo> system_data_entries_;

    ScanState scan_{};
    std::size_t scanned_nca_count_ = 0;
    std::size_t decrypted_nca_count_ = 0;
    mutable std::string last_error_;
};

}  // namespace wasmnx::firmware
