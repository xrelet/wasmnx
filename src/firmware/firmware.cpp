#include "firmware/firmware.hpp"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstring>
#include <optional>

#include "firmware/zip_reader.hpp"
#include "runtime/fs/nca.hpp"
#include "runtime/fs/romfs.hpp"

namespace wasmnx::firmware {

namespace {

bool EndsWithCaseInsensitive(std::string_view str, std::string_view suffix) {
    if (str.size() < suffix.size()) return false;
    const std::size_t off = str.size() - suffix.size();
    for (std::size_t i = 0; i < suffix.size(); ++i) {
        if (std::tolower(static_cast<unsigned char>(str[off + i])) !=
            std::tolower(static_cast<unsigned char>(suffix[i]))) {
            return false;
        }
    }
    return true;
}

std::string ReadFixedCString(const char* buf, std::size_t max_len) {
    std::size_t len = 0;
    while (len < max_len && buf[len] != '\0') ++len;
    return std::string(buf, len);
}

std::string TrimAscii(std::string_view s) {
    while (!s.empty() && (s.front() == ' ' || s.front() == '\t' || s.front() == '\r' ||
                          s.front() == '\n' || s.front() == '\0')) {
        s.remove_prefix(1);
    }
    while (!s.empty() && (s.back() == ' ' || s.back() == '\t' || s.back() == '\r' ||
                          s.back() == '\n' || s.back() == '\0')) {
        s.remove_suffix(1);
    }
    return std::string(s);
}

std::string ToLowerAscii(std::string_view s) {
    std::string out(s);
    for (char& c : out) {
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    return out;
}

std::optional<SharedFontType> ClassifyFontFile(u64 program_id, std::string_view filename) {
    const std::string lower = ToLowerAscii(filename);
    if (!EndsWithCaseInsensitive(lower, ".bfttf")) {
        return std::nullopt;
    }

    // Match explicit Switch firmware font naming first (handles both split and combined font archives).
    if (lower.find("nintendo_ext2_") != std::string::npos) {
        return SharedFontType::NintendoExtension2;
    }
    if (lower.find("nintendo_ext_") != std::string::npos) {
        return SharedFontType::NintendoExtension;
    }
    if (lower.find("_std_") != std::string::npos) {
        return SharedFontType::Standard;
    }
    if (lower.find("_org_zh-cn_") != std::string::npos) {
        return SharedFontType::ChineseSimplified;
    }
    if (lower.find("_ext_zh-cn_") != std::string::npos) {
        return SharedFontType::ExtendedChineseSimplified;
    }
    if (lower.find("_zh-tw_") != std::string::npos) {
        return SharedFontType::ChineseTraditional;
    }
    if (lower.find("_ko_") != std::string::npos) {
        return SharedFontType::Korean;
    }

    // Fallback by SystemData Program ID if a future firmware renames a single-font archive.
    switch (program_id) {
        case FirmwarePackage::kFontStandardId:           return SharedFontType::Standard;
        case FirmwarePackage::kFontKoreanId:             return SharedFontType::Korean;
        case FirmwarePackage::kFontChineseTraditionalId: return SharedFontType::ChineseTraditional;
        case FirmwarePackage::kFontNintendoExtensionId:  return SharedFontType::NintendoExtension;
        default:                                         return std::nullopt;
    }
}

void CollectZoneInfoRecursive(
    const runtime::fs::RomFs& romfs,
    const std::string& romfs_dir,
    const std::string& rel_prefix,
    std::unordered_map<std::string, std::vector<u8>, StringHash, std::equal_to<>>& out_map) {
    std::vector<runtime::fs::RomFsListItem> items;
    if (!romfs.ListDirectory(romfs_dir, items)) return;

    for (const auto& item : items) {
        std::string child_romfs = romfs_dir + "/" + item.name;
        std::string child_rel = rel_prefix.empty() ? item.name : (rel_prefix + "/" + item.name);
        if (item.is_directory) {
            CollectZoneInfoRecursive(romfs, child_romfs, child_rel, out_map);
        } else {
            auto st = romfs.OpenFile(child_romfs);
            if (!st) continue;
            out_map[std::move(child_rel)] = st->ReadAll();
        }
    }
}

bool IsFontSystemDataProgramId(u64 program_id) {
    // 0100000000000805 = legacy SharedFont (1.x), 0100000000000810..0100000000000816 = Font* / SystemData range
    return program_id == 0x0100000000000805ULL ||
           (program_id >= FirmwarePackage::kFontNintendoExtensionId &&
            program_id <= FirmwarePackage::kSystemUpdateId);
}

bool IsPreloadedSystemData(u64 data_id) {
    return data_id == FirmwarePackage::kSystemVersionProgramId ||
           data_id == FirmwarePackage::kTimeZoneBinaryProgramId || IsFontSystemDataProgramId(data_id);
}

bool IsSystemAppletProgramId(u64 program_id) {
    return program_id >= FirmwarePackage::kSystemAppletIdMin &&
           program_id <= FirmwarePackage::kSystemAppletIdMax;
}

std::string FormatProgramIdHex(u64 program_id) {
    char buf[24];
    std::snprintf(buf, sizeof(buf), "0x%016llx", static_cast<unsigned long long>(program_id));
    return std::string(buf);
}

std::string ReadMainNpdmName(const runtime::fs::Nca& nca) {
    runtime::fs::Pfs0 exefs;
    if (!nca.OpenExeFs(exefs)) return {};
    auto npdm = exefs.OpenFile("main.npdm");
    if (!npdm || npdm->GetSize() < 0x30) return {};
    std::array<u8, 0x30> hdr{};
    if (npdm->Read(0, hdr.data(), hdr.size()) != hdr.size()) return {};
    if (std::memcmp(hdr.data(), "META", 4) != 0) return {};
    return ReadFixedCString(reinterpret_cast<const char*>(hdr.data() + 0x20), 0x10);
}

}  // namespace

// ============================================================================
// TimeZoneDatabase
// ============================================================================
bool TimeZoneDatabase::Contains(std::string_view location_name) const {
    return zoneinfo.find(location_name) != zoneinfo.end();
}

const std::vector<u8>* TimeZoneDatabase::GetRawTzif(std::string_view location_name) const {
    auto it = zoneinfo.find(location_name);
    if (it == zoneinfo.end()) return nullptr;
    return &it->second;
}

bool TimeZoneDatabase::ParseRule(std::string_view location_name, TimeZoneRule& out_rule) const {
    const auto* raw = GetRawTzif(location_name);
    if (!raw) return false;
    return TimeZoneParser::ParseTimeZoneBinary(*raw, out_rule);
}

// ============================================================================
// FirmwarePackage
// ============================================================================
void FirmwarePackage::Reset() {
    has_system_version_ = false;
    system_version_ = {};
    has_timezone_binary_ = false;
    timezones_ = {};
    shared_fonts_.Reset();
    zip_reader_ = ZipReader{};
    applets_.clear();
    browser_core_dll_entry_.clear();
    browser_core_dll_nca_size_ = 0;
    system_data_entries_.clear();
    scanned_nca_count_ = 0;
    decrypted_nca_count_ = 0;
    scan_ = {};
    last_error_.clear();
}

bool FirmwarePackage::LoadFromZipMemory(std::span<const u8> zip_bytes,
                                        const runtime::fs::KeyStore& keys) {
    auto storage = std::make_shared<runtime::fs::MemoryStorage>(
        std::vector<u8>(zip_bytes.begin(), zip_bytes.end()));
    return LoadFromZipStorage(std::move(storage), keys);
}

bool FirmwarePackage::LoadFromZipFile(const std::string& zip_path,
                                      const runtime::fs::KeyStore& keys) {
    auto storage = runtime::fs::FileStorage::Open(zip_path);
    if (!storage) {
        Reset();
        last_error_ = "Failed to open firmware ZIP file";
        return false;
    }
    return LoadFromZipStorage(std::move(storage), keys);
}

bool FirmwarePackage::LoadFromZipStorage(std::shared_ptr<runtime::fs::IStorage> zip_storage,
                                         const runtime::fs::KeyStore& keys) {
    BeginLoad(std::move(zip_storage), {});
    return StepLoad(keys) == LoadStep::Done;
}

void FirmwarePackage::BeginLoad(std::shared_ptr<runtime::fs::IStorage> zip_storage,
                                std::function<bool()> data_pending) {
    Reset();
    scan_.zip_storage = std::move(zip_storage);
    scan_.data_pending = std::move(data_pending);
}

FirmwarePackage::LoadStep FirmwarePackage::StepLoad(const runtime::fs::KeyStore& keys) {
    if (!keys.HasHeaderKey()) {
        last_error_ = "KeyStore is missing NCA header key";
        return LoadStep::Failed;
    }

    if (!zip_reader_.IsOpen()) {
        const bool opened = zip_reader_.Open(scan_.zip_storage);
        if (DataPending()) {
            zip_reader_ = ZipReader{};
            return LoadStep::NeedsData;
        }
        if (!opened) {
            last_error_ = "Failed to parse firmware ZIP archive";
            return LoadStep::Failed;
        }
    }

    const auto& entries = zip_reader_.Entries();
    while (scan_.next_entry < entries.size()) {
        const std::size_t scanned = scanned_nca_count_;
        const std::size_t decrypted = decrypted_nca_count_;
        if (!ScanEntry(entries[scan_.next_entry], keys)) {
            scanned_nca_count_ = scanned;
            decrypted_nca_count_ = decrypted;
            return LoadStep::NeedsData;
        }
        ++scan_.next_entry;
    }
    return FinishLoad() ? LoadStep::Done : LoadStep::Failed;
}

// Fetches a whole entry. It continues where it stopped when it is called again for more data.
bool FirmwarePackage::ReadThrough(const runtime::fs::IStorage& storage) {
    std::vector<u8> scratch(64 * 1024);
    while (scan_.read_through < storage.GetSize()) {
        storage.Read(scan_.read_through, scratch.data(), scratch.size());
        if (DataPending()) return false;
        scan_.read_through += scratch.size();
    }
    scan_.read_through = 0;
    return true;
}

// Returns false, without recording anything, when the entry has to be scanned again
// after its data has arrived.
bool FirmwarePackage::ScanEntry(const ZipEntry& entry, const runtime::fs::KeyStore& keys) {
    auto note_missing_key = [this](const runtime::fs::Nca& opened_nca) {
        if (!opened_nca.HasCtrKey()) {
            const u8 norm_gen = runtime::fs::KeyStore::NormalizeKeyGen(opened_nca.KeyGeneration());
            if (!scan_.has_missing_key_gen || norm_gen > scan_.highest_missing_key_gen) {
                scan_.highest_missing_key_gen = norm_gen;
                scan_.has_missing_key_gen = true;
            }
        }
    };

    auto nca_has_decryptable_exefs = [](const runtime::fs::Nca& opened_nca) {
        const int exefs_idx = opened_nca.FindSectionByType(runtime::fs::NcaFsType::PartitionFs);
        if (exefs_idx < 0) return false;
        if (opened_nca.HasCtrKey()) return true;
        const auto& sec = opened_nca.Section(exefs_idx);
        return !sec.has_bktr_aes_ctr_ex && sec.encryption_type == runtime::fs::NcaEncryptionType::None;
    };

    auto record_applet = [&](u64 pid, std::string name, const std::string& entry_name,
                             u64 nca_size, bool has_romfs) {
        for (auto& existing : applets_) {
            if (existing.program_id == pid) {
                if (nca_size > existing.nca_size) {
                    existing.name = std::move(name);
                    existing.nca_entry = entry_name;
                    existing.nca_size = nca_size;
                    existing.has_romfs = has_romfs;
                }
                return;
            }
        }
        applets_.push_back(FirmwareAppletInfo{
            pid,
            std::move(name),
            entry_name,
            nca_size,
            has_romfs,
        });
    };

    auto record_system_data = [&](u64 data_id, const std::string& entry_name, u64 nca_size) {
        auto it = system_data_entries_.find(data_id);
        if (it == system_data_entries_.end() || nca_size > it->second.nca_size) {
            system_data_entries_[data_id] = SystemDataEntryInfo{entry_name, nca_size};
        }
    };

    if (entry.is_directory) return true;
    if (!EndsWithCaseInsensitive(entry.name, ".nca")) return true;
    // Skip Content Meta (.cnmt.nca) containers; SystemData & Applet payloads live in Data/Program NCAs.
    if (EndsWithCaseInsensitive(entry.name, ".cnmt.nca")) return true;

    ++scanned_nca_count_;

    runtime::fs::Nca nca;
    if (entry.compression_method == ZipReader::kMethodDeflate) {
        // Peek only the 0xC00-byte NCA header first to avoid inflating irrelevant NCAs.
        std::vector<u8> hdr_prefix;
        if (!zip_reader_.ExtractEntryPrefix(entry, 0xC00, hdr_prefix) || hdr_prefix.size() < 0xC00) {
            return true;
        }
        auto hdr_storage = std::make_shared<runtime::fs::MemoryStorage>(
            hdr_prefix.data(), hdr_prefix.size());
        runtime::fs::Nca peek_nca;
        if (!peek_nca.Open(std::move(hdr_storage), keys)) return true;
        ++decrypted_nca_count_;
        note_missing_key(peek_nca);

        const auto peek_type = peek_nca.ContentType();
        const u64 peek_pid = peek_nca.ProgramId();

        if (peek_type == runtime::fs::NcaContentType::Program && peek_pid == kBrowserCoreDllId) {
            if (entry.uncompressed_size > browser_core_dll_nca_size_) {
                browser_core_dll_entry_ = entry.name;
                browser_core_dll_nca_size_ = entry.uncompressed_size;
            }
            return true;
        }

        if (peek_type == runtime::fs::NcaContentType::Program && IsSystemAppletProgramId(peek_pid)) {
            const bool has_romfs = peek_nca.FindSectionByType(runtime::fs::NcaFsType::RomFs) >= 0;
            const bool can_decrypt_exefs = nca_has_decryptable_exefs(peek_nca);
            if (can_decrypt_exefs) {
                scan_.any_applet_decrypted = true;
            }
            std::string applet_name;
            const int exefs_idx = peek_nca.FindSectionByType(runtime::fs::NcaFsType::PartitionFs);
            if (can_decrypt_exefs && exefs_idx >= 0) {
                const auto& sec = peek_nca.Section(exefs_idx);
                const u64 need = sec.offset + sec.size;
                if (need >= 0xC00 && need <= entry.uncompressed_size && need <= (64ULL << 20)) {
                    std::vector<u8> exefs_prefix;
                    if (zip_reader_.ExtractEntryPrefix(entry, static_cast<std::size_t>(need), exefs_prefix) &&
                        exefs_prefix.size() >= need) {
                        auto pref_storage = std::make_shared<runtime::fs::MemoryStorage>(
                            exefs_prefix.data(), exefs_prefix.size());
                        runtime::fs::Nca exefs_nca;
                        if (exefs_nca.Open(std::move(pref_storage), keys)) {
                            applet_name = ReadMainNpdmName(exefs_nca);
                        }
                    }
                }
            }
            record_applet(peek_pid, std::move(applet_name), entry.name, entry.uncompressed_size, has_romfs);
            return true;
        }

        if (peek_type != runtime::fs::NcaContentType::Data &&
            peek_type != runtime::fs::NcaContentType::PublicData) return true;
        if (peek_nca.FindSectionByType(runtime::fs::NcaFsType::RomFs) >= 0) {
            record_system_data(peek_pid, entry.name, entry.uncompressed_size);
        }
        if (peek_pid != kSystemVersionProgramId &&
            peek_pid != kTimeZoneBinaryProgramId &&
            !IsFontSystemDataProgramId(peek_pid)) {
            return true;
        }

        auto full_storage = zip_reader_.OpenEntryStorage(entry);
        if (!full_storage || !nca.Open(std::move(full_storage), keys)) return true;
        note_missing_key(nca);
    } else {
        auto nca_storage = zip_reader_.OpenEntryStorage(entry);
        if (DataPending()) return false;
        if (!nca_storage) return true;
        const bool opened = nca.Open(nca_storage, keys);
        if (DataPending()) return false;
        if (!opened) return true;
        if (scan_.data_pending && nca.ContentType() != runtime::fs::NcaContentType::Program &&
            IsPreloadedSystemData(nca.ProgramId()) && !ReadThrough(*nca_storage)) {
            return false;
        }
        ++decrypted_nca_count_;
        note_missing_key(nca);
    }

    const u64 pid = nca.ProgramId();
    if (nca.ContentType() == runtime::fs::NcaContentType::Program) {
        if (pid == kBrowserCoreDllId) {
            if (entry.uncompressed_size > browser_core_dll_nca_size_) {
                browser_core_dll_entry_ = entry.name;
                browser_core_dll_nca_size_ = entry.uncompressed_size;
            }
            return true;
        }
        if (IsSystemAppletProgramId(pid)) {
            const bool has_romfs = nca.FindSectionByType(runtime::fs::NcaFsType::RomFs) >= 0;
            const bool can_decrypt_exefs = nca_has_decryptable_exefs(nca);
            std::string applet_name = can_decrypt_exefs ? ReadMainNpdmName(nca) : std::string{};
            if (DataPending()) return false;
            if (can_decrypt_exefs) {
                scan_.any_applet_decrypted = true;
            }
            record_applet(pid, std::move(applet_name), entry.name, entry.uncompressed_size, has_romfs);
        }
        return true;
    }

    if (nca.ContentType() != runtime::fs::NcaContentType::Data &&
        nca.ContentType() != runtime::fs::NcaContentType::PublicData) return true;
    if (nca.FindSectionByType(runtime::fs::NcaFsType::RomFs) >= 0) {
        record_system_data(pid, entry.name, entry.uncompressed_size);
    }

    if (pid == kSystemVersionProgramId) {
        runtime::fs::RomFs romfs;
        if (nca.OpenRomFs(romfs)) {
            ExtractSystemVersion(romfs);
        }
    } else if (pid == kTimeZoneBinaryProgramId) {
        runtime::fs::RomFs romfs;
        if (nca.OpenRomFs(romfs)) {
            ExtractTimeZoneBinary(romfs);
        }
    } else if (IsFontSystemDataProgramId(pid)) {
        runtime::fs::RomFs romfs;
        if (nca.OpenRomFs(romfs)) {
            if (ExtractSharedFonts(pid, romfs)) {
                scan_.any_font_added = true;
            }
        }
    }
    return true;
}

bool FirmwarePackage::FinishLoad() {
    std::sort(applets_.begin(), applets_.end(),
              [](const FirmwareAppletInfo& a, const FirmwareAppletInfo& b) {
                  return a.program_id < b.program_id;
              });

    if (scan_.any_font_added) {
        if (!shared_fonts_.Pack(/*release_staged=*/true)) {
            last_error_ = "Failed to pack SharedFonts into 0x1100000 SharedMemory image";
            return false;
        }
    }

    if (!has_system_version_ && !has_timezone_binary_ && !scan_.any_font_added &&
        (applets_.empty() || !scan_.any_applet_decrypted)) {
        if (scan_.has_missing_key_gen) {
            char buf[192];
            std::snprintf(buf, sizeof(buf),
                          "Missing master_key_0x%02x required by this firmware; load a newer prod.keys",
                          static_cast<unsigned>(scan_.highest_missing_key_gen));
            last_error_ = buf;
        } else {
            last_error_ = "No recognizable Switch SystemData or System Applet NCAs found in ZIP archive";
        }
        return false;
    }

    return true;
}

const FirmwareAppletInfo* FirmwarePackage::FindApplet(u64 program_id) const {
    auto it = std::lower_bound(applets_.begin(), applets_.end(), program_id,
                               [](const FirmwareAppletInfo& info, u64 pid) {
                                   return info.program_id < pid;
                               });
    if (it == applets_.end() || it->program_id != program_id) {
        return nullptr;
    }
    return &(*it);
}

bool FirmwarePackage::LoadApplet(u64 program_id,
                                 const runtime::fs::KeyStore& keys,
                                 FirmwareAppletPackage& out) const {
    out = FirmwareAppletPackage{};
    last_error_.clear();
    const std::string pid_hex = FormatProgramIdHex(program_id);

    if (!keys.HasHeaderKey()) {
        last_error_ = "KeyStore is missing NCA header_key; load prod.keys first";
        return false;
    }
    if (!zip_reader_.IsOpen()) {
        last_error_ = "No firmware ZIP archive is loaded";
        return false;
    }
    const FirmwareAppletInfo* info = FindApplet(program_id);
    if (!info) {
        last_error_ = "Firmware applet " + pid_hex + " was not found in the loaded firmware ZIP";
        return false;
    }
    const ZipEntry* ze = zip_reader_.FindEntry(info->nca_entry);
    if (!ze) {
        last_error_ = "Firmware applet " + pid_hex + " was not found in the loaded firmware ZIP";
        return false;
    }
    auto nca_storage = zip_reader_.OpenEntryStorage(*ze);
    if (!nca_storage) {
        last_error_ = "Failed to open NCA header for firmware applet " + pid_hex;
        return false;
    }
    runtime::fs::Nca nca;
    if (!nca.Open(std::move(nca_storage), keys)) {
        last_error_ = "Failed to open NCA header for firmware applet " + pid_hex;
        return false;
    }
    if (!nca.HasCtrKey()) {
        const u8 norm_gen = runtime::fs::KeyStore::NormalizeKeyGen(nca.KeyGeneration());
        char buf[224];
        std::snprintf(buf, sizeof(buf),
                      "Missing master_key_0x%02x (key generation %u) required to decrypt firmware applet %s; load a newer prod.keys",
                      static_cast<unsigned>(norm_gen),
                      static_cast<unsigned>(norm_gen),
                      pid_hex.c_str());
        last_error_ = buf;
        return false;
    }

    runtime::fs::Pfs0 exefs;
    if (!nca.OpenExeFs(exefs)) {
        last_error_ = "Failed to decrypt ExeFS for firmware applet " + pid_hex +
                      " (prod.keys may be too old for this firmware)";
        return false;
    }

    if (auto npdm_st = exefs.OpenFile("main.npdm")) {
        out.npdm_bytes = npdm_st->ReadAll();
    }

    // Check AcidFlag_LoadBrowserCoreDll (1 << 7) in main.npdm ACID.
    bool load_browser_core_dll = false;
    if (out.npdm_bytes.size() >= 0x80 && std::memcmp(out.npdm_bytes.data(), "META", 4) == 0) {
        u32 acid_offset = 0;
        u32 acid_size = 0;
        std::memcpy(&acid_offset, out.npdm_bytes.data() + 0x78, 4);
        std::memcpy(&acid_size, out.npdm_bytes.data() + 0x7C, 4);
        if (acid_size >= 0x210 &&
            static_cast<u64>(acid_offset) + 0x210ULL <= out.npdm_bytes.size() &&
            std::memcmp(out.npdm_bytes.data() + acid_offset + 0x200, "ACID", 4) == 0) {
            u32 acid_flags = 0;
            std::memcpy(&acid_flags, out.npdm_bytes.data() + acid_offset + 0x20C, 4);
            load_browser_core_dll = (acid_flags & (1u << 7)) != 0;
        }
    }

    // Open SystemProgramId::BrowserCoreDll (0x010000000000085D) ExeFS if ACID requests it.
    runtime::fs::Pfs0 bdll_exefs;
    bool has_bdll_exefs = false;
    if (load_browser_core_dll && !browser_core_dll_entry_.empty()) {
        if (const ZipEntry* bze = zip_reader_.FindEntry(browser_core_dll_entry_)) {
            if (auto bst = zip_reader_.OpenEntryStorage(*bze)) {
                runtime::fs::Nca bnca;
                if (bnca.Open(std::move(bst), keys) && bnca.OpenExeFs(bdll_exefs)) {
                    has_bdll_exefs = true;
                }
            }
        }
    }

    auto append_nso_from_pfs0 = [&](const runtime::fs::Pfs0& src_fs, const char* nso_name) -> bool {
        const runtime::fs::Pfs0Entry* e = src_fs.FindEntry(nso_name);
        if (!e) return true;
        auto st = src_fs.OpenFile(*e);
        if (!st) {
            out = FirmwareAppletPackage{};
            last_error_ = "Failed to read NSO module '" + std::string(nso_name) +
                          "' from firmware applet " + pid_hex;
            return false;
        }
        auto raw = st->ReadAll();
        runtime::fs::LoadedNso parsed;
        if (!runtime::fs::ParseNso(nso_name, raw, parsed)) {
            out = FirmwareAppletPackage{};
            last_error_ = "Failed to parse NSO module '" + std::string(nso_name) +
                          "' from firmware applet " + pid_hex;
            return false;
        }
        out.nsos.push_back(std::move(parsed));
        out.raw_nsos.emplace_back(std::string(nso_name), std::move(raw));
        return true;
    };

    // Canonical Atmosphere NsoPaths load order: rtld, main, wkc0..wkc9 (from BrowserCoreDll), subsdk0..9, sdk.
    if (!append_nso_from_pfs0(exefs, "rtld")) return false;
    if (!append_nso_from_pfs0(exefs, "main")) return false;
    if (has_bdll_exefs) {
        static constexpr const char* kWkcOrder[] = {
            "wkc0", "wkc1", "wkc2", "wkc3", "wkc4",
            "wkc5", "wkc6", "wkc7", "wkc8", "wkc9"
        };
        for (const char* wkc_name : kWkcOrder) {
            if (!append_nso_from_pfs0(bdll_exefs, wkc_name)) return false;
        }
    }
    static constexpr const char* kTailOrder[] = {
        "subsdk0", "subsdk1", "subsdk2", "subsdk3", "subsdk4",
        "subsdk5", "subsdk6", "subsdk7", "subsdk8", "subsdk9",
        "sdk"
    };
    for (const char* nso_name : kTailOrder) {
        if (!append_nso_from_pfs0(exefs, nso_name)) return false;
    }

    if (out.nsos.empty()) {
        out = FirmwareAppletPackage{};
        last_error_ = "Firmware applet " + pid_hex + " ExeFS contained no executable NSO modules";
        return false;
    }

    out.program_id = info->program_id;
    out.name = info->name;
    if (out.name.empty() && out.npdm_bytes.size() >= 0x30 &&
        std::memcmp(out.npdm_bytes.data(), "META", 4) == 0) {
        out.name = ReadFixedCString(reinterpret_cast<const char*>(out.npdm_bytes.data() + 0x20), 0x10);
    }
    out.romfs_storage = nca.OpenRomFsStorage(nullptr);
    return true;
}

bool FirmwarePackage::HasSystemData(u64 data_id) const {
    return system_data_entries_.find(data_id) != system_data_entries_.end();
}

std::vector<u64> FirmwarePackage::SystemDataIds() const {
    std::vector<u64> ids;
    ids.reserve(system_data_entries_.size());
    for (const auto& kv : system_data_entries_) {
        ids.push_back(kv.first);
    }
    std::sort(ids.begin(), ids.end());
    return ids;
}

namespace {

std::shared_ptr<runtime::fs::IStorage> BuildFlatRomFs(
    const std::vector<std::pair<std::string, std::vector<u8>>>& files) {
    constexpr u32 kInvalid = 0xFFFFFFFFu;
    auto romfs_hash = [](u32 parent, std::string_view name) -> u32 {
        u32 hash = parent ^ 123456789u;
        for (unsigned char c : name) {
            hash = ((hash >> 5) | (hash << 27)) ^ static_cast<u32>(c);
        }
        return hash;
    };
    auto append_u32 = [](std::vector<u8>& dst, u32 v) {
        const std::size_t p = dst.size();
        dst.resize(p + 4);
        std::memcpy(dst.data() + p, &v, 4);
    };
    auto append_u64 = [](std::vector<u8>& dst, u64 v) {
        const std::size_t p = dst.size();
        dst.resize(p + 8);
        std::memcpy(dst.data() + p, &v, 8);
    };
    auto align_vec = [](std::vector<u8>& dst, std::size_t align) {
        while (dst.size() % align != 0) dst.push_back(0);
    };

    const u32 dir_buckets_n = 3;
    std::vector<u32> dir_buckets(dir_buckets_n, kInvalid);
    dir_buckets[romfs_hash(0, "") % dir_buckets_n] = 0;

    std::vector<u8> dir_entries;
    append_u32(dir_entries, 0);          // parent = root
    append_u32(dir_entries, kInvalid);   // sibling
    append_u32(dir_entries, kInvalid);   // first_child_dir
    append_u32(dir_entries, files.empty() ? kInvalid : 0u);  // first_file
    append_u32(dir_entries, kInvalid);   // hash_next
    append_u32(dir_entries, 0);          // name_size = 0

    const u32 file_buckets_n = std::max<u32>(3u, static_cast<u32>(files.size() * 2u + 1u));
    std::vector<u32> file_buckets(file_buckets_n, kInvalid);

    std::vector<u8> file_entries;
    std::vector<u8> body;
    std::vector<u32> entry_offsets;
    entry_offsets.reserve(files.size());

    for (std::size_t i = 0; i < files.size(); ++i) {
        align_vec(body, 0x10);
        const u64 data_off = body.size();
        body.insert(body.end(), files[i].second.begin(), files[i].second.end());

        const u32 entry_pos = static_cast<u32>(file_entries.size());
        entry_offsets.push_back(entry_pos);
        const u32 bucket = romfs_hash(0, files[i].first) % file_buckets_n;
        const u32 hash_next = file_buckets[bucket];
        file_buckets[bucket] = entry_pos;

        append_u32(file_entries, 0);          // parent = root
        append_u32(file_entries, kInvalid);   // sibling (patched below)
        append_u64(file_entries, data_off);
        append_u64(file_entries, static_cast<u64>(files[i].second.size()));
        append_u32(file_entries, hash_next);
        append_u32(file_entries, static_cast<u32>(files[i].first.size()));
        file_entries.insert(file_entries.end(), files[i].first.begin(), files[i].first.end());
        align_vec(file_entries, 4);
    }
    for (std::size_t i = 0; i + 1 < entry_offsets.size(); ++i) {
        const u32 next_pos = entry_offsets[i + 1];
        std::memcpy(file_entries.data() + entry_offsets[i] + 4, &next_pos, 4);
    }

    // Header (0x50 bytes) -> body @ 0x200 -> tables after body
    std::vector<u8> image;
    image.resize(0x200, 0);
    const u64 body_offset = image.size();
    image.insert(image.end(), body.begin(), body.end());
    align_vec(image, 0x10);

    const u64 dir_bucket_off = image.size();
    const u64 dir_bucket_sz = dir_buckets.size() * 4;
    image.resize(image.size() + dir_bucket_sz);
    std::memcpy(image.data() + dir_bucket_off, dir_buckets.data(), dir_bucket_sz);

    const u64 dir_entry_off = image.size();
    const u64 dir_entry_sz = dir_entries.size();
    image.insert(image.end(), dir_entries.begin(), dir_entries.end());
    align_vec(image, 4);

    const u64 file_bucket_off = image.size();
    const u64 file_bucket_sz = file_buckets.size() * 4;
    image.resize(image.size() + file_bucket_sz);
    std::memcpy(image.data() + file_bucket_off, file_buckets.data(), file_bucket_sz);

    const u64 file_entry_off = image.size();
    const u64 file_entry_sz = file_entries.size();
    image.insert(image.end(), file_entries.begin(), file_entries.end());

    i64 hdr[10] = {
        0x50,
        static_cast<i64>(dir_bucket_off),
        static_cast<i64>(dir_bucket_sz),
        static_cast<i64>(dir_entry_off),
        static_cast<i64>(dir_entry_sz),
        static_cast<i64>(file_bucket_off),
        static_cast<i64>(file_bucket_sz),
        static_cast<i64>(file_entry_off),
        static_cast<i64>(file_entry_sz),
        static_cast<i64>(body_offset),
    };
    std::memcpy(image.data(), hdr, sizeof(hdr));
    return std::make_shared<runtime::fs::MemoryStorage>(std::move(image));
}

std::shared_ptr<runtime::fs::IStorage> BuildSyntheticNgWord2RomFs() {
    // Minimal empty Aho-Corasick gzip payload (no filtered words), matching Switch NgWord2 format.
    static constexpr u8 kEmptyAcNx[0x2C] = {
        0x1F, 0x8B, 0x08, 0x08, 0xD5, 0x2C, 0x09, 0x5C, 0x04, 0x00, 0x61, 0x63, 0x72, 0x61, 0x77,
        0x00, 0xED, 0xC1, 0x01, 0x0D, 0x00, 0x00, 0x00, 0xC2, 0x20, 0xFB, 0xA7, 0xB6, 0xC7, 0x07,
        0x0C, 0x00, 0x00, 0x00, 0xC8, 0x3B, 0x11, 0x00, 0x1C, 0xC7, 0x00, 0x10, 0x00, 0x00,
    };
    static constexpr u8 kVersionDat[4] = {0x00, 0x00, 0x00, 0x1A};
    std::vector<u8> ac_vec(kEmptyAcNx, kEmptyAcNx + sizeof(kEmptyAcNx));
    std::vector<u8> ver_vec(kVersionDat, kVersionDat + sizeof(kVersionDat));

    std::vector<std::pair<std::string, std::vector<u8>>> files;
    files.reserve(16 * 3 + 4);
    for (int i = 0; i < 16; ++i) {
        files.emplace_back("ac_" + std::to_string(i) + "_b1_nx", ac_vec);
        files.emplace_back("ac_" + std::to_string(i) + "_b2_nx", ac_vec);
        files.emplace_back("ac_" + std::to_string(i) + "_not_b_nx", ac_vec);
    }
    files.emplace_back("ac_common_b1_nx", ac_vec);
    files.emplace_back("ac_common_b2_nx", ac_vec);
    files.emplace_back("ac_common_not_b_nx", ac_vec);
    files.emplace_back("version.dat", ver_vec);
    return BuildFlatRomFs(files);
}

std::shared_ptr<runtime::fs::IStorage> BuildSyntheticNgWordRomFs() {
    // Minimal empty legacy NgWord (0x0100000000000807) RomFS fallback (no filtered patterns).
    // Real firmware dumps supply the decrypted NCA RomFS directly; this fallback only runs
    // when no firmware archive is attached.
    static constexpr u8 kVersionDat[4] = {0x00, 0x00, 0x00, 0x01};
    static constexpr u8 kEmptyWordList[4] = {0x00, 0x00, 0x00, 0x00};
    std::vector<u8> ver_vec(kVersionDat, kVersionDat + sizeof(kVersionDat));
    std::vector<u8> empty_vec(kEmptyWordList, kEmptyWordList + sizeof(kEmptyWordList));

    std::vector<std::pair<std::string, std::vector<u8>>> files;
    files.reserve(16 * 3 + 4);
    for (int i = 0; i < 16; ++i) {
        files.emplace_back(std::to_string(i) + "_b1_nx", empty_vec);
        files.emplace_back(std::to_string(i) + "_b2_nx", empty_vec);
        files.emplace_back(std::to_string(i) + "_not_b_nx", empty_vec);
    }
    files.emplace_back("common_b1_nx", empty_vec);
    files.emplace_back("common_b2_nx", empty_vec);
    files.emplace_back("common_not_b_nx", empty_vec);
    files.emplace_back("version.dat", ver_vec);
    return BuildFlatRomFs(files);
}

}  // namespace

std::shared_ptr<runtime::fs::IStorage> FirmwarePackage::BuildSyntheticSystemDataRomFs(u64 data_id) {
    if (data_id == 0x0100000000000823ULL) {  // NgWord2
        return BuildSyntheticNgWord2RomFs();
    }
    if (data_id == 0x0100000000000807ULL) {  // NgWord (legacy nn::ngc)
        return BuildSyntheticNgWordRomFs();
    }
    return nullptr;
}

std::shared_ptr<runtime::fs::IStorage> FirmwarePackage::OpenSystemDataRomFs(
    u64 data_id, const runtime::fs::KeyStore& keys) const {
    if (zip_reader_.IsOpen() && keys.HasHeaderKey()) {
        auto it = system_data_entries_.find(data_id);
        if (it != system_data_entries_.end()) {
            const ZipEntry* ze = zip_reader_.FindEntry(it->second.nca_entry);
            if (ze) {
                auto nca_storage = zip_reader_.OpenEntryStorage(*ze);
                if (nca_storage) {
                    runtime::fs::Nca nca;
                    if (nca.Open(std::move(nca_storage), keys)) {
                        if (auto st = nca.OpenRomFsStorage(nullptr)) {
                            return st;
                        }
                    }
                }
            }
        }
    }
    return BuildSyntheticSystemDataRomFs(data_id);
}

bool FirmwarePackage::ExtractSystemVersion(const runtime::fs::RomFs& romfs) {
    auto st = romfs.OpenFile("/file");
    if (!st || st->GetSize() < sizeof(SystemVersionRaw)) {
        return false;
    }

    SystemVersionRaw raw{};
    if (!st->ReadObject(0, raw)) {
        return false;
    }

    SystemVersion sv{};
    sv.major           = raw.major;
    sv.minor           = raw.minor;
    sv.micro           = raw.micro;
    sv.revision_major  = raw.revision_major;
    sv.revision_minor  = raw.revision_minor;
    sv.platform        = ReadFixedCString(raw.platform, sizeof(raw.platform));
    sv.version_hash    = ReadFixedCString(raw.version_hash, sizeof(raw.version_hash));
    sv.display_version = ReadFixedCString(raw.display_version, sizeof(raw.display_version));
    sv.display_title   = ReadFixedCString(raw.display_title, sizeof(raw.display_title));
    sv.raw             = raw;

    system_version_ = std::move(sv);
    has_system_version_ = true;
    return true;
}

bool FirmwarePackage::ExtractTimeZoneBinary(const runtime::fs::RomFs& romfs) {
    TimeZoneDatabase db{};

    if (auto ver_st = romfs.OpenFile("/version.txt")) {
        auto bytes = ver_st->ReadAll();
        db.version = TrimAscii(std::string_view(reinterpret_cast<const char*>(bytes.data()), bytes.size()));
    }

    if (auto list_st = romfs.OpenFile("/binaryList.txt")) {
        auto bytes = list_st->ReadAll();
        std::string_view text(reinterpret_cast<const char*>(bytes.data()), bytes.size());
        std::size_t pos = 0;
        while (pos < text.size()) {
            std::size_t nl = text.find('\n', pos);
            if (nl == std::string_view::npos) nl = text.size();
            std::string line = TrimAscii(text.substr(pos, nl - pos));
            pos = nl + 1;
            if (!line.empty()) {
                db.location_names.push_back(std::move(line));
            }
        }
    }

    CollectZoneInfoRecursive(romfs, "/zoneinfo", "", db.zoneinfo);

    if (db.zoneinfo.empty()) {
        return false;
    }

    timezones_ = std::move(db);
    has_timezone_binary_ = true;
    return true;
}

bool FirmwarePackage::ExtractSharedFonts(u64 program_id, const runtime::fs::RomFs& romfs) {
    std::vector<runtime::fs::RomFsListItem> items;
    if (!romfs.ListDirectory("/", items)) return false;

    bool extracted_any = false;
    for (const auto& item : items) {
        if (item.is_directory) continue;
        auto font_type = ClassifyFontFile(program_id, item.name);
        if (!font_type) continue;

        auto st = romfs.OpenFile("/" + item.name);
        if (!st) continue;
        auto bfttf = st->ReadAll();
        if (shared_fonts_.AddBfttfFont(*font_type, bfttf, program_id, item.name)) {
            extracted_any = true;
        }
    }
    return extracted_any;
}

}  // namespace wasmnx::firmware
