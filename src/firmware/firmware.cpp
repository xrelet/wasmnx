#include "firmware/firmware.hpp"

#include <algorithm>
#include <cctype>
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
        // System-only 7th font (SharedFontTypeForSystem::NintendoExtension2), not part of the 6 pl:u app fonts.
        return std::nullopt;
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

bool IsSystemAppletProgramId(u64 program_id) {
    return program_id >= FirmwarePackage::kSystemAppletIdMin &&
           program_id <= FirmwarePackage::kSystemAppletIdMax;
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
    system_data_entries_.clear();
    scanned_nca_count_ = 0;
    decrypted_nca_count_ = 0;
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
    Reset();

    if (!keys.HasHeaderKey()) {
        last_error_ = "KeyStore is missing NCA header key";
        return false;
    }

    if (!zip_reader_.Open(std::move(zip_storage))) {
        last_error_ = "Failed to parse firmware ZIP archive";
        return false;
    }

    bool any_font_added = false;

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

    for (const auto& entry : zip_reader_.Entries()) {
        if (entry.is_directory) continue;
        if (!EndsWithCaseInsensitive(entry.name, ".nca")) continue;
        // Skip Content Meta (.cnmt.nca) containers; SystemData & Applet payloads live in Data/Program NCAs.
        if (EndsWithCaseInsensitive(entry.name, ".cnmt.nca")) continue;

        ++scanned_nca_count_;

        runtime::fs::Nca nca;
        if (entry.compression_method == ZipReader::kMethodDeflate) {
            // Peek only the 0xC00-byte NCA header first to avoid inflating irrelevant NCAs.
            std::vector<u8> hdr_prefix;
            if (!zip_reader_.ExtractEntryPrefix(entry, 0xC00, hdr_prefix) || hdr_prefix.size() < 0xC00) {
                continue;
            }
            auto hdr_storage = std::make_shared<runtime::fs::MemoryStorage>(
                hdr_prefix.data(), hdr_prefix.size());
            runtime::fs::Nca peek_nca;
            if (!peek_nca.Open(std::move(hdr_storage), keys)) continue;
            ++decrypted_nca_count_;

            const auto peek_type = peek_nca.ContentType();
            const u64 peek_pid = peek_nca.ProgramId();

            if (peek_type == runtime::fs::NcaContentType::Program && IsSystemAppletProgramId(peek_pid)) {
                const bool has_romfs = peek_nca.FindSectionByType(runtime::fs::NcaFsType::RomFs) >= 0;
                std::string applet_name;
                const int exefs_idx = peek_nca.FindSectionByType(runtime::fs::NcaFsType::PartitionFs);
                if (exefs_idx >= 0) {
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
                continue;
            }

            if (peek_type != runtime::fs::NcaContentType::Data) continue;
            if (peek_nca.FindSectionByType(runtime::fs::NcaFsType::RomFs) >= 0) {
                record_system_data(peek_pid, entry.name, entry.uncompressed_size);
            }
            if (peek_pid != kSystemVersionProgramId &&
                peek_pid != kTimeZoneBinaryProgramId &&
                !IsFontSystemDataProgramId(peek_pid)) {
                continue;
            }

            auto full_storage = zip_reader_.OpenEntryStorage(entry);
            if (!full_storage || !nca.Open(std::move(full_storage), keys)) continue;
        } else {
            auto nca_storage = zip_reader_.OpenEntryStorage(entry);
            if (!nca_storage) continue;
            if (!nca.Open(std::move(nca_storage), keys)) continue;
            ++decrypted_nca_count_;
        }

        const u64 pid = nca.ProgramId();
        if (nca.ContentType() == runtime::fs::NcaContentType::Program) {
            if (IsSystemAppletProgramId(pid)) {
                const bool has_romfs = nca.FindSectionByType(runtime::fs::NcaFsType::RomFs) >= 0;
                std::string applet_name = ReadMainNpdmName(nca);
                record_applet(pid, std::move(applet_name), entry.name, entry.uncompressed_size, has_romfs);
            }
            continue;
        }

        if (nca.ContentType() != runtime::fs::NcaContentType::Data) continue;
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
                    any_font_added = true;
                }
            }
        }
    }

    std::sort(applets_.begin(), applets_.end(),
              [](const FirmwareAppletInfo& a, const FirmwareAppletInfo& b) {
                  return a.program_id < b.program_id;
              });

    if (any_font_added) {
        if (!shared_fonts_.Pack(/*release_staged=*/true)) {
            last_error_ = "Failed to pack SharedFonts into 0x1100000 SharedMemory image";
            return false;
        }
    }

    if (!has_system_version_ && !has_timezone_binary_ && !any_font_added && applets_.empty()) {
        last_error_ = "No recognizable Switch SystemData or System Applet NCAs found in ZIP archive";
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
    if (!zip_reader_.IsOpen() || !keys.HasHeaderKey()) {
        return false;
    }
    const FirmwareAppletInfo* info = FindApplet(program_id);
    if (!info) {
        return false;
    }
    const ZipEntry* ze = zip_reader_.FindEntry(info->nca_entry);
    if (!ze) {
        return false;
    }
    auto nca_storage = zip_reader_.OpenEntryStorage(*ze);
    if (!nca_storage) {
        return false;
    }
    runtime::fs::Nca nca;
    if (!nca.Open(std::move(nca_storage), keys)) {
        return false;
    }

    runtime::fs::Pfs0 exefs;
    if (!nca.OpenExeFs(exefs)) {
        return false;
    }

    if (auto npdm_st = exefs.OpenFile("main.npdm")) {
        out.npdm_bytes = npdm_st->ReadAll();
    }

    static constexpr const char* kLoadOrder[] = {
        "rtld", "main",
        "subsdk0", "subsdk1", "subsdk2", "subsdk3", "subsdk4",
        "subsdk5", "subsdk6", "subsdk7", "subsdk8", "subsdk9",
        "sdk"
    };

    for (const char* nso_name : kLoadOrder) {
        const runtime::fs::Pfs0Entry* e = exefs.FindEntry(nso_name);
        if (!e) continue;
        auto st = exefs.OpenFile(*e);
        if (!st) {
            out = FirmwareAppletPackage{};
            return false;
        }
        auto raw = st->ReadAll();
        runtime::fs::LoadedNso parsed;
        if (!runtime::fs::ParseNso(nso_name, raw, parsed)) {
            out = FirmwareAppletPackage{};
            return false;
        }
        out.nsos.push_back(std::move(parsed));
        out.raw_nsos.emplace_back(std::string(nso_name), std::move(raw));
    }

    if (out.nsos.empty()) {
        out = FirmwareAppletPackage{};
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

std::shared_ptr<runtime::fs::IStorage> FirmwarePackage::OpenSystemDataRomFs(
    u64 data_id, const runtime::fs::KeyStore& keys) const {
    if (!zip_reader_.IsOpen() || !keys.HasHeaderKey()) {
        return nullptr;
    }
    auto it = system_data_entries_.find(data_id);
    if (it == system_data_entries_.end()) {
        return nullptr;
    }
    const ZipEntry* ze = zip_reader_.FindEntry(it->second.nca_entry);
    if (!ze) {
        return nullptr;
    }
    auto nca_storage = zip_reader_.OpenEntryStorage(*ze);
    if (!nca_storage) {
        return nullptr;
    }
    runtime::fs::Nca nca;
    if (!nca.Open(std::move(nca_storage), keys)) {
        return nullptr;
    }
    return nca.OpenRomFsStorage(nullptr);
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
