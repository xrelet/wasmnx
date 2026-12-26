#include "runtime/services/services.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <unordered_set>

#include "runtime/host_helpers.hpp"

namespace wasmnx::runtime {

// ============================================================================
// AudioRingBuffer
// ============================================================================
AudioRingBuffer::AudioRingBuffer(u32 capacity_frames, u32 sample_rate)
    : sample_rate_(sample_rate) {
    u32 cap = 1;
    while (cap < capacity_frames && cap < (1u << 20)) cap <<= 1;
    capacity_frames_ = cap;
    mask_ = cap - 1;
    samples_.assign(static_cast<std::size_t>(cap) * 2, 0.0f);
}

u32 AudioRingBuffer::AvailableReadFrames() const {
    u32 r = read_idx_.load(std::memory_order_acquire);
    u32 w = write_idx_.load(std::memory_order_acquire);
    return w - r;
}

u32 AudioRingBuffer::AvailableWriteFrames() const {
    u32 avail = AvailableReadFrames();
    return (avail < capacity_frames_) ? (capacity_frames_ - avail) : 0;
}

u32 AudioRingBuffer::PushFramesF32(const f32* interleaved_lr, u32 frame_count) {
    if (!interleaved_lr || frame_count == 0) return 0;
    u32 r = read_idx_.load(std::memory_order_acquire);
    u32 w = write_idx_.load(std::memory_order_relaxed);
    u32 free_frames = capacity_frames_ - (w - r);
    u32 to_write = std::min(frame_count, free_frames);

    for (u32 i = 0; i < to_write; ++i) {
        u32 slot = (w + i) & mask_;
        samples_[slot * 2 + 0] = interleaved_lr[i * 2 + 0];
        samples_[slot * 2 + 1] = interleaved_lr[i * 2 + 1];
    }
    write_idx_.store(w + to_write, std::memory_order_release);
    total_pushed_.fetch_add(to_write, std::memory_order_relaxed);
    return to_write;
}

u32 AudioRingBuffer::PushFramesS16(const i16* interleaved_lr, u32 frame_count) {
    if (!interleaved_lr || frame_count == 0) return 0;
    std::vector<f32> tmp(static_cast<std::size_t>(frame_count) * 2);
    constexpr f32 kScale = 1.0f / 32768.0f;
    for (u32 i = 0; i < frame_count * 2; ++i) {
        tmp[i] = static_cast<f32>(interleaved_lr[i]) * kScale;
    }
    return PushFramesF32(tmp.data(), frame_count);
}

u32 AudioRingBuffer::PopFramesF32(f32* out_lr, u32 max_frames) {
    if (!out_lr || max_frames == 0) return 0;
    u32 r = read_idx_.load(std::memory_order_relaxed);
    u32 w = write_idx_.load(std::memory_order_acquire);
    u32 to_read = std::min(max_frames, w - r);

    for (u32 i = 0; i < to_read; ++i) {
        u32 slot = (r + i) & mask_;
        out_lr[i * 2 + 0] = samples_[slot * 2 + 0];
        out_lr[i * 2 + 1] = samples_[slot * 2 + 1];
    }
    read_idx_.store(r + to_read, std::memory_order_release);
    return to_read;
}

u32 AudioRingBuffer::PopFramesS16(i16* out_lr, u32 max_frames) {
    if (!out_lr || max_frames == 0) return 0;
    std::vector<f32> tmp(static_cast<std::size_t>(max_frames) * 2);
    u32 got = PopFramesF32(tmp.data(), max_frames);
    for (u32 i = 0; i < got * 2; ++i) {
        f32 clamped = std::clamp(tmp[i], -1.0f, 1.0f);
        out_lr[i] = static_cast<i16>(clamped * 32767.0f);
    }
    return got;
}

// ============================================================================
// VirtualFileSystem
// ============================================================================
std::string VirtualFileSystem::NormalizePath(std::string_view path) {
    std::string out;
    out.reserve(path.size() + 1);
    out.push_back('/');
    bool last_slash = true;
    for (char c : path) {
        if (c == '\\') c = '/';
        if (c == '/') {
            if (!last_slash) {
                out.push_back('/');
                last_slash = true;
            }
        } else {
            out.push_back(c);
            last_slash = false;
        }
    }
    if (out.size() > 1 && out.back() == '/') {
        out.pop_back();
    }
    return out;
}

void VirtualFileSystem::EnsureParentDirsLocked(std::string_view normalized_path) {
    dirs["/"] = true;
    std::size_t pos = 1;
    while (pos < normalized_path.size()) {
        const std::size_t slash = normalized_path.find('/', pos);
        if (slash == std::string_view::npos) break;
        dirs[std::string(normalized_path.substr(0, slash))] = true;
        pos = slash + 1;
    }
}

void VirtualFileSystem::MarkDirty(bool is_commit) {
    dirty.store(true, std::memory_order_release);
    if (is_commit) {
        commit_generation.fetch_add(1, std::memory_order_acq_rel);
    }
}

std::vector<u8> VirtualFileSystem::Serialize() {
    std::lock_guard lock(mutex);
    std::vector<u8> out;
    auto push_u32 = [&out](u32 v) {
        out.push_back(static_cast<u8>(v & 0xFFu));
        out.push_back(static_cast<u8>((v >> 8) & 0xFFu));
        out.push_back(static_cast<u8>((v >> 16) & 0xFFu));
        out.push_back(static_cast<u8>((v >> 24) & 0xFFu));
    };

    static constexpr char kMagic[8] = {'W', 'X', 'S', 'A', 'V', 'E', '0', '1'};
    out.insert(out.end(), kMagic, kMagic + 8);

    push_u32(static_cast<u32>(dirs.size()));
    for (const auto& [d, _] : dirs) {
        push_u32(static_cast<u32>(d.size()));
        out.insert(out.end(), d.begin(), d.end());
    }

    push_u32(static_cast<u32>(files.size()));
    for (const auto& [f, data] : files) {
        push_u32(static_cast<u32>(f.size()));
        out.insert(out.end(), f.begin(), f.end());
        push_u32(static_cast<u32>(data.size()));
        out.insert(out.end(), data.begin(), data.end());
    }
    return out;
}

bool VirtualFileSystem::Deserialize(std::span<const u8> bytes) {
    if (bytes.size() < 16 || std::memcmp(bytes.data(), "WXSAVE01", 8) != 0) {
        return false;
    }
    std::size_t off = 8;
    auto read_u32 = [&bytes, &off](u32& v) -> bool {
        if (off + 4 > bytes.size()) return false;
        v = static_cast<u32>(bytes[off]) |
            (static_cast<u32>(bytes[off + 1]) << 8) |
            (static_cast<u32>(bytes[off + 2]) << 16) |
            (static_cast<u32>(bytes[off + 3]) << 24);
        off += 4;
        return true;
    };

    u32 dir_count = 0;
    if (!read_u32(dir_count) || dir_count > 65536u) return false;

    std::map<std::string, bool> parsed_dirs;
    parsed_dirs["/"] = true;
    for (u32 i = 0; i < dir_count; ++i) {
        u32 len = 0;
        if (!read_u32(len) || len > 4096u || off + len > bytes.size()) return false;
        std::string raw(reinterpret_cast<const char*>(bytes.data() + off), len);
        off += len;
        std::string norm = NormalizePath(raw);
        parsed_dirs[norm] = true;
    }

    u32 file_count = 0;
    if (!read_u32(file_count) || file_count > 65536u) return false;

    std::map<std::string, std::vector<u8>> parsed_files;
    for (u32 i = 0; i < file_count; ++i) {
        u32 path_len = 0;
        if (!read_u32(path_len) || path_len > 4096u || off + path_len > bytes.size()) return false;
        std::string raw(reinterpret_cast<const char*>(bytes.data() + off), path_len);
        off += path_len;
        u32 data_len = 0;
        if (!read_u32(data_len) || data_len > (256u << 20) || off + data_len > bytes.size()) {
            return false;
        }
        std::string norm = NormalizePath(raw);
        std::vector<u8> payload(bytes.data() + off, bytes.data() + off + data_len);
        off += data_len;
        parsed_files[std::move(norm)] = std::move(payload);
    }

    std::lock_guard lock(mutex);
    dirs = std::move(parsed_dirs);
    files = std::move(parsed_files);
    for (const auto& [d, _] : dirs) {
        EnsureParentDirsLocked(d);
    }
    for (const auto& [f, _] : files) {
        EnsureParentDirsLocked(f);
    }
    dirty.store(false, std::memory_order_release);
    return true;
}

// ============================================================================
// HorizonServices lifecycle
// ============================================================================
HorizonServices::HorizonServices(HorizonKernel& kernel, ServiceProfile profile)
    : kernel_(kernel),
      profile_(profile),
      save_fs_(std::make_shared<VirtualFileSystem>()),
      sd_fs_(std::make_shared<VirtualFileSystem>()),
      vsync_event_(KEventPair::Create(true)),
      buffer_free_event_(KEventPair::Create(true)),
      video_(std::make_unique<video::VideoSubsystem>(
          [&kernel](VAddr va, void* dst, std::size_t sz) -> bool {
              return kernel.Memory().ReadBytes(va, dst, sz);
          },
          [&kernel](VAddr va, const void* src, std::size_t sz) -> bool {
              return kernel.Memory().WriteBytes(va, src, sz);
          })),
      lib_applet_in_data_event_(KEventPair::Create(false)),
      lib_applet_interactive_in_event_(KEventPair::Create(false)),
      lib_applet_extra_storage_event_(KEventPair::Create(false)) {
    hid_shmem_ = kernel_.CreateSharedMemory(0x40000, MemoryPermission::ReadWrite, MemoryPermission::Read);
    {
        const f32 one = 1.0f;
        std::memcpy(settings_.backlight_settings.data() + 4, &one, sizeof(one));
        const i64 boot_posix_s = static_cast<i64>(std::time(nullptr));
        const i64 boot_uptime_ns = CurrentUptimeNs();
        steady_boot_ns_ = boot_posix_s * 1000000000LL - boot_uptime_ns;
        const i64 init_steady_s = CurrentSteadySeconds();
        settings_.device_timezone_updated_time = init_steady_s;
        settings_.user_clock_updated_time = init_steady_s;
        settings_.initial_launch_timestamp = init_steady_s;

        AccountProfileRecord default_user{};
        default_user.uid = default_uid_;
        default_user.nickname = "WasmNX";
        default_user.last_edit_timestamp = 0;
        default_user.icon_id = kDefaultAccountIconId;
        default_user.bg_color_id = kDefaultAccountBgColorId;
        default_user.is_pending = false;
        accounts_.push_back(std::move(default_user));
        active_uid_ = default_uid_;
        last_opened_uid_ = default_uid_;
    }
    InitDefaultSystemVersion();
    RegisterAll();
}

HorizonServices::~HorizonServices() = default;

void HorizonServices::InitDefaultSystemVersion() {
    system_version_raw_.fill(0);
    // Default valid Firmware 23.6.0 SystemVersion (0x100 bytes)
    system_version_raw_[0] = 23;  // major
    system_version_raw_[1] = 6;   // minor
    system_version_raw_[2] = 0;   // micro
    system_version_raw_[3] = 0;   // pad
    system_version_raw_[4] = 1;   // revision_major
    system_version_raw_[5] = 0;   // revision_minor

    constexpr char kPlatform[] = "NX";
    constexpr char kHash[] = "wasmnx2360000000000000000000000000000000";
    constexpr char kDispVer[] = "23.6.0";
    constexpr char kDispTitle[] = "Nintendo Switch Firmware 23.6.0";

    std::memcpy(system_version_raw_.data() + 0x08, kPlatform, sizeof(kPlatform) - 1);
    std::memcpy(system_version_raw_.data() + 0x28, kHash, sizeof(kHash) - 1);
    std::memcpy(system_version_raw_.data() + 0x68, kDispVer, sizeof(kDispVer) - 1);
    std::memcpy(system_version_raw_.data() + 0x80, kDispTitle, sizeof(kDispTitle) - 1);
}

void HorizonServices::AttachSystemVersion(std::span<const u8> raw_0x100) {
    std::lock_guard lock(applet_mutex_);
    system_version_raw_.fill(0);
    if (!raw_0x100.empty()) {
        std::size_t n = std::min<std::size_t>(raw_0x100.size(), system_version_raw_.size());
        std::memcpy(system_version_raw_.data(), raw_0x100.data(), n);
    }
}

std::vector<u8> HorizonServices::BuildDefaultNacp(std::string_view name,
                                                  std::string_view author,
                                                  std::string_view version,
                                                  u64 title_id) {
    // Exact 0x4000-byte Switch ApplicationControlProperty (NACP)
    std::vector<u8> nacp(0x4000, 0);

    const std::string_view eff_name = name.empty() ? std::string_view("WasmNX Title") : name;
    const std::string_view eff_author = author.empty() ? std::string_view("WasmNX") : author;
    const std::string_view eff_ver = version.empty() ? std::string_view("1.0.0") : version;

    // 16 ApplicationTitle entries @ 0x0000..0x2FFF (stride 0x300: 0x200 Name + 0x100 Publisher)
    const std::size_t name_len = std::min<std::size_t>(eff_name.size(), 0x1FF);
    const std::size_t author_len = std::min<std::size_t>(eff_author.size(), 0xFF);
    for (std::size_t i = 0; i < 16; ++i) {
        std::size_t base = i * 0x300;
        std::memcpy(nacp.data() + base + 0x000, eff_name.data(), name_len);
        std::memcpy(nacp.data() + base + 0x200, eff_author.data(), author_len);
    }

    // AddOnContentRegistrationType @ 0x3027 = 1 (OnDemand)
    nacp[0x3027] = 1;
    // SupportedLanguageFlag @ 0x302C = all 16 languages supported
    u32 lang_mask = 0x0000FFFFu;
    std::memcpy(nacp.data() + 0x302C, &lang_mask, sizeof(lang_mask));
    // Screenshot @ 0x3034 = 0 (Allow), VideoCapture @ 0x3035 = 2 (Enable)
    nacp[0x3034] = 0;
    nacp[0x3035] = 2;
    // PresenceGroupId @ 0x3038
    std::memcpy(nacp.data() + 0x3038, &title_id, sizeof(title_id));
    // RatingAge[32] @ 0x3040 = -1 (unrated)
    std::memset(nacp.data() + 0x3040, 0xFF, 32);
    // DisplayVersion[16] @ 0x3060
    const std::size_t ver_len = std::min<std::size_t>(eff_ver.size(), 15);
    std::memcpy(nacp.data() + 0x3060, eff_ver.data(), ver_len);
    // AddOnContentBaseId @ 0x3070, SaveDataOwnerId @ 0x3078
    u64 aoc_base = title_id ? (title_id + 0x1000ULL) : 0ULL;
    std::memcpy(nacp.data() + 0x3070, &aoc_base, sizeof(aoc_base));
    std::memcpy(nacp.data() + 0x3078, &title_id, sizeof(title_id));
    // UserAccountSaveDataSize @ 0x3080 (16 MiB), Journal @ 0x3088 (4 MiB)
    i64 save_sz = 16LL * 1024 * 1024;
    i64 journal_sz = 4LL * 1024 * 1024;
    std::memcpy(nacp.data() + 0x3080, &save_sz, sizeof(save_sz));
    std::memcpy(nacp.data() + 0x3088, &journal_sz, sizeof(journal_sz));
    // LogoType @ 0x30F0 = 2 (Nintendo), LogoHandling @ 0x30F1 = 0 (Auto)
    nacp[0x30F0] = 2;
    nacp[0x30F1] = 0;

    return nacp;
}

void HorizonServices::RegisterTitle(InstalledTitleEntry entry) {
    if (entry.nacp_raw.size() != 0x4000) {
        entry.nacp_raw = BuildDefaultNacp(entry.name, entry.author, entry.display_version, entry.title_id);
    }
    std::lock_guard lock(applet_mutex_);
    for (auto& existing : titles_) {
        if (existing.title_id == entry.title_id) {
            existing = std::move(entry);
            return;
        }
    }
    titles_.push_back(std::move(entry));
}

const InstalledTitleEntry* HorizonServices::FindTitle(u64 title_id) const {
    std::lock_guard lock(applet_mutex_);
    for (const auto& t : titles_) {
        if (t.title_id == title_id) return &t;
    }
    return nullptr;
}

void HorizonServices::ClearTitles() {
    std::lock_guard lock(applet_mutex_);
    titles_.clear();
}

void HorizonServices::ClearLibraryAppletInData() {
    std::lock_guard lock(applet_mutex_);
    lib_applet_in_data_.clear();
    lib_applet_in_data_ever_seeded_ = false;
    if (lib_applet_in_data_event_.writable) {
        lib_applet_in_data_event_.writable->Clear();
    }
}

void HorizonServices::ClearLibraryAppletOutData() {
    std::lock_guard lock(applet_mutex_);
    lib_applet_out_data_.clear();
}

void HorizonServices::PushLibraryAppletInData(std::vector<u8> data) {
    std::lock_guard lock(applet_mutex_);
    lib_applet_in_data_.push_back(std::move(data));
    lib_applet_in_data_ever_seeded_ = true;
    if (lib_applet_in_data_event_.writable) {
        lib_applet_in_data_event_.writable->Signal();
    }
}

void HorizonServices::UnpopLibraryAppletInData(std::vector<u8> data) {
    std::lock_guard lock(applet_mutex_);
    lib_applet_in_data_.push_front(std::move(data));
    lib_applet_in_data_ever_seeded_ = true;
    if (lib_applet_in_data_event_.writable) {
        lib_applet_in_data_event_.writable->Signal();
    }
}

std::optional<std::vector<u8>> HorizonServices::PopLibraryAppletInData() {
    std::lock_guard lock(applet_mutex_);
    if (lib_applet_in_data_.empty()) {
        if (lib_applet_in_data_event_.writable) {
            lib_applet_in_data_event_.writable->Clear();
        }
        return std::nullopt;
    }
    auto data = std::move(lib_applet_in_data_.front());
    lib_applet_in_data_.pop_front();
    if (lib_applet_in_data_.empty() && lib_applet_in_data_event_.writable) {
        lib_applet_in_data_event_.writable->Clear();
    }
    return data;
}

std::vector<std::vector<u8>> HorizonServices::BuildStandaloneAppletInData(
    u64 program_id, u32 theme_color, const std::array<u8, 16>& active_uid) {
    std::vector<std::vector<u8>> out;
    auto push_common_args = [&](u32 version, u32 library_version) {
        std::vector<u8> common_args(0x20, 0);
        const u32 size = 0x20;
        const u8 play_startup_sound = 1;
        const u64 system_tick = 0;
        std::memcpy(common_args.data() + 0x00, &version, sizeof(version));
        std::memcpy(common_args.data() + 0x04, &size, sizeof(size));
        std::memcpy(common_args.data() + 0x08, &library_version, sizeof(library_version));
        std::memcpy(common_args.data() + 0x0C, &theme_color, sizeof(theme_color));
        common_args[0x10] = play_startup_sound;
        std::memcpy(common_args.data() + 0x18, &system_tick, sizeof(system_tick));
        out.push_back(std::move(common_args));
    };

    switch (program_id) {
        case 0x0100000000001000ULL:  // qlaunch (Home Menu)
            push_common_args(3u, 0u);
            break;
        case 0x0100000000001003ULL: {  // controller
            push_common_args(1u, 9u);
            // The same arguments the Home Menu passes for its Controllers button.
            // ControllerSupportArgPrivate (0x14B)
            std::vector<u8> priv(0x14, 0);
            const u32 priv_sz = 0x14u;
            const u32 arg_sz = 0x430u;
            const u32 style_set = 0u;
            const u32 joy_hold_type = 1u;
            std::memcpy(priv.data() + 0x00, &priv_sz, sizeof(priv_sz));
            std::memcpy(priv.data() + 0x04, &arg_sz, sizeof(arg_sz));
            priv[0x08] = 1u;  // is_home_menu
            priv[0x09] = 1u;  // flag_1
            priv[0x0A] = 0u;  // mode = ShowControllerSupport
            priv[0x0B] = 0u;  // caller = Application
            std::memcpy(priv.data() + 0x0C, &style_set, sizeof(style_set));
            std::memcpy(priv.data() + 0x10, &joy_hold_type, sizeof(joy_hold_type));
            out.push_back(std::move(priv));

            // ControllerSupportArgNew (0x430B)
            std::vector<u8> arg(0x430, 0);
            arg[0x00] = 0u;  // player_count_min
            arg[0x01] = 4u;  // player_count_max
            arg[0x02] = 0u;  // enable_take_over_connection
            arg[0x03] = 1u;  // enable_left_justify
            arg[0x04] = 1u;  // enable_permit_joy_dual
            arg[0x05] = 0u;  // enable_single_mode
            out.push_back(std::move(arg));
            break;
        }
        case 0x0100000000001007ULL: {  // playerSelect
            // ProfileSelectAppletVersion::Version3 (0x20000) -> UiSettings (0xA0B)
            push_common_args(1u, 0x20000u);
            std::vector<u8> ui_settings(0xA0, 0);
            // mode @ 0x00 = 0 (UserSelector)
            // UiSettingsDisplayOptions @ 0x90:
            ui_settings[0x90] = 0u;  // is_network_service_account_required
            ui_settings[0x91] = 0u;  // is_skip_enabled
            ui_settings[0x92] = 0u;  // is_system_or_launcher
            ui_settings[0x93] = 1u;  // is_registration_permitted
            ui_settings[0x94] = 0u;  // show_skip_button
            ui_settings[0x95] = 0u;  // additional_select
            ui_settings[0x96] = 1u;  // show_user_selector
            ui_settings[0x97] = 0u;  // is_unqualified_user_selectable
            out.push_back(std::move(ui_settings));
            break;
        }
        case 0x0100000000001008ULL: {  // swkbd
            push_common_args(1u, 0x0006000Bu);
            std::vector<u8> swkbd_cfg(0x4D0, 0);
            const u16 ok_utf16[3] = {u'O', u'K', 0};
            std::memcpy(swkbd_cfg.data() + 0x04, ok_utf16, sizeof(ok_utf16));
            const u32 max_len = 32;
            std::memcpy(swkbd_cfg.data() + 0x3AC, &max_len, sizeof(max_len));
            swkbd_cfg[0x3BD] = 1u;  // use_utf8
            swkbd_cfg[0x3BE] = 0u;  // use_blur_background
            out.push_back(std::move(swkbd_cfg));
            out.push_back(std::vector<u8>(0x1000, 0));  // work_buffer
            break;
        }
        case 0x0100000000001009ULL: {  // miiEdit
            push_common_args(1u, 0x1u);
            std::vector<u8> mii_arg(0x100, 0);
            const u32 mii_ver = 3u;
            const u32 mii_mode = 0u;  // ShowMiiEdit
            std::memcpy(mii_arg.data() + 0x00, &mii_ver, sizeof(mii_ver));
            std::memcpy(mii_arg.data() + 0x04, &mii_mode, sizeof(mii_mode));
            out.push_back(std::move(mii_arg));
            break;
        }
        case 0x010000000000100AULL:    // web
        case 0x010000000000100FULL:    // offlineWeb
        case 0x0100000000001011ULL:    // webAuth / wifiWebAuth
        case 0x0100000000001042ULL:    // systemWeb
        case 0x0100000000001043ULL: {  // openWeb
            const u32 web_lib_ver = (program_id == 0x0100000000001011ULL) ? 0u : 0x80000u;
            push_common_args(1u, web_lib_ver);
            std::vector<u8> web_arg(0x2000, 0);
            u32 shim_kind = 5u;  // Web
            if (program_id == 0x010000000000100FULL) {
                shim_kind = 3u;  // Offline
            } else if (program_id == 0x0100000000001011ULL) {
                shim_kind = 6u;  // Wifi
            }
            u16 tlv_count = 0;
            std::size_t off = 8;
            auto append_tlv = [&](u16 tlv_type, const void* data, u16 sz) {
                if (off + 8 + sz > web_arg.size()) return;
                // WebArgInputTLV is 8 bytes: u16 type, u16 size, u32 pad
                std::memcpy(web_arg.data() + off + 0, &tlv_type, sizeof(tlv_type));
                std::memcpy(web_arg.data() + off + 2, &sz, sizeof(sz));
                if (sz > 0 && data) {
                    std::memcpy(web_arg.data() + off + 8, data, sz);
                }
                off += 8 + sz;
                ++tlv_count;
            };
            if (shim_kind == 3u) {
                const u32 doc_kind = 3u;  // SystemData (Help / Legal)
                const u64 sysdata_id = 0x0100000000000804ULL;  // SystemDataId::Help
                constexpr char kDocPath[] = "legallines.htdocs/index.html";
                append_tlv(0x0007u, &doc_kind, sizeof(doc_kind));
                append_tlv(0x0008u, &sysdata_id, sizeof(sysdata_id));
                append_tlv(0x0006u, kDocPath, static_cast<u16>(sizeof(kDocPath)));
            } else {
                constexpr char kInitialUrl[] = "about:blank";
                append_tlv(0x0001u, kInitialUrl, static_cast<u16>(sizeof(kInitialUrl)));
            }
            std::memcpy(web_arg.data() + 0, &tlv_count, sizeof(tlv_count));
            std::memcpy(web_arg.data() + 4, &shim_kind, sizeof(shim_kind));
            out.push_back(std::move(web_arg));
            break;
        }
        case 0x010000000000100CULL:  // overlayDisp (OverlayApplet, no InData)
            break;
        case 0x010000000000100DULL: {  // photoViewer
            push_common_args(1u, 0x1u);
            out.push_back(std::vector<u8>(0x20, 0));
            break;
        }
        case 0x0100000000001013ULL: {  // myPage
            push_common_args(1u, 0x1u);
            std::vector<u8> mypage_arg(0x10A8, 0);
            std::memcpy(mypage_arg.data() + 0x08, active_uid.data(), active_uid.size());
            out.push_back(std::move(mypage_arg));
            break;
        }
        case 0x0100000000001048ULL:  // splay (GameShare)
        case 0x0100000000001054ULL: {
            push_common_args(1u, 0x1u);
            std::vector<u8> splay_arg(0x100, 0);
            out.push_back(std::move(splay_arg));
            break;
        }
        default:
            push_common_args(1u, 0x1u);
            break;
    }
    return out;
}

bool HorizonServices::SeedDefaultStandaloneInDataIfNeeded(u64 program_id) {
    {
        std::lock_guard lock(applet_mutex_);
        if (lib_applet_in_data_ever_seeded_ || !lib_applet_in_data_.empty()) {
            return false;
        }
    }
    const u32 theme_color = ColorSetId() ? 3u : 0u;
    auto uid = ActiveUserId();
    if (IsZeroUid(uid)) uid = DefaultUserId();
    auto bufs = BuildStandaloneAppletInData(program_id, theme_color, uid);

    std::lock_guard lock(applet_mutex_);
    if (lib_applet_in_data_ever_seeded_ || !lib_applet_in_data_.empty()) {
        return false;
    }
    lib_applet_in_data_ever_seeded_ = true;
    for (auto& b : bufs) {
        lib_applet_in_data_.push_back(std::move(b));
    }
    if (!lib_applet_in_data_.empty() && lib_applet_in_data_event_.writable) {
        lib_applet_in_data_event_.writable->Signal();
    }
    return !lib_applet_in_data_.empty();
}

void HorizonServices::PushLibraryAppletOutData(std::vector<u8> data) {
    std::lock_guard lock(applet_mutex_);
    lib_applet_out_data_.push_back(std::move(data));
}

std::optional<std::vector<u8>> HorizonServices::PopLibraryAppletOutData() {
    std::lock_guard lock(applet_mutex_);
    if (lib_applet_out_data_.empty()) return std::nullopt;
    auto data = std::move(lib_applet_out_data_.front());
    lib_applet_out_data_.pop_front();
    return data;
}

void HorizonServices::PushLibraryAppletInteractiveInData(std::vector<u8> data) {
    std::lock_guard lock(applet_mutex_);
    lib_applet_interactive_in_.push_back(std::move(data));
    if (lib_applet_interactive_in_event_.writable) {
        lib_applet_interactive_in_event_.writable->Signal();
    }
}

std::optional<std::vector<u8>> HorizonServices::PopLibraryAppletInteractiveInData() {
    std::lock_guard lock(applet_mutex_);
    if (lib_applet_interactive_in_.empty()) {
        if (lib_applet_interactive_in_event_.writable) {
            lib_applet_interactive_in_event_.writable->Clear();
        }
        return std::nullopt;
    }
    auto data = std::move(lib_applet_interactive_in_.front());
    lib_applet_interactive_in_.pop_front();
    if (lib_applet_interactive_in_.empty() && lib_applet_interactive_in_event_.writable) {
        lib_applet_interactive_in_event_.writable->Clear();
    }
    return data;
}

void HorizonServices::PushLibraryAppletInteractiveOutData(std::vector<u8> data) {
    std::lock_guard lock(applet_mutex_);
    lib_applet_interactive_out_.push_back(std::move(data));
}

std::optional<std::vector<u8>> HorizonServices::PopLibraryAppletInteractiveOutData() {
    std::lock_guard lock(applet_mutex_);
    if (lib_applet_interactive_out_.empty()) return std::nullopt;
    auto data = std::move(lib_applet_interactive_out_.front());
    lib_applet_interactive_out_.pop_front();
    return data;
}

void HorizonServices::PushLibraryAppletExtraStorage(std::vector<u8> data) {
    std::lock_guard lock(applet_mutex_);
    lib_applet_extra_storage_.push_back(std::move(data));
    if (lib_applet_extra_storage_event_.writable) {
        lib_applet_extra_storage_event_.writable->Signal();
    }
}

void HorizonServices::UnpopLibraryAppletExtraStorage(std::vector<u8> data) {
    std::lock_guard lock(applet_mutex_);
    lib_applet_extra_storage_.push_front(std::move(data));
    if (lib_applet_extra_storage_event_.writable) {
        lib_applet_extra_storage_event_.writable->Signal();
    }
}

std::optional<std::vector<u8>> HorizonServices::PopLibraryAppletExtraStorage() {
    std::lock_guard lock(applet_mutex_);
    if (lib_applet_extra_storage_.empty()) {
        if (lib_applet_extra_storage_event_.writable) {
            lib_applet_extra_storage_event_.writable->Clear();
        }
        return std::nullopt;
    }
    auto data = std::move(lib_applet_extra_storage_.front());
    lib_applet_extra_storage_.pop_front();
    if (lib_applet_extra_storage_.empty() && lib_applet_extra_storage_event_.writable) {
        lib_applet_extra_storage_event_.writable->Clear();
    }
    return data;
}

void HorizonServices::EnqueuePendingLibraryAppletRequest(PendingLibraryAppletRequest req) {
    std::lock_guard lock(applet_mutex_);
    pending_lib_applet_reqs_.push_back(std::move(req));
}

std::optional<PendingLibraryAppletRequest> HorizonServices::PopPendingLibraryAppletRequest() {
    std::lock_guard lock(applet_mutex_);
    if (pending_lib_applet_reqs_.empty()) return std::nullopt;
    auto req = std::move(pending_lib_applet_reqs_.front());
    pending_lib_applet_reqs_.erase(pending_lib_applet_reqs_.begin());
    return req;
}

void HorizonServices::PushWindingContext(std::vector<u8> data) {
    std::lock_guard lock(applet_mutex_);
    winding_context_.push_back(std::move(data));
}

std::optional<std::vector<u8>> HorizonServices::PopWindingContext() {
    std::lock_guard lock(applet_mutex_);
    if (winding_context_.empty()) return std::nullopt;
    auto data = std::move(winding_context_.back());
    winding_context_.pop_back();
    return data;
}

WoundAppletState HorizonServices::TakeWoundAppletState(const PendingLibraryAppletRequest& req) {
    std::lock_guard lock(applet_mutex_);
    WoundAppletState state{};
    state.applet_id = req.applet_id;
    state.mode = req.mode;
    state.in_data.assign(lib_applet_in_data_.begin(), lib_applet_in_data_.end());
    state.context = std::move(winding_context_);
    winding_context_.clear();
    return state;
}

void HorizonServices::SetActiveLibraryAppletCompleter(LibraryAppletCompletionCallback cb) {
    std::lock_guard lock(applet_mutex_);
    active_lib_applet_completer_ = std::move(cb);
}

void HorizonServices::CompleteActiveLibraryApplet(u32 result, std::vector<std::vector<u8>> out_data) {
    LibraryAppletCompletionCallback cb;
    {
        std::lock_guard lock(applet_mutex_);
        cb = std::move(active_lib_applet_completer_);
        active_lib_applet_completer_ = nullptr;
        active_lib_applet_interactive_out_sink_ = nullptr;
    }
    if (cb) {
        cb(result, std::move(out_data));
    } else {
        for (auto& buf : out_data) {
            PushLibraryAppletOutData(std::move(buf));
        }
    }
}

void HorizonServices::SetActiveLibraryAppletInteractiveOutSink(LibraryAppletInteractiveOutCallback cb) {
    std::lock_guard lock(applet_mutex_);
    active_lib_applet_interactive_out_sink_ = std::move(cb);
}

void HorizonServices::DeliverLibraryAppletInteractiveOutData(std::vector<u8> data) {
    LibraryAppletInteractiveOutCallback sink;
    {
        std::lock_guard lock(applet_mutex_);
        sink = active_lib_applet_interactive_out_sink_;
    }
    if (sink) {
        sink(std::move(data));
    } else {
        PushLibraryAppletInteractiveOutData(std::move(data));
    }
}

void HorizonServices::RegisterAppletMessageSink(std::function<bool(u32)> sink) {
    std::lock_guard lock(applet_mutex_);
    applet_message_sinks_.push_back(std::move(sink));
}

void HorizonServices::PushAppletMessage(u32 msg) {
    if (msg == 0x01u) {
        current_focus_state_.store(1, std::memory_order_release);
    } else if (msg == 0x02u) {
        current_focus_state_.store(2, std::memory_order_release);
    } else if (msg == 20u) {
        PulseHomeButton();
    }
    std::vector<std::function<bool(u32)>> sinks;
    {
        std::lock_guard lock(applet_mutex_);
        sinks = applet_message_sinks_;
    }
    bool any_expired = false;
    for (auto& sink : sinks) {
        if (!sink || !sink(msg)) {
            any_expired = true;
        }
    }
    if (any_expired) {
        std::lock_guard lock(applet_mutex_);
        applet_message_sinks_.erase(
            std::remove_if(applet_message_sinks_.begin(), applet_message_sinks_.end(),
                           [](const auto& fn) { return !fn; }),
            applet_message_sinks_.end());
    }
}

void HorizonServices::SetCallerAppletIdentity(u32 applet_id, u64 program_id) {
    caller_applet_id_.store(applet_id, std::memory_order_release);
    caller_program_id_.store(program_id, std::memory_order_release);
}

void HorizonServices::RegisterApplicationExitSink(std::function<bool()> sink) {
    std::lock_guard lock(applet_mutex_);
    app_exit_sinks_.push_back(std::move(sink));
}

void HorizonServices::SetRunningApplication(u64 title_id, bool running) {
    const bool was_running = running_application_active_.exchange(running, std::memory_order_acq_rel);
    running_application_id_.store(running ? title_id : 0ULL, std::memory_order_release);
    if (running && title_id != 0ULL) {
        const u64 base_tid = title_id & ~0xFFFULL;
        if (attached_application_id_.load(std::memory_order_acquire) != base_tid) {
            const u64 prev_floating = floating_application_id_.exchange(title_id, std::memory_order_acq_rel);
            // Notify Home Menu via Horizon AM FloatingApplicationDetected (60) once per pending
            // floating application so qlaunch calls PopFloatingApplicationForDevelopment (cmd=100)
            // without ever receiving a duplicate 60u that fails with 0x480 (AM::NoStorage).
            if ((prev_floating & ~0xFFFULL) != base_tid) {
                PushAppletMessage(60u);
            }
        }
        return;
    }
    const u64 prev_attached = attached_application_id_.exchange(0ULL, std::memory_order_acq_rel);
    floating_application_id_.store(0ULL, std::memory_order_release);
    floating_attach_pending_.store(false, std::memory_order_release);
    if (!running && (was_running || prev_attached != 0ULL)) {
        std::vector<std::function<bool()>> sinks;
        {
            std::lock_guard lock(applet_mutex_);
            sinks = app_exit_sinks_;
        }
        for (auto& sink : sinks) {
            if (sink) sink();
        }
        PushAppletMessage(0x06u);  // AppletMessage::ApplicationExited
    }
}

void HorizonServices::PushHostWindowEvent(HostWindowEvent ev) {
    if (ev == HostWindowEvent::None) return;
    std::lock_guard lock(applet_mutex_);
    host_window_events_.push_back(ev);
}

HostWindowEvent HorizonServices::PopHostWindowEvent() {
    std::lock_guard lock(applet_mutex_);
    if (host_window_events_.empty()) return HostWindowEvent::None;
    HostWindowEvent ev = host_window_events_.front();
    host_window_events_.pop_front();
    return ev;
}

void HorizonServices::RegisterOvlnReceiveEvent(std::shared_ptr<KWritableEvent> ev) {
    if (!ev) return;
    bool has_pending = false;
    {
        std::lock_guard lock(applet_mutex_);
        ovln_receive_events_.push_back(ev);
        has_pending = !ovln_messages_.empty();
    }
    if (has_pending) {
        ev->Signal();
    }
}

void HorizonServices::PushOvlnMessage(u32 tag, std::span<const u8> payload, u64 flags) {
    OvlnQueuedMessage msg{};
    const u32 data_sz = static_cast<u32>(std::min<std::size_t>(payload.size(), 120u));
    std::memcpy(msg.raw.data() + 0, &tag, sizeof(tag));
    std::memcpy(msg.raw.data() + 4, &data_sz, sizeof(data_sz));
    if (data_sz > 0) {
        std::memcpy(msg.raw.data() + 8, payload.data(), data_sz);
    }
    msg.flags = flags;
    msg.tick = GetCntpct();

    std::vector<std::shared_ptr<KWritableEvent>> live;
    {
        std::lock_guard lock(applet_mutex_);
        if (ovln_messages_.size() >= 16) {
            ovln_messages_.pop_front();
        }
        ovln_messages_.push_back(msg);
        for (auto it = ovln_receive_events_.begin(); it != ovln_receive_events_.end();) {
            if (auto ev = it->lock()) {
                live.push_back(std::move(ev));
                ++it;
            } else {
                it = ovln_receive_events_.erase(it);
            }
        }
    }
    for (auto& ev : live) {
        ev->Signal();
    }
}

bool HorizonServices::PopOvlnMessage(OvlnQueuedMessage& out_msg) {
    std::vector<std::shared_ptr<KWritableEvent>> to_clear;
    bool got = false;
    {
        std::lock_guard lock(applet_mutex_);
        if (!ovln_messages_.empty()) {
            out_msg = ovln_messages_.front();
            ovln_messages_.pop_front();
            got = true;
        }
        if (ovln_messages_.empty()) {
            for (auto it = ovln_receive_events_.begin(); it != ovln_receive_events_.end();) {
                if (auto ev = it->lock()) {
                    to_clear.push_back(std::move(ev));
                    ++it;
                } else {
                    it = ovln_receive_events_.erase(it);
                }
            }
        }
    }
    for (auto& ev : to_clear) {
        ev->Clear();
    }
    return got;
}

u32 HorizonServices::EffectiveSystemAppletKind() const {
    if (system_applet_kind_ != 0) return system_applet_kind_;
    switch (kernel_.Process().ProgramId()) {
        case 0x0100000000001000ULL: return 0x03u;  // SystemAppletMenu (qlaunch)
        case 0x0100000000001001ULL: return 0x0Au;  // auth
        case 0x0100000000001002ULL: return 0x0Bu;  // cabinet
        case 0x0100000000001003ULL: return 0x0Cu;  // controller
        case 0x0100000000001004ULL: return 0x0Du;  // dataErase
        case 0x0100000000001005ULL: return 0x0Eu;  // error
        case 0x0100000000001006ULL: return 0x0Fu;  // netConnect
        case 0x0100000000001007ULL: return 0x10u;  // playerSelect
        case 0x0100000000001008ULL: return 0x11u;  // swkbd
        case 0x0100000000001009ULL: return 0x12u;  // miiEdit
        case 0x010000000000100AULL: return 0x13u;  // web
        case 0x010000000000100BULL: return 0x14u;  // shop
        case 0x010000000000100CULL: return 0x02u;  // overlayDisp
        case 0x010000000000100DULL: return 0x15u;  // photoViewer
        case 0x010000000000100EULL: return 0x16u;  // settings
        case 0x010000000000100FULL: return 0x17u;  // offlineWeb
        case 0x0100000000001010ULL: return 0x18u;  // loginShare
        case 0x0100000000001011ULL: return 0x19u;  // webAuth
        case 0x0100000000001012ULL: return 0x04u;  // starter
        case 0x0100000000001013ULL: return 0x1Au;  // myPage
        case 0x0100000000001015ULL: return 0x05u;  // maintenanceMenu
        case 0x0100000000001042ULL: return 0x32u;  // systemWeb
        case 0x0100000000001043ULL: return 0x33u;  // openWeb
        case 0x0100000000001048ULL: return 0x66u;  // splay (GameShare)
        case 0x0100000000001054ULL: return 0x66u;  // splay variant
        default: return 0x03u;
    }
}

void HorizonServices::SetOperationMode(u8 mode) {
    operation_mode_ = mode ? 1u : 0u;
    SyncHidConnectionForOperationMode();
}

bool HorizonServices::IsZeroUid(const std::array<u8, 16>& uid) {
    for (u8 b : uid) {
        if (b != 0) return false;
    }
    return true;
}

std::string HorizonServices::FormatUidHex(const std::array<u8, 16>& uid) {
    static constexpr char kHex[] = "0123456789ABCDEF";
    std::string out;
    out.resize(32);
    for (std::size_t i = 0; i < 16; ++i) {
        out[i * 2 + 0] = kHex[(uid[i] >> 4) & 0xFu];
        out[i * 2 + 1] = kHex[uid[i] & 0xFu];
    }
    return out;
}

bool HorizonServices::ParseUidHex(std::string_view hex, std::array<u8, 16>& out) {
    std::string cleaned;
    cleaned.reserve(32);
    if (hex.size() >= 2 && hex[0] == '0' && (hex[1] == 'x' || hex[1] == 'X')) {
        hex.remove_prefix(2);
    }
    for (char c : hex) {
        if (c == '-' || c == ' ' || c == '\t') continue;
        cleaned.push_back(c);
    }
    if (cleaned.size() != 32) return false;
    auto nibble = [](char c, u8& v) -> bool {
        if (c >= '0' && c <= '9') { v = static_cast<u8>(c - '0'); return true; }
        if (c >= 'a' && c <= 'f') { v = static_cast<u8>(c - 'a' + 10); return true; }
        if (c >= 'A' && c <= 'F') { v = static_cast<u8>(c - 'A' + 10); return true; }
        return false;
    };
    std::array<u8, 16> parsed{};
    for (std::size_t i = 0; i < 16; ++i) {
        u8 hi = 0, lo = 0;
        if (!nibble(cleaned[i * 2], hi) || !nibble(cleaned[i * 2 + 1], lo)) return false;
        parsed[i] = static_cast<u8>((hi << 4) | lo);
    }
    if (IsZeroUid(parsed)) return false;
    out = parsed;
    return true;
}

std::array<u8, 16> HorizonServices::ActiveUserId() const {
    std::lock_guard lock(settings_mutex_);
    if (!IsZeroUid(active_uid_)) {
        for (const auto& a : accounts_) {
            if (!a.is_pending && a.uid == active_uid_) return active_uid_;
        }
    }
    for (const auto& a : accounts_) {
        if (!a.is_pending) return a.uid;
    }
    return {};
}

std::array<u8, 16> HorizonServices::LastOpenedUserId() const {
    std::lock_guard lock(settings_mutex_);
    if (!IsZeroUid(last_opened_uid_)) {
        for (const auto& a : accounts_) {
            if (!a.is_pending && a.uid == last_opened_uid_) return last_opened_uid_;
        }
    }
    if (!IsZeroUid(active_uid_)) {
        for (const auto& a : accounts_) {
            if (!a.is_pending && a.uid == active_uid_) return active_uid_;
        }
    }
    for (const auto& a : accounts_) {
        if (!a.is_pending) return a.uid;
    }
    return {};
}

void HorizonServices::SetLastOpenedUserId(const std::array<u8, 16>& uid) {
    if (IsZeroUid(uid)) return;
    std::lock_guard lock(settings_mutex_);
    for (const auto& a : accounts_) {
        if (!a.is_pending && a.uid == uid) {
            last_opened_uid_ = uid;
            active_uid_ = uid;
            return;
        }
    }
}

std::string HorizonServices::AccountNickname() const {
    std::lock_guard lock(settings_mutex_);
    for (const auto& a : accounts_) {
        if (!a.is_pending && a.uid == active_uid_) return a.nickname;
    }
    for (const auto& a : accounts_) {
        if (!a.is_pending) return a.nickname;
    }
    return "WasmNX";
}

void HorizonServices::SetAccountNickname(std::string nickname) {
    if (nickname.size() > 31) nickname.resize(31);
    bool changed = false;
    {
        std::lock_guard lock(settings_mutex_);
        for (auto& a : accounts_) {
            if (!a.is_pending && a.uid == active_uid_) {
                a.nickname = std::move(nickname);
                changed = true;
                break;
            }
        }
        if (!changed) {
            for (auto& a : accounts_) {
                if (!a.is_pending) {
                    a.nickname = std::move(nickname);
                    changed = true;
                    break;
                }
            }
        }
    }
    if (changed) {
        MarkSettingsDirty();
        SignalAccountNotifiers(false, false, true);
    }
}

std::size_t HorizonServices::CommittedUserCount() const {
    std::lock_guard lock(settings_mutex_);
    std::size_t count = 0;
    for (const auto& a : accounts_) {
        if (!a.is_pending) ++count;
    }
    return count;
}

bool HorizonServices::HasCommittedUser(const std::array<u8, 16>& uid) const {
    if (IsZeroUid(uid)) return false;
    std::lock_guard lock(settings_mutex_);
    for (const auto& a : accounts_) {
        if (!a.is_pending && a.uid == uid) return true;
    }
    return false;
}

bool HorizonServices::HasAnyUser(const std::array<u8, 16>& uid) const {
    if (IsZeroUid(uid)) return false;
    std::lock_guard lock(settings_mutex_);
    for (const auto& a : accounts_) {
        if (a.uid == uid) return true;
    }
    return false;
}

std::vector<std::array<u8, 16>> HorizonServices::ListCommittedUserIds() const {
    std::lock_guard lock(settings_mutex_);
    std::vector<std::array<u8, 16>> out;
    out.reserve(kMaxAccounts);
    for (const auto& a : accounts_) {
        if (!a.is_pending) {
            out.push_back(a.uid);
            if (out.size() >= kMaxAccounts) break;
        }
    }
    return out;
}

std::optional<AccountProfileRecord> HorizonServices::GetUserProfile(const std::array<u8, 16>& uid) const {
    if (IsZeroUid(uid)) return std::nullopt;
    std::lock_guard lock(settings_mutex_);
    for (const auto& a : accounts_) {
        if (a.uid == uid) return a;
    }
    return std::nullopt;
}

Result HorizonServices::BeginUserRegistration(std::array<u8, 16>& out_uid) {
    auto splitmix64 = [](u64 x) -> u64 {
        x += 0x9E3779B97F4A7C15ULL;
        x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
        x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
        return x ^ (x >> 31);
    };

    std::lock_guard lock(settings_mutex_);
    std::size_t committed = 0;
    for (const auto& a : accounts_) {
        if (!a.is_pending) ++committed;
    }
    if (committed >= kMaxAccounts) {
        return acc_result::kUserListFull;
    }

    std::array<u8, 16> fresh{};
    for (int attempt = 0; attempt < 64; ++attempt) {
        const u64 seq = next_uid_counter_++;
        const u64 seed = static_cast<u64>(steady_boot_ns_) ^ static_cast<u64>(CurrentUptimeNs()) ^ (seq * 0xD6E8FEB86659FD93ULL);
        u64 lo = splitmix64(seed);
        u64 hi = splitmix64(lo ^ 0x5741534D4E584143ULL);
        if (lo == 0) lo = 1;
        if (hi == 0) hi = 1;
        std::memcpy(fresh.data() + 0, &lo, 8);
        std::memcpy(fresh.data() + 8, &hi, 8);
        fresh[0] |= 0x01u;
        fresh[8] |= 0x01u;

        bool collision = false;
        for (const auto& a : accounts_) {
            if (a.uid == fresh) {
                collision = true;
                break;
            }
        }
        if (!collision) break;
    }

    AccountProfileRecord rec{};
    rec.uid = fresh;
    rec.nickname = "User " + std::to_string(committed + 1);
    const i64 now_posix = static_cast<i64>(std::time(nullptr)) + settings_.rtc_offset_seconds;
    rec.last_edit_timestamp = static_cast<u64>(std::max<i64>(0, now_posix));
    rec.icon_id = kDefaultAccountIconId;
    rec.bg_color_id = kAccountBgColorPalette[(committed + 2) % kAccountBgColorPalette.size()];
    rec.is_pending = true;
    accounts_.push_back(std::move(rec));
    out_uid = fresh;
    return svc_result::kSuccess;
}

Result HorizonServices::CompleteUserRegistration(const std::array<u8, 16>& uid, bool /*forcible*/) {
    if (IsZeroUid(uid)) return acc_result::kUserNotFound;
    bool newly_committed = false;
    {
        std::lock_guard lock(settings_mutex_);
        std::size_t committed = 0;
        AccountProfileRecord* target = nullptr;
        for (auto& a : accounts_) {
            if (!a.is_pending) ++committed;
            if (a.uid == uid) target = &a;
        }
        if (!target) {
            return acc_result::kUserNotFound;
        }
        if (target->is_pending) {
            if (committed >= kMaxAccounts) {
                return acc_result::kUserListFull;
            }
            target->is_pending = false;
            if (target->last_edit_timestamp == 0) {
                const i64 now_posix = static_cast<i64>(std::time(nullptr)) + settings_.rtc_offset_seconds;
                target->last_edit_timestamp = static_cast<u64>(std::max<i64>(0, now_posix));
            }
            newly_committed = true;
        }
        bool active_valid = false;
        if (!IsZeroUid(active_uid_)) {
            for (const auto& a : accounts_) {
                if (!a.is_pending && a.uid == active_uid_) {
                    active_valid = true;
                    break;
                }
            }
        }
        if (!active_valid) {
            active_uid_ = uid;
            last_opened_uid_ = uid;
        }
    }
    if (newly_committed) {
        MarkSettingsDirty();
        SignalAccountNotifiers(true, true, true);
    }
    return svc_result::kSuccess;
}

Result HorizonServices::CancelUserRegistration(const std::array<u8, 16>& uid) {
    if (IsZeroUid(uid)) return svc_result::kSuccess;
    std::lock_guard lock(settings_mutex_);
    accounts_.erase(
        std::remove_if(accounts_.begin(), accounts_.end(),
                       [&](const AccountProfileRecord& a) { return a.is_pending && a.uid == uid; }),
        accounts_.end());
    return svc_result::kSuccess;
}

Result HorizonServices::DeleteUser(const std::array<u8, 16>& uid) {
    if (IsZeroUid(uid)) return acc_result::kUserNotFound;
    bool erased_committed = false;
    {
        std::lock_guard lock(settings_mutex_);
        auto it = std::find_if(accounts_.begin(), accounts_.end(),
                               [&](const AccountProfileRecord& a) { return a.uid == uid; });
        if (it == accounts_.end()) {
            return acc_result::kUserNotFound;
        }
        erased_committed = !it->is_pending;
        accounts_.erase(it);

        std::array<u8, 16> first_committed{};
        for (const auto& a : accounts_) {
            if (!a.is_pending) {
                first_committed = a.uid;
                break;
            }
        }
        if (active_uid_ == uid) {
            active_uid_ = first_committed;
        }
        if (last_opened_uid_ == uid) {
            last_opened_uid_ = first_committed;
        }
    }
    if (erased_committed) {
        MarkSettingsDirty();
        SignalAccountNotifiers(true, true, true);
    }
    return svc_result::kSuccess;
}

Result HorizonServices::SetUserPosition(u32 pos, const std::array<u8, 16>& uid) {
    if (IsZeroUid(uid)) return acc_result::kUserNotFound;
    {
        std::lock_guard lock(settings_mutex_);
        std::vector<AccountProfileRecord> committed;
        std::vector<AccountProfileRecord> pending;
        std::optional<AccountProfileRecord> moving;
        for (auto& a : accounts_) {
            if (a.is_pending) {
                pending.push_back(std::move(a));
            } else if (a.uid == uid) {
                moving = std::move(a);
            } else {
                committed.push_back(std::move(a));
            }
        }
        if (!moving.has_value()) {
            // Restore unchanged accounts_
            accounts_.clear();
            for (auto& a : committed) accounts_.push_back(std::move(a));
            for (auto& a : pending) accounts_.push_back(std::move(a));
            return acc_result::kUserNotFound;
        }
        const std::size_t insert_at = std::min<std::size_t>(pos, committed.size());
        committed.insert(committed.begin() + static_cast<std::ptrdiff_t>(insert_at), std::move(*moving));
        accounts_.clear();
        for (auto& a : committed) accounts_.push_back(std::move(a));
        for (auto& a : pending) accounts_.push_back(std::move(a));
    }
    MarkSettingsDirty();
    SignalAccountNotifiers(false, true, false);
    return svc_result::kSuccess;
}

Result HorizonServices::StoreUserProfile(const std::array<u8, 16>& uid,
                                         std::string_view nickname,
                                         u64 last_edit_timestamp,
                                         u32 icon_id,
                                         u32 bg_color_id,
                                         const std::array<u8, 16>& mii_id,
                                         const std::vector<u8>* avatar_jpeg,
                                         const std::array<u8, 0x80>* raw_user_data) {
    if (IsZeroUid(uid)) return acc_result::kUserNotFound;
    {
        std::lock_guard lock(settings_mutex_);
        AccountProfileRecord* target = nullptr;
        for (auto& a : accounts_) {
            if (a.uid == uid) {
                target = &a;
                break;
            }
        }
        if (!target) {
            return acc_result::kUserNotFound;
        }
        if (!nickname.empty()) {
            std::string clean(nickname);
            if (clean.size() > 31) clean.resize(31);
            target->nickname = std::move(clean);
        }
        const i64 now_posix = static_cast<i64>(std::time(nullptr)) + settings_.rtc_offset_seconds;
        target->last_edit_timestamp =
            last_edit_timestamp ? last_edit_timestamp
                                : static_cast<u64>(std::max<i64>(0, now_posix));
        target->icon_id = icon_id;
        target->bg_color_id = NormalizeSwitchBgColorId(bg_color_id);
        target->mii_id = mii_id;
        if (raw_user_data) {
            target->raw_user_data = *raw_user_data;
            if (target->raw_user_data[0] == 0) {
                target->raw_user_data[0] = 1;
            }
            target->has_raw_user_data = true;
        } else if (target->has_raw_user_data) {
            target->raw_user_data[0] = 1;
            std::memcpy(target->raw_user_data.data() + 0x04, &icon_id, sizeof(icon_id));
            const u32 bg32 = target->bg_color_id;
            std::memcpy(target->raw_user_data.data() + 0x08, &bg32, sizeof(bg32));
            std::memcpy(target->raw_user_data.data() + 0x10, mii_id.data(), 16);
        }
        if (avatar_jpeg && !avatar_jpeg->empty() && avatar_jpeg->size() <= 256u * 1024u) {
            target->avatar_jpeg = *avatar_jpeg;
        }
    }
    MarkSettingsDirty();
    SignalAccountNotifiers(false, true, true);
    return svc_result::kSuccess;
}

void HorizonServices::RegisterAccountRegistrationNotifier(std::shared_ptr<KWritableEvent> ev) {
    if (!ev) return;
    std::lock_guard lock(settings_mutex_);
    registration_notifiers_.push_back(std::move(ev));
}

void HorizonServices::RegisterAccountStateChangeNotifier(std::shared_ptr<KWritableEvent> ev) {
    if (!ev) return;
    std::lock_guard lock(settings_mutex_);
    state_change_notifiers_.push_back(std::move(ev));
}

void HorizonServices::RegisterAccountProfileUpdateNotifier(std::shared_ptr<KWritableEvent> ev) {
    if (!ev) return;
    std::lock_guard lock(settings_mutex_);
    profile_update_notifiers_.push_back(std::move(ev));
}

void HorizonServices::SignalAccountNotifiers(bool registration, bool state_change, bool profile_update) {
    std::vector<std::shared_ptr<KWritableEvent>> live;
    auto collect = [&](std::vector<std::weak_ptr<KWritableEvent>>& list) {
        auto it = list.begin();
        while (it != list.end()) {
            if (auto sp = it->lock()) {
                live.push_back(std::move(sp));
                ++it;
            } else {
                it = list.erase(it);
            }
        }
    };
    {
        std::lock_guard lock(settings_mutex_);
        if (registration) collect(registration_notifiers_);
        if (state_change) collect(state_change_notifiers_);
        if (profile_update) collect(profile_update_notifiers_);
    }
    for (auto& ev : live) {
        ev->Signal();
    }
}

// ============================================================================
// Horizon System Settings & Real-Time Clock / TimeSharedMemory State
// ============================================================================
namespace {

struct TimeSteadyPoint {
    i64 time_point = 0;
    std::array<u8, 16> clock_source_id{};
};
static_assert(sizeof(TimeSteadyPoint) == 0x18);

struct TimeClockContext {
    i64 offset = 0;
    TimeSteadyPoint steady_time_point{};
};
static_assert(sizeof(TimeClockContext) == 0x20);

struct TimeContinuousAdjustment {
    i64 rtc_offset = 0;
    i64 diff_scale = 0;
    i64 shift_amount = 0;
    i64 lower = 0;
    i64 upper = 0;
    std::array<u8, 16> clock_source_id{};
};
static_assert(sizeof(TimeContinuousAdjustment) == 0x38);

template <typename T>
struct TimeLockFreeAtomic {
    u32 counter = 0;
    std::array<T, 2> value{};
};

struct TimeSharedMemoryLayout {
    TimeLockFreeAtomic<TimeSteadyPoint> steady_time_points{};
    TimeLockFreeAtomic<TimeClockContext> local_system_clock_contexts{};
    TimeLockFreeAtomic<TimeClockContext> network_system_clock_contexts{};
    TimeLockFreeAtomic<u8> automatic_corrections{};
    TimeLockFreeAtomic<TimeContinuousAdjustment> continuous_adjustment_time_points{};
    std::array<u8, 0xEB8> pad0148{};
};
static_assert(offsetof(TimeSharedMemoryLayout, steady_time_points) == 0x00);
static_assert(offsetof(TimeSharedMemoryLayout, local_system_clock_contexts) == 0x38);
static_assert(offsetof(TimeSharedMemoryLayout, network_system_clock_contexts) == 0x80);
static_assert(offsetof(TimeSharedMemoryLayout, automatic_corrections) == 0xC8);
static_assert(offsetof(TimeSharedMemoryLayout, continuous_adjustment_time_points) == 0xD0);
static_assert(sizeof(TimeSharedMemoryLayout) == 0x1000);

std::string Base64EncodeBytes(std::span<const u8> data) {
    static constexpr char kTab[] =
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    out.reserve(((data.size() + 2) / 3) * 4);
    std::size_t i = 0;
    while (i + 2 < data.size()) {
        const u32 n = (static_cast<u32>(data[i]) << 16) |
                      (static_cast<u32>(data[i + 1]) << 8) |
                      static_cast<u32>(data[i + 2]);
        out.push_back(kTab[(n >> 18) & 63]);
        out.push_back(kTab[(n >> 12) & 63]);
        out.push_back(kTab[(n >> 6) & 63]);
        out.push_back(kTab[n & 63]);
        i += 3;
    }
    if (i < data.size()) {
        const u32 b0 = data[i];
        const u32 b1 = (i + 1 < data.size()) ? data[i + 1] : 0u;
        const u32 n = (b0 << 16) | (b1 << 8);
        out.push_back(kTab[(n >> 18) & 63]);
        out.push_back(kTab[(n >> 12) & 63]);
        out.push_back((i + 1 < data.size()) ? kTab[(n >> 6) & 63] : '=');
        out.push_back('=');
    }
    return out;
}

std::vector<u8> Base64DecodeBytes(std::string_view s) {
    auto val = [](unsigned char c) -> int {
        if (c >= 'A' && c <= 'Z') return c - 'A';
        if (c >= 'a' && c <= 'z') return c - 'a' + 26;
        if (c >= '0' && c <= '9') return c - '0' + 52;
        if (c == '+') return 62;
        if (c == '/') return 63;
        return -1;
    };
    std::vector<u8> out;
    out.reserve((s.size() * 3) / 4);
    u32 acc = 0;
    int bits = 0;
    for (unsigned char c : s) {
        if (c == '=') break;
        const int v = val(c);
        if (v < 0) continue;
        acc = (acc << 6) | static_cast<u32>(v);
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            out.push_back(static_cast<u8>((acc >> bits) & 0xFFu));
        }
    }
    return out;
}

std::string EscapeJsonString(std::string_view s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (unsigned char c : s) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", c);
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(c));
                }
                break;
        }
    }
    return out;
}

class MiniJsonParser {
public:
    explicit MiniJsonParser(std::string_view s) : s_(s) {}

    void SkipWs() {
        while (pos_ < s_.size() &&
               (s_[pos_] == ' ' || s_[pos_] == '\t' || s_[pos_] == '\r' || s_[pos_] == '\n')) {
            ++pos_;
        }
    }

    bool Consume(char ch) {
        SkipWs();
        if (pos_ < s_.size() && s_[pos_] == ch) {
            ++pos_;
            return true;
        }
        return false;
    }

    char Peek() {
        SkipWs();
        return pos_ < s_.size() ? s_[pos_] : '\0';
    }

    bool AtEnd() {
        SkipWs();
        return pos_ >= s_.size();
    }

    static void AppendUtf8(std::string& out, u32 cp) {
        if (cp <= 0x7Fu) {
            out.push_back(static_cast<char>(cp));
        } else if (cp <= 0x7FFu) {
            out.push_back(static_cast<char>(0xC0u | (cp >> 6)));
            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        } else if (cp <= 0xFFFFu) {
            out.push_back(static_cast<char>(0xE0u | (cp >> 12)));
            out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        } else if (cp <= 0x10FFFFu) {
            out.push_back(static_cast<char>(0xF0u | (cp >> 18)));
            out.push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
            out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        }
    }

    bool ParseHex4(u32& out) {
        if (pos_ + 4 > s_.size()) return false;
        u32 v = 0;
        for (int i = 0; i < 4; ++i) {
            char c = s_[pos_++];
            v <<= 4;
            if (c >= '0' && c <= '9') v |= static_cast<u32>(c - '0');
            else if (c >= 'a' && c <= 'f') v |= static_cast<u32>(c - 'a' + 10);
            else if (c >= 'A' && c <= 'F') v |= static_cast<u32>(c - 'A' + 10);
            else return false;
        }
        out = v;
        return true;
    }

    bool ParseString(std::string& out) {
        SkipWs();
        if (pos_ >= s_.size() || s_[pos_] != '"') return false;
        ++pos_;
        out.clear();
        while (pos_ < s_.size()) {
            char c = s_[pos_++];
            if (c == '"') return true;
            if (c == '\\') {
                if (pos_ >= s_.size()) return false;
                char esc = s_[pos_++];
                switch (esc) {
                    case '"':  out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/':  out.push_back('/'); break;
                    case 'b':  out.push_back('\b'); break;
                    case 'f':  out.push_back('\f'); break;
                    case 'n':  out.push_back('\n'); break;
                    case 'r':  out.push_back('\r'); break;
                    case 't':  out.push_back('\t'); break;
                    case 'u': {
                        u32 cp = 0;
                        if (!ParseHex4(cp)) return false;
                        if (cp >= 0xD800u && cp <= 0xDBFFu &&
                            pos_ + 6 <= s_.size() && s_[pos_] == '\\' && s_[pos_ + 1] == 'u') {
                            pos_ += 2;
                            u32 lo = 0;
                            if (!ParseHex4(lo)) return false;
                            if (lo >= 0xDC00u && lo <= 0xDFFFu) {
                                cp = 0x10000u + (((cp - 0xD800u) << 10) | (lo - 0xDC00u));
                            }
                        }
                        AppendUtf8(out, cp);
                        break;
                    }
                    default:
                        return false;
                }
            } else {
                out.push_back(c);
            }
        }
        return false;
    }

    bool ParseInt64(i64& out) {
        SkipWs();
        if (pos_ >= s_.size()) return false;
        std::size_t start = pos_;
        if (s_[pos_] == '-') ++pos_;
        if (pos_ >= s_.size() || s_[pos_] < '0' || s_[pos_] > '9') return false;
        while (pos_ < s_.size() && s_[pos_] >= '0' && s_[pos_] <= '9') ++pos_;
        bool is_float = false;
        if (pos_ < s_.size() && s_[pos_] == '.') {
            is_float = true;
            ++pos_;
            if (pos_ >= s_.size() || s_[pos_] < '0' || s_[pos_] > '9') return false;
            while (pos_ < s_.size() && s_[pos_] >= '0' && s_[pos_] <= '9') ++pos_;
        }
        if (pos_ < s_.size() && (s_[pos_] == 'e' || s_[pos_] == 'E')) {
            is_float = true;
            ++pos_;
            if (pos_ < s_.size() && (s_[pos_] == '+' || s_[pos_] == '-')) ++pos_;
            if (pos_ >= s_.size() || s_[pos_] < '0' || s_[pos_] > '9') return false;
            while (pos_ < s_.size() && s_[pos_] >= '0' && s_[pos_] <= '9') ++pos_;
        }
        std::string num_str(s_.substr(start, pos_ - start));
        char* endp = nullptr;
        if (is_float) {
            double d = std::strtod(num_str.c_str(), &endp);
            if (!endp || *endp != '\0') return false;
            out = static_cast<i64>(std::llround(d));
        } else {
            long long v = std::strtoll(num_str.c_str(), &endp, 10);
            if (!endp || *endp != '\0') return false;
            out = static_cast<i64>(v);
        }
        return true;
    }

    bool ParseBool(bool& out) {
        SkipWs();
        if (s_.substr(pos_, 4) == "true") {
            pos_ += 4;
            out = true;
            return true;
        }
        if (s_.substr(pos_, 5) == "false") {
            pos_ += 5;
            out = false;
            return true;
        }
        i64 num = 0;
        if (ParseInt64(num)) {
            out = (num != 0);
            return true;
        }
        return false;
    }

    bool SkipValue(int depth = 0) {
        if (depth > 32) return false;
        char c = Peek();
        if (c == '"') {
            std::string tmp;
            return ParseString(tmp);
        }
        if (c == '{') {
            ++pos_;
            if (Consume('}')) return true;
            while (true) {
                std::string k;
                if (!ParseString(k)) return false;
                if (!Consume(':')) return false;
                if (!SkipValue(depth + 1)) return false;
                if (Consume('}')) return true;
                if (!Consume(',')) return false;
            }
        }
        if (c == '[') {
            ++pos_;
            if (Consume(']')) return true;
            while (true) {
                if (!SkipValue(depth + 1)) return false;
                if (Consume(']')) return true;
                if (!Consume(',')) return false;
            }
        }
        if (s_.substr(pos_, 4) == "true") { pos_ += 4; return true; }
        if (s_.substr(pos_, 5) == "false") { pos_ += 5; return true; }
        if (s_.substr(pos_, 4) == "null") { pos_ += 4; return true; }
        i64 tmp = 0;
        return ParseInt64(tmp);
    }

private:
    std::string_view s_;
    std::size_t pos_ = 0;
};

}  // namespace

u64 HorizonServices::PackLanguageCode(std::string_view code) {
    u64 v = 0;
    const std::size_t n = std::min<std::size_t>(code.size(), 8);
    for (std::size_t i = 0; i < n; ++i) {
        if (code[i] == '\0') break;
        v |= static_cast<u64>(static_cast<u8>(code[i])) << (i * 8);
    }
    return v;
}

std::string HorizonServices::UnpackLanguageCode(u64 packed) {
    char buf[9]{};
    std::memcpy(buf, &packed, 8);
    std::size_t len = 0;
    while (len < 8 && buf[len] != '\0') ++len;
    return std::string(buf, len);
}

SystemSettingsState HorizonServices::SnapshotSystemSettings() const {
    std::lock_guard lock(settings_mutex_);
    return settings_;
}

void HorizonServices::MutateSystemSettings(const std::function<void(SystemSettingsState&)>& fn,
                                           bool mark_dirty,
                                           bool sync_time_shmem) {
    if (fn) {
        std::lock_guard lock(settings_mutex_);
        fn(settings_);
    }
    if (mark_dirty) {
        MarkSettingsDirty();
    }
    if (sync_time_shmem) {
        SyncTimeSharedMemory();
    }
}

u64 HorizonServices::LanguageCode() const {
    std::lock_guard lock(settings_mutex_);
    return PackLanguageCode(settings_.language_code);
}

void HorizonServices::SetLanguageCode(u64 lang, bool mark_dirty) {
    std::string unpacked = UnpackLanguageCode(lang);
    if (unpacked.empty()) return;
    {
        std::lock_guard lock(settings_mutex_);
        settings_.language_code = std::move(unpacked);
    }
    if (mark_dirty) MarkSettingsDirty();
}

i32 HorizonServices::ColorSetId() const {
    std::lock_guard lock(settings_mutex_);
    return static_cast<i32>(settings_.color_set_id);
}

void HorizonServices::SetColorSetId(i32 id, bool mark_dirty) {
    {
        std::lock_guard lock(settings_mutex_);
        settings_.color_set_id = static_cast<u32>(id);
    }
    if (mark_dirty) MarkSettingsDirty();
}

i32 HorizonServices::RegionCode() const {
    std::lock_guard lock(settings_mutex_);
    return settings_.region_code;
}

void HorizonServices::SetRegionCode(i32 region, bool mark_dirty) {
    {
        std::lock_guard lock(settings_mutex_);
        settings_.region_code = region;
    }
    if (mark_dirty) MarkSettingsDirty();
}

std::string HorizonServices::DeviceNickname() const {
    std::lock_guard lock(settings_mutex_);
    return settings_.nickname;
}

void HorizonServices::SetDeviceNickname(std::string nickname, bool mark_dirty) {
    if (nickname.size() > 0x7F) nickname.resize(0x7F);
    {
        std::lock_guard lock(settings_mutex_);
        settings_.nickname = std::move(nickname);
    }
    if (mark_dirty) MarkSettingsDirty();
}

std::string HorizonServices::TimeZoneName() const {
    std::lock_guard lock(settings_mutex_);
    return settings_.timezone_name;
}

void HorizonServices::SetTimeZoneName(std::string tz, bool mark_dirty) {
    if (tz.size() > 0x23) tz.resize(0x23);
    if (tz.empty()) tz = "UTC";
    {
        std::lock_guard lock(settings_mutex_);
        settings_.timezone_name = std::move(tz);
        settings_.device_timezone_updated_time = CurrentSteadySeconds();
    }
    if (mark_dirty) MarkSettingsDirty();
}

i32 HorizonServices::UtcOffsetSeconds() const {
    std::lock_guard lock(settings_mutex_);
    return settings_.utc_offset_seconds;
}

void HorizonServices::SetUtcOffsetSeconds(i32 offset_sec, bool mark_dirty) {
    {
        std::lock_guard lock(settings_mutex_);
        settings_.utc_offset_seconds = offset_sec;
    }
    if (mark_dirty) MarkSettingsDirty();
}

i64 HorizonServices::RtcOffsetSeconds() const {
    std::lock_guard lock(settings_mutex_);
    return settings_.rtc_offset_seconds;
}

void HorizonServices::SetRtcOffsetSeconds(i64 offset_sec, bool mark_dirty) {
    {
        std::lock_guard lock(settings_mutex_);
        settings_.rtc_offset_seconds = offset_sec;
        settings_.user_clock_updated_time = CurrentSteadySeconds();
    }
    SyncTimeSharedMemory();
    SignalTimeOperationEvents();
    if (mark_dirty) MarkSettingsDirty();
}

bool HorizonServices::AutoTimeCorrection() const {
    std::lock_guard lock(settings_mutex_);
    return settings_.auto_time_correction;
}

void HorizonServices::SetAutoTimeCorrection(bool enabled, bool mark_dirty) {
    {
        std::lock_guard lock(settings_mutex_);
        settings_.auto_time_correction = enabled;
        if (enabled) {
            settings_.rtc_offset_seconds = 0;
        }
        settings_.user_clock_updated_time = CurrentSteadySeconds();
    }
    SyncTimeSharedMemory();
    SignalTimeOperationEvents();
    if (mark_dirty) MarkSettingsDirty();
}

i64 HorizonServices::CurrentUptimeNs() {
    const u64 ticks = GetCntpct();
    constexpr u64 kCntFrq = 19200000ULL;
    constexpr u64 kNsPerSec = 1000000000ULL;
    return static_cast<i64>((ticks / kCntFrq) * kNsPerSec + ((ticks % kCntFrq) * kNsPerSec) / kCntFrq);
}

i64 HorizonServices::CurrentSteadyRawNs() const {
    return steady_boot_ns_ + CurrentUptimeNs();
}

i64 HorizonServices::CurrentSteadySeconds() const {
    return CurrentSteadyRawNs() / 1000000000LL;
}

i64 HorizonServices::CurrentPosixSeconds() const {
    return static_cast<i64>(std::time(nullptr)) + RtcOffsetSeconds();
}

std::shared_ptr<KSharedMemory> HorizonServices::EnsureTimeSharedMemory() {
    bool created = false;
    std::shared_ptr<KSharedMemory> shmem;
    {
        std::lock_guard lock(settings_mutex_);
        if (!time_shmem_) {
            time_shmem_ = kernel_.CreateSharedMemory(
                0x1000, MemoryPermission::ReadWrite, MemoryPermission::Read);
            created = (time_shmem_ != nullptr);
        }
        shmem = time_shmem_;
    }
    if (created) {
        SyncTimeSharedMemory();
    }
    return shmem;
}

std::shared_ptr<KSharedMemory> HorizonServices::TimeSharedMemory() const {
    std::lock_guard lock(settings_mutex_);
    return time_shmem_;
}

void HorizonServices::SyncTimeSharedMemory() {
    std::shared_ptr<KSharedMemory> shmem;
    TimeSharedMemoryLayout layout{};
    {
        std::lock_guard lock(settings_mutex_);
        if (!time_shmem_) return;
        shmem = time_shmem_;

        time_shmem_counter_ += 2u;  // Always even & strictly increasing (2, 4, 6, ...)
        const u32 counter = time_shmem_counter_;

        const i64 uptime_ns = CurrentUptimeNs();
        const i64 steady_now_s = (steady_boot_ns_ + uptime_ns) / 1000000000LL;
        const i64 posix_now_s = static_cast<i64>(std::time(nullptr)) + settings_.rtc_offset_seconds;

        TimeSteadyPoint steady_shmem_tp{};
        steady_shmem_tp.time_point = steady_boot_ns_;  // Horizon TimeSharedMemory stores boot base in ns
        steady_shmem_tp.clock_source_id = settings_.clock_source_id;

        TimeClockContext sys_ctx{};
        sys_ctx.offset = posix_now_s - steady_now_s;
        sys_ctx.steady_time_point.time_point = steady_now_s;
        sys_ctx.steady_time_point.clock_source_id = settings_.clock_source_id;

        TimeContinuousAdjustment cont_adj{};
        cont_adj.rtc_offset = uptime_ns;
        cont_adj.diff_scale = 0;
        cont_adj.shift_amount = 0;
        cont_adj.lower = steady_boot_ns_;
        cont_adj.upper = steady_boot_ns_;
        cont_adj.clock_source_id = settings_.clock_source_id;

        const u8 auto_corr = settings_.auto_time_correction ? 1u : 0u;

        layout.steady_time_points.counter = counter;
        layout.steady_time_points.value[0] = steady_shmem_tp;
        layout.steady_time_points.value[1] = steady_shmem_tp;

        layout.local_system_clock_contexts.counter = counter;
        layout.local_system_clock_contexts.value[0] = sys_ctx;
        layout.local_system_clock_contexts.value[1] = sys_ctx;

        layout.network_system_clock_contexts.counter = counter;
        layout.network_system_clock_contexts.value[0] = sys_ctx;
        layout.network_system_clock_contexts.value[1] = sys_ctx;

        layout.automatic_corrections.counter = counter;
        layout.automatic_corrections.value[0] = auto_corr;
        layout.automatic_corrections.value[1] = auto_corr;

        layout.continuous_adjustment_time_points.counter = counter;
        layout.continuous_adjustment_time_points.value[0] = cont_adj;
        layout.continuous_adjustment_time_points.value[1] = cont_adj;
    }

    if (shmem) {
        shmem->WriteHost(0, &layout, sizeof(layout));
    }
}

void HorizonServices::RegisterTimeOperationEvent(std::shared_ptr<KWritableEvent> ev) {
    if (!ev) return;
    std::lock_guard lock(settings_mutex_);
    time_op_events_.push_back(std::move(ev));
}

void HorizonServices::SignalTimeOperationEvents() {
    std::vector<std::shared_ptr<KWritableEvent>> live;
    {
        std::lock_guard lock(settings_mutex_);
        auto it = time_op_events_.begin();
        while (it != time_op_events_.end()) {
            if (auto sp = it->lock()) {
                live.push_back(std::move(sp));
                ++it;
            } else {
                it = time_op_events_.erase(it);
            }
        }
    }
    for (auto& ev : live) {
        ev->Signal();
    }
}

bool HorizonServices::ApplySystemSettingsJson(std::string_view json) {
    MiniJsonParser parser(json);
    if (!parser.Consume('{')) return false;

    SystemSettingsState updated = SnapshotSystemSettings();
    bool clock_changed = false;
    bool has_accounts = false;
    std::vector<AccountProfileRecord> parsed_accounts;
    std::vector<bool> parsed_avatar_present;
    bool has_active_uid = false;
    std::array<u8, 16> parsed_active_uid{};
    std::optional<u8> parsed_op_mode;

    if (!parser.Consume('}')) {
        while (true) {
            std::string key;
            if (!parser.ParseString(key)) return false;
            if (!parser.Consume(':')) return false;

            if (key == "language") {
                std::string val;
                if (!parser.ParseString(val)) return false;
                if (!val.empty()) {
                    if (val.size() > 8) val.resize(8);
                    updated.language_code = std::move(val);
                }
            } else if (key == "colorSetId") {
                i64 val = 0;
                if (!parser.ParseInt64(val)) return false;
                updated.color_set_id = (val == 0) ? 0u : 1u;
            } else if (key == "regionCode") {
                i64 val = 0;
                if (!parser.ParseInt64(val)) return false;
                updated.region_code = static_cast<i32>(val);
            } else if (key == "nickname") {
                std::string val;
                if (!parser.ParseString(val)) return false;
                if (val.size() > 0x7F) val.resize(0x7F);
                updated.nickname = std::move(val);
            } else if (key == "appVersion") {
                if (!parser.ParseString(updated.app_version)) return false;
            } else if (key == "timezone") {
                std::string val;
                if (!parser.ParseString(val)) return false;
                if (!val.empty()) {
                    if (val.size() > 0x23) val.resize(0x23);
                    if (updated.timezone_name != val) {
                        updated.timezone_name = std::move(val);
                        updated.device_timezone_updated_time = CurrentSteadySeconds();
                    }
                }
            } else if (key == "utcOffsetSeconds") {
                i64 val = 0;
                if (!parser.ParseInt64(val)) return false;
                updated.utc_offset_seconds = static_cast<i32>(val);
            } else if (key == "rtcOffsetSeconds") {
                i64 val = 0;
                if (!parser.ParseInt64(val)) return false;
                if (updated.rtc_offset_seconds != val) {
                    updated.rtc_offset_seconds = val;
                    updated.user_clock_updated_time = CurrentSteadySeconds();
                    clock_changed = true;
                }
            } else if (key == "autoTimeCorrection") {
                bool val = true;
                if (!parser.ParseBool(val)) return false;
                if (updated.auto_time_correction != val) {
                    updated.auto_time_correction = val;
                    updated.user_clock_updated_time = CurrentSteadySeconds();
                    clock_changed = true;
                }
            } else if (key == "batteryPercent") {
                bool val = true;
                if (!parser.ParseBool(val)) return false;
                updated.battery_percentage_flag = val;
            } else if (key == "wirelessLan") {
                bool val = true;
                if (!parser.ParseBool(val)) return false;
                updated.wireless_lan_enabled = val;
            } else if (key == "bluetooth") {
                bool val = true;
                if (!parser.ParseBool(val)) return false;
                updated.bluetooth_enabled = val;
            } else if (key == "nfc") {
                bool val = true;
                if (!parser.ParseBool(val)) return false;
                updated.nfc_enabled = val;
            } else if (key == "autoUpdate") {
                bool val = false;
                if (!parser.ParseBool(val)) return false;
                updated.auto_update_enabled = val;
            } else if (key == "skipAccountSelection") {
                bool val = true;
                if (!parser.ParseBool(val)) return false;
                if (val) {
                    updated.account_settings_flags |= 1u;
                } else {
                    updated.account_settings_flags &= ~1u;
                }
            } else if (key == "initialLaunchFlags") {
                i64 val = 0x00010101;
                if (!parser.ParseInt64(val)) return false;
                updated.initial_launch_flags = static_cast<u32>(val);
            } else if (key == "activeUserUid" || (key == "activeAccountUid" && !has_active_uid)) {
                std::string val;
                if (!parser.ParseString(val)) return false;
                has_active_uid = true;
                parsed_active_uid.fill(0);
                if (!val.empty()) {
                    std::array<u8, 16> tmp{};
                    if (ParseUidHex(val, tmp)) {
                        parsed_active_uid = tmp;
                    }
                }
            } else if (key == "accounts") {
                if (!parser.Consume('[')) return false;
                has_accounts = true;
                parsed_accounts.clear();
                parsed_avatar_present.clear();
                if (!parser.Consume(']')) {
                    while (true) {
                        if (!parser.Consume('{')) return false;
                        AccountProfileRecord rec{};
                        rec.icon_id = kDefaultAccountIconId;
                        rec.bg_color_id = kDefaultAccountBgColorId;
                        rec.is_pending = false;
                        bool uid_ok = false;
                        bool has_avatar_field = false;
                        if (!parser.Consume('}')) {
                            while (true) {
                                std::string akey;
                                if (!parser.ParseString(akey)) return false;
                                if (!parser.Consume(':')) return false;
                                if (akey == "uid") {
                                    std::string uval;
                                    if (!parser.ParseString(uval)) return false;
                                    uid_ok = ParseUidHex(uval, rec.uid);
                                } else if (akey == "nickname") {
                                    std::string nval;
                                    if (!parser.ParseString(nval)) return false;
                                    if (nval.size() > 31) nval.resize(31);
                                    rec.nickname = std::move(nval);
                                } else if (akey == "iconId") {
                                    i64 ival = 1;
                                    if (!parser.ParseInt64(ival)) return false;
                                    rec.icon_id = static_cast<u32>(std::max<i64>(0, ival));
                                } else if (akey == "bgColorId") {
                                    i64 bval = static_cast<i64>(kDefaultAccountBgColorId);
                                    if (!parser.ParseInt64(bval)) return false;
                                    rec.bg_color_id = NormalizeSwitchBgColorId(
                                        static_cast<u32>(std::max<i64>(0, bval)));
                                } else if (akey == "lastEditTimestamp") {
                                    i64 tval = 0;
                                    if (!parser.ParseInt64(tval)) return false;
                                    rec.last_edit_timestamp = static_cast<u64>(std::max<i64>(0, tval));
                                } else if (akey == "avatarJpegBase64") {
                                    std::string b64;
                                    if (!parser.ParseString(b64)) return false;
                                    has_avatar_field = true;
                                    if (!b64.empty() && b64.size() <= 512 * 1024) {
                                        auto decoded = Base64DecodeBytes(b64);
                                        if (decoded.size() <= 256u * 1024u) {
                                            rec.avatar_jpeg = std::move(decoded);
                                        }
                                    } else {
                                        rec.avatar_jpeg.clear();
                                    }
                                } else if (akey == "userDataBase64") {
                                    std::string b64;
                                    if (!parser.ParseString(b64)) return false;
                                    if (!b64.empty() && b64.size() <= 512) {
                                        auto decoded = Base64DecodeBytes(b64);
                                        if (decoded.size() == 0x80u) {
                                            std::memcpy(rec.raw_user_data.data(), decoded.data(), 0x80u);
                                            if (rec.raw_user_data[0] == 0) rec.raw_user_data[0] = 1;
                                            rec.has_raw_user_data = true;
                                        }
                                    }
                                } else {
                                    if (!parser.SkipValue()) return false;
                                }
                                if (parser.Consume('}')) break;
                                if (!parser.Consume(',')) return false;
                            }
                        }
                        if (uid_ok && parsed_accounts.size() < kMaxAccounts) {
                            bool dup = false;
                            for (const auto& existing : parsed_accounts) {
                                if (existing.uid == rec.uid) {
                                    dup = true;
                                    break;
                                }
                            }
                            if (!dup) {
                                if (rec.nickname.empty()) {
                                    rec.nickname = "User " + std::to_string(parsed_accounts.size() + 1);
                                }
                                parsed_avatar_present.push_back(has_avatar_field);
                                parsed_accounts.push_back(std::move(rec));
                            }
                        }
                        if (parser.Consume(']')) break;
                        if (!parser.Consume(',')) return false;
                    }
                }
            } else if (key == "miis") {
                std::string b64;
                if (!parser.ParseString(b64)) return false;
                std::vector<mii::StoreData> miis = mii::ParseStore(Base64DecodeBytes(b64));
                if (miis != updated.miis) {
                    updated.miis = std::move(miis);
                    ++updated.mii_revision;
                }
            } else if (key == "operationMode") {
                i64 val = 1;
                if (!parser.ParseInt64(val)) return false;
                parsed_op_mode = val ? 1u : 0u;
            } else {
                if (!parser.SkipValue()) return false;
            }

            if (parser.Consume('}')) break;
            if (!parser.Consume(',')) return false;
        }
    }

    if (!parser.AtEnd()) return false;

    bool accounts_mutated = false;
    {
        std::lock_guard lock(settings_mutex_);
        settings_ = std::move(updated);
        if (has_accounts) {
            // Preserve in-memory avatar_jpeg only when omitted from JSON, and preserve mii_id for surviving UIDs
            for (std::size_t idx = 0; idx < parsed_accounts.size(); ++idx) {
                auto& rec = parsed_accounts[idx];
                const bool explicit_avatar =
                    idx < parsed_avatar_present.size() && parsed_avatar_present[idx];
                for (const auto& prev : accounts_) {
                    if (prev.uid == rec.uid) {
                        if (!explicit_avatar && rec.avatar_jpeg.empty()) {
                            rec.avatar_jpeg = prev.avatar_jpeg;
                        }
                        if (!rec.has_raw_user_data && prev.has_raw_user_data) {
                            rec.raw_user_data = prev.raw_user_data;
                            rec.has_raw_user_data = true;
                        }
                        rec.mii_id = prev.mii_id;
                        break;
                    }
                }
            }
            accounts_ = std::move(parsed_accounts);
            accounts_mutated = true;
        }
        if (has_active_uid) {
            active_uid_ = parsed_active_uid;
            last_opened_uid_ = parsed_active_uid;
        }
        // Keep active_uid_ pointing to first committed user if non-empty and current active is missing
        std::array<u8, 16> first_committed{};
        bool active_found = false;
        for (const auto& a : accounts_) {
            if (!a.is_pending) {
                if (IsZeroUid(first_committed)) first_committed = a.uid;
                if (!IsZeroUid(active_uid_) && a.uid == active_uid_) active_found = true;
            }
        }
        if (!active_found) {
            active_uid_ = first_committed;
            last_opened_uid_ = first_committed;
        }
    }

    if (parsed_op_mode.has_value() && operation_mode_ != *parsed_op_mode) {
        SetOperationMode(*parsed_op_mode);
        PushAppletMessage(30u);  // OperationModeChanged
        PushAppletMessage(31u);  // PerformanceModeChanged
    }

    SyncTimeSharedMemory();
    if (clock_changed) {
        SignalTimeOperationEvents();
    }
    if (accounts_mutated) {
        SignalAccountNotifiers(true, true, true);
    }
    return true;
}

std::string HorizonServices::ExportSystemSettingsJson() const {
    SystemSettingsState s;
    std::vector<AccountProfileRecord> committed_accounts;
    std::array<u8, 16> active{};
    {
        std::lock_guard lock(settings_mutex_);
        s = settings_;
        for (const auto& a : accounts_) {
            if (!a.is_pending) {
                committed_accounts.push_back(a);
                if (committed_accounts.size() >= kMaxAccounts) break;
            }
        }
        if (!IsZeroUid(active_uid_)) {
            for (const auto& a : committed_accounts) {
                if (a.uid == active_uid_) {
                    active = active_uid_;
                    break;
                }
            }
        }
        if (IsZeroUid(active) && !committed_accounts.empty()) {
            active = committed_accounts.front().uid;
        }
    }
    std::string out;
    out.reserve(512);
    out += "{\"miis\":\"";
    out += Base64EncodeBytes({reinterpret_cast<const u8*>(s.miis.data()), s.miis.size() * sizeof(mii::StoreData)});
    out += "\",\"language\":\"";
    out += EscapeJsonString(s.language_code);
    out += "\",\"colorSetId\":";
    out += std::to_string(s.color_set_id);
    out += ",\"regionCode\":";
    out += std::to_string(s.region_code);
    out += ",\"nickname\":\"";
    out += EscapeJsonString(s.nickname);
    out += "\",\"timezone\":\"";
    out += EscapeJsonString(s.timezone_name);
    out += "\",\"utcOffsetSeconds\":";
    out += std::to_string(s.utc_offset_seconds);
    out += ",\"rtcOffsetSeconds\":";
    out += std::to_string(s.rtc_offset_seconds);
    out += ",\"autoTimeCorrection\":";
    out += s.auto_time_correction ? "true" : "false";
    out += ",\"batteryPercent\":";
    out += s.battery_percentage_flag ? "true" : "false";
    out += ",\"wirelessLan\":";
    out += s.wireless_lan_enabled ? "true" : "false";
    out += ",\"bluetooth\":";
    out += s.bluetooth_enabled ? "true" : "false";
    out += ",\"nfc\":";
    out += s.nfc_enabled ? "true" : "false";
    out += ",\"autoUpdate\":";
    out += s.auto_update_enabled ? "true" : "false";
    out += ",\"skipAccountSelection\":";
    out += ((s.account_settings_flags & 1u) != 0) ? "true" : "false";
    out += ",\"operationMode\":";
    out += operation_mode_ ? "1" : "0";
    out += ",\"initialLaunchFlags\":";
    out += std::to_string(s.initial_launch_flags);
    out += ",\"activeUserUid\":\"";
    if (!IsZeroUid(active)) {
        out += FormatUidHex(active);
    }
    out += "\",\"accounts\":[";
    for (std::size_t i = 0; i < committed_accounts.size(); ++i) {
        const auto& a = committed_accounts[i];
        if (i > 0) out.push_back(',');
        out += "{\"uid\":\"";
        out += FormatUidHex(a.uid);
        out += "\",\"nickname\":\"";
        out += EscapeJsonString(a.nickname);
        out += "\",\"iconId\":";
        out += std::to_string(a.icon_id);
        out += ",\"bgColorId\":";
        out += std::to_string(static_cast<u32>(a.bg_color_id));
        out += ",\"lastEditTimestamp\":";
        out += std::to_string(a.last_edit_timestamp);
        if (!a.avatar_jpeg.empty() && a.avatar_jpeg.size() <= 256 * 1024) {
            out += ",\"avatarJpegBase64\":\"";
            out += Base64EncodeBytes(a.avatar_jpeg);
            out.push_back('"');
        }
        if (a.has_raw_user_data) {
            out += ",\"userDataBase64\":\"";
            out += Base64EncodeBytes(a.raw_user_data);
            out.push_back('"');
        }
        out.push_back('}');
    }
    out += "]}";
    return out;
}

std::shared_ptr<KSharedMemory> HorizonServices::EnsureSharedFontMemory() {
    if (!shared_font_shmem_) {
        shared_font_shmem_ = kernel_.CreateSharedMemory(0x1100000, MemoryPermission::ReadWrite, MemoryPermission::Read);
    }
    return shared_font_shmem_;
}

void HorizonServices::AttachSharedFont(std::span<const u8> packed_image,
                                       const std::array<SharedFontEntryInfo, 7>& entries) {
    shared_font_entries_ = entries;
    auto shmem = EnsureSharedFontMemory();
    if (shmem && !packed_image.empty()) {
        const u64 n = std::min<u64>(packed_image.size(), shmem->Size());
        shmem->WriteHost(0, packed_image.data(), n);
    }
}

void HorizonServices::MountRomFs(std::shared_ptr<fs::IStorage> romfs_storage) {
    romfs_storage_ = std::move(romfs_storage);
    romfs_.reset();
    if (romfs_storage_) {
        auto r = std::make_shared<fs::RomFs>();
        if (r->Open(romfs_storage_)) {
            romfs_ = std::move(r);
        }
    }
}

void HorizonServices::SetSystemDataRomFsProvider(SystemDataRomFsProvider provider) {
    std::lock_guard lock(applet_mutex_);
    system_data_provider_ = std::move(provider);
    system_data_cache_.clear();
}

std::shared_ptr<fs::IStorage> HorizonServices::OpenSystemDataRomFs(u64 data_id) const {
    std::lock_guard lock(applet_mutex_);
    if (auto it = system_data_cache_.find(data_id); it != system_data_cache_.end()) {
        return it->second;
    }
    if (!system_data_provider_) {
        return nullptr;
    }
    auto st = system_data_provider_(data_id);
    if (st) {
        system_data_cache_[data_id] = st;
    }
    return st;
}

void HorizonServices::AddVsyncHook(std::function<void()> hook) {
    if (hook) {
        vsync_hooks_.push_back(std::move(hook));
    }
}

void HorizonServices::SignalVsync() {
    TickHomeButtonRelease();
    if (vsync_event_.writable) {
        vsync_event_.writable->Signal();
    }
    for (auto& hook : vsync_hooks_) {
        hook();
    }
}

void HorizonServices::SetAllowedServicesFromNpdm(std::span<const u8> npdm_bytes) {
    sac_allowed_services_.clear();
    has_npdm_sac_ = false;
    if (npdm_bytes.size() < 0x80 || std::memcmp(npdm_bytes.data(), "META", 4) != 0) {
        return;
    }
    u32 aci0_off = 0, aci0_size = 0;
    std::memcpy(&aci0_off, npdm_bytes.data() + 0x70, 4);
    std::memcpy(&aci0_size, npdm_bytes.data() + 0x74, 4);
    if (aci0_size < 0x30 || static_cast<u64>(aci0_off) + aci0_size > npdm_bytes.size()) {
        return;
    }
    const u8* aci0 = npdm_bytes.data() + aci0_off;
    if (std::memcmp(aci0, "ACI0", 4) != 0) {
        return;
    }
    u32 sac_off = 0, sac_size = 0;
    std::memcpy(&sac_off, aci0 + 0x28, 4);
    std::memcpy(&sac_size, aci0 + 0x2C, 4);
    if (sac_size == 0 || static_cast<u64>(sac_off) + sac_size > aci0_size) {
        return;
    }
    const u8* sac = aci0 + sac_off;
    u32 pos = 0;
    while (pos < sac_size) {
        const u8 ctrl = sac[pos++];
        const u32 len = static_cast<u32>(ctrl & 0x07u) + 1u;
        const bool is_server = (ctrl & 0x80u) != 0;
        if (pos + len > sac_size) break;
        if (!is_server) {
            std::string entry(reinterpret_cast<const char*>(sac + pos), len);
            while (!entry.empty() && entry.back() == '\0') entry.pop_back();
            if (!entry.empty()) {
                sac_allowed_services_.push_back(std::move(entry));
            }
        }
        pos += len;
    }
    has_npdm_sac_ = !sac_allowed_services_.empty();
}

bool HorizonServices::IsServiceAllowedBySac(std::string_view name) const {
    if (!has_npdm_sac_) return true;
    for (const auto& entry : sac_allowed_services_) {
        if (entry == "*") return true;
        if (!entry.empty() && entry.back() == '*') {
            std::string_view prefix(entry.data(), entry.size() - 1);
            if (name.starts_with(prefix)) return true;
        } else if (entry == name) {
            return true;
        }
    }
    return false;
}

void HorizonServices::RegisterAll() {
    RegisterSmService(kernel_, *this);
    RegisterFspSrvService(kernel_, *this);
    RegisterHidService(kernel_, *this);
    RegisterViAndBinderServices(kernel_, *this);
    RegisterAmServices(kernel_, *this);
    RegisterApmSetTimeAccServices(kernel_, *this);
    RegisterAudrenServices(kernel_, *this);
    RegisterLmNvdrvMiscServices(kernel_, *this);
    RegisterRoServices(kernel_, *this);
    RegisterSystemAppletServices(kernel_, *this);
}

// ============================================================================
// sm: (IUserInterface)
// ============================================================================
namespace {

class SmUserService final : public IService {
public:
    explicit SmUserService(HorizonServices& services) : services_(services) {}
    const char* Name() const override { return "sm:"; }

    Result HandleCommand(IpcContext& ctx) override {
        switch (ctx.req.command_id) {
            case 0: {  // RegisterClient / Initialize
                registered_ = true;
                return svc_result::kSuccess;
            }
            case 1: {  // GetService / GetServiceHandle
                // Horizon TIPC GetService ALWAYS returns a 1-move-handle special header
                // (kInvalidHandle = 0 on error) so Result sits at word 4 of the IPC reply.
                auto fail_get_service = [&](Result err) -> Result {
                    if (ctx.req.is_tipc) {
                        ctx.resp.move_handles.push_back(kInvalidHandle);
                    }
                    return err;
                };

                // ServiceName is 8-byte NUL-padded ASCII packed as u64
                if (ctx.req.raw_data.size() < 8) {
                    return fail_get_service(sm_result::kInvalidServiceName);
                }
                char name_buf[9]{};
                std::memcpy(name_buf, ctx.req.raw_data.data(), 8);
                std::string_view svc_name(name_buf);
                if (svc_name.empty()) {
                    return fail_get_service(sm_result::kInvalidServiceName);
                }

                // Enforce real Horizon ACI0 SAC from main.npdm when loaded.
                if (services_.HasNpdmSac()) {
                    if (!services_.IsServiceAllowedBySac(svc_name)) {
                        if (ctx.kernel.TraceIpcEnabled() &&
                            denied_logged_.insert(std::string(svc_name)).second) {
                            ctx.kernel.AppendLog(std::string("[sm:] Denied by NPDM SAC: ") +
                                                 std::string(svc_name));
                        }
                        return fail_get_service(sm_result::kNotAllowed);
                    }
                    auto svc = ctx.kernel.CreateServiceByName(svc_name);
                    if (!svc) {
                        svc = ctx.kernel.CreatePrivilegedServiceByName(svc_name);
                    }
                    if (!svc) {
                        ctx.kernel.AppendLog(std::string("[sm:] Unregistered service requested: ") +
                                             std::string(svc_name));
                        return fail_get_service(sm_result::kNotRegistered);
                    }
                    auto sub_session = std::make_shared<KClientSession>(std::move(svc));
                    return ctx.PushMoveHandle(std::move(sub_session));
                }

                auto svc = ctx.kernel.CreateServiceByName(svc_name);
                if (!svc) {
                    // Horizon SDK probes privileged tiers first (vi:m -> vi:s -> vi:u, pctl:s -> pctl:a -> pctl:r -> pctl, etc.)
                    // and only falls back to the unprivileged user tier when sm: returns ResultNotAllowed (0x1015)!
                    if (services_.Profile() == ServiceProfile::Application) {
                        static constexpr std::string_view kPrivilegedServices[] = {
                            "vi:m", "vi:s", "pctl:s", "pctl:a", "pctl:r",
                            "appletAE", "set:sys", "time:s", "time:a", "time:r",
                            "acc:su", "acc:aa", "nvdrv:a", "nvdrv:s", "nvdrv:t",
                            "friend:a", "friend:m", "friend:s", "prepo:a", "prepo:a2", "prepo:m", "prepo:s",
                            "nifm:a", "nifm:s", "bsd:a", "bsd:s", "bsdcfg", "hid:dbg", "hid:sys",
                            "caps:a", "caps:c", "caps:sc", "caps:ss", "pl:s", "ssl:s", "nsd:a",
                            "ns:am2", "ns:su", "ns:vm", "mii:e", "miiimg", "lbl",
                            "pdm:qry", "pdm:ntfy", "news:m", "news:p", "news:c", "news:a", "news:v",
                            "notif:s", "bcat:m", "nim:shp",
                            "olsc:s", "ovln:snd", "ovln:rcv", "npns:s", "btm:sys", "erpt:r",
                            "ngct:s", "ldn:m", "ldn:s", "lp2p:m",
                            "nfc:sys", "nfp:sys", "audctl", "ntc",
                            "htc", "htc:tenv", "htcs:sys", "htcs", "capmtp", "mig:usr",
                            "eupld:r", "banana", "stpl:sys", "pcv", "ectx:w", "ectx:r",
                            "wlan:lcl", "wlan:lg", "wlan:lga", "wlan:sg",
                            "wlan:soc", "wlan:dtc", "wlan:p", "wlan:nd", "btdrv",
                        };
                        for (std::string_view priv : kPrivilegedServices) {
                            if (svc_name == priv) {
                                if (ctx.kernel.TraceIpcEnabled() &&
                                    denied_logged_.insert(std::string(svc_name)).second) {
                                    ctx.kernel.AppendLog(std::string("[sm:] Denied privileged service: ") +
                                                         std::string(svc_name));
                                }
                                return fail_get_service(sm_result::kNotAllowed);
                            }
                        }
                    }
                    ctx.kernel.AppendLog(std::string("[sm:] Unregistered service requested: ") + std::string(svc_name));
                    return fail_get_service(sm_result::kNotRegistered);
                }

                auto sub_session = std::make_shared<KClientSession>(std::move(svc));
                return ctx.PushMoveHandle(std::move(sub_session));
            }
            case 2: {  // RegisterService (stub)
                auto dummy_session = std::make_shared<KClientSession>(nullptr);
                return ctx.PushMoveHandle(std::move(dummy_session));
            }
            case 3: {  // UnregisterService
                return svc_result::kSuccess;
            }
            default:
                return sf_result::kUnknownCommandId;
        }
    }

private:
    HorizonServices& services_;
    bool registered_ = false;
    std::unordered_set<std::string> denied_logged_;
};

}  // namespace

void RegisterSmService(HorizonKernel& kernel, HorizonServices& services) {
    kernel.RegisterNamedPort("sm:", [&services]() {
        return std::make_shared<SmUserService>(services);
    });
}

}  // namespace wasmnx::runtime
