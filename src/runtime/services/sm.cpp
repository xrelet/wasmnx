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
    if (lib_applet_in_data_event_.writable) {
        lib_applet_in_data_event_.writable->Signal();
    }
}

void HorizonServices::UnpopLibraryAppletInData(std::vector<u8> data) {
    std::lock_guard lock(applet_mutex_);
    lib_applet_in_data_.push_front(std::move(data));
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
    }
    if (cb) {
        cb(result, std::move(out_data));
    } else {
        for (auto& buf : out_data) {
            PushLibraryAppletOutData(std::move(buf));
        }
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
    attached_application_id_.store(0ULL, std::memory_order_release);
    floating_application_id_.store(0ULL, std::memory_order_release);
    if (was_running && !running) {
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
        default: return 0x03u;
    }
}

std::string HorizonServices::AccountNickname() const {
    std::lock_guard lock(applet_mutex_);
    return account_nickname_;
}

void HorizonServices::SetAccountNickname(std::string nickname) {
    std::lock_guard lock(applet_mutex_);
    account_nickname_ = std::move(nickname);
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
            } else if (key == "operationMode") {
                i64 val = 1;
                if (!parser.ParseInt64(val)) return false;
                const u8 mode = val ? 1u : 0u;
                if (operation_mode_ != mode) {
                    operation_mode_ = mode;
                    PushAppletMessage(30u);  // OperationModeChanged
                    PushAppletMessage(31u);  // PerformanceModeChanged
                }
            } else {
                if (!parser.SkipValue()) return false;
            }

            if (parser.Consume('}')) break;
            if (!parser.Consume(',')) return false;
        }
    }

    if (!parser.AtEnd()) return false;

    {
        std::lock_guard lock(settings_mutex_);
        settings_ = std::move(updated);
    }

    SyncTimeSharedMemory();
    if (clock_changed) {
        SignalTimeOperationEvents();
    }
    return true;
}

std::string HorizonServices::ExportSystemSettingsJson() const {
    const SystemSettingsState s = SnapshotSystemSettings();
    std::string out;
    out.reserve(256);
    out += "{\"language\":\"";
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
    out += "}";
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
    if (vsync_event_.writable) {
        vsync_event_.writable->Signal();
    }
    for (auto& hook : vsync_hooks_) {
        hook();
    }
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

                auto svc = ctx.kernel.CreateServiceByName(svc_name);
                if (!svc) {
                    // Horizon SDK probes privileged tiers first (vi:m -> vi:s -> vi:u, pctl:s -> pctl:a -> pctl:r -> pctl, etc.)
                    // and only falls back to the unprivileged user tier when sm: returns ResultNotAllowed (0x1015)!
                    if (services_.Profile() == ServiceProfile::Application) {
                        static constexpr std::string_view kPrivilegedServices[] = {
                            "vi:m", "vi:s", "pctl:s", "pctl:a", "pctl:r",
                            "appletAE", "set:sys", "time:s", "time:a", "time:r",
                            "acc:su", "nvdrv:a", "nvdrv:s", "nvdrv:t",
                            "friend:a", "friend:m", "friend:s", "prepo:a", "prepo:m", "prepo:s",
                            "nifm:a", "nifm:s", "bsd:a", "bsd:s", "bsdcfg", "hid:dbg", "hid:sys",
                            "caps:a", "caps:c", "caps:sc", "caps:ss", "pl:s",
                            "ns:am2", "ns:su", "ns:vm", "mii:e", "miiimg", "lbl",
                            "pdm:qry", "news:m", "news:p", "news:c", "news:a", "news:v",
                            "notif:s", "bcat:m", "nim:shp",
                            "olsc:s", "ovln:snd", "npns:s", "btm:sys", "erpt:r",
                            "ngct:s", "ldn:m", "ldn:s", "lp2p:m",
                            "nfc:sys", "nfp:sys", "audctl", "ntc",
                            "htc", "htc:tenv", "htcs:sys", "capmtp", "mig:usr",
                            "eupld:r", "banana", "stpl:sys",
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
