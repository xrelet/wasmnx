#include "runtime/services/services.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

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

u32 HorizonServices::EffectiveSystemAppletKind() const {
    if (system_applet_kind_ != 0) return system_applet_kind_;
    switch (kernel_.Process().ProgramId()) {
        case 0x0100000000001000ULL: return 0x03u;  // SystemAppletMenu (qlaunch)
        case 0x0100000000001003ULL: return 0x0Cu;  // LibraryAppletController
        case 0x0100000000001005ULL: return 0x0Eu;  // LibraryAppletError
        case 0x0100000000001006ULL: return 0x10u;  // LibraryAppletPlayerSelect
        case 0x0100000000001008ULL: return 0x11u;  // LibraryAppletSwkbd
        case 0x0100000000001009ULL: return 0x12u;  // LibraryAppletMiiEdit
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

std::string HorizonServices::DeviceNickname() const {
    std::lock_guard lock(applet_mutex_);
    return device_nickname_;
}

void HorizonServices::SetDeviceNickname(std::string nickname) {
    std::lock_guard lock(applet_mutex_);
    device_nickname_ = std::move(nickname);
}

std::shared_ptr<KSharedMemory> HorizonServices::EnsureSharedFontMemory() {
    if (!shared_font_shmem_) {
        shared_font_shmem_ = kernel_.CreateSharedMemory(0x1100000, MemoryPermission::ReadWrite, MemoryPermission::Read);
    }
    return shared_font_shmem_;
}

void HorizonServices::AttachSharedFont(std::span<const u8> packed_image,
                                       const std::array<SharedFontEntryInfo, 6>& entries) {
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
    if (AllowSystemAppletServices()) {
        RegisterSystemAppletServices(kernel_, *this);
    }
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
                // ServiceName is 8-byte NUL-padded ASCII packed as u64
                if (ctx.req.raw_data.size() < 8) {
                    return sm_result::kInvalidServiceName;
                }
                char name_buf[9]{};
                std::memcpy(name_buf, ctx.req.raw_data.data(), 8);
                std::string_view svc_name(name_buf);
                if (svc_name.empty()) {
                    return sm_result::kInvalidServiceName;
                }

                auto svc = ctx.kernel.CreateServiceByName(svc_name);
                if (!svc) {
                    // Horizon SDK probes privileged tiers first (vi:m -> vi:s -> vi:u, pctl:s -> pctl:a -> pctl:r -> pctl, etc.)
                    // and only falls back to the unprivileged user tier when sm: returns ResultNotAllowed (0x1015)!
                    if (services_.Profile() == ServiceProfile::Application) {
                        static constexpr std::string_view kPrivilegedServices[] = {
                            "vi:m", "vi:s", "pctl:s", "pctl:a", "pctl:r",
                            "appletAE", "set:sys", "time:s", "time:a", "time:r",
                            "acc:u1", "acc:su", "nvdrv:a", "nvdrv:s", "nvdrv:t",
                            "friend:a", "friend:m", "friend:s", "prepo:a", "prepo:m", "prepo:s",
                            "nifm:a", "nifm:s", "bsd:a", "bsd:s", "bsdcfg", "hid:dbg", "hid:sys",
                            "caps:a", "caps:c", "caps:sc", "caps:ss", "pl:s",
                            "ns:am2", "ns:su", "ns:vm", "mii:e", "miiimg", "psm", "lbl",
                            "pdm:qry", "news:m", "news:p", "news:c", "news:a", "news:v",
                            "notif:s", "bcat:m", "nim:shp",
                            "olsc:s", "ovln:snd", "npns:s", "btm:sys", "erpt:c", "erpt:r",
                            "fatal:u", "ngc:u", "ngct:s", "ldn:m", "ldn:s", "lp2p:m",
                            "nfc:sys", "nfp:sys", "irs", "audctl", "audin:u", "ntc",
                            "nsd:u", "htc", "htc:tenv", "htcs:sys", "capmtp", "mig:usr",
                            "eupld:r", "banana", "sfdnsres", "stpl:u", "stpl:sys",
                        };
                        for (std::string_view priv : kPrivilegedServices) {
                            if (svc_name == priv) {
                                return sm_result::kNotAllowed;
                            }
                        }
                    }
                    ctx.kernel.AppendLog(std::string("[sm:] Unregistered service requested: ") + std::string(svc_name));
                    return sm_result::kNotRegistered;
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
};

}  // namespace

void RegisterSmService(HorizonKernel& kernel, HorizonServices& services) {
    kernel.RegisterNamedPort("sm:", [&services]() {
        return std::make_shared<SmUserService>(services);
    });
}

}  // namespace wasmnx::runtime
