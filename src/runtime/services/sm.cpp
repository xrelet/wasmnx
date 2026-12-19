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
          })) {
    hid_shmem_ = kernel_.CreateSharedMemory(0x40000, MemoryPermission::ReadWrite, MemoryPermission::Read);
    RegisterAll();
}

HorizonServices::~HorizonServices() = default;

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
}

// ============================================================================
// sm: (IUserInterface)
// ============================================================================
namespace {

class SmUserService final : public IService {
public:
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
                    static constexpr std::string_view kPrivilegedServices[] = {
                        "vi:m", "vi:s", "pctl:s", "pctl:a", "pctl:r",
                        "appletAE", "set:sys", "time:s", "time:a", "time:r",
                        "acc:u1", "acc:su", "nvdrv:a", "nvdrv:s", "nvdrv:t",
                        "friend:a", "friend:m", "friend:s", "prepo:a", "prepo:s",
                        "nifm:a", "nifm:s", "bsd:s", "hid:dbg", "hid:sys",
                        "caps:a", "caps:c", "caps:sc", "caps:ss", "pl:s",
                    };
                    for (std::string_view priv : kPrivilegedServices) {
                        if (svc_name == priv) {
                            return sm_result::kNotAllowed;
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
    bool registered_ = false;
};

}  // namespace

void RegisterSmService(HorizonKernel& kernel, HorizonServices&) {
    kernel.RegisterNamedPort("sm:", []() {
        return std::make_shared<SmUserService>();
    });
}

}  // namespace wasmnx::runtime
