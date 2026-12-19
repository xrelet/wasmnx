#pragma once

#include <array>
#include <atomic>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "common/types.hpp"
#include "runtime/fs/romfs.hpp"
#include "runtime/fs/storage.hpp"
#include "runtime/kernel/k_object.hpp"
#include "runtime/kernel/kernel.hpp"
#include "video/video_subsystem.hpp"

namespace wasmnx::runtime {

// Lock-free-friendly interleaved stereo Float32 ring buffer (with s16 conversion helper)
class AudioRingBuffer {
public:
    static constexpr u32 kDefaultCapacityFrames = 8192;  // Power of two (~170ms @ 48kHz)

    explicit AudioRingBuffer(u32 capacity_frames = kDefaultCapacityFrames, u32 sample_rate = 48000);

    u32 CapacityFrames() const { return capacity_frames_; }
    u32 SampleRate() const { return sample_rate_; }
    void SetSampleRate(u32 sr) { sample_rate_ = sr; }

    u32 AvailableReadFrames() const;
    u32 AvailableWriteFrames() const;

    // Push interleaved stereo float32 frames (2 floats per frame)
    u32 PushFramesF32(const f32* interleaved_lr, u32 frame_count);
    // Push interleaved stereo int16 frames (converted to f32)
    u32 PushFramesS16(const i16* interleaved_lr, u32 frame_count);

    // Pop interleaved stereo float32 or int16 frames
    u32 PopFramesF32(f32* out_lr, u32 max_frames);
    u32 PopFramesS16(i16* out_lr, u32 max_frames);

    u64 TotalFramesPushed() const { return total_pushed_.load(std::memory_order_relaxed); }

private:
    u32 capacity_frames_ = kDefaultCapacityFrames;
    u32 mask_ = kDefaultCapacityFrames - 1;
    u32 sample_rate_ = 48000;
    std::vector<f32> samples_;  // capacity_frames_ * 2
    std::atomic<u32> read_idx_{0};
    std::atomic<u32> write_idx_{0};
    std::atomic<u64> total_pushed_{0};
};

// Host-injectable controller state for Switch HID SharedMemory
struct HidPadInput {
    u64 buttons = 0;  // Switch HidNpadButton bitmask (A=1, B=2, X=4, Y=8, ..., Plus=0x400, DPad=0xF000)
    i32 lstick_x = 0; // [-32767..32767]
    i32 lstick_y = 0;
    i32 rstick_x = 0;
    i32 rstick_y = 0;
};

// In-memory virtual filesystem (used for SaveData and SD card)
struct VirtualFileSystem {
    std::mutex mutex;
    std::map<std::string, std::vector<u8>> files;
    std::map<std::string, bool> dirs;

    VirtualFileSystem() { dirs["/"] = true; }
    static std::string NormalizePath(std::string_view path);
};

// Service access profile:
//   Application  - lean retail game SAC surface (no privileged vi:m/appletAE/set:sys/time:s)
//   SystemApplet - unlocks system applet services (e.g. for qlaunch Home Menu bring-up)
enum class ServiceProfile : u32 {
    Application = 0,
    SystemApplet = 1,
};

struct SharedFontEntryInfo {
    u32 offset = 0;
    u32 size = 0;
    bool loaded = false;
};

// Central Horizon HLE Service Registry & Shared State
class HorizonServices {
public:
    explicit HorizonServices(HorizonKernel& kernel, ServiceProfile profile = ServiceProfile::Application);
    ~HorizonServices();

    ServiceProfile Profile() const { return profile_; }
    bool AllowSystemAppletServices() const { return profile_ == ServiceProfile::SystemApplet; }

    // Attach packed 0x1100000 SharedFont image from FirmwarePackage (Track C)
    void AttachSharedFont(std::span<const u8> packed_image, const std::array<SharedFontEntryInfo, 6>& entries);
    std::shared_ptr<KSharedMemory> EnsureSharedFontMemory();
    std::shared_ptr<KSharedMemory> SharedFontMemory() const { return shared_font_shmem_; }
    const std::array<SharedFontEntryInfo, 6>& SharedFontEntries() const { return shared_font_entries_; }

    // Attach game RomFS (from loaded NSP/NCA) so fsp-srv OpenDataStorageByCurrentProcess serves real game data!
    void MountRomFs(std::shared_ptr<fs::IStorage> romfs_storage);
    std::shared_ptr<fs::IStorage> RomFsStorage() const { return romfs_storage_; }
    std::shared_ptr<fs::RomFs> MountedRomFs() const { return romfs_; }

    // Virtual SD & SaveData access
    std::shared_ptr<VirtualFileSystem> SaveDataFs() const { return save_fs_; }
    std::shared_ptr<VirtualFileSystem> SdCardFs() const { return sd_fs_; }

    // HID SharedMemory & live input updates
    std::shared_ptr<KSharedMemory> HidSharedMemory() const { return hid_shmem_; }
    void SetPadInput(u32 controller_index, const HidPadInput& input);

    // Display / VI / Binder state
    KEventPair& VsyncEvent() { return vsync_event_; }
    KEventPair& BufferFreeEvent() { return buffer_free_event_; }
    void SignalVsync();
    void AddVsyncHook(std::function<void()> hook);
    u64 QueuedFramesCount() const { return queued_frames_.load(std::memory_order_relaxed); }
    void IncrementQueuedFrames() { queued_frames_.fetch_add(1, std::memory_order_relaxed); }

    // Audio Renderer shared ring buffer
    AudioRingBuffer& AudioRing() { return audio_ring_; }
    const AudioRingBuffer& AudioRing() const { return audio_ring_; }

    // Video subsystem (NVDEC + VIC + Host1x + nvmap)
    video::VideoSubsystem& Video() { return *video_; }
    const video::VideoSubsystem& Video() const { return *video_; }

    // Applet state
    u8 OperationMode() const { return operation_mode_; }
    void SetOperationMode(u8 mode) { operation_mode_ = mode; }  // 0=Handheld, 1=Docked

    // Default user UID (128-bit Switch account ID)
    std::array<u8, 16> DefaultUserId() const { return default_uid_; }

    // Language & settings
    u64 LanguageCode() const { return language_code_; }  // e.g. "en-US\0\0\0"

private:
    void RegisterAll();

    HorizonKernel& kernel_;
    ServiceProfile profile_ = ServiceProfile::Application;

    std::shared_ptr<KSharedMemory> shared_font_shmem_;
    std::array<SharedFontEntryInfo, 6> shared_font_entries_{};

    std::shared_ptr<fs::IStorage> romfs_storage_;
    std::shared_ptr<fs::RomFs> romfs_;
    std::shared_ptr<VirtualFileSystem> save_fs_;
    std::shared_ptr<VirtualFileSystem> sd_fs_;

    std::shared_ptr<KSharedMemory> hid_shmem_;
    std::array<u64, 10> hid_sample_counters_{};
    std::mutex hid_mutex_;

    KEventPair vsync_event_;
    KEventPair buffer_free_event_;
    std::vector<std::function<void()>> vsync_hooks_;
    std::atomic<u64> queued_frames_{0};

    AudioRingBuffer audio_ring_;
    std::unique_ptr<video::VideoSubsystem> video_;

    u8 operation_mode_ = 0;  // 0 = Handheld, 1 = Docked
    u64 language_code_ = 0x00000053552D6E65ULL;  // "en-US" little-endian
    std::array<u8, 16> default_uid_{
        0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x57, 0x41, 0x53, 0x4D, 0x4E, 0x58, 0x00, 0x01
    };
};

// Individual service registration functions (implemented across src/runtime/services/*.cpp)
void RegisterSmService(HorizonKernel& kernel, HorizonServices& services);
void RegisterFspSrvService(HorizonKernel& kernel, HorizonServices& services);
void RegisterHidService(HorizonKernel& kernel, HorizonServices& services);
void RegisterViAndBinderServices(HorizonKernel& kernel, HorizonServices& services);
void RegisterAmServices(HorizonKernel& kernel, HorizonServices& services);
void RegisterApmSetTimeAccServices(HorizonKernel& kernel, HorizonServices& services);
void RegisterAudrenServices(HorizonKernel& kernel, HorizonServices& services);
void RegisterLmNvdrvMiscServices(HorizonKernel& kernel, HorizonServices& services);

}  // namespace wasmnx::runtime
