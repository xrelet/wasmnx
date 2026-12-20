#pragma once

#include <array>
#include <atomic>
#include <deque>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <string_view>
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
    static constexpr u32 kDefaultCapacityFrames = 16384;  // Power of two (~341ms @ 48kHz)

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

// Installed title metadata served via ns:am2 (qlaunch Home Menu grid, VGC status & control data)
struct InstalledTitleEntry {
    u64 title_id = 0;
    u32 version = 0x70000;
    bool vgc_inserted = true;      // true = NSP mounted (inserted VGC); false = cached metadata only (ejected VGC)
    i64 last_updated = 0;          // timestamp for sorting ListApplicationRecord descending
    std::string name;
    std::string author;
    std::string display_version;
    std::vector<u8> nacp_raw;      // 0x4000 bytes (synthesized if empty)
    std::vector<u8> icon_jpeg;     // JPEG bytes for Home Menu icon
    std::vector<u8> cnmt_raw;      // optional raw .cnmt bytes
};

// Captures a game/applet's request to launch an LLE Library Applet (swkbd, miiEdit, playerSelect, etc.)
struct PendingLibraryAppletRequest {
    u32 applet_id = 0;
    u32 mode = 0;
    std::vector<std::vector<u8>> in_data_buffers;
};

// Central Horizon HLE Service Registry & Shared State
class HorizonServices {
public:
    explicit HorizonServices(HorizonKernel& kernel, ServiceProfile profile = ServiceProfile::Application);
    ~HorizonServices();

    ServiceProfile Profile() const { return profile_; }
    bool AllowSystemAppletServices() const { return profile_ == ServiceProfile::SystemApplet; }

    // Title registry (served via ns:am2 for Home Menu & application control data)
    void RegisterTitle(InstalledTitleEntry entry);
    const std::vector<InstalledTitleEntry>& Titles() const { return titles_; }
    const InstalledTitleEntry* FindTitle(u64 title_id) const;
    void ClearTitles();
    static std::vector<u8> BuildDefaultNacp(std::string_view name,
                                            std::string_view author,
                                            std::string_view version,
                                            u64 title_id = 0);

    // SystemVersion 0x100-byte binary blob (served via set:sys GetFirmwareVersion / GetFirmwareVersion2)
    void AttachSystemVersion(std::span<const u8> raw_0x100);
    const std::array<u8, 0x100>& SystemVersionRaw() const { return system_version_raw_; }

    // Library Applet IStorage channels (used by swkbd, miiEdit, playerSelect, controller, error)
    void PushLibraryAppletInData(std::vector<u8> data);
    void UnpopLibraryAppletInData(std::vector<u8> data);
    std::optional<std::vector<u8>> PopLibraryAppletInData();

    void PushLibraryAppletOutData(std::vector<u8> data);
    std::optional<std::vector<u8>> PopLibraryAppletOutData();

    void PushLibraryAppletInteractiveInData(std::vector<u8> data);
    std::optional<std::vector<u8>> PopLibraryAppletInteractiveInData();

    void PushLibraryAppletInteractiveOutData(std::vector<u8> data);
    std::optional<std::vector<u8>> PopLibraryAppletInteractiveOutData();

    void PushLibraryAppletExtraStorage(std::vector<u8> data);
    void UnpopLibraryAppletExtraStorage(std::vector<u8> data);
    std::optional<std::vector<u8>> PopLibraryAppletExtraStorage();

    KEventPair& LibraryAppletInDataEvent() { return lib_applet_in_data_event_; }
    KEventPair& LibraryAppletInteractiveInDataEvent() { return lib_applet_interactive_in_event_; }
    KEventPair& LibraryAppletExtraStorageEvent() { return lib_applet_extra_storage_event_; }

    // Title launch capture (when qlaunch asks IApplicationCreator / IHomeMenuFunctions to launch a game)
    void SetRequestedLaunchTitleId(u64 title_id) { requested_launch_title_id_.store(title_id, std::memory_order_release); }
    u64 RequestedLaunchTitleId() const { return requested_launch_title_id_.load(std::memory_order_acquire); }
    void ClearRequestedLaunchTitleId() { requested_launch_title_id_.store(0, std::memory_order_release); }

    // Pending library applet launch requests initiated by callers via ILibraryAppletCreator
    void EnqueuePendingLibraryAppletRequest(PendingLibraryAppletRequest req);
    const std::vector<PendingLibraryAppletRequest>& PendingLibraryAppletRequests() const { return pending_lib_applet_reqs_; }
    std::optional<PendingLibraryAppletRequest> PopPendingLibraryAppletRequest();

    // Active system/library applet kind (e.g. 0x0F/0x03=qlaunch, 0x11=swkbd, 0x12=miiEdit, 0x10=playerSelect, 0x0C=controller, 0x0E=error)
    void SetSystemAppletKind(u32 applet_id) { system_applet_kind_ = applet_id; }
    u32 SystemAppletKind() const { return system_applet_kind_; }
    u32 EffectiveSystemAppletKind() const;

    void SetLibraryAppletExitRequested(bool v) { lib_applet_exit_requested_.store(v, std::memory_order_release); }
    bool LibraryAppletExitRequested() const { return lib_applet_exit_requested_.load(std::memory_order_acquire); }

    // Attach packed 0x1100000 SharedFont image from FirmwarePackage (Track C)
    void AttachSharedFont(std::span<const u8> packed_image, const std::array<SharedFontEntryInfo, 6>& entries);
    std::shared_ptr<KSharedMemory> EnsureSharedFontMemory();
    std::shared_ptr<KSharedMemory> SharedFontMemory() const { return shared_font_shmem_; }
    const std::array<SharedFontEntryInfo, 6>& SharedFontEntries() const { return shared_font_entries_; }

    // Attach game RomFS (from loaded NSP/NCA) so fsp-srv OpenDataStorageByCurrentProcess serves real game data!
    void MountRomFs(std::shared_ptr<fs::IStorage> romfs_storage);
    std::shared_ptr<fs::IStorage> RomFsStorage() const { return romfs_storage_; }
    std::shared_ptr<fs::RomFs> MountedRomFs() const { return romfs_; }

    // On-demand Firmware SystemData RomFS provider (for fsp-srv OpenDataStorageByDataId)
    using SystemDataRomFsProvider = std::function<std::shared_ptr<fs::IStorage>(u64 data_id)>;
    void SetSystemDataRomFsProvider(SystemDataRomFsProvider provider);
    std::shared_ptr<fs::IStorage> OpenSystemDataRomFs(u64 data_id) const;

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

    // Default user UID (128-bit Switch account ID) & profile nickname
    std::array<u8, 16> DefaultUserId() const { return default_uid_; }
    std::string AccountNickname() const;
    void SetAccountNickname(std::string nickname);

    // Language & system settings
    u64 LanguageCode() const { return language_code_; }  // e.g. "en-US\0\0\0"
    void SetLanguageCode(u64 lang) { language_code_ = lang; }
    i32 ColorSetId() const { return color_set_id_; }
    void SetColorSetId(i32 id) { color_set_id_ = id; }
    std::string DeviceNickname() const;
    void SetDeviceNickname(std::string nickname);

private:
    void RegisterAll();
    void InitDefaultSystemVersion();

    HorizonKernel& kernel_;
    ServiceProfile profile_ = ServiceProfile::Application;

    std::shared_ptr<KSharedMemory> shared_font_shmem_;
    std::array<SharedFontEntryInfo, 6> shared_font_entries_{};

    std::shared_ptr<fs::IStorage> romfs_storage_;
    std::shared_ptr<fs::RomFs> romfs_;
    SystemDataRomFsProvider system_data_provider_;
    mutable std::map<u64, std::shared_ptr<fs::IStorage>> system_data_cache_;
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

    // System Applet & Library Applet shared state
    mutable std::mutex applet_mutex_;
    std::vector<InstalledTitleEntry> titles_;
    std::array<u8, 0x100> system_version_raw_{};
    std::deque<std::vector<u8>> lib_applet_in_data_;
    std::deque<std::vector<u8>> lib_applet_out_data_;
    std::deque<std::vector<u8>> lib_applet_interactive_in_;
    std::deque<std::vector<u8>> lib_applet_interactive_out_;
    std::deque<std::vector<u8>> lib_applet_extra_storage_;
    KEventPair lib_applet_in_data_event_;
    KEventPair lib_applet_interactive_in_event_;
    KEventPair lib_applet_extra_storage_event_;
    std::atomic<u64> requested_launch_title_id_{0};
    std::vector<PendingLibraryAppletRequest> pending_lib_applet_reqs_;
    u32 system_applet_kind_ = 0;
    std::atomic<bool> lib_applet_exit_requested_{false};

    u8 operation_mode_ = 0;  // 0 = Handheld, 1 = Docked
    u64 language_code_ = 0x00000053552D6E65ULL;  // "en-US" little-endian
    i32 color_set_id_ = 1;  // 0 = BasicWhite, 1 = BasicBlack
    std::string device_nickname_ = "WasmNX";
    std::string account_nickname_ = "WasmNX";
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
void RegisterSystemAppletServices(HorizonKernel& kernel, HorizonServices& services);

}  // namespace wasmnx::runtime
