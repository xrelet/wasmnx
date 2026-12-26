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
#include "runtime/services/mii_database.hpp"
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
    bool single_joy_con = false;
};

// What a controller shows up as in docked mode.
enum class HostControllerType : u8 {
    Unchanged = 0,
    Automatic = 1,  // The first type the game supports
    Pro = 2,
    JoyDual = 3,
    JoyLeft = 4,
    JoyRight = 5,
};

// Input state of one player, written by the page and read by PublishPadStates.
// web/src/input/pad_state.ts mirrors this layout.
struct HostPadState {
    u32 buttons = 0;   // HidNpadButton bits 0-15 and 24-27
    i32 lstick_x = 0;  // [-32767..32767]
    i32 lstick_y = 0;
    i32 rstick_x = 0;
    i32 rstick_y = 0;
    u32 flags = 0;     // bit 0 = connected, bit 1 = HOME held, bits 4-6 = HostControllerType, bit 7 = input of a real single Joy-Con
    u32 reserved[2]{};
};
static_assert(sizeof(HostPadState) == 0x20);
inline constexpr u32 kHostPadSingleJoyCon = 1u << 7;

inline constexpr std::size_t kHostPadPlayers = 8;
using HostPadStates = std::array<HostPadState, kHostPadPlayers>;

// Newest motion sample of player 1, written by the page. web/src/input/motion.ts mirrors this layout.
struct HostMotionState {
    std::array<f32, 3> acceleration{0.0f, 0.0f, -1.0f};  // g
    std::array<f32, 3> angular_velocity{};               // turns per second
    std::array<f32, 3> angle{};                          // turns
    std::array<f32, 9> direction{1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 1.0f};
    f32 delta_seconds = 0.0f;
    f32 reserved = 0.0f;
};
static_assert(sizeof(HostMotionState) == 0x50);

// One side's vibration. web/src/input/rumble.ts reads two of these, left first.
struct HidVibrationValue {
    f32 amplitude_low = 0.0f;
    f32 frequency_low = 160.0f;
    f32 amplitude_high = 0.0f;
    f32 frequency_high = 320.0f;

    f32 Strength() const { return amplitude_low + amplitude_high; }
};
static_assert(sizeof(HidVibrationValue) == 0x10);

// In-memory virtual filesystem (used for SaveData and SD card)
struct VirtualFileSystem {
    std::mutex mutex;
    std::map<std::string, std::vector<u8>> files;
    std::map<std::string, bool> dirs;
    std::atomic<bool> dirty{false};
    std::atomic<u64> commit_generation{0};

    VirtualFileSystem() { dirs["/"] = true; }
    static std::string NormalizePath(std::string_view path);
    void EnsureParentDirsLocked(std::string_view normalized_path);
    void MarkDirty(bool is_commit = false);
    bool IsDirty() const { return dirty.load(std::memory_order_acquire); }
    bool ConsumeDirty() { return dirty.exchange(false, std::memory_order_acq_rel); }
    u64 CommitGeneration() const { return commit_generation.load(std::memory_order_acquire); }
    std::vector<u8> Serialize();
    bool Deserialize(std::span<const u8> bytes);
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
    std::vector<u8> icon_jpeg;     // JPEG bytes for Home Menu icon (256x256)
    mutable std::vector<u8> icon_jpeg_174;  // Lazily resized 174x174 JPEG for All Software grid (flag1==1)
    std::vector<u8> cnmt_raw;      // optional raw .cnmt bytes
};

// Captures a game/applet's request to launch an LLE Library Applet (swkbd, miiEdit, playerSelect, etc.)
struct PendingLibraryAppletRequest {
    u32 applet_id = 0;
    u32 mode = 0;
    bool suspend_caller_out_of_focus = false;
    // The caller has saved its context and ends here; it is relaunched when this applet completes.
    bool winds_caller = false;
    std::vector<std::vector<u8>> in_data_buffers;
};

// What a library applet that wound itself up needs back when it is relaunched.
struct WoundAppletState {
    u32 applet_id = 0;  // the applet it was waiting for
    u32 mode = 0;
    std::vector<std::vector<u8>> in_data;
    std::vector<std::vector<u8>> context;
};

// Host-level multi-process window events emitted by Horizon AM services
enum class HostWindowEvent : u32 {
    None = 0,
    RequestHomeMenuForeground = 1,
    RequestApplicationForeground = 2,
    TerminateApplication = 3,
    TerminateLibraryApplet = 4,
    AppletExited = 5,
    StartupLogoDisappeared = 6,
    ApplicationNotifyRunning = 7,
};

struct TvSettingsState {
    u32 flags = 0;
    u32 tv_resolution = 0;      // Auto
    u32 hdmi_content_type = 4;  // Game
    u32 rgb_range = 1;          // Full
    u32 cmu_mode = 0;           // None
    u32 tv_underscan = 0;
    f32 tv_gamma = 1.0f;
    f32 contrast_ratio = 1.0f;
};
static_assert(sizeof(TvSettingsState) == 0x20);

struct SleepSettingsState {
    u32 flags = 0;
    u32 handheld_sleep_plan = 5;  // Never
    u32 console_sleep_plan = 5;   // Never
};
static_assert(sizeof(SleepSettingsState) == 0x0C);

struct NotificationSettingsState {
    u32 flags = 0;
    u32 volume = 1;  // Low
    u32 head_hour = 9;
    u32 head_minute = 0;
    u32 tail_hour = 21;
    u32 tail_minute = 0;
};
static_assert(sizeof(NotificationSettingsState) == 0x18);

inline constexpr u32 kDefaultAccountIconId = 1u;
inline constexpr u32 kDefaultAccountBgColorId = 0x1000002Fu;  // Switch AvatarImage Royal Blue (#0051BD)
inline constexpr u32 kSwitchBgColorIdMin = 0x10000001u;
inline constexpr u32 kSwitchBgColorIdMax = 0x10000048u;

inline constexpr std::array<u32, 8> kAccountBgColorPalette = {
    0x10000005u,  // 0: Switch Red (#C80A0A)
    0x1000002Au,  // 1: Horizon Teal (#165E72)
    0x1000002Fu,  // 2: Cobalt Blue (#0051BD)
    0x1000001Eu,  // 3: Forest Green (#247519)
    0x10000035u,  // 4: Amethyst (#711DBD)
    0x1000000Au,  // 5: Burnt Orange (#FF8400)
    0x1000003Bu,  // 6: Berry (#BF0ABC)
    0x10000041u,  // 7: Slate (#474B55)
};

inline constexpr u32 NormalizeSwitchBgColorId(u32 raw) {
    if (raw >= kSwitchBgColorIdMin && raw <= kSwitchBgColorIdMax) {
        return raw;
    }
    if (raw < kAccountBgColorPalette.size()) {
        return kAccountBgColorPalette[raw];
    }
    return kDefaultAccountBgColorId;
}

// Per-user Nintendo Switch account profile record (max 8 committed users)
struct AccountProfileRecord {
    std::array<u8, 16> uid{};
    std::string nickname;
    u64 last_edit_timestamp = 0;
    u32 icon_id = kDefaultAccountIconId;
    u32 bg_color_id = kDefaultAccountBgColorId;
    std::array<u8, 16> mii_id{};
    std::array<u8, 0x80> raw_user_data{};
    bool has_raw_user_data = false;
    std::vector<u8> avatar_jpeg;  // defaults to kDefaultAvatarJpeg when empty
    bool is_pending = false;      // true between BeginUserRegistration and CompleteUserRegistration
};

// Mutable Horizon System Settings & RTC/TimeZone state (persisted via browser JSON bridge)
struct FatalErrorReport {
    bool active = false;
    u32 error_code = 0;
    u32 policy = 0;
    u64 program_id = 0;
    u64 pc = 0;
    u64 lr = 0;
    u64 sp = 0;
    u64 start_address = 0;
    std::vector<u64> backtrace;
};

struct SystemSettingsState {
    std::string language_code = "en-US";
    u32 color_set_id = 1;               // 0 = BasicWhite (Light), 1 = BasicBlack (Dark)
    i32 region_code = 1;                // 0=Japan, 1=USA, 2=Europe, 3=Australia, 4=HTK, 5=Taiwan
    std::string nickname = "WasmNX";    // up to 0x7F bytes
    std::string app_version;            // shown next to the firmware version
    std::string timezone_name = "UTC";  // IANA location name, up to 0x23 bytes
    i32 utc_offset_seconds = 0;         // local timezone UTC offset in seconds (e.g. +3600 = UTC+1)
    i64 rtc_offset_seconds = 0;         // signed offset added to host std::time(nullptr)
    bool auto_time_correction = true;
    bool battery_percentage_flag = true;
    bool wireless_lan_enabled = true;
    bool bluetooth_enabled = true;
    bool nfc_enabled = true;
    bool auto_update_enabled = false;

    // Additional mutable Horizon system settings
    u32 primary_album_storage = 0;      // 0 = Nand, 1 = SdCard
    bool lock_screen_flag = false;
    bool console_info_upload_flag = false;
    bool auto_app_download_flag = false;
    bool usb30_enabled = true;
    bool speaker_auto_mute_flag = true;
    u8 quest_flag = 0;
    bool bluetooth_afh_enabled = true;
    bool bluetooth_boost_enabled = true;
    bool in_repair_process_enabled = false;
    u32 error_report_share_permission = 0;
    u32 applet_launch_flags = 0;
    u32 keyboard_layout = 1;            // EnglishUs
    u32 touch_screen_mode = 1;          // Standard
    i32 platform_region = 1;            // Global
    i32 push_notification_activity_mode_on_sleep = 0;
    i32 panel_crc_mode = 0;
    f32 vibration_master_volume = 1.0f;
    u32 account_settings_flags = 1u;  // bit 0 = SetSysUserSelectorFlag_SkipsIfSingleUser
    u32 initial_launch_flags = 0x00010101u;  // bit 0=Completed, bit 8=UserAdded, bit 16=TimestampSet
    i64 initial_launch_timestamp = 0;
    std::vector<std::array<u8, 0x30>> eula_versions;  // stored via set:sys SetEulaVersions (cmd 22)
    std::array<u32, 5> audio_output_modes = {1, 1, 1, 1, 1};
    std::array<u8, 8> audio_volume_speaker = {0x00, 0x00, 0x80, 0x3F, 0, 0, 0, 0};
    std::array<u8, 8> audio_volume_headphone = {0x00, 0x00, 0x80, 0x3F, 0, 0, 0, 0};
    std::array<u8, 0x2C> backlight_settings{};
    TvSettingsState tv_settings{};
    SleepSettingsState sleep_settings{};
    NotificationSettingsState notification_settings{};
    std::vector<std::array<u8, 0x18>> account_notification_settings;
    std::vector<u8> network_settings;   // packed 0x400-byte entries
    std::vector<mii::StoreData> miis;
    u32 mii_revision = 0;               // changes with every edit of miis
    std::array<u8, 16> clock_source_id{
        0x57, 0x4E, 0x58, 0x54, 0x49, 0x4D, 0x45, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01
    };
    i64 external_steady_clock_internal_offset = 0;
    i64 steady_clock_test_offset = 0;
    i64 device_timezone_updated_time = 0;
    i64 user_clock_updated_time = 0;
};

// Central Horizon HLE Service Registry & Shared State
class HorizonServices {
public:
    explicit HorizonServices(HorizonKernel& kernel, ServiceProfile profile = ServiceProfile::Application);
    ~HorizonServices();

    ServiceProfile Profile() const { return profile_; }
    bool AllowSystemAppletServices() const { return profile_ == ServiceProfile::SystemApplet; }

    // Real Horizon ACI0 Service Access Control (SAC) parsed from main.npdm
    void SetAllowedServicesFromNpdm(std::span<const u8> npdm_bytes);
    bool HasNpdmSac() const { return has_npdm_sac_; }
    bool IsServiceAllowedBySac(std::string_view name) const;
    void ClearNpdmSac() {
        sac_allowed_services_.clear();
        has_npdm_sac_ = false;
    }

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
    void ClearLibraryAppletInData();
    void ClearLibraryAppletOutData();
    void PushLibraryAppletInData(std::vector<u8> data);
    void UnpopLibraryAppletInData(std::vector<u8> data);
    std::optional<std::vector<u8>> PopLibraryAppletInData();
    bool SeedDefaultStandaloneInDataIfNeeded(u64 program_id);
    static std::vector<std::vector<u8>> BuildStandaloneAppletInData(u64 program_id, u32 theme_color,
                                                                    const std::array<u8, 16>& active_uid);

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

    // Process winding: an applet stores its context, ends, and is relaunched after a child applet
    void PushWindingContext(std::vector<u8> data);
    std::optional<std::vector<u8>> PopWindingContext();
    WoundAppletState TakeWoundAppletState(const PendingLibraryAppletRequest& req);
    // The next library applet completion goes to the accessor from OpenCallingLibraryApplet.
    void RestoreWoundApplet(WoundAppletState state);
    std::shared_ptr<IService> UnwoundLibraryApplet() const {
        std::lock_guard lock(applet_mutex_);
        return unwound_lib_applet_;
    }

    // Multi-process LLE library applet & window manager coordination
    void SetLleLibraryAppletsAvailable(bool available) {
        lle_library_applets_available_.store(available, std::memory_order_release);
    }
    bool LleLibraryAppletsAvailable() const {
        return lle_library_applets_available_.load(std::memory_order_acquire);
    }
    using LibraryAppletCompletionCallback =
        std::function<void(u32 result, std::vector<std::vector<u8>> out_data)>;
    using LibraryAppletInteractiveOutCallback = std::function<void(std::vector<u8> data)>;
    void SetActiveLibraryAppletCompleter(LibraryAppletCompletionCallback cb);
    void CompleteActiveLibraryApplet(u32 result, std::vector<std::vector<u8>> out_data);
    void SetActiveLibraryAppletInteractiveOutSink(LibraryAppletInteractiveOutCallback cb);
    void DeliverLibraryAppletInteractiveOutData(std::vector<u8> data);

    void RegisterAppletMessageSink(std::function<bool(u32)> sink);
    void PushAppletMessage(u32 msg);
    u8 CurrentFocusState() const { return current_focus_state_.load(std::memory_order_acquire); }
    void SetCurrentFocusState(u8 state) { current_focus_state_.store(state, std::memory_order_release); }

    // Focus handling / suspend policy (ISelfController cmds 13 & 16):
    // bit 0 = suspend in OutOfFocus (default false), bit 1 = suspend in Background (default true).
    void SetFocusHandlingMode(bool notify_focus, bool notify_bg, bool bg_auto_suspend) {
        focus_notify_enabled_.store(notify_focus, std::memory_order_release);
        bg_notify_enabled_.store(notify_bg, std::memory_order_release);
        bg_auto_suspend_.store(bg_auto_suspend, std::memory_order_release);
        if (!bg_auto_suspend) {
            out_of_focus_suspend_.store(false, std::memory_order_release);
        }
    }
    void SetOutOfFocusSuspendingEnabled(bool enabled) {
        out_of_focus_suspend_.store(enabled, std::memory_order_release);
    }
    u32 FocusSuspendMask() const {
        u32 mask = 0;
        if (out_of_focus_suspend_.load(std::memory_order_acquire)) mask |= 1u;
        if (bg_auto_suspend_.load(std::memory_order_acquire)) mask |= 2u;
        return mask;
    }

    // Real display capture buffers (1280x720x4 = 0x384000 bytes linear RGBA8)
    // kind: 0 = LastForeground, 1 = LastApplication, 2 = CallerApplet
    static constexpr std::size_t kCaptureImageBytes = 1280u * 720u * 4u;
    void SetCaptureImage(u32 kind, std::span<const u8> rgba) {
        if (kind >= 3u) return;
        {
            std::lock_guard lock(applet_mutex_);
            if (rgba.empty()) {
                capture_images_[kind].clear();
            } else {
                const std::size_t take = std::min(rgba.size(), kCaptureImageBytes);
                capture_images_[kind].assign(rgba.data(), rgba.data() + take);
            }
        }
        RefreshSharedCaptureSlotForKind(kind);
    }

    // VI System Buffer Sharing & Shared Surfaces (ISystemDisplayService 8225, 8250..8258 + ISelfController 41..43)
    static constexpr u32 kSharedSlotWidth = 1280u;
    static constexpr u32 kSharedSlotHeight = 720u;
    static constexpr u32 kSharedSlotAlignedHeight = 768u;
    static constexpr u32 kSharedSlotSize = kSharedSlotWidth * kSharedSlotAlignedHeight * 4u;  // 0x3C0000 (3.75 MiB)
    static constexpr u32 kSharedCaptureSlotCount = 3u;  // 0=LastApp, 1=LastFg, 2=CallerApplet
    static constexpr u32 kSharedPresentSlotCount = 2u;  // 3, 4 = presentation double-buffer
    static constexpr u32 kSharedTotalSlots = kSharedCaptureSlotCount + kSharedPresentSlotCount;
    static constexpr u32 kSharedTotalSize = kSharedTotalSlots * kSharedSlotSize;  // 0x12C0000 (18.75 MiB)

    Result EnsureSharedBufferSession();
    bool SharedBufferEnabled() const;
    u64 SharedBufferId() const;
    u64 SharedLayerId() const;
    i32 SharedBufferNvMapId() const;
    VAddr SharedBufferGuestVa() const;
    i64 AcquireNextSharedPresentSlot();
    KEventPair& SharedBufferAcquirableEvent();
    bool WriteSharedCaptureSlot(u32 pool_slot, u32 primary_kind, u32 fallback_kind);
    bool FillSharedBufferSlotColor(i64 slot_index, u32 rgba32);
    void RefreshSharedCaptureSlotForKind(u32 capture_kind);
    std::vector<u8> CopyCaptureImage(u32 kind) const {
        if (kind >= 3u) return {};
        std::lock_guard lock(applet_mutex_);
        return capture_images_[kind];
    }
    void ClearCaptureImages() {
        std::lock_guard lock(applet_mutex_);
        for (auto& img : capture_images_) {
            img.clear();
        }
    }
    void SetHostRamDirtyCallback(std::function<void(VAddr, u64)> cb) {
        std::lock_guard lock(applet_mutex_);
        host_ram_dirty_cb_ = std::move(cb);
    }
    void NotifyHostRamWrite(VAddr guest_va, u64 size) const {
        if (guest_va == 0 || size == 0) return;
        std::function<void(VAddr, u64)> cb;
        {
            std::lock_guard lock(applet_mutex_);
            cb = host_ram_dirty_cb_;
        }
        if (cb) cb(guest_va, size);
    }

    // Per-(Uid, ApplicationId) save-data thumbnails for acc:su/u0/u1 cmds 110..113
    struct SaveThumbnailKey {
        std::array<u8, 16> uid{};
        u64 app_id = 0;
        bool operator<(const SaveThumbnailKey& o) const {
            if (app_id != o.app_id) return app_id < o.app_id;
            return uid < o.uid;
        }
    };
    void StoreSaveDataThumbnail(const std::array<u8, 16>& uid, u64 app_id, std::span<const u8> data) {
        std::lock_guard lock(settings_mutex_);
        if (data.empty()) {
            save_thumbnails_.erase(SaveThumbnailKey{uid, app_id});
            return;
        }
        save_thumbnails_[SaveThumbnailKey{uid, app_id}].assign(data.begin(), data.end());
    }
    void ClearSaveDataThumbnail(const std::array<u8, 16>& uid, u64 app_id) {
        std::lock_guard lock(settings_mutex_);
        save_thumbnails_.erase(SaveThumbnailKey{uid, app_id});
    }
    bool HasSaveDataThumbnail(const std::array<u8, 16>& uid, u64 app_id) const {
        std::lock_guard lock(settings_mutex_);
        auto it = save_thumbnails_.find(SaveThumbnailKey{uid, app_id});
        return it != save_thumbnails_.end() && !it->second.empty();
    }
    std::optional<std::vector<u8>> LoadSaveDataThumbnail(const std::array<u8, 16>& uid, u64 app_id) const {
        std::lock_guard lock(settings_mutex_);
        auto it = save_thumbnails_.find(SaveThumbnailKey{uid, app_id});
        if (it == save_thumbnails_.end() || it->second.empty()) {
            return std::nullopt;
        }
        return it->second;
    }

    void SetCallerAppletIdentity(u32 applet_id, u64 program_id);
    u32 CallerAppletId() const { return caller_applet_id_.load(std::memory_order_acquire); }
    u64 CallerProgramId() const { return caller_program_id_.load(std::memory_order_acquire); }

    void RegisterApplicationExitSink(std::function<bool()> sink);
    void SetRunningApplication(u64 title_id, bool running);
    u64 RunningApplicationId() const { return running_application_id_.load(std::memory_order_acquire); }
    bool IsApplicationRunning() const { return running_application_active_.load(std::memory_order_acquire); }
    void MarkApplicationAttached(u64 title_id) {
        const u64 base_tid = title_id & ~0xFFFULL;
        attached_application_id_.store(base_tid, std::memory_order_release);
        if ((floating_application_id_.load(std::memory_order_acquire) & ~0xFFFULL) == base_tid) {
            floating_application_id_.store(0ULL, std::memory_order_release);
        }
    }
    u64 FloatingApplicationId() const { return floating_application_id_.load(std::memory_order_acquire); }
    u64 ConsumeFloatingApplicationId() { return floating_application_id_.exchange(0ULL, std::memory_order_acq_rel); }
    void SetFloatingAttachPending(bool pending) {
        floating_attach_pending_.store(pending, std::memory_order_release);
    }
    bool IsFloatingAttachPending() const {
        return floating_attach_pending_.load(std::memory_order_acquire);
    }

    void PushHostWindowEvent(HostWindowEvent ev);
    HostWindowEvent PopHostWindowEvent();

    // Horizon fatal:u / fatal:p system crash state (Atmosphere 2MMM-DDDD reporting).
    void RecordFatalError(FatalErrorReport report) {
        std::lock_guard lock(applet_mutex_);
        if (!fatal_error_.active) {
            fatal_error_ = std::move(report);
            fatal_error_.active = true;
        }
    }
    bool HasFatalError() const {
        std::lock_guard lock(applet_mutex_);
        return fatal_error_.active;
    }
    FatalErrorReport CopyFatalError() const {
        std::lock_guard lock(applet_mutex_);
        return fatal_error_;
    }
    void ClearFatalError() {
        std::lock_guard lock(applet_mutex_);
        fatal_error_ = {};
    }

    // OverlayDisplay (0x010000000000100C) visibility & short-home-button watch state
    void SetOverlayWindowVisible(bool visible) {
        overlay_window_visible_.store(visible, std::memory_order_release);
    }
    void SetOverlayWatchingShortHome(bool watching) {
        overlay_watching_short_home_.store(watching, std::memory_order_release);
    }
    void SetOverlayHandlingTouch(bool handling) {
        overlay_handling_touch_.store(handling, std::memory_order_release);
    }
    void SetOverlayRequiresGpu(bool requires_gpu) {
        overlay_requires_gpu_.store(requires_gpu, std::memory_order_release);
    }
    u32 OverlayStatusMask() const {
        u32 mask = 0;
        if (overlay_window_visible_.load(std::memory_order_acquire)) mask |= 1u;
        if (overlay_watching_short_home_.load(std::memory_order_acquire)) mask |= 2u;
        if (overlay_handling_touch_.load(std::memory_order_acquire)) mask |= 4u;
        if (overlay_requires_gpu_.load(std::memory_order_acquire)) mask |= 8u;
        return mask;
    }

    // Stock Nintendo Switch Boot Logo assets (NCA Section 2: NintendoLogo.png & StartupMovie.gif)
    // served to overlayDisp via IOverlayFunctions cmds 2/40/41 and ns:am2 cmd 40.
    void SetLogoAssets(u64 app_id, std::span<const u8> nintendo_png, std::span<const u8> startup_gif) {
        std::lock_guard lock(applet_mutex_);
        logo_app_id_ = app_id;
        logo_nintendo_png_.assign(nintendo_png.begin(), nintendo_png.end());
        logo_startup_gif_.assign(startup_gif.begin(), startup_gif.end());
    }
    u64 LogoApplicationId() const {
        std::lock_guard lock(applet_mutex_);
        return logo_app_id_;
    }
    std::vector<u8> CopyLogoNintendoPng() const {
        std::lock_guard lock(applet_mutex_);
        return logo_nintendo_png_;
    }
    std::vector<u8> CopyLogoStartupGif() const {
        std::lock_guard lock(applet_mutex_);
        return logo_startup_gif_;
    }

    // NACP per-application launch flags:
    //   startup_user_account (0x3025): 0=None (defer user select), 1=Required, 2=RequiredWithNsa
    //   logo_handling (0x30F1):        0=Auto (hide logo on proxy open), 1=Manual (wait for NotifyRunning)
    void SetNacpLaunchFlags(u8 startup_user_account, u8 logo_handling) {
        nacp_startup_user_account_.store(startup_user_account, std::memory_order_release);
        nacp_logo_handling_.store(logo_handling, std::memory_order_release);
    }
    u8 NacpStartupUserAccount() const {
        return nacp_startup_user_account_.load(std::memory_order_acquire);
    }
    u8 NacpLogoHandling() const {
        return nacp_logo_handling_.load(std::memory_order_acquire);
    }
    void SetRequestedLaunchUserUid(const std::array<u8, 16>& uid) {
        std::lock_guard lock(applet_mutex_);
        requested_launch_user_uid_ = uid;
        has_requested_launch_user_uid_ = !IsZeroUid(uid);
    }
    std::string ConsumeRequestedLaunchUserUidHex() {
        std::lock_guard lock(applet_mutex_);
        if (!has_requested_launch_user_uid_) return {};
        has_requested_launch_user_uid_ = false;
        auto uid = requested_launch_user_uid_;
        requested_launch_user_uid_.fill(0);
        return FormatUidHex(uid);
    }
    void SetExplicitPreselectedUser(bool has_preselected) {
        has_explicit_preselected_user_.store(has_preselected, std::memory_order_release);
    }
    bool HasExplicitPreselectedUser() const {
        return has_explicit_preselected_user_.load(std::memory_order_acquire);
    }

    // Home Button blocking (IApplicationFunctions 30..33, ICommonStateGetter 100,
    // IHomeMenuFunctions::GetHomeButtonWriterLockAccessor, IAppletCommonFunctions 52).
    void SetHomeButtonShortBlocked(bool blocked) {
        home_button_short_blocked_.store(blocked, std::memory_order_release);
    }
    void SetHomeButtonLongBlocked(bool blocked) {
        home_button_long_blocked_.store(blocked, std::memory_order_release);
    }
    void SetHomeButtonDoubleClickEnabled(bool enabled) {
        home_button_double_click_.store(enabled, std::memory_order_release);
    }
    void SetHomeButtonWriterLocked(bool locked) {
        home_button_writer_locked_.store(locked, std::memory_order_release);
    }
    void SetHandlingHomeButtonShortPressedEnabled(bool enabled) {
        handling_home_short_enabled_.store(enabled, std::memory_order_release);
    }
    bool IsHomeButtonDoubleClickEnabled() const {
        return home_button_double_click_.load(std::memory_order_acquire);
    }
    bool IsHomeButtonShortBlocked() const {
        if (handling_home_short_enabled_.load(std::memory_order_acquire)) {
            return false;
        }
        return home_button_short_blocked_.load(std::memory_order_acquire) ||
               home_button_writer_locked_.load(std::memory_order_acquire);
    }
    bool IsHomeButtonLongBlocked() const {
        return home_button_long_blocked_.load(std::memory_order_acquire) ||
               home_button_writer_locked_.load(std::memory_order_acquire);
    }
    u32 HomeButtonBlockMask() const {
        u32 mask = 0;
        if (IsHomeButtonShortBlocked()) mask |= 1u;
        if (IsHomeButtonLongBlocked()) mask |= 2u;
        if (home_button_writer_locked_.load(std::memory_order_acquire)) mask |= 4u;
        return mask;
    }

    // ovln (Overlay Notification) queue for overlayDisp (e.g. tag 2000/2001 Home prohibited)
    struct OvlnQueuedMessage {
        std::array<u8, 0x80> raw{};
        u64 flags = 0;
        u64 tick = 0;
    };
    void RegisterOvlnReceiveEvent(std::shared_ptr<KWritableEvent> ev);
    void PushOvlnMessage(u32 tag, std::span<const u8> payload = {}, u64 flags = 0);
    bool PopOvlnMessage(OvlnQueuedMessage& out_msg);

    // Active system/library applet kind (e.g. 0x0F/0x03=qlaunch, 0x11=swkbd, 0x12=miiEdit, 0x10=playerSelect, 0x0C=controller, 0x0E=error)
    void SetSystemAppletKind(u32 applet_id) { system_applet_kind_ = applet_id; }
    u32 SystemAppletKind() const { return system_applet_kind_; }
    u32 EffectiveSystemAppletKind() const;

    void SetLibraryAppletExitRequested(bool v) { lib_applet_exit_requested_.store(v, std::memory_order_release); }
    bool LibraryAppletExitRequested() const { return lib_applet_exit_requested_.load(std::memory_order_acquire); }

    // Attach packed 0x1100000 SharedFont image from FirmwarePackage (Track C)
    void AttachSharedFont(std::span<const u8> packed_image, const std::array<SharedFontEntryInfo, 7>& entries);
    std::shared_ptr<KSharedMemory> EnsureSharedFontMemory();
    std::shared_ptr<KSharedMemory> SharedFontMemory() const { return shared_font_shmem_; }
    const std::array<SharedFontEntryInfo, 7>& SharedFontEntries() const { return shared_font_entries_; }

    // Attach game RomFS (from loaded NSP/NCA) so fsp-srv OpenDataStorageByCurrentProcess serves real game data!
    void MountRomFs(std::shared_ptr<fs::IStorage> romfs_storage);
    std::shared_ptr<fs::IStorage> RomFsStorage() const { return romfs_storage_; }
    std::shared_ptr<fs::RomFs> MountedRomFs() const { return romfs_; }

    // On-demand Firmware SystemData RomFS provider (for fsp-srv OpenDataStorageByDataId)
    using SystemDataRomFsProvider = std::function<std::shared_ptr<fs::IStorage>(u64 data_id)>;
    void SetSystemDataRomFsProvider(SystemDataRomFsProvider provider);
    std::shared_ptr<fs::IStorage> OpenSystemDataRomFs(u64 data_id) const;

    // Dynamic NRO module loading hooks (ldr:ro / ro:1)
    struct DynamicNroModuleInfo {
        VAddr base_va = 0;
        u64 total_size = 0;
        u64 text_offset = 0;
        u64 text_size = 0;
        u64 ro_offset = 0;
        u64 ro_size = 0;
        u64 data_offset = 0;
        u64 data_size = 0;
        u64 bss_size = 0;
        bool aligned_header = false;
        std::array<u8, 0x20> module_id{};
        std::vector<u8> raw_nro_bytes;  // Contiguous uncompressed NRO0 [0 .. data_offset + data_size)
    };
    using RoModuleLoadedCallback = std::function<void(DynamicNroModuleInfo&&)>;
    using RoModuleUnloadedCallback = std::function<void(VAddr base_va, u64 total_size)>;
    void SetRoModuleCallbacks(RoModuleLoadedCallback on_load, RoModuleUnloadedCallback on_unload) {
        std::lock_guard lock(ro_cb_mutex_);
        ro_loaded_cb_ = std::move(on_load);
        ro_unloaded_cb_ = std::move(on_unload);
    }
    void NotifyRoModuleLoaded(DynamicNroModuleInfo&& info) {
        RoModuleLoadedCallback cb;
        {
            std::lock_guard lock(ro_cb_mutex_);
            cb = ro_loaded_cb_;
        }
        if (cb) cb(std::move(info));
    }
    void NotifyRoModuleUnloaded(VAddr base_va, u64 total_size) {
        RoModuleUnloadedCallback cb;
        {
            std::lock_guard lock(ro_cb_mutex_);
            cb = ro_unloaded_cb_;
        }
        if (cb) cb(base_va, total_size);
    }

    // Virtual SD & SaveData access
    std::shared_ptr<VirtualFileSystem> SaveDataFs() const { return save_fs_; }
    std::shared_ptr<VirtualFileSystem> SdCardFs() const { return sd_fs_; }

    // HID SharedMemory & live input updates
    std::shared_ptr<KSharedMemory> HidSharedMemory() const { return hid_shmem_; }
    void SetPadInput(u32 npad_index, const HidPadInput& input);
    void PublishPadStates(const HostPadStates& states);
    // Which npad each host controller plays as, 4 bits per controller, 0xF for none. The page carries it
    // over when input moves to another guest, so an order picked in the controller applet lasts.
    u32 ControllerAssignment() const;
    void SetControllerAssignment(u32 packed);
    void PublishMotion(const HostMotionState& state);
    bool IsMotionAtRest() const;
    void SetVibration(u32 device_handle, const HidVibrationValue& value);
    HidVibrationValue Vibration(u32 device_handle) const;
    // The strongest vibration per side since the last call, so short pulses are not missed.
    std::array<HidVibrationValue, 2> TakeVibration();
    void SetTouchInput(bool active, u32 x, u32 y);
    void SyncHidConnectionForOperationMode();
    bool IsNpadConnected(u32 npad_index) const;
    // The NpadStyleSet bit of a connected npad, 0 if nothing is connected.
    u32 ConnectedNpadStyle(u32 npad_index) const;
    // The AppletFooterUiType that draws a connected npad, 0 if nothing is connected.
    u8 NpadFooterUiType(u32 npad_index) const;
    u32 SupportedNpadStyles() const;
    void SetSupportedNpadStyles(u32 styles);
    void DisconnectNpad(u32 npad_id);
    void StartLrAssignmentMode();
    void StopLrAssignmentMode();
    void SetAssignSingleSlSr(bool enabled);
    void SetNpadJoyHoldType(u32 hold_type);
    u32 NpadJoyHoldType() const;
    void SetNpadJoyAssignmentMode(u32 npad_id, u32 mode);
    void MergeSingleJoyAsDualJoy(u32 npad_id_1, u32 npad_id_2);
    void SwapNpadAssignment(u32 npad_id_1, u32 npad_id_2);
    void RegisterHidStyleUpdateEvent(std::shared_ptr<KWritableEvent> ev);
    void RegisterHidFooterUpdateEvent(std::shared_ptr<KWritableEvent> ev);
    void RegisterHidHomeButtonEvent(std::shared_ptr<KWritableEvent> ev);
    void PulseHomeButton();
    void TickHomeButtonRelease();
    void SignalHidStyleUpdateEvents();
    void SignalHidFooterUpdateEvents();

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
    void SetHostAudioBufferedFrames(u32 frames) {
        host_audio_buffered_frames_.store(frames, std::memory_order_relaxed);
    }
    u32 HostAudioBufferedFrames() const {
        return host_audio_buffered_frames_.load(std::memory_order_relaxed);
    }
    u32 TotalBufferedAudioFrames() const {
        return audio_ring_.AvailableReadFrames() +
               host_audio_buffered_frames_.load(std::memory_order_relaxed);
    }

    // Video subsystem (NVDEC + VIC + Host1x + nvmap)
    video::VideoSubsystem& Video() { return *video_; }
    const video::VideoSubsystem& Video() const { return *video_; }

    // Applet state
    u8 OperationMode() const { return operation_mode_; }
    void SetOperationMode(u8 mode);  // 0=Handheld, 1=Docked (syncs HID controller state)

    // Multi-Account Profile Store (up to 8 committed Switch user profiles)
    static constexpr std::size_t kMaxAccounts = 8;
    static bool IsZeroUid(const std::array<u8, 16>& uid);
    static std::string FormatUidHex(const std::array<u8, 16>& uid);
    static bool ParseUidHex(std::string_view hex, std::array<u8, 16>& out);

    std::array<u8, 16> DefaultUserId() const { return default_uid_; }
    std::array<u8, 16> ActiveUserId() const;
    std::array<u8, 16> LastOpenedUserId() const;
    void SetLastOpenedUserId(const std::array<u8, 16>& uid);
    std::string AccountNickname() const;
    void SetAccountNickname(std::string nickname);

    std::size_t CommittedUserCount() const;
    bool HasCommittedUser(const std::array<u8, 16>& uid) const;
    bool HasAnyUser(const std::array<u8, 16>& uid) const;
    std::vector<std::array<u8, 16>> ListCommittedUserIds() const;
    std::optional<AccountProfileRecord> GetUserProfile(const std::array<u8, 16>& uid) const;
    Result BeginUserRegistration(std::array<u8, 16>& out_uid);
    Result CompleteUserRegistration(const std::array<u8, 16>& uid, bool forcible = false);
    Result CancelUserRegistration(const std::array<u8, 16>& uid);
    Result DeleteUser(const std::array<u8, 16>& uid);
    Result SetUserPosition(u32 pos, const std::array<u8, 16>& uid);
    Result StoreUserProfile(const std::array<u8, 16>& uid,
                            std::string_view nickname,
                            u64 last_edit_timestamp,
                            u32 icon_id,
                            u32 bg_color_id,
                            const std::array<u8, 16>& mii_id,
                            const std::vector<u8>* avatar_jpeg = nullptr,
                            const std::array<u8, 0x80>* raw_user_data = nullptr);
    void RegisterAccountRegistrationNotifier(std::shared_ptr<KWritableEvent> ev);
    void RegisterAccountStateChangeNotifier(std::shared_ptr<KWritableEvent> ev);
    void RegisterAccountProfileUpdateNotifier(std::shared_ptr<KWritableEvent> ev);
    void SignalAccountNotifiers(bool registration, bool state_change, bool profile_update);

    // Mutable System Settings & RTC/TimeZone persistence
    static u64 PackLanguageCode(std::string_view code);
    static std::string UnpackLanguageCode(u64 packed);

    SystemSettingsState SnapshotSystemSettings() const;
    void MutateSystemSettings(const std::function<void(SystemSettingsState&)>& fn,
                              bool mark_dirty = false,
                              bool sync_time_shmem = false);

    void MarkSettingsDirty() { settings_dirty_.store(true, std::memory_order_release); }
    bool IsSettingsDirty() const { return settings_dirty_.load(std::memory_order_acquire); }
    bool ConsumeSettingsDirty() { return settings_dirty_.exchange(false, std::memory_order_acq_rel); }

    bool ApplySystemSettingsJson(std::string_view json);
    std::string ExportSystemSettingsJson() const;

    // Language & system settings convenience accessors (backed by SystemSettingsState)
    u64 LanguageCode() const;  // e.g. "en-US\0\0\0"
    void SetLanguageCode(u64 lang, bool mark_dirty = false);
    i32 ColorSetId() const;
    void SetColorSetId(i32 id, bool mark_dirty = false);
    i32 RegionCode() const;
    void SetRegionCode(i32 region, bool mark_dirty = false);
    std::string DeviceNickname() const;
    void SetDeviceNickname(std::string nickname, bool mark_dirty = false);
    std::string TimeZoneName() const;
    void SetTimeZoneName(std::string tz, bool mark_dirty = false);
    i32 UtcOffsetSeconds() const;
    void SetUtcOffsetSeconds(i32 offset_sec, bool mark_dirty = false);
    i64 RtcOffsetSeconds() const;
    void SetRtcOffsetSeconds(i64 offset_sec, bool mark_dirty = false);
    bool AutoTimeCorrection() const;
    void SetAutoTimeCorrection(bool enabled, bool mark_dirty = false);

    // Unified Horizon Time SharedMemory & steady/POSIX clock helpers
    static i64 CurrentUptimeNs();
    i64 SteadyBootNs() const { return steady_boot_ns_; }
    i64 CurrentSteadyRawNs() const;
    i64 CurrentSteadySeconds() const;
    i64 CurrentPosixSeconds() const;
    std::shared_ptr<KSharedMemory> EnsureTimeSharedMemory();
    std::shared_ptr<KSharedMemory> TimeSharedMemory() const;
    void SyncTimeSharedMemory();
    void RegisterTimeOperationEvent(std::shared_ptr<KWritableEvent> ev);
    void SignalTimeOperationEvents();

private:
    void RegisterAll();
    void InitDefaultSystemVersion();

    HorizonKernel& kernel_;
    ServiceProfile profile_ = ServiceProfile::Application;

    std::shared_ptr<KSharedMemory> shared_font_shmem_;
    std::array<SharedFontEntryInfo, 7> shared_font_entries_{};

    std::shared_ptr<fs::IStorage> romfs_storage_;
    std::shared_ptr<fs::RomFs> romfs_;
    SystemDataRomFsProvider system_data_provider_;
    mutable std::map<u64, std::shared_ptr<fs::IStorage>> system_data_cache_;
    std::shared_ptr<VirtualFileSystem> save_fs_;
    std::shared_ptr<VirtualFileSystem> sd_fs_;

    std::shared_ptr<KSharedMemory> hid_shmem_;
    std::array<u64, 10> hid_sample_counters_{1, 1, 1, 1, 1, 1, 1, 1, 1, 1};
    std::array<u64, 10> hid_six_axis_counters_{1, 1, 1, 1, 1, 1, 1, 1, 1, 1};
    HostMotionState hid_motion_{};
    u32 hid_motion_frames_ = 0;  // Pad updates to wait before the sensors count as unused
    void AppendMotionLocked();
    struct HidVibrationSlot {
        HidVibrationValue current{};
        HidVibrationValue peak{};
        bool has_peak = false;
    };
    std::array<HidVibrationSlot, 2> hid_vibration_{};
    mutable std::mutex hid_vibration_mutex_;
    u64 hid_touch_sample_counter_ = 1;
    bool hid_touch_prev_active_ = false;
    u32 hid_touch_start_x_ = 0;
    u32 hid_touch_start_y_ = 0;
    u32 hid_touch_prev_x_ = 0;
    u32 hid_touch_prev_y_ = 0;
    bool hid_touch_panned_ = false;
    u64 hid_gesture_event_counter_ = 1;
    u64 hid_gesture_context_counter_ = 1;
    u64 hid_home_button_counter_ = 1;
    u32 hid_home_button_hold_frames_ = 0;
    std::array<bool, 9> npad_connected_{false, false, false, false, false, false, false, false, true};
    std::array<u32, 9> npad_joy_assignment_mode_{0, 0, 0, 0, 0, 0, 0, 0, 0};
    static constexpr i8 kNoNpad = -1;
    std::array<i8, kHostPadPlayers> controller_npads_{8,       kNoNpad, kNoNpad, kNoNpad,
                                                      kNoNpad, kNoNpad, kNoNpad, kNoNpad};
    std::array<bool, kHostPadPlayers> controller_present_{};
    std::array<u32, kHostPadPlayers> controller_buttons_{};
    std::array<HostControllerType, kHostPadPlayers> controller_types_{};
    u32 npad_supported_styles_ = 0x3Fu;
    std::array<u32, 8> npad_styles_{1u, 1u, 1u, 1u, 1u, 1u, 1u, 1u};
    // The last sample before each npad's style changed. Its rings have no older history.
    std::array<u64, 10> npad_history_start_{};
    std::array<u64, 9> six_axis_history_start_{};
    u32 NpadStyleLocked(u32 npad_index) const;
    bool UpdateNpadStylesLocked();
    void WriteNpadSlotLocked(u32 idx, bool connected, u32 joy_assignment_mode, bool write_ring_sample);
    void AppendPadInputLocked(u32 npad_index, const HidPadInput& pad);
    void ReleaseNpadLocked(u32 npad_index);
    void SetNpadConnectedLocked(u32 npad_index, bool connected);
    bool JoinFreeNpadLocked(u32 controller);
    bool WantsToJoinLocked(u32 controller, u32 buttons) const;
    bool UpdateControllerLocked(u32 controller, const HostPadState& pad);
    u32 npad_joy_hold_type_ = 1u;
    bool lr_assignment_mode_ = false;
    bool assign_single_sl_sr_ = false;
    std::vector<std::weak_ptr<KWritableEvent>> hid_style_update_events_;
    std::vector<std::weak_ptr<KWritableEvent>> hid_footer_update_events_;
    std::vector<std::weak_ptr<KWritableEvent>> hid_home_button_events_;
    mutable std::mutex hid_mutex_;

    KEventPair vsync_event_;
    KEventPair buffer_free_event_;
    std::vector<std::function<void()>> vsync_hooks_;
    std::atomic<u64> queued_frames_{0};

    struct SharedBufferSessionState {
        bool enabled = false;
        u64 buffer_id = 1;
        u64 layer_id = 1;
        VAddr guest_va = 0;
        i32 nvmap_id = 0;
        u32 next_present_idx = 0;
        KEventPair acquirable_event;
    };
    mutable std::mutex shared_buf_mutex_;
    SharedBufferSessionState shared_buf_;

    AudioRingBuffer audio_ring_;
    std::atomic<u32> host_audio_buffered_frames_{0};
    std::unique_ptr<video::VideoSubsystem> video_;

    // System Applet & Library Applet shared state
    mutable std::mutex applet_mutex_;
    std::vector<InstalledTitleEntry> titles_;
    std::array<u8, 0x100> system_version_raw_{};
    std::deque<std::vector<u8>> lib_applet_in_data_;
    bool lib_applet_in_data_ever_seeded_ = false;
    std::deque<std::vector<u8>> lib_applet_out_data_;
    std::deque<std::vector<u8>> lib_applet_interactive_in_;
    std::deque<std::vector<u8>> lib_applet_interactive_out_;
    std::deque<std::vector<u8>> lib_applet_extra_storage_;
    KEventPair lib_applet_in_data_event_;
    KEventPair lib_applet_interactive_in_event_;
    KEventPair lib_applet_extra_storage_event_;
    std::atomic<u64> requested_launch_title_id_{0};
    std::vector<PendingLibraryAppletRequest> pending_lib_applet_reqs_;
    std::vector<std::vector<u8>> winding_context_;  // last in, first out
    std::shared_ptr<IService> unwound_lib_applet_;
    std::atomic<bool> lle_library_applets_available_{false};
    LibraryAppletCompletionCallback active_lib_applet_completer_;
    LibraryAppletInteractiveOutCallback active_lib_applet_interactive_out_sink_;
    std::vector<std::function<bool(u32)>> applet_message_sinks_;
    std::vector<std::function<bool()>> app_exit_sinks_;
    std::deque<HostWindowEvent> host_window_events_;
    FatalErrorReport fatal_error_{};
    std::atomic<u8> current_focus_state_{1};
    std::atomic<bool> focus_notify_enabled_{false};
    std::atomic<bool> bg_notify_enabled_{false};
    std::atomic<bool> bg_auto_suspend_{true};
    std::atomic<bool> out_of_focus_suspend_{false};
    std::array<std::vector<u8>, 3> capture_images_;
    std::function<void(VAddr, u64)> host_ram_dirty_cb_;
    std::map<SaveThumbnailKey, std::vector<u8>> save_thumbnails_;
    std::atomic<u32> caller_applet_id_{3};
    std::atomic<u64> caller_program_id_{0x0100000000001000ULL};
    std::atomic<u64> running_application_id_{0};
    std::atomic<bool> running_application_active_{false};
    std::atomic<u64> attached_application_id_{0};
    std::atomic<u64> floating_application_id_{0};
    std::atomic<bool> floating_attach_pending_{false};
    std::atomic<bool> overlay_window_visible_{false};
    std::atomic<bool> overlay_watching_short_home_{false};
    std::atomic<bool> overlay_handling_touch_{false};
    std::atomic<bool> overlay_requires_gpu_{false};
    u64 logo_app_id_ = 0;
    std::vector<u8> logo_nintendo_png_;
    std::vector<u8> logo_startup_gif_;
    std::atomic<u8> nacp_startup_user_account_{1};
    std::atomic<u8> nacp_logo_handling_{0};
    std::atomic<bool> has_explicit_preselected_user_{false};
    std::array<u8, 16> requested_launch_user_uid_{};
    bool has_requested_launch_user_uid_ = false;
    std::atomic<bool> home_button_short_blocked_{false};
    std::atomic<bool> home_button_long_blocked_{false};
    std::atomic<bool> home_button_double_click_{false};
    std::atomic<bool> home_button_writer_locked_{false};
    std::atomic<bool> handling_home_short_enabled_{false};
    std::deque<OvlnQueuedMessage> ovln_messages_;
    std::vector<std::weak_ptr<KWritableEvent>> ovln_receive_events_;
    u32 system_applet_kind_ = 0;
    std::atomic<bool> lib_applet_exit_requested_{false};

    u8 operation_mode_ = 0;  // 0 = Handheld, 1 = Docked
    mutable std::mutex settings_mutex_;
    SystemSettingsState settings_{};
    mutable std::mutex ro_cb_mutex_;
    RoModuleLoadedCallback ro_loaded_cb_;
    RoModuleUnloadedCallback ro_unloaded_cb_;
    std::atomic<bool> settings_dirty_{false};
    i64 steady_boot_ns_ = 0;
    std::shared_ptr<KSharedMemory> time_shmem_;
    u32 time_shmem_counter_ = 0;
    std::vector<std::weak_ptr<KWritableEvent>> time_op_events_;
    std::vector<AccountProfileRecord> accounts_;
    std::array<u8, 16> active_uid_{};
    std::array<u8, 16> last_opened_uid_{};
    u64 next_uid_counter_ = 2;
    std::vector<std::weak_ptr<KWritableEvent>> registration_notifiers_;
    std::vector<std::weak_ptr<KWritableEvent>> state_change_notifiers_;
    std::vector<std::weak_ptr<KWritableEvent>> profile_update_notifiers_;
    std::array<u8, 16> default_uid_{
        0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x57, 0x41, 0x53, 0x4D, 0x4E, 0x58, 0x00, 0x01
    };
    std::vector<std::string> sac_allowed_services_;
    bool has_npdm_sac_ = false;
};

inline void RegisterPrivilegedOrProfileService(HorizonKernel& kernel,
                                               const HorizonServices& services,
                                               const std::string& name,
                                               HorizonKernel::ServiceFactory factory) {
    if (services.AllowSystemAppletServices()) {
        kernel.RegisterService(name, std::move(factory));
    } else {
        kernel.RegisterPrivilegedService(name, std::move(factory));
    }
}

// Individual service registration functions (implemented across src/runtime/services/*.cpp)
std::shared_ptr<IService> CreateFriendService(const char* name);
void RegisterSmService(HorizonKernel& kernel, HorizonServices& services);
void RegisterFspSrvService(HorizonKernel& kernel, HorizonServices& services);
void RegisterHidService(HorizonKernel& kernel, HorizonServices& services);
void RegisterViAndBinderServices(HorizonKernel& kernel, HorizonServices& services);
void RegisterAmServices(HorizonKernel& kernel, HorizonServices& services);
void RegisterApmSetTimeAccServices(HorizonKernel& kernel, HorizonServices& services);
void RegisterAudrenServices(HorizonKernel& kernel, HorizonServices& services);
void RegisterLmNvdrvMiscServices(HorizonKernel& kernel, HorizonServices& services);
void RegisterRoServices(HorizonKernel& kernel, HorizonServices& services);
void RegisterSystemAppletServices(HorizonKernel& kernel, HorizonServices& services);

}  // namespace wasmnx::runtime
