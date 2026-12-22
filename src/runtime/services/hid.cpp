#include "runtime/services/services.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdlib>
#include <cstring>

namespace wasmnx::runtime {

namespace {

// Exact Switch HID SharedMemory structures (0x40000 bytes), verified against Ryujinx & Horizon OS
struct HidRingLifoHeader {
    u64 unused = 0;
    u64 buffer_count = 17;
    u64 tail = 0;
    u64 count = 0;
};
static_assert(sizeof(HidRingLifoHeader) == 0x20);

struct HidNpadCommonState {
    u64 sampling_number = 0;
    u64 buttons = 0;
    i32 lstick_x = 0;
    i32 lstick_y = 0;
    i32 rstick_x = 0;
    i32 rstick_y = 0;
    u32 attributes = 0;  // bit 0 = IsConnected, bit 1 = IsWired, bit 2 = IsLeftConnected, bit 4 = IsRightConnected
    u32 reserved = 0;
};
static_assert(sizeof(HidNpadCommonState) == 0x28);

struct HidAtomicNpadState {
    u64 sampling_number = 0;
    HidNpadCommonState state{};
};
static_assert(sizeof(HidAtomicNpadState) == 0x30);

struct HidNpadRingLifo {
    HidRingLifoHeader header{};
    HidAtomicNpadState entries[17]{};
};
static_assert(sizeof(HidNpadRingLifo) == 0x350);

struct HidSixAxisSensorState {
    u64 delta_time = 0;
    u64 sampling_number = 0;
    f32 acceleration[3]{0.0f, 0.0f, -1.0f};
    f32 angular_velocity[3]{0.0f, 0.0f, 0.0f};
    f32 angle[3]{0.0f, 0.0f, 0.0f};
    f32 direction[9]{
        1.0f, 0.0f, 0.0f,
        0.0f, 1.0f, 0.0f,
        0.0f, 0.0f, 1.0f,
    };
    u32 attributes = 0;  // bit 0 = IsConnected
    u32 reserved = 0;
};
static_assert(sizeof(HidSixAxisSensorState) == 0x60);

struct HidAtomicSixAxisState {
    u64 sampling_number = 0;
    HidSixAxisSensorState state{};
};
static_assert(sizeof(HidAtomicSixAxisState) == 0x68);

struct HidSixAxisRingLifo {
    HidRingLifoHeader header{};
    HidAtomicSixAxisState entries[17]{};
};
static_assert(sizeof(HidSixAxisRingLifo) == 0x708);

struct HidNpadColorHeader {
    u32 style_set = 0;
    u32 joy_assignment_mode = 0;
    u32 fullkey_color_attr = 0;
    u32 fullkey_body_color = 0xFF2D2D2Du;
    u32 fullkey_button_color = 0xFFE6E6E6u;
    u32 joy_color_attr = 0;
    // Neon blue left and neon red right Joy-Con, bytes in R, G, B, A order
    u32 joy_left_body = 0xFFE6B90Au;
    u32 joy_left_btn = 0xFF1E1E00u;
    u32 joy_right_body = 0xFF283CFFu;
    u32 joy_right_btn = 0xFF0A0A1Eu;
};
static_assert(sizeof(HidNpadColorHeader) == 0x28);

// Metadata fields inside NpadInternalState immediately following the 6 SixAxisSensor rings (+0x4188)
struct HidNpadTailMeta {
    u32 device_type = 0;                  // +0x4188
    u32 reserved1 = 0;                    // +0x418C
    u64 system_properties = 0;            // +0x4190
    u32 system_button_properties = 0;     // +0x4198
    u32 battery_level_joy_dual = 0;       // +0x419C (4 = High/Full)
    u32 battery_level_joy_left = 0;       // +0x41A0
    u32 battery_level_joy_right = 0;      // +0x41A4
    u32 applet_footer_ui_attributes = 0;  // +0x41A8
    u8 applet_footer_ui_type = 0;         // +0x41AC (4 = HandheldJoyConLeftJoyConRight, 12 = SwitchProController)
    u8 reserved_pad[3]{};                 // +0x41AD..+0x41AF
};
static_assert(sizeof(HidNpadTailMeta) == 0x28);
static_assert(offsetof(HidNpadTailMeta, device_type) == 0x00);
static_assert(offsetof(HidNpadTailMeta, system_properties) == 0x08);
static_assert(offsetof(HidNpadTailMeta, system_button_properties) == 0x10);
static_assert(offsetof(HidNpadTailMeta, battery_level_joy_dual) == 0x14);
static_assert(offsetof(HidNpadTailMeta, battery_level_joy_left) == 0x18);
static_assert(offsetof(HidNpadTailMeta, battery_level_joy_right) == 0x1C);
static_assert(offsetof(HidNpadTailMeta, applet_footer_ui_attributes) == 0x20);
static_assert(offsetof(HidNpadTailMeta, applet_footer_ui_type) == 0x24);

struct HidNpadCondition {
    u32 last_active_npad_id = 0;        // +0x00 (0..7 = No1..No8, 0x20 = Handheld)
    u32 is_last_active_npad_valid = 1;  // +0x04 (bit 0 = 1 if a controller is connected)
    u32 hold_type = 1;                  // +0x08 (0 = Vertical, 1 = Horizontal)
    u32 is_hold_type_valid = 1;         // +0x0C (1 = valid)
};
static_assert(sizeof(HidNpadCondition) == 0x10);

struct HidTouchState {
    u64 delta_time = 0;
    u32 attribute = 0;       // bit 0 = Start (1), bit 1 = End (2)
    u32 finger_id = 0;
    u32 x = 0;
    u32 y = 0;
    u32 diameter_x = 0;
    u32 diameter_y = 0;
    u32 rotation_angle = 0;
    u32 reserved = 0;
};
static_assert(sizeof(HidTouchState) == 0x28);

struct HidTouchScreenState {
    u64 sampling_number = 0;
    i32 count = 0;
    i32 reserved = 0;
    HidTouchState touches[16]{};
};
static_assert(sizeof(HidTouchScreenState) == 0x290);

struct HidAtomicTouchScreenState {
    u64 sampling_number = 0;
    HidTouchScreenState state{};
};
static_assert(sizeof(HidAtomicTouchScreenState) == 0x298);

struct HidTouchScreenRingLifo {
    HidRingLifoHeader header{};
    HidAtomicTouchScreenState entries[17]{};
};
static_assert(sizeof(HidTouchScreenRingLifo) == 0x2C38);

struct HidGesturePoint {
    i32 x = 0;
    i32 y = 0;
};
static_assert(sizeof(HidGesturePoint) == 0x08);

struct HidGestureState {
    u64 event_number = 0;    // doubles as LIFO sampling_number
    u64 context_number = 0;
    u32 type = 0;            // 0=Idle, 1=Complete, 2=Cancel, 3=Touch, 4=Press, 5=Tap, 6=Pan, 7=Swipe
    u32 direction = 0;
    i32 x = 0;
    i32 y = 0;
    i32 delta_x = 0;
    i32 delta_y = 0;
    f32 velocity_x = 0.0f;
    f32 velocity_y = 0.0f;
    u32 attributes = 0;      // bit 4 = IsNewTouch (0x10), bit 8 = IsDoubleTap (0x100)
    f32 scale = 0.0f;
    f32 rotation_angle = 0.0f;
    i32 point_count = 0;
    HidGesturePoint points[4]{};
};
static_assert(sizeof(HidGestureState) == 0x60);

struct HidAtomicGestureState {
    u64 sampling_number = 0;
    HidGestureState state{};
};
static_assert(sizeof(HidAtomicGestureState) == 0x68);

struct HidGestureRingLifo {
    HidRingLifoHeader header{};
    HidAtomicGestureState entries[17]{};
};
static_assert(sizeof(HidGestureRingLifo) == 0x708);

struct HidHomeButtonState {
    u64 sampling_number = 0;
    u64 buttons = 0;  // bit 0 = HOME
};
static_assert(sizeof(HidHomeButtonState) == 0x10);

struct HidAtomicHomeButtonState {
    u64 sampling_number = 0;
    HidHomeButtonState state{};
};
static_assert(sizeof(HidAtomicHomeButtonState) == 0x18);

constexpr u64 kHidDebugPadOffset      = 0x00000;
constexpr u64 kHidTouchScreenOffset   = 0x00400;
constexpr u64 kHidMouseOffset         = 0x03400;
constexpr u64 kHidKeyboardOffset      = 0x03800;
constexpr u64 kHidHomeButtonOffset    = 0x04C00;
constexpr u64 kHidNpadsOffset         = 0x09A00;
constexpr u64 kHidNpadStride          = 0x05000;
constexpr u64 kHidGestureOffset       = 0x3BA00;
constexpr u64 kHidNpadConditionOffset = 0x3E200;

constexpr u64 kNpadFullKeyRingOff   = 0x0028;
constexpr u64 kNpadHandheldRingOff  = kNpadFullKeyRingOff + sizeof(HidNpadRingLifo) * 1;  // 0x0378
constexpr u64 kNpadJoyDualRingOff   = kNpadFullKeyRingOff + sizeof(HidNpadRingLifo) * 2;  // 0x06C8
constexpr u64 kNpadJoyLeftRingOff   = kNpadFullKeyRingOff + sizeof(HidNpadRingLifo) * 3;  // 0x0A18
constexpr u64 kNpadJoyRightRingOff  = kNpadFullKeyRingOff + sizeof(HidNpadRingLifo) * 4;  // 0x0D68
constexpr u64 kNpadPalmaRingOff     = kNpadFullKeyRingOff + sizeof(HidNpadRingLifo) * 5;  // 0x10B8
constexpr u64 kNpadSystemExtRingOff = kNpadFullKeyRingOff + sizeof(HidNpadRingLifo) * 6;  // 0x1408
constexpr u64 kNpadSixAxisBaseOff   = kNpadFullKeyRingOff + sizeof(HidNpadRingLifo) * 7;  // 0x1758
constexpr u64 kNpadTailMetaOff      = kNpadSixAxisBaseOff + sizeof(HidSixAxisRingLifo) * 6;  // 0x4188
constexpr u64 kNpadGcTriggerRingOff = kNpadTailMetaOff + 0xA0;                            // 0x4228

static_assert(kNpadSystemExtRingOff == 0x1408);
static_assert(kNpadSixAxisBaseOff == 0x1758);
static_assert(kNpadTailMetaOff == 0x4188);
static_assert(kNpadGcTriggerRingOff == 0x4228);

// DeviceType & NpadSystemProperties & AppletFooterUiType constants (matching Ryujinx/Horizon OS)
constexpr u32 kDeviceTypeFullKey       = 1u << 0;
constexpr u32 kDeviceTypeHandheldLeft  = 1u << 2;
constexpr u32 kDeviceTypeHandheldRight = 1u << 3;

constexpr u32 kNpadAttrConnectedWired = 0x03u;  // IsConnected | IsWired
constexpr u32 kNpadAttrHandheldRails  = 0x3Fu;  // IsConnected | IsWired | IsLeftConnected | IsLeftWired | IsRightConnected | IsRightWired

constexpr u64 kNpadSysPropHandheldRail =
    (1ULL << 1) |   // IsChargingJoyLeft
    (1ULL << 2) |   // IsChargingJoyRight
    (1ULL << 4) |   // IsPoweredJoyLeft
    (1ULL << 5);    // IsPoweredJoyRight

constexpr u64 kNpadSysPropStandard =
    (1ULL << 11) |  // IsAbxyButtonOriented
    (1ULL << 13) |  // IsPlusAvailable
    (1ULL << 14) |  // IsMinusAvailable
    (1ULL << 15);   // IsDirectionalButtonsAvailable

constexpr u8 kAppletFooterHandheldDual  = 4;   // AppletFooterUiType::HandheldJoyConLeftJoyConRight
constexpr u8 kAppletFooterProController = 12;  // AppletFooterUiType::SwitchProController

constexpr u32 kTouchAttrStart = 1u << 0;
constexpr u32 kTouchAttrEnd   = 1u << 1;

constexpr u32 kGestureTypeIdle     = 0;
constexpr u32 kGestureTypeComplete = 1;
constexpr u32 kGestureTypeTouch    = 3;
constexpr u32 kGestureTypeTap      = 5;
constexpr u32 kGestureTypePan      = 6;
constexpr u32 kGestureAttrNewTouch = 1u << 4;

std::optional<u32> NpadIdToIndex(u32 npad_id) {
    if (npad_id <= 7u) return npad_id;
    if (npad_id == 0x20u) return 8u;
    return std::nullopt;
}

void WriteNpadConditionLocked(KSharedMemory& shmem,
                              const std::array<bool, 9>& npad_connected,
                              u32 hold_type) {
    HidNpadCondition cond{};
    cond.hold_type = hold_type;
    cond.is_hold_type_valid = 1u;
    if (!npad_connected[0] && npad_connected[8]) {
        cond.last_active_npad_id = 0x20u;  // NpadId::Handheld
        cond.is_last_active_npad_valid = 1u;
    } else {
        bool found = false;
        for (u32 i = 0; i < 8u; ++i) {
            if (npad_connected[i]) {
                cond.last_active_npad_id = i;
                cond.is_last_active_npad_valid = 1u;
                found = true;
                break;
            }
        }
        if (!found) {
            if (npad_connected[8]) {
                cond.last_active_npad_id = 0x20u;
                cond.is_last_active_npad_valid = 1u;
            } else {
                cond.last_active_npad_id = 0u;
                cond.is_last_active_npad_valid = 0u;
            }
        }
    }
    shmem.WriteHost(kHidNpadConditionOffset, &cond, sizeof(cond));
}

void WriteNpadSlotMetadataLocked(KSharedMemory& shmem,
                                 u32 idx,
                                 bool connected,
                                 u32 joy_assignment_mode,
                                 std::array<u64, 10>& sample_counters,
                                 bool write_ring_sample) {
    if (idx >= 10u) return;
    const u64 base = kHidNpadsOffset + static_cast<u64>(idx) * kHidNpadStride;

    HidNpadColorHeader ch{};
    HidNpadTailMeta meta{};
    if (connected) {
        if (idx == 8u) {
            ch.style_set = 1u << 1;  // NpadStyleHandheld
            ch.joy_assignment_mode = 0u;
            meta.device_type = kDeviceTypeHandheldLeft | kDeviceTypeHandheldRight;
            meta.system_properties = kNpadSysPropStandard | kNpadSysPropHandheldRail;
            meta.battery_level_joy_dual = 4;
            meta.battery_level_joy_left = 4;
            meta.battery_level_joy_right = 4;
            meta.applet_footer_ui_type = kAppletFooterHandheldDual;
        } else {
            ch.style_set = 1u << 0;  // NpadStyleFullKey (Pro Controller)
            ch.joy_assignment_mode = joy_assignment_mode;
            meta.device_type = kDeviceTypeFullKey;
            meta.system_properties = kNpadSysPropStandard;
            meta.battery_level_joy_dual = 4;
            meta.battery_level_joy_left = 4;
            meta.battery_level_joy_right = 4;
            meta.applet_footer_ui_type = kAppletFooterProController;
        }
    }
    shmem.WriteHost(base, &ch, sizeof(ch));
    shmem.WriteHost(base + kNpadTailMetaOff, &meta, sizeof(meta));

    // Update SixAxisSensor connected attribute
    {
        HidRingLifoHeader sa_hdr{};
        sa_hdr.buffer_count = 17;
        sa_hdr.tail = 0;
        sa_hdr.count = 1;
        for (std::size_t s = 0; s < 6; ++s) {
            const u64 off = base + kNpadSixAxisBaseOff + static_cast<u64>(s) * sizeof(HidSixAxisRingLifo);
            HidAtomicSixAxisState sa{};
            sa.sampling_number = 2;
            sa.state.sampling_number = 1;
            if (connected && ((idx < 8u && s == 0) || (idx == 8u && (s == 1 || s == 2 || s == 3)))) {
                sa.state.attributes = 1u;  // IsConnected
            }
            shmem.WriteHost(off + sizeof(HidRingLifoHeader), &sa, sizeof(sa));
            shmem.WriteHost(off, &sa_hdr, sizeof(sa_hdr));
        }
    }

    if (!write_ring_sample) return;

    const u64 sample = ++sample_counters[idx];
    const u64 tail = (sample - 1) % 17;
    const u64 count = std::min<u64>(sample, 16);

    HidRingLifoHeader hdr{};
    hdr.buffer_count = 17;
    hdr.tail = tail;
    hdr.count = count;

    HidAtomicNpadState entry{};
    entry.sampling_number = sample * 2;
    entry.state.sampling_number = sample;
    entry.state.attributes = connected
        ? (idx == 8u ? kNpadAttrHandheldRails : kNpadAttrConnectedWired)
        : 0u;

    HidAtomicNpadState disconn{};
    disconn.sampling_number = sample * 2;
    disconn.state.sampling_number = sample;
    disconn.state.attributes = 0u;

    auto write_ring = [&](u64 ring_off, const HidAtomicNpadState& e) {
        shmem.WriteHost(base + ring_off + sizeof(HidRingLifoHeader) + tail * sizeof(HidAtomicNpadState),
                        &e, sizeof(e));
        shmem.WriteHost(base + ring_off, &hdr, sizeof(hdr));
    };

    if (idx == 8u) {
        write_ring(kNpadHandheldRingOff, entry);
        write_ring(kNpadSystemExtRingOff, entry);
    } else {
        write_ring(kNpadFullKeyRingOff, entry);
        write_ring(kNpadSystemExtRingOff, entry);
        HidAtomicNpadState joy_dual = entry;
        joy_dual.state.attributes = connected ? 0x17u : 0u;
        write_ring(kNpadJoyDualRingOff, joy_dual);
        if (!connected) {
            write_ring(kNpadJoyLeftRingOff, disconn);
            write_ring(kNpadJoyRightRingOff, disconn);
        }
    }
}

void InitHidSharedMemory(KSharedMemory& shmem, const std::array<bool, 9>& npad_connected) {
    HidRingLifoHeader hdr{};
    hdr.buffer_count = 17;
    hdr.tail = 0;
    hdr.count = 1;

    shmem.WriteHost(kHidDebugPadOffset, &hdr, sizeof(hdr));
    shmem.WriteHost(kHidMouseOffset, &hdr, sizeof(hdr));
    shmem.WriteHost(kHidKeyboardOffset, &hdr, sizeof(hdr));

    // HomeButton initial idle sample at 0x4C00
    {
        HidAtomicHomeButtonState init_home{};
        init_home.sampling_number = 2;
        init_home.state.sampling_number = 1;
        init_home.state.buttons = 0;
        shmem.WriteHost(kHidHomeButtonOffset, &hdr, sizeof(hdr));
        shmem.WriteHost(kHidHomeButtonOffset + sizeof(HidRingLifoHeader), &init_home, sizeof(init_home));
    }

    // TouchScreen initial sample (outer seqlock = 2 (even), inner sampling_number = 1, 0 active touches)
    {
        HidAtomicTouchScreenState init_touch{};
        init_touch.sampling_number = 2;
        init_touch.state.sampling_number = 1;
        init_touch.state.count = 0;
        shmem.WriteHost(kHidTouchScreenOffset, &hdr, sizeof(hdr));
        shmem.WriteHost(kHidTouchScreenOffset + sizeof(HidRingLifoHeader), &init_touch, sizeof(init_touch));
    }

    // Gesture initial Idle entry (outer seqlock = 2 (even), event_number = 1, context_number = 1, type = Idle)
    {
        HidAtomicGestureState init_gesture{};
        init_gesture.sampling_number = 2;
        init_gesture.state.event_number = 1;
        init_gesture.state.context_number = 1;
        init_gesture.state.type = kGestureTypeIdle;
        shmem.WriteHost(kHidGestureOffset, &hdr, sizeof(hdr));
        shmem.WriteHost(kHidGestureOffset + sizeof(HidRingLifoHeader), &init_gesture, sizeof(init_gesture));
    }

    // NpadCondition at 0x3E200: active Npad ID (0x20 Handheld vs 0 No1) + hold type
    WriteNpadConditionLocked(shmem, npad_connected, 1u);

    // Initialize all 10 Npad slots (0..7 players, 8 handheld, 9 other) based on OperationMode connected flags.
    for (u32 idx = 0; idx < 10; ++idx) {
        const bool connected = (idx < 9u) ? npad_connected[idx] : false;
        const u64 base = kHidNpadsOffset + static_cast<u64>(idx) * kHidNpadStride;
        HidNpadColorHeader ch{};
        HidNpadTailMeta meta{};
        if (connected) {
            if (idx == 8u) {
                ch.style_set = 1u << 1;  // NpadStyleHandheld
                meta.device_type = kDeviceTypeHandheldLeft | kDeviceTypeHandheldRight;
                meta.system_properties = kNpadSysPropStandard | kNpadSysPropHandheldRail;
                meta.battery_level_joy_dual = 4;
                meta.battery_level_joy_left = 4;
                meta.battery_level_joy_right = 4;
                meta.applet_footer_ui_type = kAppletFooterHandheldDual;
            } else {
                ch.style_set = 1u << 0;  // NpadStyleFullKey (Pro Controller)
                meta.device_type = kDeviceTypeFullKey;
                meta.system_properties = kNpadSysPropStandard;
                meta.battery_level_joy_dual = 4;
                meta.battery_level_joy_left = 4;
                meta.battery_level_joy_right = 4;
                meta.applet_footer_ui_type = kAppletFooterProController;
            }
        }
        shmem.WriteHost(base, &ch, sizeof(ch));

        // FW 19+/23.6.0 AtomicStorage<T> uses bit 0 of the outer sampling_number as a seqlock
        // write-in-progress bit (tbnz w1, #0 -> retry). Committed entries MUST have an EVEN outer
        // sampling_number (sample * 2) while inner state.sampling_number increments by +1.
        HidAtomicNpadState connected_entry{};
        connected_entry.sampling_number = 2;
        connected_entry.state.sampling_number = 1;
        connected_entry.state.attributes =
            (idx == 8u) ? kNpadAttrHandheldRails : kNpadAttrConnectedWired;

        HidAtomicNpadState disconnected_entry{};
        disconnected_entry.sampling_number = 2;
        disconnected_entry.state.sampling_number = 1;
        disconnected_entry.state.attributes = 0;

        constexpr std::array<u64, 7> kNpadRingOffsets = {
            kNpadFullKeyRingOff,
            kNpadHandheldRingOff,
            kNpadJoyDualRingOff,
            kNpadJoyLeftRingOff,
            kNpadJoyRightRingOff,
            kNpadPalmaRingOff,
            kNpadSystemExtRingOff,
        };
        for (std::size_t r = 0; r < kNpadRingOffsets.size(); ++r) {
            const u64 off = base + kNpadRingOffsets[r];
            bool active_ring = false;
            if (connected) {
                if (idx == 8u) {
                    active_ring = (r == 1 || r == 6);  // Handheld, SystemExt
                } else {
                    active_ring = (r == 0 || r == 2 || r == 6);  // FullKey, JoyDual, SystemExt
                }
            }
            const auto& entry = active_ring ? connected_entry : disconnected_entry;
            shmem.WriteHost(off, &hdr, sizeof(hdr));
            shmem.WriteHost(off + sizeof(HidRingLifoHeader), &entry, sizeof(entry));
        }

        // Initialize all 6 SixAxisSensor rings
        for (std::size_t s = 0; s < 6; ++s) {
            const u64 off = base + kNpadSixAxisBaseOff + static_cast<u64>(s) * sizeof(HidSixAxisRingLifo);
            HidAtomicSixAxisState sa{};
            sa.sampling_number = 2;
            sa.state.sampling_number = 1;
            if (connected && ((idx < 8u && s == 0) || (idx == 8u && (s == 1 || s == 2 || s == 3)))) {
                sa.state.attributes = 1u;  // IsConnected
            }
            shmem.WriteHost(off, &hdr, sizeof(hdr));
            shmem.WriteHost(off + sizeof(HidRingLifoHeader), &sa, sizeof(sa));
        }

        // Write DeviceType, SystemProperties, BatteryLevels, AppletFooterUiType
        shmem.WriteHost(base + kNpadTailMetaOff, &meta, sizeof(meta));

        // Initialize GcTrigger RingLifo header
        shmem.WriteHost(base + kNpadGcTriggerRingOff, &hdr, sizeof(hdr));
    }
}

class ActiveVibrationDeviceListService final : public IService {
public:
    const char* Name() const override { return "IActiveVibrationDeviceList"; }
    Result HandleCommand(IpcContext&) override { return svc_result::kSuccess; }
};

class AppletResourceService final : public IService {
public:
    explicit AppletResourceService(HorizonServices& services) : services_(services) {}
    const char* Name() const override { return "IAppletResource"; }

    Result HandleCommand(IpcContext& ctx) override {
        switch (ctx.req.command_id) {
            case 0: {  // GetSharedMemoryHandle -> CopyHandle
                return ctx.PushCopyHandle(services_.HidSharedMemory());
            }
            default:
                return sf_result::kUnknownCommandId;
        }
    }

private:
    HorizonServices& services_;
};

class HidServerService final : public IService {
public:
    explicit HidServerService(HorizonServices& services)
        : services_(services),
          style_update_event_(KEventPair::Create(false)),
          palma_event_(KEventPair::Create(false)) {
        services_.RegisterHidStyleUpdateEvent(style_update_event_.writable);
    }

    const char* Name() const override { return "hid"; }

    Result HandleCommand(IpcContext& ctx) override {
        switch (ctx.req.command_id) {
            case 0: {  // CreateAppletResource
                return ctx.PushInterface(std::make_shared<AppletResourceService>(services_));
            }
            case 1:   // ActivateDebugPad
            case 11:  // ActivateTouchScreen
            case 21:  // ActivateMouse
            case 26:  // ActivateDebugMouse
            case 31:  // ActivateKeyboard
            case 32:  // SendKeyboardLockKeyEvent
            case 51:  // ActivateXpad
            case 60:  // ActivateSixAxisSensor
            case 61:  // DeactivateSixAxisSensor
            case 66:  // StartSixAxisSensor
            case 67:  // StopSixAxisSensor
            case 69:  // EnableSixAxisSensorFusion
            case 70:  // SetSixAxisSensorFusionParameters
            case 72:  // ResetSixAxisSensorFusionParameters
            case 73:  // SetAccelerometerParameters
            case 75:  // ResetAccelerometerParameters
            case 76:  // SetAccelerometerPlayMode
            case 78:  // ResetAccelerometerPlayMode
            case 79:  // SetGyroscopeZeroDriftMode
            case 81:  // ResetGyroscopeZeroDriftMode
            case 91:  // ActivateGesture
            case 102: // SetSupportedNpadIdType
            case 103: // ActivateNpad
            case 104: // DeactivateNpad
            case 109: // ActivateNpadWithRevision
            case 128: // SetNpadHandheldActivationMode
            case 132: // EnableUnintendedHomeButtonInputProtection
            case 134: // SetNpadAnalogStickUseCenterClamp
            case 201: // SendVibrationValue
            case 204: // PermitVibration
            case 206: // SendVibrationValues
            case 209: // BeginPermitVibrationSession
            case 210: // EndPermitVibrationSession
            case 300: // ActivateConsoleSixAxisSensor
            case 301: // StartConsoleSixAxisSensor
            case 302: // StopConsoleSixAxisSensor
            case 1000: // SetNpadCommunicationMode
            case 1002: // SetTouchScreenConfiguration
            case 1004: // SetTouchScreenResolution
                return svc_result::kSuccess;

            case 100: {  // SetSupportedNpadStyleSet
                supported_style_set_ = ctx.req.ReadArgOr<u32>(0, 0x3F);
                return svc_result::kSuccess;
            }
            case 101: {  // GetSupportedNpadStyleSet
                ctx.resp.Push<u32>(supported_style_set_);
                return svc_result::kSuccess;
            }
            case 106: {  // AcquireNpadStyleSetUpdateEventHandle -> CopyHandle
                if (style_update_event_.writable) style_update_event_.writable->Signal();
                return ctx.PushCopyHandle(style_update_event_.readable);
            }
            case 107: {  // DisconnectNpad(u32 npad_id, u64 aruid)
                const u32 npad_id = ctx.req.ReadArgOr<u32>(0, 0);
                services_.DisconnectNpad(npad_id);
                return svc_result::kSuccess;
            }
            case 108: {  // GetPlayerLedPattern
                ctx.resp.Push<u64>(1);
                return svc_result::kSuccess;
            }
            case 120: {  // SetNpadJoyHoldType(u64 aruid @ 0, i64 hold_type @ 8)
                const u64 hold_val = ctx.req.ReadArgOr<u64>(8, 1);
                services_.SetNpadJoyHoldType(static_cast<u32>(hold_val));
                return svc_result::kSuccess;
            }
            case 121: {  // GetNpadJoyHoldType -> i64
                ctx.resp.Push<u64>(services_.NpadJoyHoldType());
                return svc_result::kSuccess;
            }
            case 122:    // SetNpadJoyAssignmentModeSingleByDefault(u32 npad_id, u64 aruid)
            case 123: {  // SetNpadJoyAssignmentModeSingle(u32 npad_id, u64 aruid, i64 joy_type)
                services_.SetNpadJoyAssignmentMode(ctx.req.ReadArgOr<u32>(0, 0), 1u);
                return svc_result::kSuccess;
            }
            case 124: {  // SetNpadJoyAssignmentModeDual(u32 npad_id, u64 aruid)
                services_.SetNpadJoyAssignmentMode(ctx.req.ReadArgOr<u32>(0, 0), 0u);
                return svc_result::kSuccess;
            }
            case 125: {  // MergeSingleJoyAsDualJoy(u32 npad_id_1, u32 npad_id_2, u64 aruid)
                services_.MergeSingleJoyAsDualJoy(ctx.req.ReadArgOr<u32>(0, 0), ctx.req.ReadArgOr<u32>(4, 1));
                return svc_result::kSuccess;
            }
            case 126: {  // StartLrAssignmentMode(u64 aruid)
                services_.StartLrAssignmentMode();
                return svc_result::kSuccess;
            }
            case 127: {  // StopLrAssignmentMode(u64 aruid)
                services_.StopLrAssignmentMode();
                return svc_result::kSuccess;
            }
            case 129: {  // GetNpadHandheldActivationMode
                ctx.resp.Push<i64>(0);
                return svc_result::kSuccess;
            }
            case 130: {  // SwapNpadAssignment(u32 npad_id_1, u32 npad_id_2, u64 aruid)
                services_.SwapNpadAssignment(ctx.req.ReadArgOr<u32>(0, 0), ctx.req.ReadArgOr<u32>(4, 1));
                return svc_result::kSuccess;
            }
            case 133: {  // SetNpadJoyAssignmentModeSingleWithDestination
                ctx.resp.Push<u8>(1);
                ctx.resp.PushZero(3);
                ctx.resp.Push<u32>(ctx.req.ReadArgOr<u32>(0));
                return svc_result::kSuccess;
            }
            case 200: {  // GetVibrationDeviceInfo -> VibrationDeviceInfo (8 bytes: device_type=1, position=0)
                ctx.resp.Push<u32>(1);  // LinearResonantActuator
                ctx.resp.Push<u32>(0);  // None/Left
                return svc_result::kSuccess;
            }
            case 202: {  // GetActualVibrationValue -> 16 bytes zero
                ctx.resp.PushZero(16);
                return svc_result::kSuccess;
            }
            case 203: {  // CreateActiveVibrationDeviceList
                return ctx.PushInterface(std::make_shared<ActiveVibrationDeviceListService>());
            }
            case 205: {  // IsVibrationPermitted
                ctx.resp.Push<u8>(1);
                return svc_result::kSuccess;
            }
            case 211: {  // IsVibrationDeviceMounted
                ctx.resp.Push<u8>(1);
                return svc_result::kSuccess;
            }
            case 402:    // IsUsbFullKeyControllerConnected
            case 403: {  // HasBattery
                ctx.resp.Push<u8>(1);
                return svc_result::kSuccess;
            }
            case 500: {  // GetPalmaConnectionHandle(u32 npad_id, u64 aruid) -> PalmaConnectionHandle(u64)
                const u32 npad_id = ctx.req.ReadArgOr<u32>(0, 0);
                ctx.resp.Push<u64>(static_cast<u64>(npad_id));
                return svc_result::kSuccess;
            }
            case 502: {  // AcquirePalmaOperationCompleteEvent -> CopyHandle(KReadableEvent)
                return ctx.PushCopyHandle(palma_event_.readable);
            }
            case 503: {  // GetPalmaOperationInfo -> (u64 op_type=0, OutBuffer zeroed)
                const u64 out_sz = ctx.OutAutoBufferSize(0);
                if (out_sz > 0) {
                    std::vector<u8> zeros(static_cast<std::size_t>(out_sz), 0);
                    ctx.WriteOutAutoBuffer(zeros.data(), zeros.size(), 0);
                }
                ctx.resp.Push<u64>(0);
                return svc_result::kSuccess;
            }
            case 517: {  // GetPalmaDataBaseIdentificationVersion -> u32(0)
                ctx.resp.Push<u32>(0);
                return svc_result::kSuccess;
            }
            case 528: {  // GetPalmaBluetoothAddress -> 6-byte BD address + 2-byte pad
                ctx.resp.PushZero(8);
                return svc_result::kSuccess;
            }
            case 1001: {  // GetNpadCommunicationMode
                ctx.resp.Push<i64>(0);
                return svc_result::kSuccess;
            }
            default:
                return svc_result::kSuccess;
        }
    }

private:
    HorizonServices& services_;
    u32 supported_style_set_ = 0x3Fu;
    KEventPair style_update_event_;
    KEventPair palma_event_;
};

}  // namespace

void HorizonServices::SyncHidConnectionForOperationMode() {
    bool changed = false;
    {
        std::lock_guard lock(hid_mutex_);
        const bool docked = (operation_mode_ != 0);
        const bool want_p1 = docked;
        const bool want_hh = !docked;
        if (npad_connected_[0] != want_p1) {
            npad_connected_[0] = want_p1;
            changed = true;
        }
        if (npad_connected_[8] != want_hh) {
            npad_connected_[8] = want_hh;
            changed = true;
        }
        for (u32 i = 1; i < 8; ++i) {
            if (npad_connected_[i]) {
                npad_connected_[i] = false;
                changed = true;
            }
        }
        if (hid_shmem_) {
            WriteNpadSlotMetadataLocked(*hid_shmem_, 0u, npad_connected_[0], npad_joy_assignment_mode_[0],
                                        hid_sample_counters_, true);
            WriteNpadSlotMetadataLocked(*hid_shmem_, 8u, npad_connected_[8], npad_joy_assignment_mode_[8],
                                        hid_sample_counters_, true);
            WriteNpadConditionLocked(*hid_shmem_, npad_connected_, npad_joy_hold_type_);
        }
    }
    if (changed) {
        SignalHidStyleUpdateEvents();
        SignalHidFooterUpdateEvents();
    }
}

bool HorizonServices::IsNpadConnected(u32 npad_index) const {
    if (npad_index >= 9u) return false;
    std::lock_guard lock(hid_mutex_);
    return npad_connected_[npad_index];
}

void HorizonServices::DisconnectNpad(u32 npad_id) {
    auto idx_opt = NpadIdToIndex(npad_id);
    if (!idx_opt) return;
    const u32 idx = *idx_opt;
    {
        std::lock_guard lock(hid_mutex_);
        npad_connected_[idx] = false;
        if (hid_shmem_) {
            WriteNpadSlotMetadataLocked(*hid_shmem_, idx, false, 0u, hid_sample_counters_, true);
            WriteNpadConditionLocked(*hid_shmem_, npad_connected_, npad_joy_hold_type_);
        }
    }
    SignalHidStyleUpdateEvents();
    SignalHidFooterUpdateEvents();
}

void HorizonServices::StartLrAssignmentMode() {
    std::lock_guard lock(hid_mutex_);
    lr_assignment_mode_ = true;
}

void HorizonServices::StopLrAssignmentMode() {
    bool reconnected = false;
    {
        std::lock_guard lock(hid_mutex_);
        lr_assignment_mode_ = false;
        bool any_connected = false;
        for (bool c : npad_connected_) {
            if (c) {
                any_connected = true;
                break;
            }
        }
        if (!any_connected) {
            const u32 default_idx = (operation_mode_ != 0) ? 0u : 8u;
            npad_connected_[default_idx] = true;
            if (hid_shmem_) {
                WriteNpadSlotMetadataLocked(*hid_shmem_, default_idx, true,
                                            npad_joy_assignment_mode_[default_idx],
                                            hid_sample_counters_, true);
                WriteNpadConditionLocked(*hid_shmem_, npad_connected_, npad_joy_hold_type_);
            }
            reconnected = true;
        }
    }
    if (reconnected) {
        SignalHidStyleUpdateEvents();
        SignalHidFooterUpdateEvents();
    }
}

void HorizonServices::SetAssignSingleSlSr(bool enabled) {
    std::lock_guard lock(hid_mutex_);
    assign_single_sl_sr_ = enabled;
}

void HorizonServices::SetNpadJoyHoldType(u32 hold_type) {
    std::lock_guard lock(hid_mutex_);
    npad_joy_hold_type_ = hold_type;
    if (hid_shmem_) {
        WriteNpadConditionLocked(*hid_shmem_, npad_connected_, npad_joy_hold_type_);
    }
}

u32 HorizonServices::NpadJoyHoldType() const {
    std::lock_guard lock(hid_mutex_);
    return npad_joy_hold_type_;
}

void HorizonServices::SetNpadJoyAssignmentMode(u32 npad_id, u32 mode) {
    auto idx_opt = NpadIdToIndex(npad_id);
    if (!idx_opt) return;
    const u32 idx = *idx_opt;
    {
        std::lock_guard lock(hid_mutex_);
        npad_joy_assignment_mode_[idx] = mode;
        if (hid_shmem_ && npad_connected_[idx]) {
            WriteNpadSlotMetadataLocked(*hid_shmem_, idx, true, mode, hid_sample_counters_, false);
        }
    }
    SignalHidStyleUpdateEvents();
}

void HorizonServices::MergeSingleJoyAsDualJoy(u32 npad_id_1, u32 npad_id_2) {
    auto idx1 = NpadIdToIndex(npad_id_1);
    auto idx2 = NpadIdToIndex(npad_id_2);
    {
        std::lock_guard lock(hid_mutex_);
        if (idx1) {
            npad_joy_assignment_mode_[*idx1] = 0u;
            if (hid_shmem_ && npad_connected_[*idx1]) {
                WriteNpadSlotMetadataLocked(*hid_shmem_, *idx1, true, 0u, hid_sample_counters_, false);
            }
        }
        if (idx2 && (!idx1 || *idx2 != *idx1)) {
            npad_connected_[*idx2] = false;
            npad_joy_assignment_mode_[*idx2] = 0u;
            if (hid_shmem_) {
                WriteNpadSlotMetadataLocked(*hid_shmem_, *idx2, false, 0u, hid_sample_counters_, true);
            }
        }
        if (hid_shmem_) {
            WriteNpadConditionLocked(*hid_shmem_, npad_connected_, npad_joy_hold_type_);
        }
    }
    SignalHidStyleUpdateEvents();
    SignalHidFooterUpdateEvents();
}

void HorizonServices::SwapNpadAssignment(u32 npad_id_1, u32 npad_id_2) {
    auto idx1 = NpadIdToIndex(npad_id_1);
    auto idx2 = NpadIdToIndex(npad_id_2);
    if (!idx1 || !idx2 || *idx1 == *idx2) return;
    {
        std::lock_guard lock(hid_mutex_);
        std::swap(npad_connected_[*idx1], npad_connected_[*idx2]);
        std::swap(npad_joy_assignment_mode_[*idx1], npad_joy_assignment_mode_[*idx2]);
        if (hid_shmem_) {
            WriteNpadSlotMetadataLocked(*hid_shmem_, *idx1, npad_connected_[*idx1],
                                        npad_joy_assignment_mode_[*idx1], hid_sample_counters_, true);
            WriteNpadSlotMetadataLocked(*hid_shmem_, *idx2, npad_connected_[*idx2],
                                        npad_joy_assignment_mode_[*idx2], hid_sample_counters_, true);
            WriteNpadConditionLocked(*hid_shmem_, npad_connected_, npad_joy_hold_type_);
        }
    }
    SignalHidStyleUpdateEvents();
    SignalHidFooterUpdateEvents();
}

void HorizonServices::RegisterHidStyleUpdateEvent(std::shared_ptr<KWritableEvent> ev) {
    if (!ev) return;
    std::lock_guard lock(hid_mutex_);
    hid_style_update_events_.push_back(std::move(ev));
}

void HorizonServices::RegisterHidFooterUpdateEvent(std::shared_ptr<KWritableEvent> ev) {
    if (!ev) return;
    std::lock_guard lock(hid_mutex_);
    hid_footer_update_events_.push_back(std::move(ev));
}

void HorizonServices::RegisterHidHomeButtonEvent(std::shared_ptr<KWritableEvent> ev) {
    if (!ev) return;
    std::lock_guard lock(hid_mutex_);
    hid_home_button_events_.push_back(std::move(ev));
}

void HorizonServices::PulseHomeButton() {
    std::vector<std::shared_ptr<KWritableEvent>> live;
    {
        std::lock_guard lock(hid_mutex_);
        if (hid_shmem_) {
            const u64 sample = ++hid_home_button_counter_;
            const u64 tail = (sample - 1) % 17;
            const u64 count = std::min<u64>(sample, 16);

            HidAtomicHomeButtonState entry{};
            entry.sampling_number = sample * 2;
            entry.state.sampling_number = sample;
            entry.state.buttons = 1ULL;  // HOME pressed

            HidRingLifoHeader hdr{};
            hdr.buffer_count = 17;
            hdr.tail = tail;
            hdr.count = count;

            hid_shmem_->WriteHost(kHidHomeButtonOffset + sizeof(HidRingLifoHeader) +
                                      tail * sizeof(HidAtomicHomeButtonState),
                                  &entry, sizeof(entry));
            hid_shmem_->WriteHost(kHidHomeButtonOffset, &hdr, sizeof(hdr));
            hid_home_button_hold_frames_ = 3u;
        }
        auto it = hid_home_button_events_.begin();
        while (it != hid_home_button_events_.end()) {
            if (auto sp = it->lock()) {
                live.push_back(std::move(sp));
                ++it;
            } else {
                it = hid_home_button_events_.erase(it);
            }
        }
    }
    for (auto& ev : live) {
        ev->Signal();
    }
}

void HorizonServices::TickHomeButtonRelease() {
    std::vector<std::shared_ptr<KWritableEvent>> live;
    {
        std::lock_guard lock(hid_mutex_);
        if (hid_home_button_hold_frames_ == 0u) return;
        --hid_home_button_hold_frames_;
        if (hid_home_button_hold_frames_ != 0u || !hid_shmem_) return;

        const u64 sample = ++hid_home_button_counter_;
        const u64 tail = (sample - 1) % 17;
        const u64 count = std::min<u64>(sample, 16);

        HidAtomicHomeButtonState entry{};
        entry.sampling_number = sample * 2;
        entry.state.sampling_number = sample;
        entry.state.buttons = 0ULL;  // HOME released

        HidRingLifoHeader hdr{};
        hdr.buffer_count = 17;
        hdr.tail = tail;
        hdr.count = count;

        hid_shmem_->WriteHost(kHidHomeButtonOffset + sizeof(HidRingLifoHeader) +
                                  tail * sizeof(HidAtomicHomeButtonState),
                              &entry, sizeof(entry));
        hid_shmem_->WriteHost(kHidHomeButtonOffset, &hdr, sizeof(hdr));

        auto it = hid_home_button_events_.begin();
        while (it != hid_home_button_events_.end()) {
            if (auto sp = it->lock()) {
                live.push_back(std::move(sp));
                ++it;
            } else {
                it = hid_home_button_events_.erase(it);
            }
        }
    }
    for (auto& ev : live) {
        ev->Signal();
    }
}

void HorizonServices::SignalHidStyleUpdateEvents() {
    std::vector<std::shared_ptr<KWritableEvent>> live;
    {
        std::lock_guard lock(hid_mutex_);
        auto it = hid_style_update_events_.begin();
        while (it != hid_style_update_events_.end()) {
            if (auto sp = it->lock()) {
                live.push_back(std::move(sp));
                ++it;
            } else {
                it = hid_style_update_events_.erase(it);
            }
        }
    }
    for (auto& ev : live) {
        ev->Signal();
    }
}

void HorizonServices::SignalHidFooterUpdateEvents() {
    std::vector<std::shared_ptr<KWritableEvent>> live;
    {
        std::lock_guard lock(hid_mutex_);
        auto it = hid_footer_update_events_.begin();
        while (it != hid_footer_update_events_.end()) {
            if (auto sp = it->lock()) {
                live.push_back(std::move(sp));
                ++it;
            } else {
                it = hid_footer_update_events_.erase(it);
            }
        }
    }
    for (auto& ev : live) {
        ev->Signal();
    }
}

void HorizonServices::SetPadInput(u32 controller_index, const HidPadInput& input) {
    if (!hid_shmem_ || controller_index >= 10) return;
    bool lr_reconnected = false;
    {
        std::lock_guard lock(hid_mutex_);

        // While controller applet LR assignment mode is active, reconnect Player 1 Pro Controller on L+R
        // (or SL+SR when assign_single_sl_sr_ is enabled) and wake the applet via style_update_event_.
        if (lr_assignment_mode_ && !npad_connected_[0]) {
            constexpr u64 kBtnLR = (1ULL << 6) | (1ULL << 7);
            constexpr u64 kBtnLeftSlSr = (1ULL << 24) | (1ULL << 25);
            constexpr u64 kBtnRightSlSr = (1ULL << 26) | (1ULL << 27);
            const bool lr_pressed = (input.buttons & kBtnLR) == kBtnLR;
            const bool slsr_pressed = assign_single_sl_sr_ &&
                (((input.buttons & kBtnLeftSlSr) == kBtnLeftSlSr) ||
                 ((input.buttons & kBtnRightSlSr) == kBtnRightSlSr));
            if (lr_pressed || slsr_pressed) {
                npad_connected_[0] = true;
                WriteNpadSlotMetadataLocked(*hid_shmem_, 0u, true, npad_joy_assignment_mode_[0],
                                            hid_sample_counters_, false);
                WriteNpadConditionLocked(*hid_shmem_, npad_connected_, npad_joy_hold_type_);
                lr_reconnected = true;
            }
        }

        const bool connected = (controller_index < 9u) ? npad_connected_[controller_index] : false;

        const u64 sample = ++hid_sample_counters_[controller_index];
        const u64 tail = (sample - 1) % 17;
        const u64 count = std::min<u64>(sample, 16);

        HidAtomicNpadState entry{};
        entry.sampling_number = sample * 2;  // Even seqlock value (bit 0 = 0 = committed)
        entry.state.sampling_number = sample;
        entry.state.buttons = input.buttons;
        entry.state.lstick_x = input.lstick_x;
        entry.state.lstick_y = input.lstick_y;
        entry.state.rstick_x = input.rstick_x;
        entry.state.rstick_y = input.rstick_y;
        entry.state.attributes = connected
            ? (controller_index == 8u ? kNpadAttrHandheldRails : kNpadAttrConnectedWired)
            : 0u;

        HidRingLifoHeader hdr{};
        hdr.buffer_count = 17;
        hdr.tail = tail;
        hdr.count = count;

        const u64 npad_base = kHidNpadsOffset + static_cast<u64>(controller_index) * kHidNpadStride;
        auto write_ring = [&](u64 ring_off, const HidAtomicNpadState& e) {
            hid_shmem_->WriteHost(npad_base + ring_off + sizeof(HidRingLifoHeader) + tail * sizeof(HidAtomicNpadState),
                                  &e, sizeof(e));
            hid_shmem_->WriteHost(npad_base + ring_off, &hdr, sizeof(hdr));
        };

        if (controller_index == 8) {
            write_ring(kNpadHandheldRingOff, entry);
            write_ring(kNpadSystemExtRingOff, entry);
        } else {
            write_ring(kNpadFullKeyRingOff, entry);
            write_ring(kNpadSystemExtRingOff, entry);
            HidAtomicNpadState joy_dual_entry = entry;
            joy_dual_entry.state.attributes = connected ? 0x17u : 0u;
            write_ring(kNpadJoyDualRingOff, joy_dual_entry);
        }
    }
    if (lr_reconnected) {
        SignalHidStyleUpdateEvents();
        SignalHidFooterUpdateEvents();
    }
}

void HorizonServices::SetTouchInput(bool active, u32 x, u32 y) {
    if (!hid_shmem_) return;
    std::lock_guard lock(hid_mutex_);

    x = std::min<u32>(x, 1279u);
    y = std::min<u32>(y, 719u);

    auto push_touch_sample = [&](bool has_touch, u32 attr, u32 tx, u32 ty) {
        const u64 sample = ++hid_touch_sample_counter_;
        const u64 tail = (sample - 1) % 17;
        const u64 count = std::min<u64>(sample, 16);

        HidAtomicTouchScreenState entry{};
        entry.sampling_number = sample * 2;  // Even seqlock value (bit 0 = 0 = committed)
        entry.state.sampling_number = sample;
        if (has_touch) {
            entry.state.count = 1;
            entry.state.touches[0].delta_time = sample;
            entry.state.touches[0].attribute = attr;
            entry.state.touches[0].finger_id = 0;
            entry.state.touches[0].x = tx;
            entry.state.touches[0].y = ty;
            entry.state.touches[0].diameter_x = 16;
            entry.state.touches[0].diameter_y = 16;
            entry.state.touches[0].rotation_angle = 0;
        } else {
            entry.state.count = 0;
        }

        HidRingLifoHeader hdr{};
        hdr.buffer_count = 17;
        hdr.tail = tail;
        hdr.count = count;

        hid_shmem_->WriteHost(kHidTouchScreenOffset + sizeof(HidRingLifoHeader) +
                                  tail * sizeof(HidAtomicTouchScreenState),
                              &entry, sizeof(entry));
        hid_shmem_->WriteHost(kHidTouchScreenOffset, &hdr, sizeof(hdr));
    };

    auto push_gesture_event = [&](u32 type, u32 attrs, i32 gx, i32 gy,
                                  i32 dx, i32 dy, f32 vx, f32 vy, bool with_point) {
        const u64 event_num = ++hid_gesture_event_counter_;
        const u64 tail = (event_num - 1) % 17;
        const u64 count = std::min<u64>(event_num, 16);

        HidAtomicGestureState entry{};
        entry.sampling_number = event_num * 2;  // Even seqlock value (bit 0 = 0 = committed)
        entry.state.event_number = event_num;
        entry.state.context_number = hid_gesture_context_counter_;
        entry.state.type = type;
        entry.state.attributes = attrs;
        entry.state.x = gx;
        entry.state.y = gy;
        entry.state.delta_x = dx;
        entry.state.delta_y = dy;
        entry.state.velocity_x = vx;
        entry.state.velocity_y = vy;
        if (with_point) {
            entry.state.point_count = 1;
            entry.state.points[0] = HidGesturePoint{gx, gy};
        }

        HidRingLifoHeader hdr{};
        hdr.buffer_count = 17;
        hdr.tail = tail;
        hdr.count = count;

        hid_shmem_->WriteHost(kHidGestureOffset + sizeof(HidRingLifoHeader) +
                                  tail * sizeof(HidAtomicGestureState),
                              &entry, sizeof(entry));
        hid_shmem_->WriteHost(kHidGestureOffset, &hdr, sizeof(hdr));
    };

    const bool was_active = hid_touch_prev_active_;
    const i32 ix = static_cast<i32>(x);
    const i32 iy = static_cast<i32>(y);

    if (!was_active && active) {
        // Touch down
        push_touch_sample(true, kTouchAttrStart, x, y);
        hid_touch_start_x_ = x;
        hid_touch_start_y_ = y;
        hid_touch_prev_x_ = x;
        hid_touch_prev_y_ = y;
        hid_touch_panned_ = false;
        push_gesture_event(kGestureTypeTouch, kGestureAttrNewTouch, ix, iy, 0, 0, 0.0f, 0.0f, true);
    } else if (was_active && active) {
        // Touch move / hold
        push_touch_sample(true, 0u, x, y);
        const i32 dx = ix - static_cast<i32>(hid_touch_prev_x_);
        const i32 dy = iy - static_cast<i32>(hid_touch_prev_y_);
        const i32 total_dx = ix - static_cast<i32>(hid_touch_start_x_);
        const i32 total_dy = iy - static_cast<i32>(hid_touch_start_y_);
        if (!hid_touch_panned_ && (std::abs(total_dx) >= 8 || std::abs(total_dy) >= 8)) {
            hid_touch_panned_ = true;
        }
        if (hid_touch_panned_ && (dx != 0 || dy != 0)) {
            push_gesture_event(kGestureTypePan, 0u, ix, iy, dx, dy,
                               static_cast<f32>(dx) * 60.0f, static_cast<f32>(dy) * 60.0f, true);
        }
        hid_touch_prev_x_ = x;
        hid_touch_prev_y_ = y;
    } else if (was_active && !active) {
        // Touch release: emit End sample followed by empty sample so both history and latest-state readers see release
        push_touch_sample(true, kTouchAttrEnd, x, y);
        push_touch_sample(false, 0u, 0u, 0u);
        if (!hid_touch_panned_) {
            push_gesture_event(kGestureTypeTap, 0u, ix, iy, 0, 0, 0.0f, 0.0f, true);
        }
        push_gesture_event(kGestureTypeComplete, 0u, ix, iy, 0, 0, 0.0f, 0.0f, false);
        ++hid_gesture_context_counter_;
        push_gesture_event(kGestureTypeIdle, 0u, 0, 0, 0, 0, 0.0f, 0.0f, false);
        hid_touch_panned_ = false;
    } else {
        // Idle touch sample (no finger down)
        push_touch_sample(false, 0u, 0u, 0u);
    }

    hid_touch_prev_active_ = active;
}

void RegisterHidService(HorizonKernel& kernel, HorizonServices& services) {
    if (services.HidSharedMemory()) {
        std::array<bool, 9> init_conn{};
        if (services.OperationMode() != 0) {
            init_conn[0] = true;
        } else {
            init_conn[8] = true;
        }
        InitHidSharedMemory(*services.HidSharedMemory(), init_conn);
    }
    services.SyncHidConnectionForOperationMode();
    kernel.RegisterService("hid", [&services]() {
        return std::make_shared<HidServerService>(services);
    });
}

}  // namespace wasmnx::runtime
