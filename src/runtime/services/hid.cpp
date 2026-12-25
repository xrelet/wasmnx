#include "runtime/services/services.hpp"

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <utility>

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

constexpr u64 kHidLifoEntries  = 17;
constexpr u64 kHidLifoMaxCount = kHidLifoEntries - 1;  // one entry is always free for the writer

// Appends a sample to a ring that guest threads read concurrently. The outer sampling number is odd
// while the entry is being written and even once it is complete. The tail moves only after that.
void AppendLifoSample(KSharedMemory& shmem, u64 ring_off, u64 sample, const void* state, u64 state_size,
                      u64 max_count = kHidLifoMaxCount) {
    const u64 tail = (sample - 1) % kHidLifoEntries;
    const u64 entry_off = ring_off + sizeof(HidRingLifoHeader) + tail * (sizeof(u64) + state_size);
    shmem.StoreHost64(entry_off, sample * 2 - 1, std::memory_order_relaxed);
    std::atomic_thread_fence(std::memory_order_release);
    const u8* in = static_cast<const u8*>(state);
    for (u64 off = 0; off < state_size; off += sizeof(u64)) {
        u64 word = 0;
        std::memcpy(&word, in + off, sizeof(word));
        shmem.StoreHost64(entry_off + sizeof(u64) + off, word, std::memory_order_relaxed);
    }
    shmem.StoreHost64(entry_off, sample * 2, std::memory_order_release);
    shmem.StoreHost64(ring_off + offsetof(HidRingLifoHeader, tail), tail, std::memory_order_release);
    shmem.StoreHost64(ring_off + offsetof(HidRingLifoHeader, count), std::min(sample, max_count),
                      std::memory_order_release);
}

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
constexpr u32 kDeviceTypeJoyLeft       = 1u << 4;
constexpr u32 kDeviceTypeJoyRight      = 1u << 5;

constexpr u32 kNpadStyleFullKey  = 1u << 0;  // Pro Controller
constexpr u32 kNpadStyleHandheld = 1u << 1;
constexpr u32 kNpadStyleJoyDual  = 1u << 2;
constexpr u32 kNpadStyleJoyLeft  = 1u << 3;
constexpr u32 kNpadStyleJoyRight = 1u << 4;

constexpr u32 kNpadAttrConnectedWired = 0x03u;  // IsConnected | IsWired
constexpr u32 kNpadAttrJoyDual        = 0x17u;  // IsConnected | IsWired | IsLeftConnected | IsRightConnected
constexpr u32 kNpadAttrJoyLeft       = 0x07u;  // IsConnected | IsWired | IsLeftConnected
constexpr u32 kNpadAttrJoyRight      = 0x13u;  // IsConnected | IsWired | IsRightConnected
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
constexpr u8 kAppletFooterJoyDual            = 5;
constexpr u8 kAppletFooterJoyLeftHorizontal  = 8;
constexpr u8 kAppletFooterJoyLeftVertical    = 9;
constexpr u8 kAppletFooterJoyRightHorizontal = 10;
constexpr u8 kAppletFooterJoyRightVertical   = 11;

constexpr u32 kHoldTypeHorizontal = 1;

struct NpadStyleInfo {
    u32 device_type;
    u32 attributes;
    u64 system_properties;
    u8 footer;
};

NpadStyleInfo DescribeNpadStyle(u32 style, u32 hold_type) {
    constexpr u64 kSlSrOriented = 1ULL << 12;
    constexpr u64 kPlusAvailable = 1ULL << 13;
    constexpr u64 kMinusAvailable = 1ULL << 14;
    const bool horizontal = hold_type == kHoldTypeHorizontal;
    const u64 orientation = horizontal ? kSlSrOriented : 0u;
    switch (style) {
        case kNpadStyleHandheld:
            return {kDeviceTypeHandheldLeft | kDeviceTypeHandheldRight, kNpadAttrHandheldRails,
                    kNpadSysPropStandard | kNpadSysPropHandheldRail, kAppletFooterHandheldDual};
        case kNpadStyleJoyDual:
            return {kDeviceTypeJoyLeft | kDeviceTypeJoyRight, kNpadAttrJoyDual, kNpadSysPropStandard,
                    kAppletFooterJoyDual};
        case kNpadStyleJoyLeft:
            return {kDeviceTypeJoyLeft, kNpadAttrJoyLeft, orientation | kMinusAvailable,
                    horizontal ? kAppletFooterJoyLeftHorizontal : kAppletFooterJoyLeftVertical};
        case kNpadStyleJoyRight:
            return {kDeviceTypeJoyRight, kNpadAttrJoyRight, orientation | kPlusAvailable,
                    horizontal ? kAppletFooterJoyRightHorizontal : kAppletFooterJoyRightVertical};
        default:
            return {kDeviceTypeFullKey, kNpadAttrConnectedWired, kNpadSysPropStandard, kAppletFooterProController};
    }
}

// The style a controller shows up as: the chosen one if the game takes it, or the closest it does take.
u32 ResolveNpadStyle(HostControllerType type, u32 supported) {
    u32 wanted = 0;
    switch (type) {
        case HostControllerType::Pro: wanted = kNpadStyleFullKey; break;
        case HostControllerType::JoyDual: wanted = kNpadStyleJoyDual; break;
        case HostControllerType::JoyLeft: wanted = kNpadStyleJoyLeft; break;
        case HostControllerType::JoyRight: wanted = kNpadStyleJoyRight; break;
        default: break;
    }
    for (const u32 style : {wanted, kNpadStyleFullKey, kNpadStyleJoyDual, kNpadStyleJoyRight, kNpadStyleJoyLeft}) {
        if ((style & supported) != 0) return style;
    }
    return kNpadStyleFullKey;
}

// Plays a full controller on one Joy-Con. The left stick or the D-pad moves, the face buttons go by position.
// Games turn sideways input themselves, so it is reported the way the upright Joy-Con sees it.
HidPadInput ToSingleJoyCon(const HidPadInput& in, bool left, bool horizontal) {
    enum : u32 { A, B, X, Y, StickL, StickR, L, R, ZL, ZR, Plus, Minus, Left, Up, Right, Down };
    constexpr u64 kSideButtons = 0xFULL << 24;
    constexpr i32 kFull = 32767;
    HidPadInput out{};
    out.buttons = in.buttons & kSideButtons;
    const auto map = [&](u32 from, u32 to) {
        if ((in.buttons >> from) & 1u) out.buttons |= 1ULL << to;
    };
    const auto map_face = [&](u32 right, u32 bottom, u32 top, u32 left_button) {
        map(A, right);
        map(B, bottom);
        map(X, top);
        map(Y, left_button);
    };
    const auto held = [&](u32 button) { return static_cast<i32>((in.buttons >> button) & 1u); };

    i32 x = in.lstick_x;
    i32 y = in.lstick_y;
    if (x == 0 && y == 0) {
        x = (held(Right) - held(Left)) * kFull;
        y = (held(Up) - held(Down)) * kFull;
    }
    if (x == 0 && y == 0) {
        x = in.rstick_x;
        y = in.rstick_y;
    }

    map(StickL, left ? StickL : StickR);
    map(StickR, left ? StickL : StickR);
    map(Plus, left ? Minus : Plus);
    map(Minus, left ? Minus : Plus);
    if (horizontal) {
        map(L, left ? 24u : 26u);  // SL
        map(R, left ? 25u : 27u);  // SR
        map(ZL, left ? L : R);
        map(ZR, left ? ZL : ZR);
        if (left) {
            map_face(Down, Left, Right, Up);
        } else {
            map_face(X, A, Y, B);
        }
        const i32 player_x = x;
        x = left ? y : -y;
        y = left ? -player_x : player_x;
    } else {
        map(L, left ? L : R);
        map(R, left ? L : R);
        map(ZL, left ? ZL : ZR);
        map(ZR, left ? ZL : ZR);
        if (left) {
            map_face(Right, Down, Up, Left);
        } else {
            map_face(A, B, X, Y);
        }
    }
    (left ? out.lstick_x : out.rstick_x) = x;
    (left ? out.lstick_y : out.rstick_y) = y;
    return out;
}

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

struct NpadRing {
    u64 offset;
    u32 styles;  // The styles that report through it
};
constexpr std::array<NpadRing, 6> kNpadRings{{
    {kNpadFullKeyRingOff, kNpadStyleFullKey},
    {kNpadHandheldRingOff, kNpadStyleHandheld},
    {kNpadJoyDualRingOff, kNpadStyleJoyDual | kNpadStyleFullKey},
    {kNpadJoyLeftRingOff, kNpadStyleJoyLeft},
    {kNpadJoyRightRingOff, kNpadStyleJoyRight},
    {kNpadSystemExtRingOff, ~0u},
}};

// FullKey, Handheld, JoyDual left and right, JoyLeft, JoyRight
constexpr std::array<u32, 6> kSixAxisRingStyles{
    kNpadStyleFullKey,
    kNpadStyleHandheld,
    kNpadStyleJoyDual | kNpadStyleHandheld,
    kNpadStyleJoyDual | kNpadStyleHandheld,
    kNpadStyleJoyLeft,
    kNpadStyleJoyRight,
};

// Writes one sample to every ring the slot's style reads. Attributes follow the connection state.
// `history` is how many consecutive samples the slot has written since its style last changed.
void AppendNpadSample(KSharedMemory& shmem, u32 idx, u32 style, bool connected, u64 history,
                      HidNpadCommonState state) {
    const u64 base = kHidNpadsOffset + static_cast<u64>(idx) * kHidNpadStride;
    for (const NpadRing& ring : kNpadRings) {
        if ((ring.styles & style) == 0) continue;
        // A Pro Controller also fills the ring of a Joy-Con pair
        const bool as_pair = ring.offset == kNpadJoyDualRingOff;
        const u32 attributes = as_pair ? kNpadAttrJoyDual : DescribeNpadStyle(style, 0).attributes;
        state.attributes = connected ? attributes : 0u;
        AppendLifoSample(shmem, base + ring.offset, state.sampling_number, &state, sizeof(state),
                         std::min(history, kHidLifoMaxCount));
    }
}

// Writes one motion sample to every sensor ring the slot's style reads.
void AppendSixAxisSample(KSharedMemory& shmem, u32 idx, u32 style, bool connected, u64 history,
                         HidSixAxisSensorState state) {
    state.attributes = connected ? 1u : 0u;
    const u64 rings = kHidNpadsOffset + static_cast<u64>(idx) * kHidNpadStride + kNpadSixAxisBaseOff;
    for (u32 ring = 0; ring < kSixAxisRingStyles.size(); ++ring) {
        if ((kSixAxisRingStyles[ring] & style) == 0) continue;
        AppendLifoSample(shmem, rings + ring * sizeof(HidSixAxisRingLifo), state.sampling_number, &state,
                         sizeof(state), std::min(history, kHidLifoMaxCount));
    }
}

// Player 1's vibration device, or nothing for the other players.
// The handle holds the controller style, the npad id and the side, one byte each.
std::optional<std::size_t> VibrationSide(u32 handle) {
    const u32 npad_id = (handle >> 8) & 0xFFu;
    const u32 side = (handle >> 16) & 0xFFu;
    if ((npad_id != 0u && npad_id != 0x20u) || side > 1u) return std::nullopt;
    return side;
}

// The console reports a deflected stick as direction buttons too.
u64 StickDirectionButtons(i32 x, i32 y, u32 first_bit) {
    constexpr i32 kThreshold = 0x4000;
    u64 mask = 0;
    if (x <= -kThreshold) mask |= 1ULL << first_bit;        // Left
    if (y >= kThreshold) mask |= 1ULL << (first_bit + 1);   // Up
    if (x >= kThreshold) mask |= 1ULL << (first_bit + 2);   // Right
    if (y <= -kThreshold) mask |= 1ULL << (first_bit + 3);  // Down
    return mask;
}

void WriteNpadMetadata(KSharedMemory& shmem, u32 idx, u32 style, bool connected, u32 joy_assignment_mode,
                       u32 hold_type) {
    const u64 base = kHidNpadsOffset + static_cast<u64>(idx) * kHidNpadStride;
    HidNpadColorHeader ch{};
    HidNpadTailMeta meta{};
    if (connected) {
        const NpadStyleInfo info = DescribeNpadStyle(style, hold_type);
        ch.style_set = style;
        ch.joy_assignment_mode = style == kNpadStyleHandheld ? 0u : joy_assignment_mode;
        meta.device_type = info.device_type;
        meta.system_properties = info.system_properties;
        meta.battery_level_joy_dual = 4;
        meta.battery_level_joy_left = 4;
        meta.battery_level_joy_right = 4;
        meta.applet_footer_ui_type = info.footer;
    }
    shmem.WriteHost(base, &ch, sizeof(ch));
    shmem.WriteHost(base + kNpadTailMetaOff, &meta, sizeof(meta));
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
        WriteNpadMetadata(shmem, idx, idx == 8u ? kNpadStyleHandheld : kNpadStyleFullKey, connected, 0u,
                          kHoldTypeHorizontal);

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
        : services_(services), palma_event_(KEventPair::Create(false)) {
        for (KEventPair& event : style_update_events_) {
            event = KEventPair::Create(false);
            services_.RegisterHidStyleUpdateEvent(event.writable);
        }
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
            case 204: // PermitVibration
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
                services_.SetSupportedNpadStyles(ctx.req.ReadArgOr<u32>(0, 0x3F));
                return svc_result::kSuccess;
            }
            case 101: {  // GetSupportedNpadStyleSet
                ctx.resp.Push<u32>(services_.SupportedNpadStyles());
                return svc_result::kSuccess;
            }
            case 106: {  // AcquireNpadStyleSetUpdateEventHandle(u32 npad_id, u64 aruid, u64 unknown) -> CopyHandle
                const auto index = NpadIdToIndex(ctx.req.ReadArgOr<u32>(0, 0));
                const KEventPair& event = style_update_events_[index.value_or(0u)];
                event.writable->Signal();
                return ctx.PushCopyHandle(event.readable);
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
            case 68: {  // IsSixAxisSensorFusionEnabled
                ctx.resp.Push<u8>(1);
                return svc_result::kSuccess;
            }
            case 80: {  // GetGyroscopeZeroDriftMode
                ctx.resp.Push<u32>(1);  // Standard
                return svc_result::kSuccess;
            }
            case 82: {  // IsSixAxisSensorAtRest
                ctx.resp.Push<u8>(services_.IsMotionAtRest() ? 1 : 0);
                return svc_result::kSuccess;
            }
            case 200: {  // GetVibrationDeviceInfo -> VibrationDeviceInfo (type, position)
                const u32 side = (ctx.req.ReadArgOr<u32>(0, 0) >> 16) & 0xFFu;
                ctx.resp.Push<u32>(1);                           // LinearResonantActuator
                ctx.resp.Push<u32>(side <= 1u ? side + 1u : 0u);  // Left, Right or None
                return svc_result::kSuccess;
            }
            case 201: {  // SendVibrationValue(VibrationDeviceHandle, VibrationValue, u64 aruid)
                services_.SetVibration(ctx.req.ReadArgOr<u32>(0, 0),
                                       ctx.req.ReadArgOr<HidVibrationValue>(4, HidVibrationValue{}));
                return svc_result::kSuccess;
            }
            case 202: {  // GetActualVibrationValue(VibrationDeviceHandle, u64 aruid) -> VibrationValue
                ctx.resp.Push<HidVibrationValue>(services_.Vibration(ctx.req.ReadArgOr<u32>(0, 0)));
                return svc_result::kSuccess;
            }
            case 206: {  // SendVibrationValues(InPointer handles, InPointer values)
                const std::vector<u8> handles = ctx.ReadInPointer(0);
                const std::vector<u8> values = ctx.ReadInPointer(1);
                const std::size_t count = std::min(handles.size() / sizeof(u32),
                                                   values.size() / sizeof(HidVibrationValue));
                for (std::size_t i = 0; i < count; ++i) {
                    u32 handle = 0;
                    HidVibrationValue value{};
                    std::memcpy(&handle, handles.data() + i * sizeof(handle), sizeof(handle));
                    std::memcpy(&value, values.data() + i * sizeof(value), sizeof(value));
                    services_.SetVibration(handle, value);
                }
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
    // One per npad: games poll them one after another, and a shared one would be cleared by the first.
    std::array<KEventPair, 9> style_update_events_;
    KEventPair palma_event_;
};

}  // namespace

void HorizonServices::WriteNpadSlotLocked(u32 idx, bool connected, u32 joy_assignment_mode, bool write_ring_sample) {
    if (!hid_shmem_ || idx >= npad_connected_.size()) return;
    const u32 style = NpadStyleLocked(idx);
    WriteNpadMetadata(*hid_shmem_, idx, style, connected, joy_assignment_mode, npad_joy_hold_type_);
    if (!write_ring_sample) return;

    HidNpadCommonState state{};
    state.sampling_number = ++hid_sample_counters_[idx];
    AppendNpadSample(*hid_shmem_, idx, style, connected, state.sampling_number - npad_history_start_[idx], state);
    // Rings of other styles only change here, so their older entries are not consecutive samples.
    const u64 base = kHidNpadsOffset + static_cast<u64>(idx) * kHidNpadStride;
    for (const NpadRing& ring : kNpadRings) {
        if ((ring.styles & style) != 0) continue;
        AppendLifoSample(*hid_shmem_, base + ring.offset, state.sampling_number, &state, sizeof(state), 1);
    }
}

u32 HorizonServices::NpadStyleLocked(u32 npad_index) const {
    return npad_index == 8u ? kNpadStyleHandheld : npad_styles_[npad_index];
}

u32 HorizonServices::ConnectedNpadStyle(u32 npad_index) const {
    std::lock_guard lock(hid_mutex_);
    if (npad_index >= npad_connected_.size() || !npad_connected_[npad_index]) return 0;
    return NpadStyleLocked(npad_index);
}

u8 HorizonServices::NpadFooterUiType(u32 npad_index) const {
    std::lock_guard lock(hid_mutex_);
    if (npad_index >= npad_connected_.size() || !npad_connected_[npad_index]) return 0;
    return DescribeNpadStyle(NpadStyleLocked(npad_index), npad_joy_hold_type_).footer;
}

u32 HorizonServices::SupportedNpadStyles() const {
    std::lock_guard lock(hid_mutex_);
    return npad_supported_styles_;
}

void HorizonServices::SetSupportedNpadStyles(u32 styles) {
    bool changed = false;
    {
        std::lock_guard lock(hid_mutex_);
        npad_supported_styles_ = styles;
        changed = UpdateNpadStylesLocked();
    }
    if (!changed) return;
    SignalHidStyleUpdateEvents();
    SignalHidFooterUpdateEvents();
}

bool HorizonServices::UpdateNpadStylesLocked() {
    bool changed = false;
    for (u32 idx = 0; idx < npad_styles_.size(); ++idx) {
        const auto owner = std::find(controller_npads_.begin(), controller_npads_.end(), static_cast<i8>(idx));
        const HostControllerType type = owner == controller_npads_.end()
                                            ? HostControllerType::Automatic
                                            : controller_types_[static_cast<std::size_t>(owner - controller_npads_.begin())];
        const u32 style = ResolveNpadStyle(type, npad_supported_styles_);
        if (style == npad_styles_[idx]) continue;
        npad_styles_[idx] = style;
        changed = true;
        npad_history_start_[idx] = hid_sample_counters_[idx];
        six_axis_history_start_[idx] = hid_six_axis_counters_[idx];
        WriteNpadSlotLocked(idx, npad_connected_[idx], npad_connected_[idx] ? npad_joy_assignment_mode_[idx] : 0u,
                            true);
        if (!hid_shmem_) continue;
        HidSixAxisSensorState still{};
        still.sampling_number = hid_six_axis_counters_[idx];
        AppendSixAxisSample(*hid_shmem_, idx, ~style & ~kNpadStyleHandheld, false, 1, still);
    }
    return changed;
}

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
                if (hid_shmem_) WriteNpadSlotLocked(i, false, 0u, true);
            }
        }
        // The other controllers join again behind the first with their next sample.
        controller_npads_.fill(kNoNpad);
        controller_present_.fill(false);
        controller_npads_[0] = docked ? 0 : 8;
        if (hid_shmem_) {
            WriteNpadSlotLocked(0u, npad_connected_[0], npad_joy_assignment_mode_[0], true);
            WriteNpadSlotLocked(8u, npad_connected_[8], npad_joy_assignment_mode_[8], true);
            WriteNpadConditionLocked(*hid_shmem_, npad_connected_, npad_joy_hold_type_);
        }
    }
    if (changed) {
        SignalHidStyleUpdateEvents();
        SignalHidFooterUpdateEvents();
    }
}

u32 HorizonServices::ControllerAssignment() const {
    std::lock_guard lock(hid_mutex_);
    u32 packed = 0;
    for (u32 c = 0; c < kHostPadPlayers; ++c) {
        packed |= (static_cast<u32>(controller_npads_[c]) & 0xFu) << (c * 4u);
    }
    return packed;
}

void HorizonServices::SetControllerAssignment(u32 packed) {
    if (packed == ControllerAssignment()) return;
    {
        std::lock_guard lock(hid_mutex_);
        std::array<bool, 9> connected{};
        // Controllers that were left out stay out until they are plugged in again or press a new button.
        controller_present_.fill(true);
        controller_buttons_.fill(~0u);
        for (u32 c = 0; c < kHostPadPlayers; ++c) {
            const u32 npad = (packed >> (c * 4u)) & 0xFu;
            const bool valid = npad < connected.size() && !connected[npad];
            controller_npads_[c] = valid ? static_cast<i8>(npad) : kNoNpad;
            if (valid) connected[npad] = true;
        }
        for (u32 npad = 0; npad < connected.size(); ++npad) {
            if (npad_connected_[npad] != connected[npad]) SetNpadConnectedLocked(npad, connected[npad]);
        }
    }
    SignalHidStyleUpdateEvents();
    SignalHidFooterUpdateEvents();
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
        ReleaseNpadLocked(idx);
        if (hid_shmem_) {
            WriteNpadSlotLocked(idx, false, 0u, true);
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
            controller_npads_[0] = static_cast<i8>(default_idx);
            if (hid_shmem_) {
                WriteNpadSlotLocked(default_idx, true, npad_joy_assignment_mode_[default_idx], true);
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
    for (u32 idx = 0; idx < 8u; ++idx) {
        if (npad_connected_[idx]) WriteNpadSlotLocked(idx, true, npad_joy_assignment_mode_[idx], false);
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
            WriteNpadSlotLocked(idx, true, mode, false);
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
                WriteNpadSlotLocked(*idx1, true, 0u, false);
            }
        }
        if (idx2 && (!idx1 || *idx2 != *idx1)) {
            npad_connected_[*idx2] = false;
            ReleaseNpadLocked(*idx2);
            npad_joy_assignment_mode_[*idx2] = 0u;
            if (hid_shmem_) {
                WriteNpadSlotLocked(*idx2, false, 0u, true);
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
        for (i8& npad : controller_npads_) {
            if (npad == static_cast<i8>(*idx1)) {
                npad = static_cast<i8>(*idx2);
            } else if (npad == static_cast<i8>(*idx2)) {
                npad = static_cast<i8>(*idx1);
            }
        }
        std::swap(npad_joy_assignment_mode_[*idx1], npad_joy_assignment_mode_[*idx2]);
        if (hid_shmem_) {
            WriteNpadSlotLocked(*idx1, npad_connected_[*idx1], npad_joy_assignment_mode_[*idx1], true);
            WriteNpadSlotLocked(*idx2, npad_connected_[*idx2], npad_joy_assignment_mode_[*idx2], true);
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
            HidHomeButtonState state{};
            state.sampling_number = ++hid_home_button_counter_;
            state.buttons = 1ULL;  // HOME pressed
            AppendLifoSample(*hid_shmem_, kHidHomeButtonOffset, state.sampling_number, &state, sizeof(state));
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

        HidHomeButtonState state{};
        state.sampling_number = ++hid_home_button_counter_;
        state.buttons = 0ULL;  // HOME released
        AppendLifoSample(*hid_shmem_, kHidHomeButtonOffset, state.sampling_number, &state, sizeof(state));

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

void HorizonServices::SetPadInput(u32 npad_index, const HidPadInput& input) {
    std::lock_guard lock(hid_mutex_);
    AppendPadInputLocked(npad_index, input);
}

void HorizonServices::AppendPadInputLocked(u32 npad_index, const HidPadInput& pad) {
    if (!hid_shmem_ || npad_index >= npad_connected_.size()) return;
    const bool connected = npad_connected_[npad_index];
    const u32 style = NpadStyleLocked(npad_index);
    // A real Joy-Con already reports its buttons the way games expect them.
    const bool single = !pad.single_joy_con && (style == kNpadStyleJoyLeft || style == kNpadStyleJoyRight);
    const HidPadInput input =
        single ? ToSingleJoyCon(pad, style == kNpadStyleJoyLeft, npad_joy_hold_type_ == kHoldTypeHorizontal) : pad;
    HidNpadCommonState state{};
    state.sampling_number = ++hid_sample_counters_[npad_index];
    state.buttons = input.buttons | StickDirectionButtons(input.lstick_x, input.lstick_y, 16) |
                    StickDirectionButtons(input.rstick_x, input.rstick_y, 20);
    state.lstick_x = input.lstick_x;
    state.lstick_y = input.lstick_y;
    state.rstick_x = input.rstick_x;
    state.rstick_y = input.rstick_y;
    AppendNpadSample(*hid_shmem_, npad_index, style, connected,
                     state.sampling_number - npad_history_start_[npad_index], state);
}

void HorizonServices::ReleaseNpadLocked(u32 npad_index) {
    for (i8& npad : controller_npads_) {
        if (npad == static_cast<i8>(npad_index)) npad = kNoNpad;
    }
}

void HorizonServices::SetNpadConnectedLocked(u32 npad_index, bool connected) {
    npad_connected_[npad_index] = connected;
    if (!hid_shmem_) return;
    WriteNpadSlotLocked(npad_index, connected, connected ? npad_joy_assignment_mode_[npad_index] : 0u, !connected);
    WriteNpadConditionLocked(*hid_shmem_, npad_connected_, npad_joy_hold_type_);
}

bool HorizonServices::JoinFreeNpadLocked(u32 controller) {
    for (u32 npad = 0; npad < 8u; ++npad) {
        const bool taken = std::find(controller_npads_.begin(), controller_npads_.end(),
                                     static_cast<i8>(npad)) != controller_npads_.end();
        if (taken) continue;
        controller_npads_[controller] = static_cast<i8>(npad);
        SetNpadConnectedLocked(npad, true);
        return true;
    }
    return false;
}

bool HorizonServices::WantsToJoinLocked(u32 controller, u32 buttons) const {
    const auto holds = [buttons](u32 mask) { return (buttons & mask) == mask; };
    if (!lr_assignment_mode_) return buttons != 0 && controller_buttons_[controller] == 0;
    if (holds((1u << 6) | (1u << 7))) return true;  // L + R
    if (!assign_single_sl_sr_) return false;
    return holds((1u << 24) | (1u << 25)) || holds((1u << 26) | (1u << 27));  // SL + SR of one side
}

bool HorizonServices::UpdateControllerLocked(u32 controller, const HostPadState& pad) {
    // The first controller also stands for the keyboard and the touch controls, so it never leaves.
    const bool present = controller == 0 || (pad.flags & 1u) != 0;
    const bool was_present = std::exchange(controller_present_[controller], present);
    i8& npad = controller_npads_[controller];
    bool changed = false;
    if (!present) {
        if (npad != kNoNpad) {
            SetNpadConnectedLocked(static_cast<u32>(npad), false);
            npad = kNoNpad;
            changed = true;
        }
    } else if (npad == 8 && lr_assignment_mode_ && WantsToJoinLocked(controller, pad.buttons)) {
        // Taken off the console to play wirelessly.
        SetNpadConnectedLocked(8u, false);
        npad = kNoNpad;
        JoinFreeNpadLocked(controller);
        changed = true;
    } else if (npad == kNoNpad) {
        const bool plugged_in = controller != 0 && !was_present && !lr_assignment_mode_;
        if (plugged_in || WantsToJoinLocked(controller, pad.buttons)) changed = JoinFreeNpadLocked(controller);
    }
    controller_buttons_[controller] = pad.buttons;
    return changed;
}

void HorizonServices::PublishPadStates(const HostPadStates& states) {
    bool changed = false;
    {
        std::lock_guard lock(hid_mutex_);
        if (!hid_shmem_) return;
        for (u32 c = 0; c < kHostPadPlayers; ++c) {
            const auto type = static_cast<HostControllerType>((states[c].flags >> 4) & 7u);
            if (type != HostControllerType::Unchanged) controller_types_[c] = type;
            changed |= UpdateControllerLocked(c, states[c]);
        }
        changed |= UpdateNpadStylesLocked();
        for (u32 c = 0; c < kHostPadPlayers; ++c) {
            const HostPadState& pad = states[c];
            const i8 npad = controller_npads_[c];
            if (npad == kNoNpad) continue;
            AppendPadInputLocked(static_cast<u32>(npad),
                                 HidPadInput{pad.buttons, pad.lstick_x, pad.lstick_y, pad.rstick_x, pad.rstick_y,
                                             (pad.flags & kHostPadSingleJoyCon) != 0});
        }
    }
    if (changed) {
        SignalHidStyleUpdateEvents();
        SignalHidFooterUpdateEvents();
    }

    // Sensors keep reporting while nothing moves them, or when the controller has none.
    std::lock_guard lock(hid_mutex_);
    if (!hid_shmem_) return;
    if (hid_motion_frames_ > 0) {
        --hid_motion_frames_;
        return;
    }
    hid_motion_.angular_velocity.fill(0.0f);
    hid_motion_.delta_seconds = 1.0f / 60.0f;
    AppendMotionLocked();
}

void HorizonServices::PublishMotion(const HostMotionState& state) {
    constexpr u32 kKeepFrames = 30;
    std::lock_guard lock(hid_mutex_);
    if (!hid_shmem_) return;
    hid_motion_ = state;
    hid_motion_frames_ = kKeepFrames;
    AppendMotionLocked();
}

void HorizonServices::AppendMotionLocked() {
    HidSixAxisSensorState state{};
    state.delta_time = static_cast<u64>(static_cast<f64>(hid_motion_.delta_seconds) * 1e9);
    std::copy(hid_motion_.acceleration.begin(), hid_motion_.acceleration.end(), state.acceleration);
    std::copy(hid_motion_.angular_velocity.begin(), hid_motion_.angular_velocity.end(), state.angular_velocity);
    std::copy(hid_motion_.angle.begin(), hid_motion_.angle.end(), state.angle);
    std::copy(hid_motion_.direction.begin(), hid_motion_.direction.end(), state.direction);
    // Only the first controller has sensors.
    for (u32 idx = 0; idx < npad_connected_.size(); ++idx) {
        if (idx != 0u && idx != 8u && static_cast<i8>(idx) != controller_npads_[0]) continue;
        const auto owner = std::find(controller_npads_.begin(), controller_npads_.end(), static_cast<i8>(idx));
        if (owner != controller_npads_.end() && owner != controller_npads_.begin()) continue;
        state.sampling_number = ++hid_six_axis_counters_[idx];
        AppendSixAxisSample(*hid_shmem_, idx, NpadStyleLocked(idx), npad_connected_[idx],
                            state.sampling_number - six_axis_history_start_[idx], state);
    }
}

bool HorizonServices::IsMotionAtRest() const {
    constexpr f32 kRestTurnsPerSecond = 0.01f;
    std::lock_guard lock(hid_mutex_);
    const auto& speed = hid_motion_.angular_velocity;
    return std::all_of(speed.begin(), speed.end(),
                       [](f32 v) { return v < kRestTurnsPerSecond && v > -kRestTurnsPerSecond; });
}

void HorizonServices::SetVibration(u32 device_handle, const HidVibrationValue& value) {
    const auto side = VibrationSide(device_handle);
    if (!side) return;
    std::lock_guard lock(hid_vibration_mutex_);
    HidVibrationSlot& slot = hid_vibration_[*side];
    slot.current = value;
    if (!slot.has_peak || value.Strength() > slot.peak.Strength()) slot.peak = value;
    slot.has_peak = true;
}

HidVibrationValue HorizonServices::Vibration(u32 device_handle) const {
    const auto side = VibrationSide(device_handle);
    if (!side) return {};
    std::lock_guard lock(hid_vibration_mutex_);
    return hid_vibration_[*side].current;
}

std::array<HidVibrationValue, 2> HorizonServices::TakeVibration() {
    std::array<HidVibrationValue, 2> out{};
    bool active = false;
    {
        std::lock_guard lock(hid_vibration_mutex_);
        for (std::size_t side = 0; side < out.size(); ++side) {
            HidVibrationSlot& slot = hid_vibration_[side];
            out[side] = slot.has_peak ? slot.peak : slot.current;
            slot.has_peak = false;
            active = active || out[side].Strength() > 0.0f;
        }
    }
    if (!active) return out;
    const f32 volume = std::clamp(SnapshotSystemSettings().vibration_master_volume, 0.0f, 1.0f);
    for (HidVibrationValue& value : out) {
        value.amplitude_low *= volume;
        value.amplitude_high *= volume;
    }
    return out;
}

void HorizonServices::SetTouchInput(bool active, u32 x, u32 y) {
    if (!hid_shmem_) return;
    std::lock_guard lock(hid_mutex_);

    x = std::min<u32>(x, 1279u);
    y = std::min<u32>(y, 719u);

    auto push_touch_sample = [&](bool has_touch, u32 attr, u32 tx, u32 ty) {
        const u64 sample = ++hid_touch_sample_counter_;
        HidTouchScreenState state{};
        state.sampling_number = sample;
        if (has_touch) {
            state.count = 1;
            state.touches[0].delta_time = sample;
            state.touches[0].attribute = attr;
            state.touches[0].finger_id = 0;
            state.touches[0].x = tx;
            state.touches[0].y = ty;
            state.touches[0].diameter_x = 16;
            state.touches[0].diameter_y = 16;
            state.touches[0].rotation_angle = 0;
        } else {
            state.count = 0;
        }

        AppendLifoSample(*hid_shmem_, kHidTouchScreenOffset, sample, &state, sizeof(state));
    };

    auto push_gesture_event = [&](u32 type, u32 attrs, i32 gx, i32 gy,
                                  i32 dx, i32 dy, f32 vx, f32 vy, bool with_point) {
        const u64 event_num = ++hid_gesture_event_counter_;
        HidGestureState state{};
        state.event_number = event_num;
        state.context_number = hid_gesture_context_counter_;
        state.type = type;
        state.attributes = attrs;
        state.x = gx;
        state.y = gy;
        state.delta_x = dx;
        state.delta_y = dy;
        state.velocity_x = vx;
        state.velocity_y = vy;
        if (with_point) {
            state.point_count = 1;
            state.points[0] = HidGesturePoint{gx, gy};
        }

        AppendLifoSample(*hid_shmem_, kHidGestureOffset, event_num, &state, sizeof(state));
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
