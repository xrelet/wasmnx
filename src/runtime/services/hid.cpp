#include "runtime/services/services.hpp"

#include <cstring>

namespace wasmnx::runtime {

namespace {

// Exact Switch HID SharedMemory structures (0x40000 bytes)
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
    u32 attributes = 0;  // bit 0 = IsConnected, bit 1 = IsWired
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

struct HidNpadColorHeader {
    u32 style_set = 0;
    u32 joy_assignment_mode = 0;
    u32 fullkey_color_attr = 0;
    u32 fullkey_body_color = 0xFF2D2D2Du;
    u32 fullkey_button_color = 0xFFE6E6E6u;
    u32 joy_color_attr = 0;
    u32 joy_left_body = 0xFFFF3C28u;
    u32 joy_left_btn = 0xFF1E0A0Au;
    u32 joy_right_body = 0xFF0AB9E6u;
    u32 joy_right_btn = 0xFF001E1Eu;
};
static_assert(sizeof(HidNpadColorHeader) == 0x28);

constexpr u64 kHidDebugPadOffset    = 0x00000;
constexpr u64 kHidTouchScreenOffset = 0x00400;
constexpr u64 kHidMouseOffset       = 0x03400;
constexpr u64 kHidKeyboardOffset    = 0x03800;
constexpr u64 kHidNpadsOffset       = 0x09A00;
constexpr u64 kHidNpadStride        = 0x05000;
constexpr u64 kHidGestureOffset     = 0x3BA00;
constexpr u64 kHidNpadSysExtOffset  = 0x3E200;  // FW 18+/20+ NpadSystemCommonState (+0x08 hold_type, +0x0C valid=1)

constexpr u64 kNpadFullKeyRingOff   = 0x028;
constexpr u64 kNpadHandheldRingOff  = 0x028 + sizeof(HidNpadRingLifo);      // 0x378
constexpr u64 kNpadJoyDualRingOff   = 0x028 + sizeof(HidNpadRingLifo) * 2;  // 0x6C8

void InitHidSharedMemory(KSharedMemory& shmem) {
    HidRingLifoHeader hdr{};
    hdr.buffer_count = 17;
    hdr.tail = 0;
    hdr.count = 1;

    shmem.WriteHost(kHidDebugPadOffset, &hdr, sizeof(hdr));
    shmem.WriteHost(kHidTouchScreenOffset, &hdr, sizeof(hdr));
    shmem.WriteHost(kHidMouseOffset, &hdr, sizeof(hdr));
    shmem.WriteHost(kHidKeyboardOffset, &hdr, sizeof(hdr));
    shmem.WriteHost(kHidGestureOffset, &hdr, sizeof(hdr));

    // FW 18+/20+ NpadSystemCommonState at 0x3E200 (+0x08 = hold_type/mode, +0x0C = is_valid = 1)
    {
        std::array<u8, 0x10> npad_sys_ext{};
        npad_sys_ext[0x0C] = 1;
        shmem.WriteHost(kHidNpadSysExtOffset, npad_sys_ext.data(), npad_sys_ext.size());
    }

    // Initialize Player 1 (index 0, FullKey/ProController) and Handheld (index 8) as connected!
    for (u32 idx = 0; idx < 10; ++idx) {
        u64 base = kHidNpadsOffset + static_cast<u64>(idx) * kHidNpadStride;
        HidNpadColorHeader ch{};
        if (idx == 0) {
            ch.style_set = 1u << 0;  // NpadStyleFullKey (Pro Controller)
        } else if (idx == 8) {
            ch.style_set = 1u << 1;  // NpadStyleHandheld
        }
        shmem.WriteHost(base, &ch, sizeof(ch));

        HidNpadRingLifo ring{};
        ring.header.buffer_count = 17;
        ring.header.tail = 0;
        ring.header.count = 1;
        if (idx == 0 || idx == 8) {
            ring.entries[0].sampling_number = 1;
            ring.entries[0].state.sampling_number = 1;
            ring.entries[0].state.attributes = 0x3u;  // IsConnected | IsWired
        }
        shmem.WriteHost(base + kNpadFullKeyRingOff, &ring, sizeof(ring));
        shmem.WriteHost(base + kNpadHandheldRingOff, &ring, sizeof(ring));
        shmem.WriteHost(base + kNpadJoyDualRingOff, &ring, sizeof(ring));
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
          style_update_event_(KEventPair::Create(false)) {}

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
            case 107: // DisconnectNpad
            case 109: // ActivateNpadWithRevision
            case 120: // SetNpadJoyHoldType
            case 122: // SetNpadJoyAssignmentModeSingleByDefault
            case 123: // SetNpadJoyAssignmentModeSingle
            case 124: // SetNpadJoyAssignmentModeDual
            case 125: // MergeSingleJoyAsDualJoy
            case 126: // StartLrAssignmentMode
            case 127: // StopLrAssignmentMode
            case 128: // SetNpadHandheldActivationMode
            case 130: // SwapNpadAssignment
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
                return ctx.PushCopyHandle(style_update_event_.readable);
            }
            case 108: {  // GetPlayerLedPattern
                ctx.resp.Push<u64>(1);
                return svc_result::kSuccess;
            }
            case 121: {  // GetNpadJoyHoldType
                ctx.resp.Push<u64>(joy_hold_type_);
                return svc_result::kSuccess;
            }
            case 129: {  // GetNpadHandheldActivationMode
                ctx.resp.Push<i64>(0);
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
    u64 joy_hold_type_ = 0;
    KEventPair style_update_event_;
};

}  // namespace

void HorizonServices::SetPadInput(u32 controller_index, const HidPadInput& input) {
    if (!hid_shmem_ || controller_index >= 10) return;
    std::lock_guard lock(hid_mutex_);

    u64 sample = ++hid_sample_counters_[controller_index];
    u64 tail = sample % 17;
    u64 count = std::min<u64>(sample + 1, 17);

    HidAtomicNpadState entry{};
    entry.sampling_number = sample;
    entry.state.sampling_number = sample;
    entry.state.buttons = input.buttons;
    entry.state.lstick_x = input.lstick_x;
    entry.state.lstick_y = input.lstick_y;
    entry.state.rstick_x = input.rstick_x;
    entry.state.rstick_y = input.rstick_y;
    entry.state.attributes = 0x3u;  // IsConnected | IsWired

    HidRingLifoHeader hdr{};
    hdr.buffer_count = 17;
    hdr.tail = tail;
    hdr.count = count;

    u64 npad_base = kHidNpadsOffset + static_cast<u64>(controller_index) * kHidNpadStride;
    u64 ring_off = (controller_index == 8) ? kNpadHandheldRingOff : kNpadFullKeyRingOff;

    hid_shmem_->WriteHost(npad_base + ring_off + sizeof(HidRingLifoHeader) + tail * sizeof(HidAtomicNpadState),
                          &entry, sizeof(entry));
    hid_shmem_->WriteHost(npad_base + ring_off, &hdr, sizeof(hdr));
}

void RegisterHidService(HorizonKernel& kernel, HorizonServices& services) {
    if (services.HidSharedMemory()) {
        InitHidSharedMemory(*services.HidSharedMemory());
    }
    kernel.RegisterService("hid", [&services]() {
        return std::make_shared<HidServerService>(services);
    });
}

}  // namespace wasmnx::runtime
