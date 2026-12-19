#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <span>

#include "common/types.hpp"

namespace wasmnx::video {

// Tegra Host1x Class IDs
enum class Host1xClassId : u32 {
    Host1x = 0x01,
    Mpeg   = 0x20,
    Nvenc  = 0x21,
    Vi     = 0x30,
    Vic    = 0x5D,
    Gr3d   = 0x60,
    Gpu    = 0x61,
    Nvjpg  = 0xC0,
    Tsec   = 0xE0,
    Nvdec  = 0xF0,
};

// Host1x CDMA command buffer opcodes (top 4 bits of command word)
enum class Host1xOpCode : u32 {
    SetClass = 0x0,
    Incr     = 0x1,
    NonIncr  = 0x2,
    Mask     = 0x3,
    Imm      = 0x4,
    Restart  = 0x5,
    Gather   = 0x6,
    SetStrmId = 0x7,
    SetAppId  = 0x8,
    SetPyld   = 0x9,
    IncrW     = 0xA,
    NonIncrW  = 0xB,
    GatherW   = 0xC,
    RestartW  = 0xD,
    Extend    = 0xE,
};

// Simple register-sink interface for Host1x engines (NVDEC, VIC)
class IHost1xEngine {
public:
    virtual ~IHost1xEngine() = default;
    virtual void WriteRegister(u32 byte_offset, u32 value) = 0;
};

// Host1x Gather command processor + THI router + hardware syncpoint table
class Host1xDevice {
public:
    static constexpr u32 kMaxSyncpoints = 192;
    static constexpr u32 kVBlank0Syncpt = 26;
    static constexpr u32 kVBlank1Syncpt = 27;

    Host1xDevice();

    void RegisterEngine(Host1xClassId class_id, IHost1xEngine* engine);

    // Parse and execute a Host1x gather word stream (SETCL/INCR/NONINCR/MASK/IMM/EXTEND)
    void ParseAndExecuteGathers(std::span<const u32> words);

    // Syncpoint operations
    u32 AllocateSyncpoint(bool client_managed = false);
    u32 GetOrAllocateModuleSyncpoint(u32 module_slot);
    u32 IncrementSyncpt(u32 id, u32 count = 1);
    u32 IncrementSyncptMax(u32 id, u32 count);
    void AdvanceMinToMax(u32 id);
    u32 SyncptRead(u32 id) const;
    u32 SyncptReadMax(u32 id) const;
    bool SyncptWait(u32 id, u32 threshold, u32& out_value);

private:
    void StepWord(u32 word);
    void DispatchClassWrite(u32 reg_word_offset, u32 data);

    // THI / Host1x word offsets
    static constexpr u32 kThiIncrSyncptWord  = 0x00u;  // byte 0x00
    static constexpr u32 kThiMethod0Word     = 0x10u;  // byte 0x40
    static constexpr u32 kThiMethod1Word     = 0x11u;  // byte 0x44
    static constexpr u32 kHost1xPayload32    = 0x4Eu;  // byte 0x138
    static constexpr u32 kHost1xWaitSyncpt32 = 0x50u;  // byte 0x140

    IHost1xEngine* nvdec_engine_ = nullptr;
    IHost1xEngine* vic_engine_ = nullptr;

    // CDMA parser state
    Host1xClassId active_class_ = Host1xClassId::Host1x;
    u32 pending_count_ = 0;
    u32 pending_mask_ = 0;
    u32 current_offset_ = 0;
    bool incrementing_ = false;
    bool waiting_wide_count_ = false;

    // Per-engine THI Method0 latches & Host1x syncpt wait payload
    u32 nvdec_method0_ = 0;
    u32 vic_method0_ = 0;
    u32 host1x_syncpt_payload32_ = 0;

    // Hardware syncpoint state
    std::array<u32, kMaxSyncpoints> syncpt_min_{};
    std::array<u32, kMaxSyncpoints> syncpt_max_{};
    std::array<bool, kMaxSyncpoints> syncpt_allocated_{};
    std::array<u32, 32> module_syncpoints_{};
};

}  // namespace wasmnx::video
