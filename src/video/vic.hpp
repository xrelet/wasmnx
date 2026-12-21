#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>

#include "common/types.hpp"
#include "video/host1x.hpp"
#include "video/nvmap.hpp"

namespace wasmnx::video {

// Tegra X1 VIC PixelFormat values
enum class VicPixelFormat : u32 {
    A8             = 0,
    A8B8G8R8       = 31,
    A8R8G8B8       = 32,
    B8G8R8A8       = 33,
    R8G8B8A8       = 34,
    X8B8G8R8       = 35,
    X8R8G8B8       = 36,
    B8G8R8X8       = 37,
    R8G8B8X8       = 38,
    Y8___U8V8_N420 = 67,
    Y8___V8U8_N420 = 68,
};

struct VicPlaneOffsets {
    u32 luma_offset = 0;
    u32 chroma_u_offset = 0;
    u32 chroma_v_offset = 0;
};
static_assert(sizeof(VicPlaneOffsets) == 12);

// Tegra X1 VIC register block
struct VicRegisters {
    std::array<u32, 64> reserved_0{};
    u32 nop = 0;                                                         // 0x100
    std::array<u32, 15> reserved_104{};
    u32 pm_trigger = 0;                                                  // 0x140
    std::array<u32, 47> reserved_144{};
    u32 set_application_id = 0;                                          // 0x200
    u32 set_watchdog_timer = 0;                                          // 0x204
    std::array<u32, 14> reserved_208{};
    u32 semaphore_a = 0;                                                 // 0x240
    u32 semaphore_b = 0;                                                 // 0x244
    u32 semaphore_c = 0;                                                 // 0x248
    u32 ctx_save_area = 0;                                               // 0x24C
    u32 ctx_switch = 0;                                                  // 0x250
    std::array<u32, 43> reserved_254{};
    u32 execute = 0;                                                     // 0x300
    u32 semaphore_d = 0;                                                 // 0x304
    std::array<u32, 62> reserved_308{};
    std::array<std::array<VicPlaneOffsets, 8>, 8> set_surface_slot{};    // 0x400..0x6FF
    u32 set_picture_index = 0;                                           // 0x700
    u32 set_control_params = 0;                                          // 0x704
    u32 set_config_struct_offset = 0;                                    // 0x708
    u32 set_filter_struct_offset = 0;                                    // 0x70C
    u32 set_palette_offset = 0;                                          // 0x710
    u32 set_hist_offset = 0;                                             // 0x714
    u32 set_context_id = 0;                                              // 0x718
    u32 set_fce_ucode_size = 0;                                          // 0x71C
    VicPlaneOffsets set_output_surface{};                                // 0x720..0x72B
    u32 set_fce_ucode_offset = 0;                                        // 0x72C
    std::array<u32, 4> reserved_730{};
    std::array<u32, 8> set_slot_context_id{};                            // 0x740
    std::array<u32, 8> set_comp_tag_buffer_offset{};                     // 0x760
    std::array<u32, 8> set_history_buffer_offset{};                      // 0x780
};

static_assert(offsetof(VicRegisters, execute) == 0x300);
static_assert(offsetof(VicRegisters, set_surface_slot) == 0x400);
static_assert(offsetof(VicRegisters, set_config_struct_offset) == 0x708);
static_assert(offsetof(VicRegisters, set_output_surface) == 0x720);

// ---- Tegra X1 VIC ConfigStruct binary layout ----
struct VicPipeConfig {
    u64 word0 = 0;
    u64 word1 = 0;
};
static_assert(sizeof(VicPipeConfig) == 0x10);

struct VicOutputConfig {
    u64 word0 = 0;
    u64 word1 = 0;

    bool OutputFlipX() const     { return (word0 & (1ULL << 48)) != 0; }
    bool OutputFlipY() const     { return (word0 & (1ULL << 49)) != 0; }
    bool OutputTranspose() const { return (word0 & (1ULL << 50)) != 0; }

    u32 TargetRectLeft() const   { return static_cast<u32>((word1 >> 0) & 0x3FFFu); }
    u32 TargetRectRight() const  { return static_cast<u32>((word1 >> 16) & 0x3FFFu); }
    u32 TargetRectTop() const    { return static_cast<u32>((word1 >> 32) & 0x3FFFu); }
    u32 TargetRectBottom() const { return static_cast<u32>((word1 >> 48) & 0x3FFFu); }
};
static_assert(sizeof(VicOutputConfig) == 0x10);

struct VicOutputSurfaceConfig {
    u64 word0 = 0;
    u64 word1 = 0;

    VicPixelFormat OutPixelFormat() const { return static_cast<VicPixelFormat>(word0 & 0x7Fu); }
    u32 OutBlkKind() const                { return static_cast<u32>((word0 >> 11) & 0xFu); }
    u32 OutBlkHeight() const              { return static_cast<u32>((word0 >> 15) & 0xFu); }
    u32 OutSurfaceWidth() const           { return static_cast<u32>((word0 >> 32) & 0x3FFFu); }
    u32 OutSurfaceHeight() const          { return static_cast<u32>((word0 >> 46) & 0x3FFFu); }
    u32 OutLumaWidth() const              { return static_cast<u32>((word1 >> 0) & 0x3FFFu); }
    u32 OutLumaHeight() const             { return static_cast<u32>((word1 >> 14) & 0x3FFFu); }
    u32 OutChromaWidth() const            { return static_cast<u32>((word1 >> 32) & 0x3FFFu); }
    u32 OutChromaHeight() const           { return static_cast<u32>((word1 >> 46) & 0x3FFFu); }
};
static_assert(sizeof(VicOutputSurfaceConfig) == 0x10);

struct VicMatrixStruct {
    std::array<u64, 4> words{};
};
static_assert(sizeof(VicMatrixStruct) == 0x20);

struct VicClearRectStruct {
    u64 word0 = 0;
    u64 word1 = 0;
};
static_assert(sizeof(VicClearRectStruct) == 0x10);

struct VicSlotConfig {
    u64 word0 = 0;
    u64 word1 = 0;
    u64 word2 = 0;
    u64 word3 = 0;
    u64 word4 = 0;
    u64 word5 = 0;
    u64 word6 = 0;
    u64 word7 = 0;

    bool SlotEnable() const       { return (word0 & 1ULL) != 0; }
    u32  FrameFormat() const      { return static_cast<u32>((word0 >> 16) & 0xFu); }
    u32  SourceRectLeft() const   { return static_cast<u32>((word4 >> 0) & 0x3FFFFFFFu); }
    u32  SourceRectRight() const  { return static_cast<u32>((word4 >> 32) & 0x3FFFFFFFu); }
    u32  SourceRectTop() const    { return static_cast<u32>((word5 >> 0) & 0x3FFFFFFFu); }
    u32  SourceRectBottom() const { return static_cast<u32>((word5 >> 32) & 0x3FFFFFFFu); }
    u32  DstRectLeft() const      { return static_cast<u32>((word6 >> 0) & 0x3FFFu); }
    u32  DstRectRight() const     { return static_cast<u32>((word6 >> 16) & 0x3FFFu); }
    u32  DstRectTop() const       { return static_cast<u32>((word6 >> 32) & 0x3FFFu); }
    u32  DstRectBottom() const    { return static_cast<u32>((word6 >> 48) & 0x3FFFu); }
};
static_assert(sizeof(VicSlotConfig) == 0x40);

struct VicSlotSurfaceConfig {
    u64 word0 = 0;
    u64 word1 = 0;

    VicPixelFormat SlotPixelFormat() const { return static_cast<VicPixelFormat>(word0 & 0x7Fu); }
    u32 SlotBlkKind() const                { return static_cast<u32>((word0 >> 11) & 0xFu); }
    u32 SlotBlkHeight() const              { return static_cast<u32>((word0 >> 15) & 0xFu); }
    u32 SlotSurfaceWidth() const           { return static_cast<u32>((word0 >> 32) & 0x3FFFu); }
    u32 SlotSurfaceHeight() const          { return static_cast<u32>((word0 >> 46) & 0x3FFFu); }
    u32 SlotLumaWidth() const              { return static_cast<u32>((word1 >> 0) & 0x3FFFu); }
    u32 SlotLumaHeight() const             { return static_cast<u32>((word1 >> 14) & 0x3FFFu); }
    u32 SlotChromaWidth() const            { return static_cast<u32>((word1 >> 32) & 0x3FFFu); }
    u32 SlotChromaHeight() const           { return static_cast<u32>((word1 >> 46) & 0x3FFFu); }
};
static_assert(sizeof(VicSlotSurfaceConfig) == 0x10);

struct VicLumaKeyStruct {
    u64 word0 = 0;
    u64 word1 = 0;
};
static_assert(sizeof(VicLumaKeyStruct) == 0x10);

struct VicBlendingSlotStruct {
    u64 word0 = 0;
    u64 word1 = 0;
};
static_assert(sizeof(VicBlendingSlotStruct) == 0x10);

struct VicSlotStruct {
    VicSlotConfig slot_config{};
    VicSlotSurfaceConfig slot_surface_config{};
    VicLumaKeyStruct luma_key_struct{};
    VicMatrixStruct color_matrix_struct{};
    VicMatrixStruct gamut_matrix_struct{};
    VicBlendingSlotStruct blending_slot_struct{};
};
static_assert(sizeof(VicSlotStruct) == 0xB0);

struct VicConfigStruct {
    VicPipeConfig pipe_config{};
    VicOutputConfig output_config{};
    VicOutputSurfaceConfig output_surface_config{};
    VicMatrixStruct out_color_matrix{};
    std::array<VicClearRectStruct, 4> clear_rects{};
    std::array<VicSlotStruct, 8> slots{};
};

static_assert(offsetof(VicConfigStruct, output_config) == 0x010);
static_assert(offsetof(VicConfigStruct, output_surface_config) == 0x020);
static_assert(offsetof(VicConfigStruct, slots) == 0x090);
static_assert(sizeof(VicConfigStruct) == 0x610);

struct VicBlitJob {
    u64 src_surface_key = 0;
    VAddr src_luma_va = 0;
    VAddr src_chroma_va = 0;
    u32 src_width = 0;
    u32 src_height = 0;
    u32 crop_x = 0;
    u32 crop_y = 0;
    u32 crop_w = 0;
    u32 crop_h = 0;
    VAddr dst_luma_va = 0;
    VAddr dst_chroma_va = 0;
    u32 dst_tex_id = 0;
    u32 dst_width = 0;
    u32 dst_height = 0;
    u32 dst_stride = 0;
    u32 dst_chroma_stride = 0;
    u32 dst_pixel_format = 0;
    bool dst_block_linear = false;
    u32 dst_gob_height_log2 = 0;
};

// Tegra VIC Host1x engine
class VicDevice final : public IHost1xEngine {
public:
    using EmitBlitJobFn = std::function<void(VicBlitJob&&)>;

    VicDevice(DeviceMemoryMapper& mapper, EmitBlitJobFn emit_cb);

    void WriteRegister(u32 byte_offset, u32 value) override;
    const VicRegisters& Registers() const { return regs_; }

private:
    void Execute();

    DeviceMemoryMapper& mapper_;
    EmitBlitJobFn emit_cb_;
    VicRegisters regs_{};
};

}  // namespace wasmnx::video
