#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <span>
#include <string>
#include <vector>

#include "common/types.hpp"
#include "video/host1x.hpp"
#include "video/nvmap.hpp"

namespace wasmnx::video {

enum class VideoCodec : u32 {
    Unknown = 0,
    H264    = 1,
    Vp8     = 2,
};

// Tegra X1 NVDEC ApplicationId values
enum class NvdecApplicationId : u32 {
    Mpeg       = 1,
    Vc1        = 2,
    H264       = 3,
    Mpeg4      = 4,
    Vp8        = 5,
    Hevc       = 7,
    Vp9        = 9,
    HevcParser = 12,
};

// Tegra X1 NVDEC register file
struct NvdecRegisters {
    std::array<u32, 64> reserved_0{};
    u32 nop = 0;                                        // 0x100
    std::array<u32, 63> reserved_104{};
    u32 set_application_id = 0;                         // 0x200
    u32 set_watchdog_timer = 0;                         // 0x204
    std::array<u32, 14> reserved_208{};
    u32 semaphore_a = 0;                                // 0x240
    u32 semaphore_b = 0;                                // 0x244
    u32 semaphore_c = 0;                                // 0x248
    u32 ctx_save_area = 0;                              // 0x24C
    std::array<u32, 44> reserved_250{};
    u32 execute = 0;                                    // 0x300
    u32 semaphore_d = 0;                                // 0x304
    std::array<u32, 62> reserved_308{};
    u32 set_control_params = 0;                         // 0x400
    u32 set_drv_pic_setup_offset = 0;                   // 0x404
    u32 set_in_buf_base_offset = 0;                     // 0x408
    u32 set_picture_index = 0;                          // 0x40C
    u32 set_slice_offsets_buf_offset = 0;               // 0x410
    u32 set_coloc_data_offset = 0;                      // 0x414
    u32 set_history_offset = 0;                         // 0x418
    u32 set_display_buf_size = 0;                       // 0x41C
    u32 set_histogram_offset = 0;                       // 0x420
    u32 set_nvdec_status_offset = 0;                    // 0x424
    u32 set_display_buf_luma_offset = 0;                // 0x428
    u32 set_display_buf_chroma_offset = 0;              // 0x42C
    std::array<u32, 17> set_picture_luma_offset{};      // 0x430
    std::array<u32, 17> set_picture_chroma_offset{};    // 0x474
    u32 set_pic_scratch_buf_offset = 0;                 // 0x4B8
    u32 set_external_mv_buffer_offset = 0;              // 0x4BC
    u32 set_crypto_data0_offset = 0;                    // 0x4C0
    u32 set_crypto_data1_offset = 0;                    // 0x4C4
    std::array<u32, 14> unknown_4c8{};
    u32 h264_set_mb_hist_buf_offset = 0;                // 0x500
    std::array<u32, 15> unknown_504{};
    u32 vp8_set_prob_data_offset = 0;                   // 0x540
    u32 vp8_set_header_partition_buf_base_offset = 0;   // 0x544
    std::array<u32, 14> unknown_548{};
    u32 hevc_set_scaling_list_offset = 0;               // 0x580
    u32 hevc_set_tile_sizes_offset = 0;                 // 0x584
    u32 hevc_set_filter_buffer_offset = 0;              // 0x588
    u32 hevc_set_sao_buffer_offset = 0;                 // 0x58C
    u32 hevc_set_slice_info_buffer_offset = 0;          // 0x590
    u32 hevc_set_slice_group_index = 0;                 // 0x594
    std::array<u32, 10> unknown_598{};
    u32 vp9_set_prob_tab_buf_offset = 0;                // 0x5C0
    u32 vp9_set_ctx_counter_buf_offset = 0;             // 0x5C4
    u32 vp9_set_segment_read_buf_offset = 0;            // 0x5C8
    u32 vp9_set_segment_write_buf_offset = 0;           // 0x5CC
    u32 vp9_set_tile_size_buf_offset = 0;               // 0x5D0
    u32 vp9_set_col_mv_write_buf_offset = 0;            // 0x5D4
    u32 vp9_set_col_mv_read_buf_offset = 0;             // 0x5D8
    u32 vp9_set_filter_buffer_offset = 0;               // 0x5DC
};

static_assert(offsetof(NvdecRegisters, nop) == 0x100);
static_assert(offsetof(NvdecRegisters, set_application_id) == 0x200);
static_assert(offsetof(NvdecRegisters, execute) == 0x300);
static_assert(offsetof(NvdecRegisters, set_control_params) == 0x400);
static_assert(offsetof(NvdecRegisters, set_drv_pic_setup_offset) == 0x404);
static_assert(offsetof(NvdecRegisters, set_in_buf_base_offset) == 0x408);
static_assert(offsetof(NvdecRegisters, set_picture_luma_offset) == 0x430);
static_assert(offsetof(NvdecRegisters, set_picture_chroma_offset) == 0x474);
static_assert(offsetof(NvdecRegisters, h264_set_mb_hist_buf_offset) == 0x500);
static_assert(offsetof(NvdecRegisters, vp8_set_prob_data_offset) == 0x540);

// Tegra X1 NVDEC H.264 ReferenceFrame layout
struct NvdecH264ReferenceFrame {
    u32 flags = 0;
    std::array<u32, 2> field_order_cnt{};
    u32 frame_num = 0;

    u32 OutputSurfaceIndex() const { return flags & 0x7Fu; }
};
static_assert(sizeof(NvdecH264ReferenceFrame) == 0x10);

// Tegra X1 NVDEC H.264 PictureInfo layout
struct NvdecH264PictureInfo {
    std::array<u32, 18> unknown_0{};                        // 0x000
    u32 bitstream_size = 0;                                 // 0x048
    u32 num_slices = 0;                                     // 0x04C
    u32 unknown_50 = 0;                                     // 0x050
    u32 unknown_54 = 0;                                     // 0x054
    u32 log2_max_pic_order_cnt_lsb_minus4 = 0;              // 0x058
    u32 delta_pic_order_always_zero_flag = 0;               // 0x05C
    u32 frame_mbs_only_flag = 0;                            // 0x060
    u32 pic_width_in_mbs = 0;                               // 0x064
    u32 pic_height_in_mbs = 0;                              // 0x068
    u32 block_layout = 0;                                   // 0x06C
    u32 entropy_coding_mode_flag = 0;                       // 0x070
    u32 pic_order_present_flag = 0;                         // 0x074
    u32 num_ref_idx_l0_active_minus1 = 0;                   // 0x078
    u32 num_ref_idx_l1_active_minus1 = 0;                   // 0x07C
    u32 deblocking_filter_control_present_flag = 0;         // 0x080
    u32 redundant_pic_cnt_present_flag = 0;                 // 0x084
    u32 transform_8x8_mode_flag = 0;                        // 0x088
    u32 luma_pitch = 0;                                     // 0x08C
    u32 chroma_pitch = 0;                                   // 0x090
    u32 luma_top_field_offset = 0;                          // 0x094
    u32 luma_bottom_field_offset = 0;                       // 0x098
    u32 luma_frame_offset = 0;                              // 0x09C
    u32 chroma_top_field_offset = 0;                        // 0x0A0
    u32 chroma_bottom_field_offset = 0;                     // 0x0A4
    u32 chroma_frame_offset = 0;                            // 0x0A8
    u32 hist_buffer_size = 0;                               // 0x0AC
    u64 flags = 0;                                          // 0x0B0
    std::array<i32, 2> field_order_cnt{};                   // 0x0B8
    std::array<NvdecH264ReferenceFrame, 16> ref_frames{};   // 0x0C0
    std::array<std::array<u8, 16>, 6> scaling_lists_4x4{};  // 0x1C0
    std::array<std::array<u8, 64>, 2> scaling_lists_8x8{};  // 0x220
    u8 mvcext_num_inter_view_refs_l0 = 0;                   // 0x2A0
    u8 mvcext_num_inter_view_refs_l1 = 0;                   // 0x2A1
    u16 padding_2a2 = 0;                                    // 0x2A2
    u32 unknown_2a4 = 0;                                    // 0x2A4
    u32 unknown_2a8 = 0;                                    // 0x2A8
    u32 unknown_2ac = 0;                                    // 0x2AC
    std::array<u8, 16> mvcext_view_ref_masks_l0{};          // 0x2B0
    std::array<u8, 16> mvcext_view_ref_masks_l1{};          // 0x2C0
    u32 flags2 = 0;                                         // 0x2D0
    std::array<u32, 10> unknown_2d4{};                      // 0x2D4

    static i32 ExtractSx(u64 packed, u32 lsb, u32 length) {
        const u64 shifted = packed << (64u - (lsb + length));
        return static_cast<i32>(static_cast<i64>(shifted) >> (64u - length));
    }

    bool MbAdaptiveFrameFieldFlag() const { return (flags & (1ULL << 0)) != 0; }
    bool Direct8x8InferenceFlag() const   { return (flags & (1ULL << 1)) != 0; }
    bool WeightedPredFlag() const         { return (flags & (1ULL << 2)) != 0; }
    bool ConstrainedIntraPredFlag() const { return (flags & (1ULL << 3)) != 0; }
    bool IsReference() const              { return (flags & (1ULL << 4)) != 0; }
    bool FieldPicFlag() const             { return (flags & (1ULL << 5)) != 0; }
    bool BottomFieldFlag() const          { return (flags & (1ULL << 6)) != 0; }
    u32  Log2MaxFrameNumMinus4() const    { return static_cast<u32>((flags >> 8) & 0xFu); }
    u32  ChromaFormatIdc() const          { return static_cast<u32>((flags >> 12) & 0x3u); }
    u32  PicOrderCntType() const          { return static_cast<u32>((flags >> 14) & 0x3u); }
    i32  PicInitQpMinus26() const         { return ExtractSx(flags, 16, 6); }
    i32  ChromaQpIndexOffset() const      { return ExtractSx(flags, 22, 5); }
    i32  SecondChromaQpIndexOffset() const { return ExtractSx(flags, 27, 5); }
    u32  WeightedBipredIdc() const        { return static_cast<u32>((flags >> 32) & 0x3u); }
    u32  OutputSurfaceIndex() const       { return static_cast<u32>((flags >> 34) & 0x7Fu); }
    u32  ColIndex() const                 { return static_cast<u32>((flags >> 41) & 0x1Fu); }
    u16  FrameNum() const                 { return static_cast<u16>((flags >> 46) & 0xFFFFu); }
    bool QpprimeYZeroTransformBypassFlag() const { return (flags2 & (1u << 1)) != 0; }
};

static_assert(offsetof(NvdecH264PictureInfo, bitstream_size) == 0x048);
static_assert(offsetof(NvdecH264PictureInfo, pic_width_in_mbs) == 0x064);
static_assert(offsetof(NvdecH264PictureInfo, flags) == 0x0B0);
static_assert(offsetof(NvdecH264PictureInfo, ref_frames) == 0x0C0);
static_assert(offsetof(NvdecH264PictureInfo, scaling_lists_4x4) == 0x1C0);
static_assert(offsetof(NvdecH264PictureInfo, scaling_lists_8x8) == 0x220);
static_assert(offsetof(NvdecH264PictureInfo, flags2) == 0x2D0);

// Tegra X1 NVDEC VP8 PictureInfo layout
struct NvdecVp8PictureInfo {
    std::array<u32, 13> unknown_0{};        // 0x000
    u32 gp_timer_timeout_value = 0;         // 0x034
    u16 frame_width = 0;                    // 0x038
    u16 frame_height = 0;                   // 0x03A
    u8  key_frame = 0;                      // 0x03C (1=keyframe, 0=inter)
    u8  version = 0;                        // 0x03D
    u8  flags0 = 0;                         // 0x03E
    u8  error_conceal_on = 0;               // 0x03F
    u32 first_part_size = 0;                // 0x040
    u32 hist_buffer_size = 0;               // 0x044
    u32 vld_buffer_size = 0;                // 0x048
    std::array<u32, 2> frame_stride{};      // 0x04C
    u32 luma_top_offset = 0;                // 0x054
    u32 luma_bot_offset = 0;                // 0x058
    u32 luma_frame_offset = 0;              // 0x05C
    u32 chroma_top_offset = 0;              // 0x060
    u32 chroma_bot_offset = 0;              // 0x064
    u32 chroma_frame_offset = 0;            // 0x068
    u32 flags1 = 0;                         // 0x06C
    std::array<i32, 2> output_top{};        // 0x070
    std::array<i32, 2> output_bottom{};     // 0x078
    u32 flags2 = 0;                         // 0x080
    i8  current_output_memory_layout = 0;   // 0x084
    std::array<i8, 3> output_memory_layout{}; // 0x085
    u8  segmentation_feature_data_update = 0; // 0x088
    std::array<u8, 3> reserved3{};          // 0x089
    u32 result_value = 0;                   // 0x08C
    std::array<u32, 8> partition_offset{};  // 0x090
    std::array<u32, 3> reserved4{};         // 0x0B0
};

static_assert(offsetof(NvdecVp8PictureInfo, frame_width) == 0x038);
static_assert(offsetof(NvdecVp8PictureInfo, frame_height) == 0x03A);
static_assert(offsetof(NvdecVp8PictureInfo, key_frame) == 0x03C);
static_assert(offsetof(NvdecVp8PictureInfo, first_part_size) == 0x040);
static_assert(offsetof(NvdecVp8PictureInfo, vld_buffer_size) == 0x048);
static_assert(offsetof(NvdecVp8PictureInfo, luma_frame_offset) == 0x05C);
static_assert(offsetof(NvdecVp8PictureInfo, chroma_frame_offset) == 0x068);

struct VideoDecodeJob {
    VideoCodec codec = VideoCodec::Unknown;
    std::string codec_str;
    u64 surface_key = 0;
    VAddr luma_va = 0;
    VAddr chroma_va = 0;
    u32 width = 0;
    u32 height = 0;
    u32 output_surface_index = 0;
    u32 frame_index = 0;
    bool is_keyframe = false;
    std::vector<u8> bitstream;
};

// Standalone stream synthesizers (also directly unit-tested)
std::vector<u8> SynthesizeH264SpsPps(const NvdecH264PictureInfo& info,
                                     bool latency_no_reorder,
                                     std::string& out_codec_str);

std::vector<u8> SynthesizeH264AccessUnit(const NvdecH264PictureInfo& info,
                                         std::span<const u8> raw_bitstream,
                                         bool latency_no_reorder,
                                         bool& out_is_keyframe,
                                         std::string& out_codec_str);

std::vector<u8> SynthesizeVp8Frame(const NvdecVp8PictureInfo& info,
                                   std::span<const u8> raw_bitstream);

// Tegra NVDEC Host1x engine
class NvdecDevice final : public IHost1xEngine {
public:
    using EmitDecodeJobFn = std::function<void(VideoDecodeJob&&)>;

    NvdecDevice(DeviceMemoryMapper& mapper, EmitDecodeJobFn emit_cb);

    void WriteRegister(u32 byte_offset, u32 value) override;
    const NvdecRegisters& Registers() const { return regs_; }

private:
    void Execute();
    void DecodeH264();
    void DecodeVp8();

    DeviceMemoryMapper& mapper_;
    EmitDecodeJobFn emit_cb_;
    NvdecRegisters regs_{};
    u32 frame_counter_ = 0;
};

}  // namespace wasmnx::video
