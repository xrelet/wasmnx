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
    Vp9     = 3,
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
static_assert(offsetof(NvdecRegisters, vp9_set_prob_tab_buf_offset) == 0x5C0);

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

// Tegra X1 NVDEC VP9 binary layouts
struct NvdecVp9FrameDimensions {
    i16 width = 0;
    i16 height = 0;
    i16 luma_pitch = 0;
    i16 chroma_pitch = 0;

    bool operator==(const NvdecVp9FrameDimensions&) const = default;
};
static_assert(sizeof(NvdecVp9FrameDimensions) == 0x8);

struct NvdecVp9Segmentation {
    u8 enabled = 0;
    u8 update_map = 0;
    u8 temporal_update = 0;
    u8 abs_delta = 0;
    std::array<std::array<u8, 4>, 8> feature_enabled{};
    std::array<std::array<i16, 4>, 8> feature_data{};

    bool operator==(const NvdecVp9Segmentation&) const = default;
};
static_assert(sizeof(NvdecVp9Segmentation) == 0x64);

struct NvdecVp9LoopFilter {
    u8 mode_ref_delta_enabled = 0;
    std::array<i8, 4> ref_deltas{};
    std::array<i8, 2> mode_deltas{};
};
static_assert(sizeof(NvdecVp9LoopFilter) == 0x7);

struct NvdecVp9PictureInfo {
    std::array<u32, 12> unknown_0{};              // 0x00
    u32 bitstream_size = 0;                       // 0x30
    std::array<u32, 5> unknown_34{};              // 0x34
    NvdecVp9FrameDimensions last_frame_size{};    // 0x48
    NvdecVp9FrameDimensions golden_frame_size{};  // 0x50
    NvdecVp9FrameDimensions alt_frame_size{};     // 0x58
    NvdecVp9FrameDimensions current_frame_size{}; // 0x60
    u32 vp9_flags = 0;                            // 0x68
    std::array<i8, 4> ref_frame_sign_bias{};      // 0x6C
    u8 first_level = 0;                           // 0x70
    u8 sharpness_level = 0;                       // 0x71
    u8 base_q_index = 0;                          // 0x72
    u8 y_dc_delta_q = 0;                          // 0x73
    u8 uv_ac_delta_q = 0;                         // 0x74
    u8 uv_dc_delta_q = 0;                         // 0x75
    u8 lossless = 0;                              // 0x76
    u8 tx_mode = 0;                               // 0x77
    u8 allow_high_precision_mv = 0;               // 0x78
    u8 interp_filter = 0;                         // 0x79
    u8 reference_mode = 0;                        // 0x7A
    std::array<u8, 3> reserved_7b{};              // 0x7B
    u8 log2_tile_cols = 0;                        // 0x7E
    u8 log2_tile_rows = 0;                        // 0x7F
    NvdecVp9Segmentation segmentation{};          // 0x80
    NvdecVp9LoopFilter loop_filter{};             // 0xE4
    std::array<u8, 21> reserved_eb{};             // 0xEB
};

static_assert(offsetof(NvdecVp9PictureInfo, bitstream_size) == 0x30);
static_assert(offsetof(NvdecVp9PictureInfo, last_frame_size) == 0x48);
static_assert(offsetof(NvdecVp9PictureInfo, current_frame_size) == 0x60);
static_assert(offsetof(NvdecVp9PictureInfo, vp9_flags) == 0x68);
static_assert(offsetof(NvdecVp9PictureInfo, first_level) == 0x70);
static_assert(offsetof(NvdecVp9PictureInfo, segmentation) == 0x80);
static_assert(offsetof(NvdecVp9PictureInfo, loop_filter) == 0xE4);
static_assert(sizeof(NvdecVp9PictureInfo) == 0x100);

struct NvdecVp9EntropyProbs {
    std::array<u8, 10 * 10 * 8> kf_bmode_prob{};        // 0x0000
    std::array<u8, 10 * 10 * 1> kf_bmode_prob_b{};      // 0x0320
    std::array<u8, 3> ref_pred_probs{};                 // 0x0384
    std::array<u8, 7> mb_segment_tree_probs{};          // 0x0387
    std::array<u8, 3> segment_pred_probs{};             // 0x038E
    std::array<u8, 4> ref_scores{};                     // 0x0391
    std::array<u8, 2> prob_comppred{};                  // 0x0395
    std::array<u8, 9> pad_397{};                        // 0x0397
    std::array<u8, 10 * 8> kf_uv_mode_prob{};           // 0x03A0
    std::array<u8, 10 * 1> kf_uv_mode_prob_b{};         // 0x03F0
    std::array<u8, 6> pad_3fa{};                        // 0x03FA
    std::array<u8, 28> inter_mode_prob{};               // 0x0400
    std::array<u8, 4> intra_inter_prob{};               // 0x041C
    std::array<u8, 80> pad_420{};                       // 0x0420
    std::array<u8, 2> tx_8x8_prob{};                    // 0x0470
    std::array<u8, 4> tx_16x16_prob{};                  // 0x0472
    std::array<u8, 6> tx_32x32_prob{};                  // 0x0476
    std::array<u8, 4> y_mode_prob_e8{};                 // 0x047C
    std::array<std::array<u8, 8>, 4> y_mode_prob_e0e7{}; // 0x0480
    std::array<u8, 64> pad_4a0{};                       // 0x04A0
    std::array<u8, 64> partition_prob{};                // 0x04E0
    std::array<u8, 10> pad_520{};                       // 0x0520
    std::array<u8, 8> switchable_interp_prob{};         // 0x052A
    std::array<u8, 5> comp_inter_prob{};                // 0x0532
    std::array<u8, 3> skip_probs{};                     // 0x0537
    u8 pad_53a = 0;                                     // 0x053A
    std::array<u8, 3> joints{};                         // 0x053B
    std::array<u8, 2> sign{};                           // 0x053E
    std::array<u8, 2> class_0{};                        // 0x0540
    std::array<u8, 6> fr{};                             // 0x0542
    std::array<u8, 2> class_0_hp{};                     // 0x0548
    std::array<u8, 2> high_precision{};                 // 0x054A
    std::array<u8, 20> classes{};                       // 0x054C
    std::array<u8, 12> class_0_fr{};                    // 0x0560
    std::array<u8, 20> pred_bits{};                     // 0x056C
    std::array<u8, 10> single_ref_prob{};               // 0x0580
    std::array<u8, 5> comp_ref_prob{};                  // 0x058A
    std::array<u8, 17> pad_58f{};                       // 0x058F
    std::array<u8, 2304> coef_probs{};                  // 0x05A0
};

static_assert(offsetof(NvdecVp9EntropyProbs, inter_mode_prob) == 0x400);
static_assert(offsetof(NvdecVp9EntropyProbs, tx_8x8_prob) == 0x470);
static_assert(offsetof(NvdecVp9EntropyProbs, partition_prob) == 0x4E0);
static_assert(offsetof(NvdecVp9EntropyProbs, class_0) == 0x540);
static_assert(offsetof(NvdecVp9EntropyProbs, class_0_fr) == 0x560);
static_assert(offsetof(NvdecVp9EntropyProbs, coef_probs) == 0x5A0);
static_assert(sizeof(NvdecVp9EntropyProbs) == 0xEA0);

// Normalized VP9 entropy table (stripped of Tegra padding)
struct Vp9NormalizedProbs {
    std::array<u8, 36> y_mode_prob{};
    std::array<u8, 64> partition_prob{};
    std::array<u8, 1728> coef_probs{};
    std::array<u8, 8> switchable_interp_prob{};
    std::array<u8, 28> inter_mode_prob{};
    std::array<u8, 4> intra_inter_prob{};
    std::array<u8, 5> comp_inter_prob{};
    std::array<u8, 10> single_ref_prob{};
    std::array<u8, 5> comp_ref_prob{};
    std::array<u8, 6> tx_32x32_prob{};
    std::array<u8, 4> tx_16x16_prob{};
    std::array<u8, 2> tx_8x8_prob{};
    std::array<u8, 3> skip_probs{};
    std::array<u8, 3> joints{};
    std::array<u8, 2> sign{};
    std::array<u8, 20> classes{};
    std::array<u8, 2> class_0{};
    std::array<u8, 20> prob_bits{};
    std::array<u8, 12> class_0_fr{};
    std::array<u8, 6> fr{};
    std::array<u8, 2> class_0_hp{};
    std::array<u8, 2> high_precision{};
};

struct Vp9FrameParams {
    u32 bitstream_size = 0;
    std::array<u64, 4> frame_offsets{};
    std::array<i8, 4> ref_frame_sign_bias{};
    i32 base_q_index = 0;
    i32 y_dc_delta_q = 0;
    i32 uv_dc_delta_q = 0;
    i32 uv_ac_delta_q = 0;
    i32 transform_mode = 0;
    i32 interp_filter = 0;
    i32 reference_mode = 0;
    i32 log2_tile_cols = 0;
    i32 log2_tile_rows = 0;
    std::array<i8, 4> ref_deltas{};
    std::array<i8, 2> mode_deltas{};
    Vp9NormalizedProbs entropy{};
    NvdecVp9FrameDimensions last_frame_size{};
    NvdecVp9FrameDimensions frame_size{};
    u8 first_level = 0;
    u8 sharpness_level = 0;
    bool is_key_frame = false;
    bool intra_only = false;
    bool last_frame_was_key = false;
    bool error_resilient_mode = false;
    bool last_frame_shown = false;
    bool show_frame = true;
    bool lossless = false;
    bool allow_high_precision_mv = false;
    bool segment_enabled = false;
    bool mode_ref_delta_enabled = false;
    NvdecVp9Segmentation segmentation{};
    std::array<u8, 7> seg_tree_probs{};
    std::array<u8, 3> seg_pred_probs{};
};

// Stateful VP9 uncompressed + compressed frame header synthesizer (1-frame lookahead
// recovers show_frame and refresh_frame_flags stripped by Tegra NVDEC).
class Vp9FrameComposer {
public:
    Vp9FrameComposer();

    void Reset();

    std::vector<u8> ComposeFrame(const NvdecVp9PictureInfo& pic_info,
                                 const NvdecVp9EntropyProbs& raw_probs,
                                 const std::array<u64, 4>& luma_offsets,
                                 std::span<const u8> raw_bitstream,
                                 bool& out_is_keyframe,
                                 bool& out_is_hidden,
                                 u32& out_width,
                                 u32& out_height);

private:
    struct BufferedFrame {
        Vp9FrameParams info{};
        std::vector<u8> bitstream;
    };

    std::array<i8, 4> loop_filter_ref_deltas_{};
    std::array<i8, 2> loop_filter_mode_deltas_{};
    BufferedFrame next_frame_{};
    std::array<Vp9NormalizedProbs, 4> frame_ctxs_{};
    Vp9NormalizedProbs prev_frame_probs_{};
    NvdecVp9Segmentation last_segmentation_{};
    bool swap_ref_indices_ = false;
};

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
    bool is_hidden = false;
    u32 reorder_frames = 0;  // H.264 only: reorder depth declared in the bitstream's SPS
    std::vector<u8> bitstream;
};

// B-pyramids, the deepest reordering encoders commonly produce, need two frames.
inline constexpr u32 kH264ReorderFrames = 2;

// Standalone stream synthesizers (also directly unit-tested)
bool H264HasBSlices(std::span<const u8> bs);

std::vector<u8> SynthesizeH264SpsPps(const NvdecH264PictureInfo& info,
                                     u32 max_reorder_frames,
                                     std::string& out_codec_str);

std::vector<u8> SynthesizeH264AccessUnit(const NvdecH264PictureInfo& info,
                                         std::span<const u8> raw_bitstream,
                                         u32 max_reorder_frames,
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
    void DecodeVp9();

    DeviceMemoryMapper& mapper_;
    EmitDecodeJobFn emit_cb_;
    NvdecRegisters regs_{};
    Vp9FrameComposer vp9_composer_{};
    u32 frame_counter_ = 0;
    bool h264_gop_has_b_ = false;
    bool h264_last_gop_has_b_ = false;
};

}  // namespace wasmnx::video
