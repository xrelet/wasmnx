#include "video/nvdec.hpp"

#include <algorithm>
#include <bit>
#include <cstdio>
#include <cstring>

namespace wasmnx::video {

namespace {

// Compact bit-level Exp-Golomb RBSP writer for H.264 SPS/PPS synthesis
class H264BitWriter {
public:
    void WriteBit(bool value) { WriteU(value ? 1u : 0u, 1); }

    void WriteU(u32 value, u32 bit_count) {
        for (u32 i = 0; i < bit_count; ++i) {
            const u32 bit = (value >> (bit_count - 1u - i)) & 1u;
            cur_byte_ = static_cast<u8>((cur_byte_ << 1) | bit);
            ++cur_bits_;
            if (cur_bits_ == 8) {
                rbsp_.push_back(cur_byte_);
                cur_byte_ = 0;
                cur_bits_ = 0;
            }
        }
    }

    void WriteUe(u32 value) {
        const u32 code_num = value + 1u;
        const u32 bits = 32u - static_cast<u32>(std::countl_zero(code_num));
        if (bits > 1u) {
            WriteU(0u, bits - 1u);
        }
        WriteU(code_num, bits);
    }

    void WriteSe(i32 value) {
        const u32 mapped = (value <= 0)
                               ? static_cast<u32>(-static_cast<i64>(value) * 2)
                               : static_cast<u32>(static_cast<i64>(value) * 2 - 1);
        WriteUe(mapped);
    }

    void FinishRbsp() {
        WriteBit(true);  // rbsp_stop_one_bit
        if (cur_bits_ != 0) {
            cur_byte_ <<= (8u - cur_bits_);
            rbsp_.push_back(cur_byte_);
            cur_byte_ = 0;
            cur_bits_ = 0;
        }
    }

    const std::vector<u8>& Bytes() const { return rbsp_; }

private:
    std::vector<u8> rbsp_;
    u8 cur_byte_ = 0;
    u32 cur_bits_ = 0;
};

// Emit an Annex-B NAL unit (0x00 0x00 0x01 + header + RBSP with 0x03 emulation prevention)
void AppendAnnexBNalUnit(std::vector<u8>& out, u8 nal_header, std::span<const u8> rbsp) {
    out.push_back(0x00);
    out.push_back(0x00);
    out.push_back(0x01);
    out.push_back(nal_header);

    u32 zero_run = 0;
    for (u8 b : rbsp) {
        if (zero_run == 2 && b <= 0x03u) {
            out.push_back(0x03);
            zero_run = 0;
        }
        out.push_back(b);
        zero_run = (b == 0x00u) ? (zero_run + 1u) : 0u;
    }
}

// H.264 zigzag scan order tables
constexpr std::array<u8, 16> kZigZag4x4 = {
    0,  1,  4,  8,
    5,  2,  3,  6,
    9,  12, 13, 10,
    7,  11, 14, 15,
};

constexpr std::array<u8, 64> kZigZag8x8 = {
    0,  1,  8,  16, 9,  2,  3,  10,
    17, 24, 32, 25, 18, 11, 4,  5,
    12, 19, 26, 33, 40, 48, 41, 34,
    27, 20, 13, 6,  7,  14, 21, 28,
    35, 42, 49, 56, 57, 50, 43, 36,
    29, 22, 15, 23, 30, 37, 44, 51,
    58, 59, 52, 45, 38, 31, 39, 46,
    53, 60, 61, 54, 47, 55, 62, 63,
};

bool HasNonZeroScalingLists(const NvdecH264PictureInfo& info) {
    for (const auto& l4 : info.scaling_lists_4x4) {
        for (u8 v : l4) {
            if (v != 0) return true;
        }
    }
    if (info.transform_8x8_mode_flag != 0) {
        for (const auto& l8 : info.scaling_lists_8x8) {
            for (u8 v : l8) {
                if (v != 0) return true;
            }
        }
    }
    return false;
}

template <std::size_t N>
void WriteScalingList(H264BitWriter& w, const std::array<u8, N>& list, const std::array<u8, N>& scan) {
    i32 last_scale = 8;
    for (std::size_t i = 0; i < N; ++i) {
        // Clamp zero entries to 1 so H.264 nextScale never terminates early mid-list
        const i32 val = list[scan[i]] != 0 ? static_cast<i32>(list[scan[i]]) : 1;
        const i32 delta = val - last_scale;
        w.WriteSe(delta);
        last_scale = val;
    }
}

bool HasStartCodePrefix(std::span<const u8> bs) {
    if (bs.size() >= 3 && bs[0] == 0x00 && bs[1] == 0x00 && bs[2] == 0x01) {
        return true;
    }
    if (bs.size() >= 4 && bs[0] == 0x00 && bs[1] == 0x00 && bs[2] == 0x00 && bs[3] == 0x01) {
        return true;
    }
    return false;
}

void InspectAnnexBNals(std::span<const u8> bs, bool& out_has_idr, bool& out_has_sps) {
    out_has_idr = false;
    out_has_sps = false;
    if (bs.empty()) return;

    if (!HasStartCodePrefix(bs)) {
        const u8 nal_type = bs[0] & 0x1Fu;
        if (nal_type == 5u) out_has_idr = true;
        if (nal_type == 7u) out_has_sps = true;
        return;
    }

    std::size_t i = 0;
    while (i + 3 < bs.size()) {
        std::size_t sc_len = 0;
        if (bs[i] == 0x00 && bs[i + 1] == 0x00 && bs[i + 2] == 0x01) {
            sc_len = 3;
        } else if (i + 4 < bs.size() && bs[i] == 0x00 && bs[i + 1] == 0x00 &&
                   bs[i + 2] == 0x00 && bs[i + 3] == 0x01) {
            sc_len = 4;
        }
        if (sc_len != 0 && i + sc_len < bs.size()) {
            const u8 nal_type = bs[i + sc_len] & 0x1Fu;
            if (nal_type == 5u) out_has_idr = true;
            if (nal_type == 7u) out_has_sps = true;
            i += sc_len + 1;
        } else {
            ++i;
        }
    }
}

}  // namespace

std::vector<u8> SynthesizeH264SpsPps(const NvdecH264PictureInfo& info,
                                     bool latency_no_reorder,
                                     std::string& out_codec_str) {
    const u32 width_mbs = std::max(1u, info.pic_width_in_mbs);
    const u32 height_mbs = std::max(1u, info.pic_height_in_mbs);
    const bool frame_mbs_only = info.frame_mbs_only_flag != 0;
    const u32 height_map_units = std::max(1u, height_mbs >> (frame_mbs_only ? 0u : 1u));
    const u32 mb_count = width_mbs * height_mbs;

    // High Profile (100 = 0x64) is required to carry chroma_format_idc, 8x8 transform, and scaling lists.
    const u8 profile_idc = 100u;
    const u8 constraint_flags = 0x00u;
    const u8 level_idc = (mb_count > 8192u) ? 51u : 42u;

    char codec_buf[16];
    std::snprintf(codec_buf, sizeof(codec_buf), "avc1.%02x%02x%02x",
                  profile_idc, constraint_flags, level_idc);
    out_codec_str = codec_buf;

    std::vector<u8> out;
    out.reserve(256);

    // ---- 1. Sequence Parameter Set (NAL type 7, nal_ref_idc = 3 -> 0x67) ----
    {
        H264BitWriter w;
        w.WriteU(profile_idc, 8);
        w.WriteU(constraint_flags, 8);
        w.WriteU(level_idc, 8);
        w.WriteUe(0);  // seq_parameter_set_id

        const u32 chroma_fmt = info.ChromaFormatIdc();
        w.WriteUe(chroma_fmt);
        if (chroma_fmt == 3u) {
            w.WriteBit(false);  // separate_colour_plane_flag
        }
        w.WriteUe(0);  // bit_depth_luma_minus8
        w.WriteUe(0);  // bit_depth_chroma_minus8
        w.WriteBit(info.QpprimeYZeroTransformBypassFlag());
        w.WriteBit(false);  // seq_scaling_matrix_present_flag (carried in PPS)

        w.WriteUe(info.Log2MaxFrameNumMinus4());
        const u32 poc_type = info.PicOrderCntType();
        w.WriteUe(poc_type);
        if (poc_type == 0u) {
            w.WriteUe(info.log2_max_pic_order_cnt_lsb_minus4);
        } else if (poc_type == 1u) {
            w.WriteBit(info.delta_pic_order_always_zero_flag != 0);
            w.WriteSe(0);  // offset_for_non_ref_pic
            w.WriteSe(0);  // offset_for_top_to_bottom_field
            w.WriteUe(0);  // num_ref_frames_in_pic_order_cnt_cycle
        }

        w.WriteUe(16);  // max_num_ref_frames
        w.WriteBit(false);  // gaps_in_frame_num_value_allowed_flag
        w.WriteUe(width_mbs - 1u);
        w.WriteUe(height_map_units - 1u);
        w.WriteBit(frame_mbs_only);
        if (!frame_mbs_only) {
            w.WriteBit(info.MbAdaptiveFrameFieldFlag());
        }
        w.WriteBit(info.Direct8x8InferenceFlag());
        w.WriteBit(false);  // frame_cropping_flag

        // VUI parameters: emit bitstream_restriction_flag=1 with max_num_reorder_frames=0 when latency-optimized
        w.WriteBit(true);   // vui_parameters_present_flag
        w.WriteBit(false);  // aspect_ratio_info_present_flag
        w.WriteBit(false);  // overscan_info_present_flag
        w.WriteBit(false);  // video_signal_type_present_flag
        w.WriteBit(false);  // chroma_loc_info_present_flag
        w.WriteBit(false);  // timing_info_present_flag
        w.WriteBit(false);  // nal_hrd_parameters_present_flag
        w.WriteBit(false);  // vcl_hrd_parameters_present_flag
        w.WriteBit(false);  // pic_struct_present_flag
        w.WriteBit(true);   // bitstream_restriction_flag
        w.WriteBit(true);   // motion_vectors_over_pic_boundaries_flag
        w.WriteUe(0);       // max_bytes_per_pic_denom
        w.WriteUe(0);       // max_bits_per_mb_denom
        w.WriteUe(16);      // log2_max_mv_length_horizontal
        w.WriteUe(16);      // log2_max_mv_length_vertical
        const u32 max_reorder = (latency_no_reorder || poc_type == 2u) ? 0u : 16u;
        w.WriteUe(max_reorder);  // max_num_reorder_frames
        w.WriteUe(16);           // max_dec_frame_buffering

        w.FinishRbsp();
        AppendAnnexBNalUnit(out, 0x67u, w.Bytes());
    }

    // ---- 2. Picture Parameter Set (NAL type 8, nal_ref_idc = 3 -> 0x68) ----
    {
        H264BitWriter w;
        w.WriteUe(0);  // pic_parameter_set_id
        w.WriteUe(0);  // seq_parameter_set_id
        w.WriteBit(info.entropy_coding_mode_flag != 0);
        w.WriteBit(info.pic_order_present_flag != 0);
        w.WriteUe(0);  // num_slice_groups_minus1
        w.WriteUe(info.num_ref_idx_l0_active_minus1);
        w.WriteUe(info.num_ref_idx_l1_active_minus1);
        w.WriteBit(info.WeightedPredFlag());
        w.WriteU(info.WeightedBipredIdc(), 2);
        w.WriteSe(info.PicInitQpMinus26());
        w.WriteSe(0);  // pic_init_qs_minus26
        w.WriteSe(info.ChromaQpIndexOffset());
        w.WriteBit(info.deblocking_filter_control_present_flag != 0);
        w.WriteBit(info.ConstrainedIntraPredFlag());
        w.WriteBit(info.redundant_pic_cnt_present_flag != 0);

        const bool transform_8x8 = info.transform_8x8_mode_flag != 0;
        const bool scaling_present = HasNonZeroScalingLists(info);
        w.WriteBit(transform_8x8);
        w.WriteBit(scaling_present);
        if (scaling_present) {
            for (std::size_t idx = 0; idx < 6; ++idx) {
                const bool list_non_zero = info.scaling_lists_4x4[idx][kZigZag4x4[0]] != 0;
                w.WriteBit(list_non_zero);
                if (list_non_zero) {
                    WriteScalingList(w, info.scaling_lists_4x4[idx], kZigZag4x4);
                }
            }
            if (transform_8x8) {
                for (std::size_t idx = 0; idx < 2; ++idx) {
                    const bool list_non_zero = info.scaling_lists_8x8[idx][kZigZag8x8[0]] != 0;
                    w.WriteBit(list_non_zero);
                    if (list_non_zero) {
                        WriteScalingList(w, info.scaling_lists_8x8[idx], kZigZag8x8);
                    }
                }
            }
        }
        w.WriteSe(info.SecondChromaQpIndexOffset());

        w.FinishRbsp();
        AppendAnnexBNalUnit(out, 0x68u, w.Bytes());
    }

    return out;
}

std::vector<u8> SynthesizeH264AccessUnit(const NvdecH264PictureInfo& info,
                                         std::span<const u8> raw_bitstream,
                                         bool latency_no_reorder,
                                         bool& out_is_keyframe,
                                         std::string& out_codec_str) {
    bool has_idr = false;
    bool has_sps = false;
    InspectAnnexBNals(raw_bitstream, has_idr, has_sps);
    out_is_keyframe = has_idr;

    std::vector<u8> sps_pps = SynthesizeH264SpsPps(info, latency_no_reorder, out_codec_str);
    std::vector<u8> packet;
    const bool need_start_code = !raw_bitstream.empty() && !HasStartCodePrefix(raw_bitstream);

    packet.reserve((has_sps ? 0 : sps_pps.size()) + (need_start_code ? 3 : 0) + raw_bitstream.size());
    if (!has_sps) {
        packet.insert(packet.end(), sps_pps.begin(), sps_pps.end());
    }
    if (need_start_code) {
        packet.push_back(0x00);
        packet.push_back(0x00);
        packet.push_back(0x01);
    }
    packet.insert(packet.end(), raw_bitstream.begin(), raw_bitstream.end());
    return packet;
}

std::vector<u8> SynthesizeVp8Frame(const NvdecVp8PictureInfo& info,
                                   std::span<const u8> raw_bitstream) {
    const bool is_key = (info.key_frame != 0);
    const std::size_t hdr_size = is_key ? 10u : 3u;
    std::vector<u8> frame(hdr_size + raw_bitstream.size(), 0);

    const u32 first_part_shifted = info.first_part_size << 5;
    frame[0] = static_cast<u8>((is_key ? 0u : 1u) |
                               ((info.version & 7u) << 1) |
                               (1u << 4) |
                               (first_part_shifted & 0xFFu));
    frame[1] = static_cast<u8>((first_part_shifted >> 8) & 0xFFu);
    frame[2] = static_cast<u8>((first_part_shifted >> 16) & 0xFFu);

    if (is_key) {
        frame[3] = 0x9Du;
        frame[4] = 0x01u;
        frame[5] = 0x2Au;
        frame[6] = static_cast<u8>(info.frame_width & 0xFFu);
        frame[7] = static_cast<u8>((info.frame_width >> 8) & 0x3Fu);
        frame[8] = static_cast<u8>(info.frame_height & 0xFFu);
        frame[9] = static_cast<u8>((info.frame_height >> 8) & 0x3Fu);
    }

    if (!raw_bitstream.empty()) {
        std::memcpy(frame.data() + hdr_size, raw_bitstream.data(), raw_bitstream.size());
    }
    return frame;
}

// ============================================================================
// NvdecDevice
// ============================================================================
NvdecDevice::NvdecDevice(DeviceMemoryMapper& mapper, EmitDecodeJobFn emit_cb)
    : mapper_(mapper), emit_cb_(std::move(emit_cb)) {}

void NvdecDevice::WriteRegister(u32 byte_offset, u32 value) {
    if (byte_offset + sizeof(u32) > sizeof(NvdecRegisters)) {
        return;
    }
    std::memcpy(reinterpret_cast<u8*>(&regs_) + byte_offset, &value, sizeof(u32));
    if (byte_offset == offsetof(NvdecRegisters, execute)) {
        Execute();
    }
}

void NvdecDevice::Execute() {
    switch (static_cast<NvdecApplicationId>(regs_.set_application_id)) {
        case NvdecApplicationId::H264:
            DecodeH264();
            break;
        case NvdecApplicationId::Vp8:
            DecodeVp8();
            break;
        default:
            break;
    }
}

void NvdecDevice::DecodeH264() {
    NvdecH264PictureInfo info{};
    if (!mapper_.ReadShiftedStruct(regs_.set_drv_pic_setup_offset, info)) {
        return;
    }

    // Clamp bitstream size safely (max 32 MiB per frame)
    const u32 bs_size = std::min<u32>(info.bitstream_size, 32u * 1024u * 1024u);
    std::vector<u8> raw_bs(bs_size);
    if (bs_size > 0 && !mapper_.ReadDeviceBytes(static_cast<u64>(regs_.set_in_buf_base_offset) << 8,
                                                raw_bs.data(), raw_bs.size())) {
        return;
    }

    const u32 surface_idx = info.OutputSurfaceIndex() < regs_.set_picture_luma_offset.size()
                                ? info.OutputSurfaceIndex()
                                : 0u;
    const u32 luma_off = regs_.set_picture_luma_offset[surface_idx] + info.luma_frame_offset;
    const u32 chroma_off = regs_.set_picture_chroma_offset[surface_idx] + info.chroma_frame_offset;

    const VAddr luma_va = mapper_.ResolveShiftedOffset(luma_off);
    const VAddr chroma_va = mapper_.ResolveShiftedOffset(chroma_off);

    bool is_keyframe = false;
    std::string codec_str;
    std::vector<u8> synthesized = SynthesizeH264AccessUnit(
        info, raw_bs, /*latency_no_reorder=*/true, is_keyframe, codec_str);

    VideoDecodeJob job{};
    job.codec = VideoCodec::H264;
    job.codec_str = std::move(codec_str);
    job.surface_key = luma_va;
    job.luma_va = luma_va;
    job.chroma_va = chroma_va;
    job.width = std::max(1u, info.pic_width_in_mbs) * 16u;
    job.height = std::max(1u, info.pic_height_in_mbs) * 16u;
    job.output_surface_index = surface_idx;
    job.frame_index = ++frame_counter_;
    job.is_keyframe = is_keyframe;
    job.bitstream = std::move(synthesized);

    if (emit_cb_) {
        emit_cb_(std::move(job));
    }
}

void NvdecDevice::DecodeVp8() {
    NvdecVp8PictureInfo info{};
    if (!mapper_.ReadShiftedStruct(regs_.set_drv_pic_setup_offset, info)) {
        return;
    }

    const u32 bs_size = std::min<u32>(info.vld_buffer_size, 32u * 1024u * 1024u);
    std::vector<u8> raw_bs(bs_size);
    if (bs_size > 0 && !mapper_.ReadDeviceBytes(static_cast<u64>(regs_.set_in_buf_base_offset) << 8,
                                                raw_bs.data(), raw_bs.size())) {
        return;
    }

    // VP8 output surface slot is index 3 on Tegra NVDEC
    const u32 luma_off = regs_.set_picture_luma_offset[3] + info.luma_frame_offset;
    const u32 chroma_off = regs_.set_picture_chroma_offset[3] + info.chroma_frame_offset;
    const VAddr luma_va = mapper_.ResolveShiftedOffset(luma_off);
    const VAddr chroma_va = mapper_.ResolveShiftedOffset(chroma_off);

    VideoDecodeJob job{};
    job.codec = VideoCodec::Vp8;
    job.codec_str = "vp8";
    job.surface_key = luma_va;
    job.luma_va = luma_va;
    job.chroma_va = chroma_va;
    job.width = info.frame_width;
    job.height = info.frame_height;
    job.output_surface_index = 3;
    job.frame_index = ++frame_counter_;
    job.is_keyframe = (info.key_frame != 0);
    job.bitstream = SynthesizeVp8Frame(info, raw_bs);

    if (emit_cb_) {
        emit_cb_(std::move(job));
    }
}

}  // namespace wasmnx::video
