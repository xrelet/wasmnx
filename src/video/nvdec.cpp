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

// Reads slice_type from the start of a slice header.
bool IsBSlice(std::span<const u8> slice) {
    std::size_t bit = 0;
    const auto read_ue = [&]() -> u32 {
        const auto next = [&]() -> u32 {
            const std::size_t byte = bit / 8u;
            if (byte >= slice.size()) return 1u;
            const u32 value = (slice[byte] >> (7u - bit % 8u)) & 1u;
            ++bit;
            return value;
        };
        u32 zeros = 0;
        while (zeros < 31u && next() == 0u) ++zeros;
        u32 suffix = 0;
        for (u32 i = 0; i < zeros; ++i) suffix = (suffix << 1) | next();
        return (1u << zeros) - 1u + suffix;
    };
    read_ue();  // first_mb_in_slice
    return read_ue() % 5u == 1u;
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

bool H264HasBSlices(std::span<const u8> bs) {
    constexpr u8 kNonIdrSlice = 1u;
    if (!HasStartCodePrefix(bs)) {
        return !bs.empty() && (bs[0] & 0x1Fu) == kNonIdrSlice && IsBSlice(bs.subspan(1));
    }
    for (std::size_t i = 0; i + 4 < bs.size(); ++i) {
        if (bs[i] != 0x00 || bs[i + 1] != 0x00 || bs[i + 2] != 0x01) continue;
        if ((bs[i + 3] & 0x1Fu) == kNonIdrSlice && IsBSlice(bs.subspan(i + 4))) return true;
        i += 3;
    }
    return false;
}

std::vector<u8> SynthesizeH264SpsPps(const NvdecH264PictureInfo& info,
                                     u32 max_reorder_frames,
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

        // Without a declared reorder depth, decoders hold back a whole DPB of frames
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
        w.WriteUe(poc_type == 2u ? 0u : max_reorder_frames);  // max_num_reorder_frames
        w.WriteUe(16);                                        // max_dec_frame_buffering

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
                                         u32 max_reorder_frames,
                                         bool& out_is_keyframe,
                                         std::string& out_codec_str) {
    bool has_idr = false;
    bool has_sps = false;
    InspectAnnexBNals(raw_bitstream, has_idr, has_sps);
    out_is_keyframe = has_idr;

    std::vector<u8> sps_pps = SynthesizeH264SpsPps(info, max_reorder_frames, out_codec_str);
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
// VP9 Frame Header Synthesis (Uncompressed + Compressed Headers)
// ============================================================================
namespace {

constexpr u32 kVp9DiffUpdateProb = 252u;
constexpr u32 kVp9FrameSyncCode = 0x498342u;

constexpr Vp9NormalizedProbs kVp9DefaultProbs{
    // y_mode_prob
    {
        65,  32, 18, 144, 162, 194, 41, 51, 98, 132, 68,  18, 165, 217, 196, 45, 40, 78,
        173, 80, 19, 176, 240, 193, 64, 35, 46, 221, 135, 38, 194, 248, 121, 96, 85, 29,
    },
    // partition_prob
    {
        199, 122, 141, 0, 147, 63, 159, 0, 148, 133, 118, 0, 121, 104, 114, 0,
        174, 73,  87,  0, 92,  41, 83,  0, 82,  99,  50,  0, 53,  39,  39,  0,
        177, 58,  59,  0, 68,  26, 63,  0, 52,  79,  25,  0, 17,  14,  12,  0,
        222, 34,  30,  0, 72,  16, 44,  0, 58,  32,  12,  0, 10,  7,   6,   0,
    },
    // coef_probs
    {
        195, 29,  183, 84,  49,  136, 8,   42,  71,  0,   0,   0,   0,  0,  0,   0,  0,  0,
        31,  107, 169, 35,  99,  159, 17,  82,  140, 8,   66,  114, 2,  44, 76,  1,  19, 32,
        40,  132, 201, 29,  114, 187, 13,  91,  157, 7,   75,  127, 3,  58, 95,  1,  28, 47,
        69,  142, 221, 42,  122, 201, 15,  91,  159, 6,   67,  121, 1,  42, 77,  1,  17, 31,
        102, 148, 228, 67,  117, 204, 17,  82,  154, 6,   59,  114, 2,  39, 75,  1,  15, 29,
        156, 57,  233, 119, 57,  212, 58,  48,  163, 29,  40,  124, 12, 30, 81,  3,  12, 31,
        191, 107, 226, 124, 117, 204, 25,  99,  155, 0,   0,   0,   0,  0,  0,   0,  0,  0,
        29,  148, 210, 37,  126, 194, 8,   93,  157, 2,   68,  118, 1,  39, 69,  1,  17, 33,
        41,  151, 213, 27,  123, 193, 3,   82,  144, 1,   58,  105, 1,  32, 60,  1,  13, 26,
        59,  159, 220, 23,  126, 198, 4,   88,  151, 1,   66,  114, 1,  38, 71,  1,  18, 34,
        114, 136, 232, 51,  114, 207, 11,  83,  155, 3,   56,  105, 1,  33, 65,  1,  17, 34,
        149, 65,  234, 121, 57,  215, 61,  49,  166, 28,  36,  114, 12, 25, 76,  3,  16, 42,
        214, 49,  220, 132, 63,  188, 42,  65,  137, 0,   0,   0,   0,  0,  0,   0,  0,  0,
        85,  137, 221, 104, 131, 216, 49,  111, 192, 21,  87,  155, 2,  49, 87,  1,  16, 28,
        89,  163, 230, 90,  137, 220, 29,  100, 183, 10,  70,  135, 2,  42, 81,  1,  17, 33,
        108, 167, 237, 55,  133, 222, 15,  97,  179, 4,   72,  135, 1,  45, 85,  1,  19, 38,
        124, 146, 240, 66,  124, 224, 17,  88,  175, 4,   58,  122, 1,  36, 75,  1,  18, 37,
        141, 79,  241, 126, 70,  227, 66,  58,  182, 30,  44,  136, 12, 34, 96,  2,  20, 47,
        229, 99,  249, 143, 111, 235, 46,  109, 192, 0,   0,   0,   0,  0,  0,   0,  0,  0,
        82,  158, 236, 94,  146, 224, 25,  117, 191, 9,   87,  149, 3,  56, 99,  1,  33, 57,
        83,  167, 237, 68,  145, 222, 10,  103, 177, 2,   72,  131, 1,  41, 79,  1,  20, 39,
        99,  167, 239, 47,  141, 224, 10,  104, 178, 2,   73,  133, 1,  44, 85,  1,  22, 47,
        127, 145, 243, 71,  129, 228, 17,  93,  177, 3,   61,  124, 1,  41, 84,  1,  21, 52,
        157, 78,  244, 140, 72,  231, 69,  58,  184, 31,  44,  137, 14, 38, 105, 8,  23, 61,
        125, 34,  187, 52,  41,  133, 6,   31,  56,  0,   0,   0,   0,  0,  0,   0,  0,  0,
        37,  109, 153, 51,  102, 147, 23,  87,  128, 8,   67,  101, 1,  41, 63,  1,  19, 29,
        31,  154, 185, 17,  127, 175, 6,   96,  145, 2,   73,  114, 1,  51, 82,  1,  28, 45,
        23,  163, 200, 10,  131, 185, 2,   93,  148, 1,   67,  111, 1,  41, 69,  1,  14, 24,
        29,  176, 217, 12,  145, 201, 3,   101, 156, 1,   69,  111, 1,  39, 63,  1,  14, 23,
        57,  192, 233, 25,  154, 215, 6,   109, 167, 3,   78,  118, 1,  48, 69,  1,  21, 29,
        202, 105, 245, 108, 106, 216, 18,  90,  144, 0,   0,   0,   0,  0,  0,   0,  0,  0,
        33,  172, 219, 64,  149, 206, 14,  117, 177, 5,   90,  141, 2,  61, 95,  1,  37, 57,
        33,  179, 220, 11,  140, 198, 1,   89,  148, 1,   60,  104, 1,  33, 57,  1,  12, 21,
        30,  181, 221, 8,   141, 198, 1,   87,  145, 1,   58,  100, 1,  31, 55,  1,  12, 20,
        32,  186, 224, 7,   142, 198, 1,   86,  143, 1,   58,  100, 1,  31, 55,  1,  12, 22,
        57,  192, 227, 20,  143, 204, 3,   96,  154, 1,   68,  112, 1,  42, 69,  1,  19, 32,
        212, 35,  215, 113, 47,  169, 29,  48,  105, 0,   0,   0,   0,  0,  0,   0,  0,  0,
        74,  129, 203, 106, 120, 203, 49,  107, 178, 19,  84,  144, 4,  50, 84,  1,  15, 25,
        71,  172, 217, 44,  141, 209, 15,  102, 173, 6,   76,  133, 2,  51, 89,  1,  24, 42,
        64,  185, 231, 31,  148, 216, 8,   103, 175, 3,   74,  131, 1,  46, 81,  1,  18, 30,
        65,  196, 235, 25,  157, 221, 5,   105, 174, 1,   67,  120, 1,  38, 69,  1,  15, 30,
        65,  204, 238, 30,  156, 224, 7,   107, 177, 2,   70,  124, 1,  42, 73,  1,  18, 34,
        225, 86,  251, 144, 104, 235, 42,  99,  181, 0,   0,   0,   0,  0,  0,   0,  0,  0,
        85,  175, 239, 112, 165, 229, 29,  136, 200, 12,  103, 162, 6,  77, 123, 2,  53, 84,
        75,  183, 239, 30,  155, 221, 3,   106, 171, 1,   74,  128, 1,  44, 76,  1,  17, 28,
        73,  185, 240, 27,  159, 222, 2,   107, 172, 1,   75,  127, 1,  42, 73,  1,  17, 29,
        62,  190, 238, 21,  159, 222, 2,   107, 172, 1,   72,  122, 1,  40, 71,  1,  18, 32,
        61,  199, 240, 27,  161, 226, 4,   113, 180, 1,   76,  129, 1,  46, 80,  1,  23, 41,
        7,   27,  153, 5,   30,  95,  1,   16,  30,  0,   0,   0,   0,  0,  0,   0,  0,  0,
        50,  75,  127, 57,  75,  124, 27,  67,  108, 10,  54,  86,  1,  33, 52,  1,  12, 18,
        43,  125, 151, 26,  108, 148, 7,   83,  122, 2,   59,  89,  1,  38, 60,  1,  17, 27,
        23,  144, 163, 13,  112, 154, 2,   75,  117, 1,   50,  81,  1,  31, 51,  1,  14, 23,
        18,  162, 185, 6,   123, 171, 1,   78,  125, 1,   51,  86,  1,  31, 54,  1,  14, 23,
        15,  199, 227, 3,   150, 204, 1,   91,  146, 1,   55,  95,  1,  30, 53,  1,  11, 20,
        19,  55,  240, 19,  59,  196, 3,   52,  105, 0,   0,   0,   0,  0,  0,   0,  0,  0,
        41,  166, 207, 104, 153, 199, 31,  123, 181, 14,  101, 152, 5,  72, 106, 1,  36, 52,
        35,  176, 211, 12,  131, 190, 2,   88,  144, 1,   60,  101, 1,  36, 60,  1,  16, 28,
        28,  183, 213, 8,   134, 191, 1,   86,  142, 1,   56,  96,  1,  30, 53,  1,  12, 20,
        20,  190, 215, 4,   135, 192, 1,   84,  139, 1,   53,  91,  1,  28, 49,  1,  11, 20,
        13,  196, 216, 2,   137, 192, 1,   86,  143, 1,   57,  99,  1,  32, 56,  1,  13, 24,
        211, 29,  217, 96,  47,  156, 22,  43,  87,  0,   0,   0,   0,  0,  0,   0,  0,  0,
        78,  120, 193, 111, 116, 186, 46,  102, 164, 15,  80,  128, 2,  49, 76,  1,  18, 28,
        71,  161, 203, 42,  132, 192, 10,  98,  150, 3,   69,  109, 1,  44, 70,  1,  18, 29,
        57,  186, 211, 30,  140, 196, 4,   93,  146, 1,   62,  102, 1,  38, 65,  1,  16, 27,
        47,  199, 217, 14,  145, 196, 1,   88,  142, 1,   57,  98,  1,  36, 62,  1,  15, 26,
        26,  219, 229, 5,   155, 207, 1,   94,  151, 1,   60,  104, 1,  36, 62,  1,  16, 28,
        233, 29,  248, 146, 47,  220, 43,  52,  140, 0,   0,   0,   0,  0,  0,   0,  0,  0,
        100, 163, 232, 179, 161, 222, 63,  142, 204, 37,  113, 174, 26, 89, 137, 18, 68, 97,
        85,  181, 230, 32,  146, 209, 7,   100, 164, 3,   71,  121, 1,  45, 77,  1,  18, 30,
        65,  187, 230, 20,  148, 207, 2,   97,  159, 1,   68,  116, 1,  40, 70,  1,  14, 29,
        40,  194, 227, 8,   147, 204, 1,   94,  155, 1,   65,  112, 1,  39, 66,  1,  14, 26,
        16,  208, 228, 3,   151, 207, 1,   98,  160, 1,   67,  117, 1,  41, 74,  1,  17, 31,
        17,  38,  140, 7,   34,  80,  1,   17,  29,  0,   0,   0,   0,  0,  0,   0,  0,  0,
        37,  75,  128, 41,  76,  128, 26,  66,  116, 12,  52,  94,  2,  32, 55,  1,  10, 16,
        50,  127, 154, 37,  109, 152, 16,  82,  121, 5,   59,  85,  1,  35, 54,  1,  13, 20,
        40,  142, 167, 17,  110, 157, 2,   71,  112, 1,   44,  72,  1,  27, 45,  1,  11, 17,
        30,  175, 188, 9,   124, 169, 1,   74,  116, 1,   48,  78,  1,  30, 49,  1,  11, 18,
        10,  222, 223, 2,   150, 194, 1,   83,  128, 1,   48,  79,  1,  27, 45,  1,  11, 17,
        36,  41,  235, 29,  36,  193, 10,  27,  111, 0,   0,   0,   0,  0,  0,   0,  0,  0,
        85,  165, 222, 177, 162, 215, 110, 135, 195, 57,  113, 168, 23, 83, 120, 10, 49, 61,
        85,  190, 223, 36,  139, 200, 5,   90,  146, 1,   60,  103, 1,  38, 65,  1,  18, 30,
        72,  202, 223, 23,  141, 199, 2,   86,  140, 1,   56,  97,  1,  36, 61,  1,  16, 27,
        55,  218, 225, 13,  145, 200, 1,   86,  141, 1,   57,  99,  1,  35, 61,  1,  13, 22,
        15,  235, 212, 1,   132, 184, 1,   84,  139, 1,   57,  97,  1,  34, 56,  1,  14, 23,
        181, 21,  201, 61,  37,  123, 10,  38,  71,  0,   0,   0,   0,  0,  0,   0,  0,  0,
        47,  106, 172, 95,  104, 173, 42,  93,  159, 18,  77,  131, 4,  50, 81,  1,  17, 23,
        62,  147, 199, 44,  130, 189, 28,  102, 154, 18,  75,  115, 2,  44, 65,  1,  12, 19,
        55,  153, 210, 24,  130, 194, 3,   93,  146, 1,   61,  97,  1,  31, 50,  1,  10, 16,
        49,  186, 223, 17,  148, 204, 1,   96,  142, 1,   53,  83,  1,  26, 44,  1,  11, 17,
        13,  217, 212, 2,   136, 180, 1,   78,  124, 1,   50,  83,  1,  29, 49,  1,  14, 23,
        197, 13,  247, 82,  17,  222, 25,  17,  162, 0,   0,   0,   0,  0,  0,   0,  0,  0,
        126, 186, 247, 234, 191, 243, 176, 177, 234, 104, 158, 220, 66, 128, 186, 55, 90, 137,
        111, 197, 242, 46,  158, 219, 9,   104, 171, 2,   65,  125, 1,  44, 80,  1,  17, 91,
        104, 208, 245, 39,  168, 224, 3,   109, 162, 1,   79,  124, 1,  50, 102, 1,  43, 102,
        84,  220, 246, 31,  177, 231, 2,   115, 180, 1,   79,  134, 1,  55, 77,  1,  60, 79,
        43,  243, 240, 8,   180, 217, 1,   115, 166, 1,   84,  121, 1,  51, 67,  1,  16, 6,
    },
    // switchable_interp_prob
    {235, 162, 36, 255, 34, 3, 149, 144},
    // inter_mode_prob
    {
        2,  173, 34, 0,  7,  145, 85, 0,  7,  166, 63, 0,  7,  94,
        66, 0,   8,  64, 46, 0,   17, 81, 31, 0,   25, 29, 30, 0,
    },
    // intra_inter_prob
    {9, 102, 187, 225},
    // comp_inter_prob
    {9, 102, 187, 225, 0},
    // single_ref_prob
    {33, 16, 77, 74, 142, 142, 172, 170, 238, 247},
    // comp_ref_prob
    {50, 126, 123, 221, 226},
    // tx_32x32_prob
    {3, 136, 37, 5, 52, 13},
    // tx_16x16_prob
    {20, 152, 15, 101},
    // tx_8x8_prob
    {100, 66},
    // skip_probs
    {192, 128, 64},
    // joints
    {32, 64, 96},
    // sign
    {128, 128},
    // classes
    {
        224, 144, 192, 168, 192, 176, 192, 198, 198, 245,
        216, 128, 176, 160, 176, 176, 192, 198, 198, 208,
    },
    // class_0
    {216, 208},
    // prob_bits
    {
        136, 140, 148, 160, 176, 192, 224, 234, 234, 240,
        136, 140, 148, 160, 176, 192, 224, 234, 234, 240,
    },
    // class_0_fr
    {128, 128, 64, 96, 112, 64, 128, 128, 64, 96, 112, 64},
    // fr
    {64, 96, 64, 64, 96, 64},
    // class_0_hp
    {160, 160},
    // high_precision
    {128, 128},
};

class VpxRangeEncoder {
public:
    VpxRangeEncoder() { Write(false); }

    void Write(i32 value, i32 value_size) {
        for (i32 bit = value_size - 1; bit >= 0; --bit) {
            Write(((value >> bit) & 1) != 0);
        }
    }

    void Write(bool bit) { Write(bit, 128); }

    void Write(bool bit, i32 probability) {
        u32 local_range = range_;
        const u32 split = 1u + (((local_range - 1u) * static_cast<u32>(probability)) >> 8);
        local_range = split;

        if (bit) {
            low_value_ += split;
            local_range = range_ - split;
        }

        i32 shift = local_range == 0u ? 0 : (static_cast<i32>(std::countl_zero(local_range)) - 24);
        local_range <<= shift;
        count_ += shift;

        if (count_ >= 0) {
            const i32 offset = shift - count_;
            if (offset > 0 && ((low_value_ << (offset - 1)) >> 31) != 0) {
                if (!buf_.empty()) {
                    std::size_t pos = buf_.size() - 1;
                    while (pos > 0 && buf_[pos] == 0xFFu) {
                        buf_[pos] = 0u;
                        --pos;
                    }
                    buf_[pos] = (buf_[pos] == 0xFFu) ? 0u : static_cast<u8>(buf_[pos] + 1u);
                }
            }
            buf_.push_back(static_cast<u8>(low_value_ >> (24 - offset)));
            low_value_ <<= offset;
            shift = count_;
            low_value_ &= 0xFFFFFFu;
            count_ -= 8;
        }

        low_value_ <<= shift;
        range_ = local_range;
    }

    void End() {
        for (std::size_t i = 0; i < 32; ++i) {
            Write(false);
        }
    }

    std::vector<u8>& Bytes() { return buf_; }

private:
    std::vector<u8> buf_;
    u32 low_value_ = 0;
    u32 range_ = 0xFFu;
    i32 count_ = -24;
};

class VpxBitWriter {
public:
    void WriteU(u32 value, u32 bit_count) {
        for (u32 i = 0; i < bit_count; ++i) {
            const u32 bit = (value >> (bit_count - 1u - i)) & 1u;
            cur_byte_ = static_cast<u8>((cur_byte_ << 1) | bit);
            ++cur_bits_;
            if (cur_bits_ == 8) {
                bytes_.push_back(cur_byte_);
                cur_byte_ = 0;
                cur_bits_ = 0;
            }
        }
    }

    void WriteS(i32 value, u32 mag_bits) {
        const bool neg = value < 0;
        const u32 mag = static_cast<u32>(neg ? -value : value);
        WriteU((mag << 1) | (neg ? 1u : 0u), mag_bits + 1u);
    }

    void WriteDeltaQ(i32 value) {
        const bool coded = value != 0;
        WriteBit(coded);
        if (coded) {
            WriteS(value, 4u);
        }
    }

    void WriteBit(bool state) { WriteU(state ? 1u : 0u, 1u); }

    void Flush() {
        if (cur_bits_ != 0) {
            cur_byte_ <<= (8u - cur_bits_);
            bytes_.push_back(cur_byte_);
            cur_byte_ = 0;
            cur_bits_ = 0;
        }
    }

    std::vector<u8>& Bytes() { return bytes_; }

private:
    std::vector<u8> bytes_;
    u8 cur_byte_ = 0;
    u32 cur_bits_ = 0;
};

i32 CalcVp9MinLog2TileCols(i32 frame_width) {
    const i32 sb64_cols = (std::max(1, frame_width) + 63) / 64;
    i32 min_log2 = 0;
    while ((64 << min_log2) < sb64_cols) {
        ++min_log2;
    }
    return min_log2;
}

i32 CalcVp9MaxLog2TileCols(i32 frame_width) {
    const i32 sb64_cols = (std::max(1, frame_width) + 63) / 64;
    i32 max_log2 = 1;
    while ((sb64_cols >> max_log2) >= 4) {
        ++max_log2;
    }
    return max_log2 - 1;
}

i32 Vp9RecenterNonNeg(i32 new_prob, i32 old_prob) {
    if (new_prob > old_prob * 2) return new_prob;
    if (new_prob >= old_prob) return (new_prob - old_prob) * 2;
    return (old_prob - new_prob) * 2 - 1;
}

i32 Vp9RemapProbability(i32 new_prob, i32 old_prob) {
    --new_prob;
    --old_prob;
    const u8 idx = (old_prob * 2 <= 0xFF)
                       ? static_cast<u8>(std::max(0, Vp9RecenterNonNeg(new_prob, old_prob) - 1))
                       : static_cast<u8>(std::max(
                             0, Vp9RecenterNonNeg(0xFF - 1 - new_prob, 0xFF - 1 - old_prob) - 1));
    return static_cast<i32>((idx + 7) % 13 == 0 ? (idx + 7) / 13 - 1 : idx + 20 - (idx + 7) / 13);
}

bool WriteVp9LessThan(VpxRangeEncoder& writer, i32 value, i32 test) {
    const bool is_lt = value < test;
    writer.Write(!is_lt);
    return is_lt;
}

void EncodeVp9TermSubExp(VpxRangeEncoder& writer, i32 value) {
    if (WriteVp9LessThan(writer, value, 16)) {
        writer.Write(value, 4);
    } else if (WriteVp9LessThan(writer, value, 32)) {
        writer.Write(value - 16, 4);
    } else if (WriteVp9LessThan(writer, value, 64)) {
        writer.Write(value - 32, 5);
    } else {
        value -= 64;
        constexpr i32 kSize = 8;
        const i32 mask = (1 << kSize) - 191;
        const i32 delta = value - mask;
        if (delta < 0) {
            writer.Write(value, kSize - 1);
        } else {
            writer.Write(delta / 2 + mask, kSize - 1);
            writer.Write(delta & 1, 1);
        }
    }
}

void WriteVp9ProbUpdate(VpxRangeEncoder& writer, u8 new_prob, u8 old_prob) {
    const bool update = new_prob != old_prob;
    writer.Write(update, static_cast<i32>(kVp9DiffUpdateProb));
    if (update) {
        EncodeVp9TermSubExp(writer, Vp9RemapProbability(new_prob, old_prob));
    }
}

template <std::size_t N>
void WriteVp9ProbArray(VpxRangeEncoder& writer, const std::array<u8, N>& new_prob,
                       const std::array<u8, N>& old_prob) {
    for (std::size_t i = 0; i < N; ++i) {
        WriteVp9ProbUpdate(writer, new_prob[i], old_prob[i]);
    }
}

template <std::size_t N>
void WriteVp9ProbArrayAligned4(VpxRangeEncoder& writer, const std::array<u8, N>& new_prob,
                               const std::array<u8, N>& old_prob) {
    for (std::size_t i = 0; i + 2 < N; i += 4) {
        WriteVp9ProbUpdate(writer, new_prob[i + 0], old_prob[i + 0]);
        WriteVp9ProbUpdate(writer, new_prob[i + 1], old_prob[i + 1]);
        WriteVp9ProbUpdate(writer, new_prob[i + 2], old_prob[i + 2]);
    }
}

void WriteVp9CoefProbUpdates(VpxRangeEncoder& writer, i32 tx_mode,
                             const std::array<u8, 1728>& new_prob,
                             const std::array<u8, 1728>& old_prob) {
    constexpr u32 kBlockBytes = 2u * 2u * 6u * 6u * 3u;
    for (u32 block_index = 0; block_index < 4u; ++block_index) {
        const u32 base_index = block_index * kBlockBytes;
        const bool update = !std::equal(new_prob.begin() + base_index,
                                        new_prob.begin() + base_index + kBlockBytes,
                                        old_prob.begin() + base_index);
        writer.Write(update);
        if (update) {
            u32 index = base_index;
            for (i32 i = 0; i < 2; ++i) {
                for (i32 j = 0; j < 2; ++j) {
                    for (i32 k = 0; k < 6; ++k) {
                        for (i32 l = 0; l < 6; ++l) {
                            if (k != 0 || l < 3) {
                                WriteVp9ProbUpdate(writer, new_prob[index + 0], old_prob[index + 0]);
                                WriteVp9ProbUpdate(writer, new_prob[index + 1], old_prob[index + 1]);
                                WriteVp9ProbUpdate(writer, new_prob[index + 2], old_prob[index + 2]);
                            }
                            index += 3u;
                        }
                    }
                }
            }
        }
        if (block_index == static_cast<u32>(tx_mode)) {
            break;
        }
    }
}

void WriteVp9MvProbUpdate(VpxRangeEncoder& writer, u8 new_prob, u8 old_prob) {
    const bool update = new_prob != old_prob;
    writer.Write(update, static_cast<i32>(kVp9DiffUpdateProb));
    if (update) {
        writer.Write(new_prob >> 1, 7);
    }
}

void ConvertVp9Probs(const NvdecVp9EntropyProbs& src, Vp9NormalizedProbs& dst) {
    dst.inter_mode_prob = src.inter_mode_prob;
    dst.intra_inter_prob = src.intra_inter_prob;
    dst.tx_8x8_prob = src.tx_8x8_prob;
    dst.tx_16x16_prob = src.tx_16x16_prob;
    dst.tx_32x32_prob = src.tx_32x32_prob;

    for (std::size_t i = 0; i < 4; ++i) {
        for (std::size_t j = 0; j < 9; ++j) {
            dst.y_mode_prob[j + 9 * i] = (j < 8) ? src.y_mode_prob_e0e7[i][j] : src.y_mode_prob_e8[i];
        }
    }

    dst.partition_prob = src.partition_prob;
    dst.switchable_interp_prob = src.switchable_interp_prob;
    dst.comp_inter_prob = src.comp_inter_prob;
    dst.skip_probs = src.skip_probs;
    dst.joints = src.joints;
    dst.sign = src.sign;
    dst.class_0 = src.class_0;
    dst.fr = src.fr;
    dst.class_0_hp = src.class_0_hp;
    dst.high_precision = src.high_precision;
    dst.classes = src.classes;
    dst.class_0_fr = src.class_0_fr;
    dst.prob_bits = src.pred_bits;
    dst.single_ref_prob = src.single_ref_prob;
    dst.comp_ref_prob = src.comp_ref_prob;

    for (std::size_t i = 0; i < src.coef_probs.size(); i += 4) {
        const std::size_t j = i - i / 4;
        dst.coef_probs[j + 0] = src.coef_probs[i + 0];
        dst.coef_probs[j + 1] = src.coef_probs[i + 1];
        dst.coef_probs[j + 2] = src.coef_probs[i + 2];
    }
}

Vp9FrameParams ConvertVp9PicInfo(const NvdecVp9PictureInfo& pic, const NvdecVp9EntropyProbs& probs,
                                 const std::array<u64, 4>& luma_offsets) {
    Vp9FrameParams p{};
    p.bitstream_size = pic.bitstream_size;
    p.frame_offsets = luma_offsets;
    p.ref_frame_sign_bias = pic.ref_frame_sign_bias;
    p.base_q_index = pic.base_q_index;
    p.y_dc_delta_q = static_cast<i8>(pic.y_dc_delta_q);
    p.uv_dc_delta_q = static_cast<i8>(pic.uv_dc_delta_q);
    p.uv_ac_delta_q = static_cast<i8>(pic.uv_ac_delta_q);
    p.transform_mode = pic.tx_mode;
    p.interp_filter = pic.interp_filter;
    p.reference_mode = pic.reference_mode;
    p.log2_tile_cols = pic.log2_tile_cols;
    p.log2_tile_rows = pic.log2_tile_rows;
    p.ref_deltas = pic.loop_filter.ref_deltas;
    p.mode_deltas = pic.loop_filter.mode_deltas;
    p.last_frame_size = pic.last_frame_size;
    p.frame_size = pic.current_frame_size;
    p.first_level = pic.first_level;
    p.sharpness_level = pic.sharpness_level;
    p.is_key_frame = (pic.vp9_flags & (1u << 0)) != 0;
    p.last_frame_was_key = (pic.vp9_flags & (1u << 1)) != 0;
    p.error_resilient_mode = (pic.vp9_flags & (1u << 3)) != 0;
    p.last_frame_shown = (pic.vp9_flags & (1u << 4)) != 0;
    p.intra_only = (pic.vp9_flags & (1u << 5)) != 0;
    p.show_frame = true;
    p.lossless = pic.lossless != 0;
    p.allow_high_precision_mv = pic.allow_high_precision_mv != 0;
    p.segment_enabled = pic.segmentation.enabled != 0;
    p.mode_ref_delta_enabled = pic.loop_filter.mode_ref_delta_enabled != 0;
    p.segmentation = pic.segmentation;
    p.seg_tree_probs = probs.mb_segment_tree_probs;
    p.seg_pred_probs = probs.segment_pred_probs;
    ConvertVp9Probs(probs, p.entropy);
    return p;
}

}  // namespace

Vp9FrameComposer::Vp9FrameComposer() {
    Reset();
}

void Vp9FrameComposer::Reset() {
    loop_filter_ref_deltas_.fill(0);
    loop_filter_mode_deltas_.fill(0);
    next_frame_ = {};
    frame_ctxs_.fill(kVp9DefaultProbs);
    prev_frame_probs_ = kVp9DefaultProbs;
    last_segmentation_ = {};
    swap_ref_indices_ = false;
}

std::vector<u8> Vp9FrameComposer::ComposeFrame(const NvdecVp9PictureInfo& pic_info,
                                               const NvdecVp9EntropyProbs& raw_probs,
                                               const std::array<u64, 4>& luma_offsets,
                                               std::span<const u8> raw_bitstream,
                                               bool& out_is_keyframe,
                                               bool& out_is_hidden,
                                               u32& out_width,
                                               u32& out_height) {
    BufferedFrame incoming{};
    incoming.info = ConvertVp9PicInfo(pic_info, raw_probs, luma_offsets);
    incoming.bitstream.assign(raw_bitstream.begin(), raw_bitstream.end());

    BufferedFrame current{};
    if (!next_frame_.bitstream.empty()) {
        next_frame_.info.show_frame = incoming.info.last_frame_shown;
        current = std::move(next_frame_);
        next_frame_ = std::move(incoming);
    } else {
        current = incoming;
        next_frame_ = std::move(incoming);
    }

    Vp9FrameParams& info = current.info;
    const u32 frame_w = static_cast<u32>(std::max<i32>(1, info.frame_size.width));
    const u32 frame_h = static_cast<u32>(std::max<i32>(1, info.frame_size.height));
    out_width = frame_w;
    out_height = frame_h;
    out_is_keyframe = info.is_key_frame;
    out_is_hidden = !info.show_frame;

    // 1. Uncompressed VP9 frame header
    VpxBitWriter uncomp{};
    uncomp.WriteU(2u, 2u);                      // frame_marker
    uncomp.WriteU(0u, 2u);                      // profile 0 (8-bit 4:2:0)
    uncomp.WriteBit(false);                     // show_existing_frame
    uncomp.WriteBit(!info.is_key_frame);        // frame_type (0=key, 1=inter)
    uncomp.WriteBit(info.show_frame);           // show_frame
    uncomp.WriteBit(info.error_resilient_mode); // error_resilient_mode

    if (info.is_key_frame) {
        uncomp.WriteU(kVp9FrameSyncCode, 24u);
        uncomp.WriteU(0u, 3u);  // color_space
        uncomp.WriteU(0u, 1u);  // color_range
        uncomp.WriteU(frame_w - 1u, 16u);
        uncomp.WriteU(frame_h - 1u, 16u);
        uncomp.WriteBit(false);  // render_and_frame_size_different

        prev_frame_probs_ = kVp9DefaultProbs;
        swap_ref_indices_ = false;
        loop_filter_ref_deltas_.fill(0);
        loop_filter_mode_deltas_.fill(0);
        frame_ctxs_.fill(kVp9DefaultProbs);
        info.intra_only = true;
    } else {
        if (!info.show_frame) {
            uncomp.WriteBit(info.intra_only);
        } else {
            info.intra_only = false;
        }
        if (!info.error_resilient_mode) {
            uncomp.WriteU(0u, 2u);  // reset_frame_context
        }

        const auto& curr_offsets = info.frame_offsets;
        const auto& next_offsets = next_frame_.info.frame_offsets;
        const bool ref_frames_different = curr_offsets[1] != curr_offsets[2];
        const bool next_references_swap =
            (next_offsets[1] == curr_offsets[2]) || (next_offsets[2] == curr_offsets[1]);
        const bool needs_ref_swap = ref_frames_different && next_references_swap;
        if (needs_ref_swap) {
            swap_ref_indices_ = !swap_ref_indices_;
        }

        u32 refresh_flags = 0u;
        for (u32 idx = 0; idx < 3u; ++idx) {
            if (curr_offsets[3] == next_offsets[idx]) {
                refresh_flags |= (1u << idx);
            }
        }
        if (swap_ref_indices_) {
            const u32 golden = (refresh_flags >> 1) & 1u;
            const u32 alt = (refresh_flags >> 2) & 1u;
            refresh_flags = (refresh_flags & ~0x6u) | (alt << 1) | (golden << 2);
        }

        if (info.intra_only) {
            uncomp.WriteU(kVp9FrameSyncCode, 24u);
            uncomp.WriteU(refresh_flags, 8u);
            uncomp.WriteU(frame_w - 1u, 16u);
            uncomp.WriteU(frame_h - 1u, 16u);
            uncomp.WriteBit(false);
        } else {
            const bool swap_indices = needs_ref_swap ^ swap_ref_indices_;
            const std::array<u32, 3> ref_idx =
                swap_indices ? std::array<u32, 3>{0u, 2u, 1u} : std::array<u32, 3>{0u, 1u, 2u};
            uncomp.WriteU(refresh_flags, 8u);
            for (std::size_t idx = 1; idx < 4; ++idx) {
                uncomp.WriteU(ref_idx[idx - 1], 3u);
                uncomp.WriteU(static_cast<u32>(info.ref_frame_sign_bias[idx]) & 1u, 1u);
            }
            const bool same_as_last =
                (info.last_frame_size.width == 0 && info.last_frame_size.height == 0) ||
                (info.last_frame_size.width == info.frame_size.width &&
                 info.last_frame_size.height == info.frame_size.height);
            if (same_as_last) {
                uncomp.WriteBit(true);  // frame_size_with_refs: found_ref = 1
            } else {
                uncomp.WriteBit(false);
                uncomp.WriteBit(false);
                uncomp.WriteBit(false);
                uncomp.WriteU(frame_w - 1u, 16u);
                uncomp.WriteU(frame_h - 1u, 16u);
            }
            uncomp.WriteBit(false);  // render_and_frame_size_different
            uncomp.WriteBit(info.allow_high_precision_mv);
            uncomp.WriteBit(info.interp_filter == 4);
            if (info.interp_filter != 4) {
                uncomp.WriteU(static_cast<u32>(info.interp_filter), 2u);
            }
        }
    }

    if (!info.error_resilient_mode) {
        uncomp.WriteBit(true);  // refresh_frame_context
        uncomp.WriteBit(true);  // frame_parallel_decoding_mode
    }

    const u32 frame_ctx_idx = info.show_frame ? 0u : 1u;
    uncomp.WriteU(frame_ctx_idx, 2u);
    prev_frame_probs_ = frame_ctxs_[frame_ctx_idx];
    frame_ctxs_[frame_ctx_idx] = info.entropy;

    // Loop filter parameters
    uncomp.WriteU(info.first_level, 6u);
    uncomp.WriteU(info.sharpness_level, 3u);
    uncomp.WriteBit(info.mode_ref_delta_enabled);
    if (info.mode_ref_delta_enabled) {
        std::array<bool, 4> upd_ref{};
        std::array<bool, 2> upd_mode{};
        bool any_update = false;
        for (std::size_t i = 0; i < 4; ++i) {
            upd_ref[i] = loop_filter_ref_deltas_[i] != info.ref_deltas[i];
            any_update |= upd_ref[i];
        }
        for (std::size_t i = 0; i < 2; ++i) {
            upd_mode[i] = loop_filter_mode_deltas_[i] != info.mode_deltas[i];
            any_update |= upd_mode[i];
        }
        uncomp.WriteBit(any_update);
        if (any_update) {
            for (std::size_t i = 0; i < 4; ++i) {
                uncomp.WriteBit(upd_ref[i]);
                if (upd_ref[i]) {
                    uncomp.WriteS(info.ref_deltas[i], 6u);
                }
            }
            for (std::size_t i = 0; i < 2; ++i) {
                uncomp.WriteBit(upd_mode[i]);
                if (upd_mode[i]) {
                    uncomp.WriteS(info.mode_deltas[i], 6u);
                }
            }
            loop_filter_ref_deltas_ = info.ref_deltas;
            loop_filter_mode_deltas_ = info.mode_deltas;
        }
    }

    // Quantization parameters
    uncomp.WriteU(static_cast<u32>(info.base_q_index) & 0xFFu, 8u);
    uncomp.WriteDeltaQ(info.y_dc_delta_q);
    uncomp.WriteDeltaQ(info.uv_dc_delta_q);
    uncomp.WriteDeltaQ(info.uv_ac_delta_q);

    // Segmentation parameters
    const bool seg_enabled = info.segmentation.enabled != 0;
    uncomp.WriteBit(seg_enabled);
    if (seg_enabled) {
        const bool update_map = info.segmentation.update_map != 0;
        uncomp.WriteBit(update_map);
        if (update_map) {
            auto write_seg_prob = [&](u8 prob) {
                const bool coded = prob != 255u;
                uncomp.WriteBit(coded);
                if (coded) uncomp.WriteU(prob, 8u);
            };
            for (u8 prob : info.seg_tree_probs) write_seg_prob(prob);
            const bool temporal_update = info.segmentation.temporal_update != 0;
            uncomp.WriteBit(temporal_update);
            if (temporal_update) {
                for (u8 prob : info.seg_pred_probs) write_seg_prob(prob);
            }
        }
        if (last_segmentation_ == info.segmentation) {
            uncomp.WriteBit(false);
        } else {
            last_segmentation_ = info.segmentation;
            uncomp.WriteBit(true);
            uncomp.WriteBit(info.segmentation.abs_delta != 0);
            for (std::size_t i = 0; i < 8; ++i) {
                const bool q_en = info.segmentation.feature_enabled[i][0] != 0;
                uncomp.WriteBit(q_en);
                if (q_en) uncomp.WriteS(info.segmentation.feature_data[i][0], 8u);

                const bool lf_en = info.segmentation.feature_enabled[i][1] != 0;
                uncomp.WriteBit(lf_en);
                if (lf_en) uncomp.WriteS(info.segmentation.feature_data[i][1], 6u);

                const bool ref_en = info.segmentation.feature_enabled[i][2] != 0;
                uncomp.WriteBit(ref_en);
                if (ref_en) uncomp.WriteU(static_cast<u32>(info.segmentation.feature_data[i][2]), 2u);

                const bool skip_en = info.segmentation.feature_enabled[i][3] != 0;
                uncomp.WriteBit(skip_en);
            }
        }
    }

    // Tile info
    const i32 min_tile_cols = CalcVp9MinLog2TileCols(static_cast<i32>(frame_w));
    const i32 max_tile_cols = std::max(min_tile_cols, CalcVp9MaxLog2TileCols(static_cast<i32>(frame_w)));
    const i32 clamped_tile_cols = std::clamp(info.log2_tile_cols, min_tile_cols, max_tile_cols);
    const u32 tile_cols_diff = static_cast<u32>(clamped_tile_cols - min_tile_cols);
    const u32 tile_cols_mask = (1u << tile_cols_diff) - 1u;
    if (clamped_tile_cols < max_tile_cols) {
        uncomp.WriteU(tile_cols_mask << 1, tile_cols_diff + 1u);
    } else if (tile_cols_diff > 0) {
        uncomp.WriteU(tile_cols_mask, tile_cols_diff);
    }

    const bool tile_rows_nonzero = info.log2_tile_rows != 0;
    uncomp.WriteBit(tile_rows_nonzero);
    if (tile_rows_nonzero) {
        uncomp.WriteBit(info.log2_tile_rows > 1);
    }

    // 2. Compressed VP9 frame header (range-coded probability updates)
    VpxRangeEncoder comp{};
    const bool update_probs = !info.is_key_frame && info.show_frame;
    if (!info.lossless) {
        if (info.transform_mode >= 3) {
            comp.Write(3, 2);
            comp.Write(info.transform_mode == 4);
        } else {
            comp.Write(info.transform_mode, 2);
        }
    }

    if (info.transform_mode == 4) {
        WriteVp9ProbArray(comp, info.entropy.tx_8x8_prob, prev_frame_probs_.tx_8x8_prob);
        WriteVp9ProbArray(comp, info.entropy.tx_16x16_prob, prev_frame_probs_.tx_16x16_prob);
        WriteVp9ProbArray(comp, info.entropy.tx_32x32_prob, prev_frame_probs_.tx_32x32_prob);
        if (update_probs) {
            prev_frame_probs_.tx_8x8_prob = info.entropy.tx_8x8_prob;
            prev_frame_probs_.tx_16x16_prob = info.entropy.tx_16x16_prob;
            prev_frame_probs_.tx_32x32_prob = info.entropy.tx_32x32_prob;
        }
    }

    WriteVp9CoefProbUpdates(comp, info.transform_mode, info.entropy.coef_probs, prev_frame_probs_.coef_probs);
    WriteVp9ProbArray(comp, info.entropy.skip_probs, prev_frame_probs_.skip_probs);
    if (update_probs) {
        prev_frame_probs_.coef_probs = info.entropy.coef_probs;
        prev_frame_probs_.skip_probs = info.entropy.skip_probs;
    }

    if (!info.intra_only) {
        WriteVp9ProbArrayAligned4(comp, info.entropy.inter_mode_prob, prev_frame_probs_.inter_mode_prob);
        if (info.interp_filter == 4) {
            WriteVp9ProbArray(comp, info.entropy.switchable_interp_prob,
                              prev_frame_probs_.switchable_interp_prob);
            if (update_probs) {
                prev_frame_probs_.switchable_interp_prob = info.entropy.switchable_interp_prob;
            }
        }
        WriteVp9ProbArray(comp, info.entropy.intra_inter_prob, prev_frame_probs_.intra_inter_prob);

        if ((info.ref_frame_sign_bias[1] & 1) != (info.ref_frame_sign_bias[2] & 1) ||
            (info.ref_frame_sign_bias[1] & 1) != (info.ref_frame_sign_bias[3] & 1)) {
            if (info.reference_mode >= 1) {
                comp.Write(1, 1);
                comp.Write(info.reference_mode == 2);
            } else {
                comp.Write(0, 1);
            }
        }

        if (info.reference_mode == 2) {
            WriteVp9ProbArray(comp, info.entropy.comp_inter_prob, prev_frame_probs_.comp_inter_prob);
            if (update_probs) prev_frame_probs_.comp_inter_prob = info.entropy.comp_inter_prob;
        }
        if (info.reference_mode != 1) {
            WriteVp9ProbArray(comp, info.entropy.single_ref_prob, prev_frame_probs_.single_ref_prob);
            if (update_probs) prev_frame_probs_.single_ref_prob = info.entropy.single_ref_prob;
        }
        if (info.reference_mode != 0) {
            WriteVp9ProbArray(comp, info.entropy.comp_ref_prob, prev_frame_probs_.comp_ref_prob);
            if (update_probs) prev_frame_probs_.comp_ref_prob = info.entropy.comp_ref_prob;
        }

        WriteVp9ProbArray(comp, info.entropy.y_mode_prob, prev_frame_probs_.y_mode_prob);
        WriteVp9ProbArrayAligned4(comp, info.entropy.partition_prob, prev_frame_probs_.partition_prob);

        for (std::size_t i = 0; i < 3; ++i) {
            WriteVp9MvProbUpdate(comp, info.entropy.joints[i], prev_frame_probs_.joints[i]);
        }
        if (update_probs) {
            prev_frame_probs_.inter_mode_prob = info.entropy.inter_mode_prob;
            prev_frame_probs_.intra_inter_prob = info.entropy.intra_inter_prob;
            prev_frame_probs_.y_mode_prob = info.entropy.y_mode_prob;
            prev_frame_probs_.partition_prob = info.entropy.partition_prob;
            prev_frame_probs_.joints = info.entropy.joints;
        }

        for (std::size_t i = 0; i < 2; ++i) {
            WriteVp9MvProbUpdate(comp, info.entropy.sign[i], prev_frame_probs_.sign[i]);
            for (std::size_t j = 0; j < 10; ++j) {
                const std::size_t idx = i * 10 + j;
                WriteVp9MvProbUpdate(comp, info.entropy.classes[idx], prev_frame_probs_.classes[idx]);
            }
            WriteVp9MvProbUpdate(comp, info.entropy.class_0[i], prev_frame_probs_.class_0[i]);
            for (std::size_t j = 0; j < 10; ++j) {
                const std::size_t idx = i * 10 + j;
                WriteVp9MvProbUpdate(comp, info.entropy.prob_bits[idx], prev_frame_probs_.prob_bits[idx]);
            }
        }

        for (std::size_t i = 0; i < 2; ++i) {
            for (std::size_t j = 0; j < 2; ++j) {
                for (std::size_t k = 0; k < 3; ++k) {
                    const std::size_t idx = i * 6 + j * 3 + k;
                    WriteVp9MvProbUpdate(comp, info.entropy.class_0_fr[idx],
                                         prev_frame_probs_.class_0_fr[idx]);
                }
            }
            for (std::size_t j = 0; j < 3; ++j) {
                const std::size_t idx = i * 3 + j;
                WriteVp9MvProbUpdate(comp, info.entropy.fr[idx], prev_frame_probs_.fr[idx]);
            }
        }

        if (info.allow_high_precision_mv) {
            for (std::size_t i = 0; i < 2; ++i) {
                WriteVp9MvProbUpdate(comp, info.entropy.class_0_hp[i], prev_frame_probs_.class_0_hp[i]);
                WriteVp9MvProbUpdate(comp, info.entropy.high_precision[i],
                                     prev_frame_probs_.high_precision[i]);
            }
        }

        if (update_probs) {
            prev_frame_probs_.sign = info.entropy.sign;
            prev_frame_probs_.classes = info.entropy.classes;
            prev_frame_probs_.class_0 = info.entropy.class_0;
            prev_frame_probs_.prob_bits = info.entropy.prob_bits;
            prev_frame_probs_.class_0_fr = info.entropy.class_0_fr;
            prev_frame_probs_.fr = info.entropy.fr;
            prev_frame_probs_.class_0_hp = info.entropy.class_0_hp;
            prev_frame_probs_.high_precision = info.entropy.high_precision;
        }
    }

    comp.End();
    const auto& comp_bytes = comp.Bytes();

    uncomp.WriteU(static_cast<u32>(comp_bytes.size()), 16u);
    uncomp.Flush();
    const auto& uncomp_bytes = uncomp.Bytes();

    std::vector<u8> out;
    out.reserve(uncomp_bytes.size() + comp_bytes.size() + current.bitstream.size());
    out.insert(out.end(), uncomp_bytes.begin(), uncomp_bytes.end());
    out.insert(out.end(), comp_bytes.begin(), comp_bytes.end());
    out.insert(out.end(), current.bitstream.begin(), current.bitstream.end());
    return out;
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
        case NvdecApplicationId::Vp9:
            DecodeVp9();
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
    // The registers do not carry the reorder depth, so it follows from the slices seen in this and the last GOP.
    bool has_idr = false;
    bool has_sps = false;
    InspectAnnexBNals(raw_bs, has_idr, has_sps);
    if (has_idr) {
        h264_last_gop_has_b_ = h264_gop_has_b_;
        h264_gop_has_b_ = false;
    }
    h264_gop_has_b_ |= H264HasBSlices(raw_bs);
    const u32 reorder_frames = h264_gop_has_b_ || h264_last_gop_has_b_ ? kH264ReorderFrames : 0u;
    std::vector<u8> synthesized = SynthesizeH264AccessUnit(
        info, raw_bs, reorder_frames, is_keyframe, codec_str);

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
    job.reorder_frames = reorder_frames;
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

void NvdecDevice::DecodeVp9() {
    NvdecVp9PictureInfo pic_info{};
    if (!mapper_.ReadShiftedStruct(regs_.set_drv_pic_setup_offset, pic_info)) {
        return;
    }
    NvdecVp9EntropyProbs probs{};
    if (!mapper_.ReadShiftedStruct(regs_.vp9_set_prob_tab_buf_offset, probs)) {
        return;
    }

    const u32 bs_size = std::min<u32>(pic_info.bitstream_size, 32u * 1024u * 1024u);
    std::vector<u8> raw_bs(bs_size);
    if (bs_size > 0 && !mapper_.ReadDeviceBytes(static_cast<u64>(regs_.set_in_buf_base_offset) << 8,
                                                raw_bs.data(), raw_bs.size())) {
        return;
    }

    std::array<u64, 4> luma_offsets{};
    for (std::size_t i = 0; i < 4; ++i) {
        luma_offsets[i] = static_cast<u64>(regs_.set_picture_luma_offset[i]) << 8;
    }

    bool is_keyframe = false;
    bool is_hidden = false;
    u32 width = 0;
    u32 height = 0;
    std::vector<u8> frame = vp9_composer_.ComposeFrame(
        pic_info, probs, luma_offsets, raw_bs, is_keyframe, is_hidden, width, height);

    const VAddr luma_va = mapper_.ResolveShiftedOffset(regs_.set_picture_luma_offset[3]);
    const VAddr chroma_va = mapper_.ResolveShiftedOffset(regs_.set_picture_chroma_offset[3]);

    VideoDecodeJob job{};
    job.codec = VideoCodec::Vp9;
    job.codec_str = (static_cast<u64>(width) * height > 1920ULL * 1088ULL)
                        ? "vp09.00.51.08"
                        : "vp09.00.41.08";
    job.surface_key = luma_va;
    job.luma_va = luma_va;
    job.chroma_va = chroma_va;
    job.width = width;
    job.height = height;
    job.output_surface_index = 3;
    job.frame_index = ++frame_counter_;
    job.is_keyframe = is_keyframe;
    job.is_hidden = is_hidden;
    job.bitstream = std::move(frame);

    if (emit_cb_) {
        emit_cb_(std::move(job));
    }
}

}  // namespace wasmnx::video
