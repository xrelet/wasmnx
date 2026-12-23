#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

#include "gpu/nvn/nvn_runtime.hpp"
#include "runtime/ipc/ipc_message.hpp"
#include "runtime/kernel/kernel.hpp"
#include "runtime/memory.hpp"
#include "runtime/services/services.hpp"
#include "video/host1x.hpp"
#include "video/nvdec.hpp"
#include "video/nvmap.hpp"
#include "video/vic.hpp"
#include "video/video_subsystem.hpp"

using namespace wasmnx;
using namespace wasmnx::video;

#define CHECK(cond)                                                                              \
    do {                                                                                         \
        if (!(cond)) {                                                                           \
            std::fprintf(stderr, "CHECK FAILED at %s:%d: %s\n", __FILE__, __LINE__, #cond);      \
            std::abort();                                                                        \
        }                                                                                        \
    } while (0)

namespace {

// Helper H.264 Annex-B unescaper + Exp-Golomb bit reader to validate synthesized SPS/PPS
class H264BitReader {
public:
    explicit H264BitReader(std::vector<u8> rbsp) : rbsp_(std::move(rbsp)) {}

    u32 ReadBits(u32 n) {
        u32 val = 0;
        for (u32 i = 0; i < n; ++i) {
            CHECK(bit_pos_ < rbsp_.size() * 8u);
            const u8 byte = rbsp_[bit_pos_ >> 3];
            const u32 bit = (byte >> (7u - (bit_pos_ & 7u))) & 1u;
            val = (val << 1) | bit;
            ++bit_pos_;
        }
        return val;
    }

    bool ReadBit() { return ReadBits(1) != 0; }

    u32 ReadUe() {
        u32 zeros = 0;
        while (!ReadBit()) {
            ++zeros;
            CHECK(zeros <= 31u);
        }
        if (zeros == 0) return 0;
        return ((1u << zeros) - 1u) + ReadBits(zeros);
    }

    i32 ReadSe() {
        const u32 code = ReadUe();
        if (code == 0) return 0;
        const i32 mag = static_cast<i32>((code + 1u) >> 1);
        return (code & 1u) ? mag : -mag;
    }

private:
    std::vector<u8> rbsp_;
    std::size_t bit_pos_ = 0;
};

struct ParsedNal {
    u8 header = 0;
    std::vector<u8> rbsp;
};

std::vector<ParsedNal> ParseAnnexBNals(std::span<const u8> data) {
    std::vector<std::size_t> starts;
    for (std::size_t i = 0; i + 2 < data.size(); ++i) {
        if (data[i] == 0x00 && data[i + 1] == 0x00 && data[i + 2] == 0x01) {
            starts.push_back(i);
            i += 2;
        }
    }
    std::vector<ParsedNal> nals;
    for (std::size_t idx = 0; idx < starts.size(); ++idx) {
        const std::size_t payload_start = starts[idx] + 3u;
        std::size_t payload_end = (idx + 1u < starts.size()) ? starts[idx + 1u] : data.size();
        while (payload_end > payload_start && data[payload_end - 1] == 0x00 &&
               (idx + 1u < starts.size())) {
            --payload_end;
        }
        CHECK(payload_start < payload_end);
        ParsedNal nal{};
        nal.header = data[payload_start];
        u32 zeros = 0;
        for (std::size_t p = payload_start + 1u; p < payload_end; ++p) {
            const u8 b = data[p];
            if (zeros == 2 && b == 0x03u) {
                zeros = 0;
                continue;  // strip emulation prevention byte
            }
            nal.rbsp.push_back(b);
            zeros = (b == 0x00u) ? (zeros + 1u) : 0u;
        }
        nals.push_back(std::move(nal));
    }
    return nals;
}

// Host1x CDMA command encoding helpers
u32 Host1xSetClass(Host1xClassId cls, u32 offset = 0, u32 mask = 0) {
    return (0u << 28) | ((offset & 0xFFFu) << 16) | ((static_cast<u32>(cls) & 0x3FFu) << 6) | (mask & 0x3Fu);
}
u32 Host1xIncr(u32 offset, u32 count) {
    return (1u << 28) | ((offset & 0xFFFu) << 16) | (count & 0xFFFFu);
}
u32 Host1xNonIncr(u32 offset, u32 count) {
    return (2u << 28) | ((offset & 0xFFFu) << 16) | (count & 0xFFFFu);
}
u32 Host1xMask(u32 offset, u32 mask) {
    return (3u << 28) | ((offset & 0xFFFu) << 16) | (mask & 0xFFFFu);
}
u32 Host1xImm(u32 offset, u32 imm12) {
    return (4u << 28) | ((offset & 0xFFFu) << 16) | (imm12 & 0xFFFu);
}
u32 Host1xExtend(u32 subop, u32 val) {
    return (0xEu << 28) | ((subop & 0xFu) << 24) | (val & 0xFFFFFFu);
}

void EmitThiMethod(std::vector<u32>& cmds, u32 byte_offset, u32 value) {
    // THI Method0 = word 0x10 (takes engine word offset), Method1 = word 0x11 (takes value)
    cmds.push_back(Host1xIncr(0x10u, 2u));
    cmds.push_back(byte_offset / 4u);
    cmds.push_back(value);
}

void TestNvMap() {
    DeviceMemoryMapper mapper;
    NvMapManager nvmap(mapper);

    // 1. Create
    NvMapCreateArgs create{};
    create.size = 0x2345;
    CHECK(nvmap.HandleIoctl(kNvMapIocCreate, reinterpret_cast<u8*>(&create), sizeof(create)) == kNvResultSuccess);
    CHECK(create.handle > 0);

    // 2. Alloc
    NvMapAllocArgs alloc{};
    alloc.handle = create.handle;
    alloc.align = 0x1000;
    alloc.kind = 0xFE;
    alloc.address = 0x400010000ULL;
    CHECK(nvmap.HandleIoctl(kNvMapIocAlloc, reinterpret_cast<u8*>(&alloc), sizeof(alloc)) == kNvResultSuccess);

    // 3. GetId & FromId (refcount -> 2)
    NvMapGetIdArgs get_id{};
    get_id.handle = create.handle;
    CHECK(nvmap.HandleIoctl(kNvMapIocGetId, reinterpret_cast<u8*>(&get_id), sizeof(get_id)) == kNvResultSuccess);
    CHECK(get_id.id == create.handle);

    NvMapFromIdArgs from_id{};
    from_id.id = get_id.id;
    CHECK(nvmap.HandleIoctl(kNvMapIocFromId, reinterpret_cast<u8*>(&from_id), sizeof(from_id)) == kNvResultSuccess);
    CHECK(from_id.handle == create.handle);

    // 4. Param queries
    NvMapParamArgs param{};
    param.handle = create.handle;
    param.param = static_cast<u32>(NvMapHandleParam::Size);
    CHECK(nvmap.HandleIoctl(kNvMapIocParam, reinterpret_cast<u8*>(&param), sizeof(param)) == kNvResultSuccess);
    CHECK(param.result == 0x3000);  // page-aligned up from 0x2345

    param.param = static_cast<u32>(NvMapHandleParam::Align);
    CHECK(nvmap.HandleIoctl(kNvMapIocParam, reinterpret_cast<u8*>(&param), sizeof(param)) == kNvResultSuccess);
    CHECK(param.result == 0x1000);

    param.param = static_cast<u32>(NvMapHandleParam::Kind);
    CHECK(nvmap.HandleIoctl(kNvMapIocParam, reinterpret_cast<u8*>(&param), sizeof(param)) == kNvResultSuccess);
    CHECK(param.result == 0xFE);

    // 5. EnsureMappedIova + DeviceMemoryMapper resolution + direct passthrough
    const u32 iova = nvmap.EnsureMappedIova(create.handle);
    CHECK(iova >= DeviceMemoryMapper::kIovaBase);
    CHECK(mapper.ResolveIovaToGuestVa(iova + 0x400) == 0x400010400ULL);
    CHECK(mapper.ResolveShiftedOffset((iova + 0x200) >> 8) == 0x400010200ULL);
    // Unmapped address falls back cleanly to direct VA passthrough
    CHECK(mapper.ResolveIovaToGuestVa(0x412340000ULL) == 0x412340000ULL);

    // 6. Free twice (first decrements refcount, second actually frees)
    NvMapFreeArgs free1{};
    free1.handle = create.handle;
    CHECK(nvmap.HandleIoctl(kNvMapIocFree, reinterpret_cast<u8*>(&free1), sizeof(free1)) == kNvResultSuccess);
    CHECK(free1.flags == 1);  // FlagNotFreedYet
    CHECK(free1.address == 0);

    NvMapFreeArgs free2{};
    free2.handle = create.handle;
    CHECK(nvmap.HandleIoctl(kNvMapIocFree, reinterpret_cast<u8*>(&free2), sizeof(free2)) == kNvResultSuccess);
    CHECK(free2.flags == 0);
    CHECK(free2.address == 0x400010000ULL);
    CHECK(free2.size == 0x3000u);

    std::cout << "[PASS] TestNvMap\n";
}

void TestH264SpsPpsSynthesis() {
    NvdecH264PictureInfo info{};
    info.pic_width_in_mbs = 80;   // 1280 px
    info.pic_height_in_mbs = 45;  // 720 px
    info.frame_mbs_only_flag = 1;
    info.log2_max_pic_order_cnt_lsb_minus4 = 4;
    info.entropy_coding_mode_flag = 1;
    info.pic_order_present_flag = 1;
    info.num_ref_idx_l0_active_minus1 = 3;
    info.num_ref_idx_l1_active_minus1 = 1;
    info.deblocking_filter_control_present_flag = 1;
    info.redundant_pic_cnt_present_flag = 0;
    info.transform_8x8_mode_flag = 1;

    u64 flags = 0;
    flags |= (1ULL << 1);                  // direct_8x8_inference
    flags |= (1ULL << 2);                  // weighted_pred
    flags |= (2ULL << 8);                  // log2_max_frame_num_minus4
    flags |= (1ULL << 12);                 // chroma_format_idc = 1
    flags |= (0ULL << 14);                 // pic_order_cnt_type = 0
    flags |= (static_cast<u64>(-4 & 0x3F) << 16);
    flags |= (static_cast<u64>(-2 & 0x1F) << 22);
    flags |= (static_cast<u64>(3 & 0x1F) << 27);
    flags |= (2ULL << 32);                 // weighted_bipred_idc = 2
    flags |= (5ULL << 34);                 // output_surface_index = 5
    info.flags = flags;
    info.flags2 = 0;

    CHECK(info.PicInitQpMinus26() == -4);
    CHECK(info.ChromaQpIndexOffset() == -2);
    CHECK(info.SecondChromaQpIndexOffset() == 3);
    CHECK(info.OutputSurfaceIndex() == 5);

    // Populate custom 4x4 and 8x8 scaling lists
    for (std::size_t l = 0; l < 6; ++l) {
        for (std::size_t i = 0; i < 16; ++i) {
            info.scaling_lists_4x4[l][i] = static_cast<u8>(16 + l);
        }
    }
    for (std::size_t l = 0; l < 2; ++l) {
        for (std::size_t i = 0; i < 64; ++i) {
            info.scaling_lists_8x8[l][i] = static_cast<u8>(16 + (i & 7) + l);
        }
    }

    // Raw IDR slice WITHOUT start code (tests automatic 00 00 01 insertion & IDR detection)
    const std::vector<u8> raw_idr_no_sc = {0x65, 0x88, 0x84, 0x21, 0xA0};
    bool is_key = false;
    std::string codec_str;
    auto au_idr = SynthesizeH264AccessUnit(info, raw_idr_no_sc, 0u, is_key, codec_str);
    CHECK(is_key == true);
    CHECK(codec_str == "avc1.64002a");

    // Verify exact SPS + PPS NAL headers and decode every Exp-Golomb field back
    CHECK(au_idr.size() > 16);
    CHECK(au_idr[0] == 0x00 && au_idr[1] == 0x00 && au_idr[2] == 0x01 && au_idr[3] == 0x67);

    auto nals = ParseAnnexBNals(au_idr);
    CHECK(nals.size() == 3);  // SPS (0x67), PPS (0x68), IDR slice (0x65)
    CHECK(nals[0].header == 0x67);
    CHECK(nals[1].header == 0x68);
    CHECK(nals[2].header == 0x65);
    CHECK(nals[2].rbsp.size() == 4 && nals[2].rbsp[0] == 0x88);

    // Decode SPS fields
    {
        H264BitReader r(nals[0].rbsp);
        CHECK(r.ReadBits(8) == 100);  // profile_idc = High
        CHECK(r.ReadBits(8) == 0);    // constraint_flags
        CHECK(r.ReadBits(8) == 42);   // level_idc = 4.2
        CHECK(r.ReadUe() == 0);       // sps_id
        CHECK(r.ReadUe() == 1);       // chroma_format_idc
        CHECK(r.ReadUe() == 0);       // bit_depth_luma_minus8
        CHECK(r.ReadUe() == 0);       // bit_depth_chroma_minus8
        CHECK(r.ReadBit() == false);  // qpprime_y_zero_transform_bypass
        CHECK(r.ReadBit() == false);  // seq_scaling_matrix_present_flag
        CHECK(r.ReadUe() == 2);       // log2_max_frame_num_minus4
        CHECK(r.ReadUe() == 0);       // pic_order_cnt_type
        CHECK(r.ReadUe() == 4);       // log2_max_pic_order_cnt_lsb_minus4
        CHECK(r.ReadUe() == 16);      // max_num_ref_frames
        CHECK(r.ReadBit() == false);  // gaps_in_frame_num_value_allowed
        CHECK(r.ReadUe() == 79);      // pic_width_in_mbs_minus1 (80 - 1)
        CHECK(r.ReadUe() == 44);      // pic_height_in_map_units_minus1 (45 - 1)
        CHECK(r.ReadBit() == true);   // frame_mbs_only_flag
        CHECK(r.ReadBit() == true);   // direct_8x8_inference_flag
        CHECK(r.ReadBit() == false);  // frame_cropping_flag
        CHECK(r.ReadBit() == true);   // vui_parameters_present_flag
        for (int i = 0; i < 8; ++i) {
            CHECK(r.ReadBit() == false);
        }
        CHECK(r.ReadBit() == true);   // bitstream_restriction_flag
        CHECK(r.ReadBit() == true);   // motion_vectors_over_pic_boundaries
        CHECK(r.ReadUe() == 0);       // max_bytes_per_pic_denom
        CHECK(r.ReadUe() == 0);       // max_bits_per_mb_denom
        CHECK(r.ReadUe() == 16);      // log2_max_mv_length_horizontal
        CHECK(r.ReadUe() == 16);      // log2_max_mv_length_vertical
        CHECK(r.ReadUe() == 0);       // max_num_reorder_frames == 0 (low latency)
        CHECK(r.ReadUe() == 16);      // max_dec_frame_buffering
    }

    // Decode PPS fields (including 4x4 & 8x8 scaling lists)
    {
        H264BitReader r(nals[1].rbsp);
        CHECK(r.ReadUe() == 0);       // pps_id
        CHECK(r.ReadUe() == 0);       // sps_id
        CHECK(r.ReadBit() == true);   // entropy_coding_mode_flag
        CHECK(r.ReadBit() == true);   // pic_order_present_flag
        CHECK(r.ReadUe() == 0);       // num_slice_groups_minus1
        CHECK(r.ReadUe() == 3);       // num_ref_idx_l0_active_minus1
        CHECK(r.ReadUe() == 1);       // num_ref_idx_l1_active_minus1
        CHECK(r.ReadBit() == true);   // weighted_pred_flag
        CHECK(r.ReadBits(2) == 2);    // weighted_bipred_idc
        CHECK(r.ReadSe() == -4);      // pic_init_qp_minus26
        CHECK(r.ReadSe() == 0);       // pic_init_qs_minus26
        CHECK(r.ReadSe() == -2);      // chroma_qp_index_offset
        CHECK(r.ReadBit() == true);   // deblocking_filter_control_present
        CHECK(r.ReadBit() == false);  // constrained_intra_pred
        CHECK(r.ReadBit() == false);  // redundant_pic_cnt_present
        CHECK(r.ReadBit() == true);   // transform_8x8_mode_flag
        CHECK(r.ReadBit() == true);   // pic_scaling_matrix_present_flag
        for (std::size_t l = 0; l < 6; ++l) {
            CHECK(r.ReadBit() == true);
            i32 last = 8;
            for (std::size_t i = 0; i < 16; ++i) {
                const i32 delta = r.ReadSe();
                last = (last + delta + 256) & 255;
                CHECK(last == static_cast<i32>(16 + l));
            }
        }
        for (std::size_t l = 0; l < 2; ++l) {
            CHECK(r.ReadBit() == true);
            i32 last = 8;
            for (std::size_t i = 0; i < 64; ++i) {
                const i32 delta = r.ReadSe();
                last = (last + delta + 256) & 255;
                CHECK(last >= 16 && last <= 24);
            }
        }
        CHECK(r.ReadSe() == 3);       // second_chroma_qp_index_offset
    }

    // Test non-IDR P-slice with existing 4-byte start code
    const std::vector<u8> raw_p_slice = {0x00, 0x00, 0x00, 0x01, 0x41, 0x9A, 0x01};
    bool p_is_key = true;
    auto au_p = SynthesizeH264AccessUnit(info, raw_p_slice, 0u, p_is_key, codec_str);
    CHECK(p_is_key == false);
    CHECK(ParseAnnexBNals(au_p).size() == 3);

    // Test 4K level promotion (> 8192 MBs -> level 5.1 = 0x33)
    info.pic_width_in_mbs = 240;
    info.pic_height_in_mbs = 135;
    std::string codec_4k;
    SynthesizeH264SpsPps(info, 0u, codec_4k);

    // first_mb_in_slice = 0, then slice_type: 0 and 5 are P, 1 and 6 are B
    CHECK(!H264HasBSlices(std::vector<u8>{0x41, 0b11000000, 0x00}));
    CHECK(H264HasBSlices(std::vector<u8>{0x01, 0b10100000, 0x00}));
    CHECK(H264HasBSlices(std::vector<u8>{0x00, 0x00, 0x01, 0x01, 0b10011100, 0x00}));
    CHECK(!H264HasBSlices(std::vector<u8>{0x00, 0x00, 0x01, 0x41, 0b10011000, 0x00}));
    CHECK(!H264HasBSlices(std::vector<u8>{0x65, 0b10100000, 0x00}));
    CHECK(codec_4k == "avc1.640033");

    std::cout << "[PASS] TestH264SpsPpsSynthesis\n";
}

void TestVp8Synthesis() {
    NvdecVp8PictureInfo key_info{};
    key_info.frame_width = 1280;
    key_info.frame_height = 720;
    key_info.key_frame = 1;
    key_info.version = 2;
    key_info.first_part_size = 0x1234;
    const std::vector<u8> payload = {0xAA, 0xBB, 0xCC, 0xDD};

    auto kf = SynthesizeVp8Frame(key_info, payload);
    CHECK(kf.size() == 10 + payload.size());
    CHECK((kf[0] & 1u) == 0u);
    CHECK(((kf[0] >> 1) & 7u) == 2u);
    CHECK(((kf[0] >> 4) & 1u) == 1u);
    const u32 decoded_fp = ((kf[0] >> 5) & 7u) | (static_cast<u32>(kf[1]) << 3) | (static_cast<u32>(kf[2]) << 11);
    CHECK(decoded_fp == 0x1234u);
    CHECK(kf[3] == 0x9Du && kf[4] == 0x01u && kf[5] == 0x2Au);
    CHECK((static_cast<u32>(kf[6]) | (static_cast<u32>(kf[7] & 0x3Fu) << 8)) == 1280u);
    CHECK((static_cast<u32>(kf[8]) | (static_cast<u32>(kf[9] & 0x3Fu) << 8)) == 720u);
    CHECK(std::memcmp(kf.data() + 10, payload.data(), payload.size()) == 0);

    NvdecVp8PictureInfo inter_info{};
    inter_info.frame_width = 1280;
    inter_info.frame_height = 720;
    inter_info.key_frame = 0;
    inter_info.version = 1;
    inter_info.first_part_size = 0x0456;
    auto pf = SynthesizeVp8Frame(inter_info, payload);
    CHECK(pf.size() == 3 + payload.size());
    CHECK((pf[0] & 1u) == 1u);
    CHECK(((pf[0] >> 1) & 7u) == 1u);
    const u32 decoded_pf_fp = ((pf[0] >> 5) & 7u) | (static_cast<u32>(pf[1]) << 3) | (static_cast<u32>(pf[2]) << 11);
    CHECK(decoded_pf_fp == 0x0456u);
    CHECK(std::memcmp(pf.data() + 3, payload.data(), payload.size()) == 0);

    std::cout << "[PASS] TestVp8Synthesis\n";
}

void TestHost1xNvdecVicAndNvnIntegration() {
    using namespace wasmnx::runtime;
    using namespace wasmnx::gpu;

    GuestMemory mem(32ULL * 1024 * 1024);
    HorizonKernel kernel(mem);
    HorizonServices services(kernel, ServiceProfile::Application);
    NvnRuntime nvn;

    GuestMemCallbacks gpu_cb{};
    gpu_cb.user_data = &mem;
    gpu_cb.read_fn = [](void* u, VAddr va, void* dst, size_t sz) {
        return static_cast<GuestMemory*>(u)->ReadBytes(va, dst, sz);
    };
    gpu_cb.write_fn = [](void* u, VAddr va, const void* src, size_t sz) {
        return static_cast<GuestMemory*>(u)->WriteBytes(va, src, sz);
    };
    gpu_cb.translate_fn = [](void* u, VAddr va) -> PAddr {
        PAddr pa = 0;
        return static_cast<GuestMemory*>(u)->Translate(va, pa, abi::kPteValid) ? pa : 0;
    };

    services.Video().SetFindNvnTextureCallback([&nvn](VAddr guest_va) -> u32 {
        const u32 tid = nvn.FindTextureIdAtGuestVa(guest_va);
        if (tid != 0) nvn.MarkTextureHostVideoOwned(tid);
        return tid;
    });

    VAddr heap_base = 0;
    CHECK(mem.SetHeapSize(0x800000, heap_base).IsSuccess());

    const VAddr va_nvn_objs  = heap_base + 0x000000;
    const VAddr va_nvn_pool  = heap_base + 0x010000;
    const VAddr va_pic_info  = heap_base + 0x410000;
    const VAddr va_bitstream = heap_base + 0x420000;
    const VAddr va_nv12_surf = heap_base + 0x430000;
    const VAddr va_vic_cfg   = heap_base + 0x600000;
    const VAddr va_cmdbuf    = heap_base + 0x610000;

    // 1. Initialize an NVN Device, MemoryPool, and 1280x720 RGBA8 Texture at va_nvn_pool + 0x1000
    const VAddr dev_obj = va_nvn_objs + 0x000;
    const VAddr dev_bld = va_nvn_objs + 0x100;
    const VAddr pool_obj = va_nvn_objs + 0x200;
    const VAddr pool_bld = va_nvn_objs + 0x400;
    const VAddr tex_obj = va_nvn_objs + 0x600;
    const VAddr tex_bld = va_nvn_objs + 0x800;

    nvn.DeviceBuilderSetDefaults(gpu_cb, dev_bld);
    CHECK(nvn.DeviceInitialize(gpu_cb, dev_obj, dev_bld) == 1);

    nvn.MemoryPoolBuilderSetDefaults(gpu_cb, pool_bld);
    nvn.MemoryPoolBuilderSetDevice(gpu_cb, pool_bld, dev_obj);
    nvn.MemoryPoolBuilderSetStorage(gpu_cb, pool_bld, va_nvn_pool, 0x400000);
    nvn.MemoryPoolBuilderSetFlags(gpu_cb, pool_bld, kNvnPoolCpuUncached | kNvnPoolGpuCached);
    CHECK(nvn.MemoryPoolInitialize(gpu_cb, pool_obj, pool_bld) == 1);

    nvn.TextureBuilderSetDefaults(gpu_cb, tex_bld);
    nvn.TextureBuilderSetDevice(gpu_cb, tex_bld, dev_obj);
    nvn.TextureBuilderSetTarget(gpu_cb, tex_bld, kNvnTarget2D);
    nvn.TextureBuilderSetSize2D(gpu_cb, tex_bld, 1280, 720);
    nvn.TextureBuilderSetFormat(gpu_cb, tex_bld, nvn_fmt::kRGBA8);
    nvn.TextureBuilderSetStorage(gpu_cb, tex_bld, pool_obj, 0x1000);
    CHECK(nvn.TextureInitialize(gpu_cb, tex_obj, tex_bld) == 1);

    const VAddr dst_tex_va = va_nvn_pool + 0x1000;
    const u32 expected_tex_id = nvn.FindTextureIdAtGuestVa(dst_tex_va);
    CHECK(expected_tex_id > 0);
    (void)nvn.DrainCommands();

    // 2. Register guest buffers via /dev/nvmap and map IOVAs via /dev/nvhost-nvdec MAP_CMD_BUFFER
    auto& video = services.Video();
    auto alloc_nvmap = [&](VAddr va, u32 size) -> i32 {
        NvMapCreateArgs cr{};
        cr.size = size;
        CHECK(video.HandleIoctl("/dev/nvmap", kNvMapIocCreate, reinterpret_cast<u8*>(&cr), sizeof(cr)) == kNvResultSuccess);
        NvMapAllocArgs al{};
        al.handle = cr.handle;
        al.align = 0x1000;
        al.address = va;
        CHECK(video.HandleIoctl("/dev/nvmap", kNvMapIocAlloc, reinterpret_cast<u8*>(&al), sizeof(al)) == kNvResultSuccess);
        return cr.handle;
    };

    const i32 h_pic  = alloc_nvmap(va_pic_info, 0x1000);
    const i32 h_bs   = alloc_nvmap(va_bitstream, 0x4000);
    const i32 h_nv12 = alloc_nvmap(va_nv12_surf, 0x180000);
    const i32 h_vcfg = alloc_nvmap(va_vic_cfg, 0x1000);
    const i32 h_dst  = alloc_nvmap(dst_tex_va, 0x3C0000);
    const i32 h_cmd  = alloc_nvmap(va_cmdbuf, 0x4000);

    struct MapBufReq {
        i32 num_entries;
        i32 data_addr;
        u8 attach;
        u8 p1;
        u16 p2;
        struct { i32 handle; i32 addr; } entries[5];
    } map_req{};
    map_req.num_entries = 5;
    map_req.entries[0].handle = h_pic;
    map_req.entries[1].handle = h_bs;
    map_req.entries[2].handle = h_nv12;
    map_req.entries[3].handle = h_vcfg;
    map_req.entries[4].handle = h_dst;
    CHECK(video.HandleIoctl("/dev/nvhost-nvdec", 0xC0340009u,
                            reinterpret_cast<u8*>(&map_req), sizeof(map_req)) == kNvResultSuccess);

    const u32 iova_pic  = static_cast<u32>(map_req.entries[0].addr);
    const u32 iova_bs   = static_cast<u32>(map_req.entries[1].addr);
    const u32 iova_nv12 = static_cast<u32>(map_req.entries[2].addr);
    const u32 iova_vcfg = static_cast<u32>(map_req.entries[3].addr);
    const u32 iova_dst  = static_cast<u32>(map_req.entries[4].addr);
    CHECK(iova_pic != 0 && iova_bs != 0 && iova_nv12 != 0 && iova_vcfg != 0 && iova_dst != 0);

    const std::vector<u8> idr_slice = {0x00, 0x00, 0x01, 0x65, 0x88, 0x84, 0x11, 0x22};
    CHECK(mem.WriteBytes(va_bitstream, idr_slice.data(), idr_slice.size()));

    NvdecH264PictureInfo pic{};
    pic.bitstream_size = static_cast<u32>(idr_slice.size());
    pic.pic_width_in_mbs = 80;
    pic.pic_height_in_mbs = 45;
    pic.frame_mbs_only_flag = 1;
    pic.entropy_coding_mode_flag = 1;
    pic.flags = (1ULL << 12) | (2ULL << 34);  // chroma_format_idc=1, output_surface_index=2
    CHECK(mem.WriteBytes(va_pic_info, &pic, sizeof(pic)));

    VicConfigStruct vcfg{};
    vcfg.output_surface_config.word0 =
        static_cast<u64>(VicPixelFormat::A8B8G8R8) |
        (1ULL << 11) |
        (4ULL << 15) |
        (1279ULL << 32) |
        (719ULL << 46);
    vcfg.slots[0].slot_config.word0 = 1ULL;
    vcfg.slots[0].slot_config.word4 =
        (static_cast<u64>(16u << 16) << 0) |
        (static_cast<u64>(1263u << 16) << 32);
    vcfg.slots[0].slot_config.word5 =
        (static_cast<u64>(8u << 16) << 0) |
        (static_cast<u64>(711u << 16) << 32);
    vcfg.slots[0].slot_surface_config.word0 =
        static_cast<u64>(VicPixelFormat::Y8___V8U8_N420) |
        (1279ULL << 32) |
        (719ULL << 46);
    vcfg.slots[0].slot_surface_config.word1 =
        (1279ULL << 0) |
        (719ULL << 14) |
        (639ULL << 32) |
        (359ULL << 46);
    CHECK(mem.WriteBytes(va_vic_cfg, &vcfg, sizeof(vcfg)));

    struct GetParam { u32 param; u32 val; } gp{0, 0};
    CHECK(video.HandleIoctl("/dev/nvhost-nvdec", 0xC0080002u,
                            reinterpret_cast<u8*>(&gp), sizeof(gp)) == kNvResultSuccess);
    CHECK(gp.val > 0);
    const u32 syncpt_id = gp.val;

    // 3. Build Host1x gather command buffer exercising SETCL, EXTEND, INCR, NONINCR, MASK, IMM, THI Method0/Method1
    std::vector<u32> cmds;
    cmds.push_back(Host1xExtend(0, 0));
    cmds.push_back(Host1xSetClass(Host1xClassId::Nvdec));
    EmitThiMethod(cmds, offsetof(NvdecRegisters, set_application_id), static_cast<u32>(NvdecApplicationId::H264));
    EmitThiMethod(cmds, offsetof(NvdecRegisters, set_drv_pic_setup_offset), iova_pic >> 8);
    EmitThiMethod(cmds, offsetof(NvdecRegisters, set_in_buf_base_offset), iova_bs >> 8);
    EmitThiMethod(cmds, offsetof(NvdecRegisters, set_picture_luma_offset) + 2u * 4u, iova_nv12 >> 8);
    EmitThiMethod(cmds, offsetof(NvdecRegisters, set_picture_chroma_offset) + 2u * 4u, (iova_nv12 + 0xE1000u) >> 8);
    EmitThiMethod(cmds, offsetof(NvdecRegisters, execute), 1u);
    cmds.push_back(Host1xImm(0x00u, (1u << 8) | syncpt_id));

    cmds.push_back(Host1xSetClass(Host1xClassId::Vic));
    EmitThiMethod(cmds, offsetof(VicRegisters, set_config_struct_offset), iova_vcfg >> 8);
    EmitThiMethod(cmds, offsetof(VicRegisters, set_surface_slot), iova_nv12 >> 8);
    EmitThiMethod(cmds, offsetof(VicRegisters, set_surface_slot) + 4u, (iova_nv12 + 0xE1000u) >> 8);
    EmitThiMethod(cmds, offsetof(VicRegisters, set_output_surface), iova_dst >> 8);
    cmds.push_back(Host1xMask(0x10u, 0x3u));
    cmds.push_back(offsetof(VicRegisters, execute) / 4u);
    cmds.push_back(1u);
    cmds.push_back(Host1xNonIncr(0x00u, 1u));
    cmds.push_back((1u << 8) | syncpt_id);
    cmds.push_back(Host1xExtend(1, 0));

    CHECK(mem.WriteBytes(va_cmdbuf, cmds.data(), cmds.size() * sizeof(u32)));

    // 4. Submit command buffer via NVHOST_IOCTL_CHANNEL_SUBMIT
    struct SubmitPacket {
        u32 cmdbufs_count;
        u32 relocs_count;
        u32 syncpt_incrs_count;
        u32 fences_count;
        i32 cb_mem;
        u32 cb_offset;
        u32 cb_words;
        u32 sp_id;
        u32 sp_incrs;
        u32 sp_r1;
        u32 sp_r2;
        u32 sp_r3;
        u32 fence_out;
    } sub{};
    sub.cmdbufs_count = 1;
    sub.relocs_count = 0;
    sub.syncpt_incrs_count = 1;
    sub.fences_count = 1;
    sub.cb_mem = h_cmd;
    sub.cb_offset = 0;
    sub.cb_words = static_cast<u32>(cmds.size());
    sub.sp_id = syncpt_id;
    sub.sp_incrs = 2;

    CHECK(video.HandleIoctl("/dev/nvhost-nvdec", 0xC0380001u,
                            reinterpret_cast<u8*>(&sub), sizeof(sub)) == kNvResultSuccess);
    CHECK(sub.fence_out == 2u);

    // 5. Verify /dev/nvhost-ctrl SYNCPT_READ and SYNCPT_WAITEX
    struct NvFence { u32 id; u32 value; } fence_rd{syncpt_id, 0};
    CHECK(video.HandleIoctl("/dev/nvhost-ctrl", 0xC0080014u,
                            reinterpret_cast<u8*>(&fence_rd), sizeof(fence_rd)) == kNvResultSuccess);
    CHECK(fence_rd.value == 2u);

    struct SyncptWaitEx { u32 id; u32 thresh; i32 timeout; u32 value; } wait_ex{syncpt_id, 2u, 1000, 0};
    CHECK(video.HandleIoctl("/dev/nvhost-ctrl", 0xC0100019u,
                            reinterpret_cast<u8*>(&wait_ex), sizeof(wait_ex)) == kNvResultSuccess);
    CHECK(wait_ex.value == 2u);

    // 6. Verify ordered VideoJobs (Decode -> VicBlit) and NVN texture resolution
    CHECK(video.PendingJobCount() == 2u);

    VideoJob j1{};
    CHECK(video.PopNextJob(j1));
    CHECK(j1.kind == VideoJobKind::Decode);
    CHECK(j1.decode.codec == VideoCodec::H264);
    CHECK(j1.decode.codec_str == "avc1.64002a");
    CHECK(j1.decode.is_keyframe == true);
    CHECK(j1.decode.surface_key == va_nv12_surf);
    CHECK(j1.decode.luma_va == va_nv12_surf);
    CHECK(j1.decode.chroma_va == va_nv12_surf + 0xE1000u);
    CHECK(j1.decode.width == 1280u && j1.decode.height == 720u);
    CHECK(j1.decode.output_surface_index == 2u);
    const std::string j1_json = VideoSubsystem::SerializeJobToJson(j1);
    CHECK(j1_json.find("\"kind\":\"decode\"") != std::string::npos);
    CHECK(j1_json.find("\"codec_str\":\"avc1.64002a\"") != std::string::npos);

    VideoJob j2{};
    CHECK(video.PopNextJob(j2));
    CHECK(j2.kind == VideoJobKind::VicBlit);
    CHECK(j2.vic_blit.src_surface_key == j1.decode.surface_key);
    CHECK(j2.vic_blit.src_width == 1280u && j2.vic_blit.src_height == 720u);
    CHECK(j2.vic_blit.crop_x == 16u && j2.vic_blit.crop_y == 8u);
    CHECK(j2.vic_blit.crop_w == 1248u && j2.vic_blit.crop_h == 704u);
    CHECK(j2.vic_blit.dst_luma_va == dst_tex_va);
    CHECK(j2.vic_blit.dst_tex_id == expected_tex_id);
    CHECK(j2.vic_blit.dst_width == 1280u && j2.vic_blit.dst_height == 720u);
    CHECK(j2.vic_blit.dst_block_linear == true);
    CHECK(j2.vic_blit.dst_gob_height_log2 == 4u);
    const std::string j2_json = VideoSubsystem::SerializeJobToJson(j2);
    CHECK(j2_json.find("\"kind\":\"vic_blit\"") != std::string::npos);
    CHECK(j2_json.find("\"dst_tex_id\":" + std::to_string(expected_tex_id)) != std::string::npos);

    // 7. Verify MemoryPoolFlushMappedRange does NOT re-upload host-video-owned NVN texture
    nvn.MemoryPoolFlushMappedRange(gpu_cb, pool_obj, 0x1000, 0x10000);
    nvn.QueueFlush(gpu_cb, 0);
    const auto stream_after_flush = nvn.DrainCommands();
    std::size_t off = 16;
    while (off + 8 <= stream_after_flush.size()) {
        u16 op = 0;
        u32 sz = 0;
        std::memcpy(&op, stream_after_flush.data() + off, 2);
        std::memcpy(&sz, stream_after_flush.data() + off + 4, 4);
        CHECK(op != static_cast<u16>(GpuCmdOp::UploadTexture));
        off += sz;
    }

    // 8. Also test VP8 NVDEC execution through Host1x directly
    NvdecVp8PictureInfo vp8_pic{};
    vp8_pic.frame_width = 640;
    vp8_pic.frame_height = 360;
    vp8_pic.key_frame = 1;
    vp8_pic.version = 0;
    vp8_pic.first_part_size = 64;
    vp8_pic.vld_buffer_size = 4;
    const u8 vp8_bytes[4] = {0x10, 0x20, 0x30, 0x40};
    CHECK(mem.WriteBytes(va_pic_info, &vp8_pic, sizeof(vp8_pic)));
    CHECK(mem.WriteBytes(va_bitstream, vp8_bytes, sizeof(vp8_bytes)));

    std::vector<u32> vp8_cmds;
    vp8_cmds.push_back(Host1xSetClass(Host1xClassId::Nvdec));
    EmitThiMethod(vp8_cmds, offsetof(NvdecRegisters, set_application_id), static_cast<u32>(NvdecApplicationId::Vp8));
    EmitThiMethod(vp8_cmds, offsetof(NvdecRegisters, set_drv_pic_setup_offset), iova_pic >> 8);
    EmitThiMethod(vp8_cmds, offsetof(NvdecRegisters, set_in_buf_base_offset), iova_bs >> 8);
    EmitThiMethod(vp8_cmds, offsetof(NvdecRegisters, set_picture_luma_offset) + 3u * 4u, iova_nv12 >> 8);
    EmitThiMethod(vp8_cmds, offsetof(NvdecRegisters, execute), 1u);
    video.Host1x().ParseAndExecuteGathers(vp8_cmds);

    VideoJob j3{};
    CHECK(video.PopNextJob(j3));
    CHECK(j3.kind == VideoJobKind::Decode);
    CHECK(j3.decode.codec == VideoCodec::Vp8);
    CHECK(j3.decode.codec_str == "vp8");
    CHECK(j3.decode.is_keyframe == true);
    CHECK(j3.decode.width == 640u && j3.decode.height == 360u);
    CHECK(j3.decode.bitstream.size() == 14u);
    CHECK(j3.decode.bitstream[3] == 0x9Du && j3.decode.bitstream[4] == 0x01u && j3.decode.bitstream[5] == 0x2Au);

    // 9. Verify real nvdrv CMIF IPC routing (/dev/nvmap + /dev/nvhost-gpu passthrough)
    auto nvdrv = kernel.CreateServiceByName("nvdrv");
    CHECK(nvdrv != nullptr);
    auto session = std::make_shared<KClientSession>(nvdrv);
    Handle h_nvdrv = kInvalidHandle;
    CHECK(kernel.Process().Handles().Add(session, h_nvdrv).IsSuccess());

    const VAddr va_ipc_msg = heap_base + 0x700000;
    const VAddr va_ipc_in  = heap_base + 0x701000;
    const VAddr va_ipc_out = heap_base + 0x702000;

    auto send_cmif = [&](const IpcRequestBuilder& b) -> ParsedIpcResponse {
        u8 msg_buf[0x100]{};
        CHECK(b.Build(msg_buf, sizeof(msg_buf)));
        CHECK(mem.WriteBytes(va_ipc_msg, msg_buf, sizeof(msg_buf)));
        CHECK(kernel.HandleSyncRequest(h_nvdrv, va_ipc_msg, sizeof(msg_buf)).IsSuccess());
        CHECK(mem.ReadBytes(va_ipc_msg, msg_buf, sizeof(msg_buf)));
        ParsedIpcResponse resp{};
        CHECK(ParsedIpcResponse::Parse(msg_buf, sizeof(msg_buf), false, false, resp));
        CHECK(resp.result.IsSuccess());
        return resp;
    };

    // Open /dev/nvmap over CMIF
    const char nvmap_path[] = "/dev/nvmap";
    CHECK(mem.WriteBytes(va_ipc_in, nvmap_path, sizeof(nvmap_path)));
    auto open_resp = send_cmif(IpcRequestBuilder().SetCommand(0).AddSendBuffer(va_ipc_in, sizeof(nvmap_path)));
    i32 nvmap_fd = -1;
    u32 nv_err = 1;
    CHECK(open_resp.ReadOut(0, nvmap_fd) && open_resp.ReadOut(4, nv_err));
    CHECK(nvmap_fd > 0 && nv_err == 0);

    // NvMapCreate over CMIF Ioctl(1)
    NvMapCreateArgs ipc_cr{0x5000, 0};
    CHECK(mem.WriteBytes(va_ipc_in, &ipc_cr, sizeof(ipc_cr)));
    auto cr_resp = send_cmif(IpcRequestBuilder()
                                 .SetCommand(1)
                                 .Push<i32>(nvmap_fd)
                                 .Push<u32>(kNvMapIocCreate)
                                 .AddSendBuffer(va_ipc_in, sizeof(ipc_cr))
                                 .AddRecvBuffer(va_ipc_out, sizeof(ipc_cr)));
    CHECK(cr_resp.ReadOut(0, nv_err) && nv_err == 0);
    NvMapCreateArgs ipc_cr_out{};
    CHECK(mem.ReadBytes(va_ipc_out, &ipc_cr_out, sizeof(ipc_cr_out)));
    CHECK(ipc_cr_out.handle > 0);

    // Open /dev/nvhost-gpu over CMIF and verify existing stub echo still succeeds
    const char gpu_path[] = "/dev/nvhost-gpu";
    CHECK(mem.WriteBytes(va_ipc_in, gpu_path, sizeof(gpu_path)));
    auto gpu_open = send_cmif(IpcRequestBuilder().SetCommand(0).AddSendBuffer(va_ipc_in, sizeof(gpu_path)));
    i32 gpu_fd = -1;
    CHECK(gpu_open.ReadOut(0, gpu_fd) && gpu_open.ReadOut(4, nv_err) && gpu_fd > 0 && nv_err == 0);
    const u32 sentinel = 0xDEADBEEFu;
    CHECK(mem.WriteBytes(va_ipc_in, &sentinel, sizeof(sentinel)));
    auto gpu_ioc = send_cmif(IpcRequestBuilder()
                                 .SetCommand(1)
                                 .Push<i32>(gpu_fd)
                                 .Push<u32>(0xC0044701u)
                                 .AddSendBuffer(va_ipc_in, sizeof(sentinel))
                                 .AddRecvBuffer(va_ipc_out, sizeof(sentinel)));
    CHECK(gpu_ioc.ReadOut(0, nv_err) && nv_err == 0);
    u32 echoed = 0;
    CHECK(mem.ReadBytes(va_ipc_out, &echoed, sizeof(echoed)) && echoed == sentinel);

    std::cout << "[PASS] TestHost1xNvdecVicAndNvnIntegration\n";
}

void TestVp9SynthesisAndNv12Vic() {
    Vp9FrameComposer composer;
    NvdecVp9PictureInfo pic{};
    pic.current_frame_size = {1920, 1088, 2048, 2048};
    pic.last_frame_size = pic.current_frame_size;
    pic.vp9_flags = 1u << 0;  // IsKeyFrame
    pic.base_q_index = 64;
    pic.tx_mode = 4;
    pic.log2_tile_cols = 2;
    pic.log2_tile_rows = 0;
    pic.bitstream_size = 4;

    NvdecVp9EntropyProbs probs{};
    probs.mb_segment_tree_probs.fill(255);
    probs.segment_pred_probs.fill(255);

    const std::array<u8, 4> raw_payload = {0xDE, 0xAD, 0xBE, 0xEF};
    const std::array<u64, 4> offsets0 = {0x10000, 0x20000, 0x30000, 0x40000};
    bool is_key = false;
    bool is_hidden = true;
    u32 w = 0, h = 0;

    // Frame 0: keyframe -> frame_marker=2 (10), profile=0 (00), show_existing=0, frame_type=0, show=1, err=0 -> 0x82
    // Followed by sync code 0x49, 0x83, 0x42
    auto frame0 = composer.ComposeFrame(pic, probs, offsets0, raw_payload, is_key, is_hidden, w, h);
    CHECK(is_key);
    CHECK(!is_hidden);
    CHECK(w == 1920 && h == 1088);
    CHECK(frame0.size() > 12);
    CHECK(frame0[0] == 0x82u);
    CHECK(frame0[1] == 0x49u && frame0[2] == 0x83u && frame0[3] == 0x42u);
    CHECK(std::memcmp(frame0.data() + frame0.size() - 4, raw_payload.data(), 4) == 0);

    // Frame 1 (hidden alt-ref) arrives with LastShowFrame=1; lookahead emits Frame 0 (visible)
    NvdecVp9PictureInfo pic1 = pic;
    pic1.vp9_flags = (1u << 1) | (1u << 4);  // LastFrameIsKeyFrame | LastShowFrame
    const std::array<u64, 4> offsets1 = {0x40000, 0x40000, 0x40000, 0x50000};
    auto frame1_emit = composer.ComposeFrame(pic1, probs, offsets1, raw_payload, is_key, is_hidden, w, h);
    CHECK(is_key && !is_hidden && frame1_emit[0] == 0x82u);

    // Frame 2 (visible inter) arrives with LastShowFrame=0; lookahead emits Frame 1 as hidden!
    NvdecVp9PictureInfo pic2 = pic;
    pic2.vp9_flags = 0u;  // LastShowFrame = 0
    const std::array<u64, 4> offsets2 = {0x40000, 0x40000, 0x50000, 0x60000};
    auto frame2_emit = composer.ComposeFrame(pic2, probs, offsets2, raw_payload, is_key, is_hidden, w, h);
    CHECK(!is_key);
    CHECK(is_hidden);
    // frame_marker=2 (10), profile=0 (00), show_existing=0, frame_type=1, show=0, err=0 -> 0x84
    CHECK(frame2_emit[0] == 0x84u);

    // Verify NvdecDevice dispatches ApplicationId::Vp9 and VideoSubsystem serializes "vp9" + is_hidden
    std::vector<u8> ram(0x200000, 0);
    DeviceMemoryMapper mapper;
    mapper.SetGuestCallbacks(
        [&](VAddr va, void* dst, std::size_t sz) -> bool {
            if (va + sz > ram.size()) return false;
            std::memcpy(dst, ram.data() + va, sz);
            return true;
        },
        [&](VAddr va, const void* src, std::size_t sz) -> bool {
            if (va + sz > ram.size()) return false;
            std::memcpy(ram.data() + va, src, sz);
            return true;
        });

    std::memcpy(ram.data() + 0x1000, &pic, sizeof(pic));
    std::memcpy(ram.data() + 0x2000, &probs, sizeof(probs));
    std::memcpy(ram.data() + 0x4000, raw_payload.data(), raw_payload.size());

    std::vector<VideoDecodeJob> jobs;
    NvdecDevice nvdec(mapper, [&](VideoDecodeJob&& j) { jobs.push_back(std::move(j)); });
    nvdec.WriteRegister(offsetof(NvdecRegisters, set_application_id),
                        static_cast<u32>(NvdecApplicationId::Vp9));
    nvdec.WriteRegister(offsetof(NvdecRegisters, set_drv_pic_setup_offset), 0x1000u >> 8);
    nvdec.WriteRegister(offsetof(NvdecRegisters, vp9_set_prob_tab_buf_offset), 0x2000u >> 8);
    nvdec.WriteRegister(offsetof(NvdecRegisters, set_in_buf_base_offset), 0x4000u >> 8);
    nvdec.WriteRegister(offsetof(NvdecRegisters, set_picture_luma_offset) + 3 * 4, 0x50000u >> 8);
    nvdec.WriteRegister(offsetof(NvdecRegisters, set_picture_chroma_offset) + 3 * 4, 0x90000u >> 8);
    nvdec.WriteRegister(offsetof(NvdecRegisters, execute), 1u);

    CHECK(jobs.size() == 1);
    CHECK(jobs[0].codec == VideoCodec::Vp9);
    CHECK(jobs[0].codec_str == "vp09.00.41.08");
    CHECK(jobs[0].is_keyframe && !jobs[0].is_hidden);
    CHECK(jobs[0].width == 1920 && jobs[0].height == 1088);
    CHECK(jobs[0].luma_va == 0x50000u && jobs[0].chroma_va == 0x90000u);

    VideoJob vj{};
    vj.kind = VideoJobKind::Decode;
    vj.decode = jobs[0];
    const std::string json = VideoSubsystem::SerializeJobToJson(vj);
    CHECK(json.find("\"codec\":\"vp9\"") != std::string::npos);
    CHECK(json.find("\"is_hidden\":false") != std::string::npos);

    std::cout << "[PASS] TestVp9SynthesisAndNv12Vic\n";
}

}  // namespace

int main() {
    TestNvMap();
    TestH264SpsPpsSynthesis();
    TestVp8Synthesis();
    TestHost1xNvdecVicAndNvnIntegration();
    TestVp9SynthesisAndNv12Vic();
    std::cout << "ALL NVDEC + VIC + HOST1X + NVMAP TESTS PASSED!\n";
    return 0;
}
