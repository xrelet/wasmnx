#include "video/vic.hpp"

#include <algorithm>
#include <cstring>

namespace wasmnx::video {

namespace {

u32 AlignUp16(u32 v) {
    return (v + 15u) & ~15u;
}

u32 AlignUp256(u32 v) {
    return (v + 255u) & ~255u;
}

u32 PixelFormatLumaBpp(VicPixelFormat fmt) {
    switch (fmt) {
        case VicPixelFormat::A8:
        case VicPixelFormat::Y8___U8V8_N420:
        case VicPixelFormat::Y8___V8U8_N420:
            return 1u;
        default:
            return 4u;
    }
}

void ExtractSourceCrop(const VicSlotConfig& sc, u32 src_w, u32 src_h,
                       u32& out_x, u32& out_y, u32& out_w, u32& out_h) {
    const u32 raw_l = sc.SourceRectLeft();
    const u32 raw_r = sc.SourceRectRight();
    const u32 raw_t = sc.SourceRectTop();
    const u32 raw_b = sc.SourceRectBottom();

    if (raw_r == 0 && raw_b == 0) {
        out_x = 0;
        out_y = 0;
        out_w = src_w;
        out_h = src_h;
        return;
    }

    // Tegra VIC4 SourceRect coordinates are 14.16 unsigned fixed-point inclusive bounds
    const bool is_fixed_14_16 = (raw_r >= 0x10000u || raw_b >= 0x10000u ||
                                 raw_l >= 0x10000u || raw_t >= 0x10000u);
    u32 x1 = is_fixed_14_16 ? (raw_l >> 16) : raw_l;
    u32 y1 = is_fixed_14_16 ? (raw_t >> 16) : raw_t;
    u32 x2 = is_fixed_14_16 ? ((raw_r >> 16) + 1u) : (raw_r + 1u);
    u32 y2 = is_fixed_14_16 ? ((raw_b >> 16) + 1u) : (raw_b + 1u);

    x1 = std::min(x1, src_w);
    y1 = std::min(y1, src_h);
    x2 = std::clamp(x2, x1, src_w);
    y2 = std::clamp(y2, y1, src_h);

    out_x = x1;
    out_y = y1;
    out_w = (x2 > x1) ? (x2 - x1) : src_w;
    out_h = (y2 > y1) ? (y2 - y1) : src_h;
}

}  // namespace

VicDevice::VicDevice(DeviceMemoryMapper& mapper, EmitBlitJobFn emit_cb)
    : mapper_(mapper), emit_cb_(std::move(emit_cb)) {}

void VicDevice::WriteRegister(u32 byte_offset, u32 value) {
    if (byte_offset + sizeof(u32) > sizeof(VicRegisters)) {
        return;
    }
    std::memcpy(reinterpret_cast<u8*>(&regs_) + byte_offset, &value, sizeof(u32));
    if (byte_offset == offsetof(VicRegisters, execute)) {
        Execute();
    }
}

void VicDevice::Execute() {
    VicConfigStruct cfg{};
    if (!mapper_.ReadShiftedStruct(regs_.set_config_struct_offset, cfg)) {
        return;
    }

    // Find first enabled input slot (typically slot 0 for NVDEC NV12 -> RGBA8 blit)
    int active_slot = -1;
    for (int i = 0; i < static_cast<int>(cfg.slots.size()); ++i) {
        if (cfg.slots[static_cast<std::size_t>(i)].slot_config.SlotEnable()) {
            active_slot = i;
            break;
        }
    }
    if (active_slot < 0) {
        return;
    }

    const auto& slot = cfg.slots[static_cast<std::size_t>(active_slot)];
    const auto& src_surf = slot.slot_surface_config;
    const auto& dst_surf = cfg.output_surface_config;
    const auto& src_offsets = regs_.set_surface_slot[static_cast<std::size_t>(active_slot)][0];

    const u32 src_w = (src_surf.SlotLumaWidth() > 0 ? src_surf.SlotLumaWidth() : src_surf.SlotSurfaceWidth()) + 1u;
    const u32 src_h = (src_surf.SlotLumaHeight() > 0 ? src_surf.SlotLumaHeight() : src_surf.SlotSurfaceHeight()) + 1u;

    const u32 dst_w = dst_surf.OutSurfaceWidth() + 1u;
    const u32 dst_h = dst_surf.OutSurfaceHeight() + 1u;
    const VicPixelFormat dst_fmt = dst_surf.OutPixelFormat();
    const u32 dst_bpp = PixelFormatLumaBpp(dst_fmt);

    const VAddr src_luma_va = mapper_.ResolveShiftedOffset(src_offsets.luma_offset);
    const VAddr src_chroma_va = mapper_.ResolveShiftedOffset(src_offsets.chroma_u_offset);
    const VAddr dst_luma_va = mapper_.ResolveShiftedOffset(regs_.set_output_surface.luma_offset);
    const VAddr dst_chroma_va = mapper_.ResolveShiftedOffset(regs_.set_output_surface.chroma_u_offset);

    VicBlitJob job{};
    job.src_surface_key = src_luma_va;
    job.src_luma_va = src_luma_va;
    job.src_chroma_va = src_chroma_va;
    job.src_width = src_w;
    job.src_height = src_h;
    ExtractSourceCrop(slot.slot_config, src_w, src_h, job.crop_x, job.crop_y, job.crop_w, job.crop_h);
    job.dst_luma_va = dst_luma_va;
    job.dst_chroma_va = dst_chroma_va;
    job.dst_tex_id = 0;  // Resolved by VideoSubsystem's NVN lookup callback
    job.dst_width = dst_w;
    job.dst_height = dst_h;
    const bool is_nv12 = (dst_fmt == VicPixelFormat::Y8___U8V8_N420 ||
                          dst_fmt == VicPixelFormat::Y8___V8U8_N420);
    if (is_nv12) {
        const u32 out_luma_w = dst_surf.OutLumaWidth() > 0 ? (dst_surf.OutLumaWidth() + 1u) : 0u;
        const u32 out_chroma_w = dst_surf.OutChromaWidth() > 0 ? (dst_surf.OutChromaWidth() + 1u) : 0u;
        job.dst_stride = (out_luma_w >= dst_w) ? AlignUp16(out_luma_w) : AlignUp256(dst_w);
        const u32 min_chroma_bytes = ((dst_w + 1u) / 2u) * 2u;
        job.dst_chroma_stride = (out_chroma_w * 2u >= min_chroma_bytes)
                                    ? AlignUp16(out_chroma_w * 2u)
                                    : job.dst_stride;
    } else {
        job.dst_stride = AlignUp256(dst_w * dst_bpp);
        job.dst_chroma_stride = 0;
    }
    job.dst_pixel_format = static_cast<u32>(dst_fmt);
    job.dst_block_linear = (dst_surf.OutBlkKind() != 0);
    job.dst_gob_height_log2 = dst_surf.OutBlkHeight();

    if (emit_cb_) {
        emit_cb_(std::move(job));
    }
}

}  // namespace wasmnx::video
