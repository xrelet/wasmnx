#pragma once

#include <atomic>
#include <cstring>
#include <span>
#include <string_view>
#include <vector>

#include "common/gpu_cmd.hpp"
#include "common/types.hpp"

namespace wasmnx::gpu {

// 16-byte stream header placed at the start of every serialized GpuCmdStream buffer.
struct GpuCmdStreamHeader {
    u32 magic;         // kGpuCmdStreamMagic (0x574E5847, "WNXG")
    u32 version;       // kGpuCmdStreamVersion (1)
    u32 packet_count;  // Number of GpuCmdHeader packets following
    u32 total_bytes;   // Total byte length including this header (multiple of 8)
};
static_assert(sizeof(GpuCmdStreamHeader) == 16);

// Auxiliary 8-byte-aligned packet structs matching GpuCmdOp definitions in src/common/gpu_cmd.hpp
struct GpuCmdDestroyResource {
    GpuCmdHeader hdr;
    u32 id;
    u32 reserved;
};
static_assert(sizeof(GpuCmdDestroyResource) == 16);

struct GpuCmdUploadBufferData {
    GpuCmdHeader hdr;
    u32 pool_id;
    u32 reserved;
    u64 offset;
    u64 size;
    u64 guest_ram_offset;
};
static_assert(sizeof(GpuCmdUploadBufferData) == 40);

struct GpuCmdCreateSampler {
    GpuCmdHeader hdr;
    u32 sampler_id;
    u32 min_filter;
    u32 mag_filter;
    u32 wrap_s;
    u32 wrap_t;
    u32 wrap_r;
    f32 lod_min;
    f32 lod_max;
    f32 max_aniso;
    u32 compare_mode;
    u32 compare_func;
    u32 reserved;
};
static_assert(sizeof(GpuCmdCreateSampler) == 56);

struct GpuCmdCreateShaderModuleHeader {
    GpuCmdHeader hdr;
    u32 shader_id;
    u32 stage;          // 0=VS, 1=FS, 2=CS, 3=GS, 4=TCS, 5=TES
    u32 wgsl_byte_len;  // UTF-8 WGSL length (followed immediately by wgsl bytes + pad to 8B)
    u32 reserved;
};
static_assert(sizeof(GpuCmdCreateShaderModuleHeader) == 24);

struct GpuCmdSetVertexFormatHeader {
    GpuCmdHeader hdr;
    u32 attrib_count;
    u32 stream_count;
};
static_assert(sizeof(GpuCmdSetVertexFormatHeader) == 16);

struct GpuCmdDispatchCompute {
    GpuCmdHeader hdr;
    u32 cs_id;
    u32 groups_x;
    u32 groups_y;
    u32 groups_z;
};
static_assert(sizeof(GpuCmdDispatchCompute) == 24);

struct GpuCmdCopyBufferToBuffer {
    GpuCmdHeader hdr;
    u32 src_pool;
    u32 dst_pool;
    u64 src_off;
    u64 dst_off;
    u64 size;
};
static_assert(sizeof(GpuCmdCopyBufferToBuffer) == 40);

struct GpuCmdCopyBufferToTexture {
    GpuCmdHeader hdr;
    u32 src_pool;
    u32 dst_tex;
    u64 src_off;
    u32 x, y, z;
    u32 w, h, d;
    u32 mip, layer;
};
static_assert(sizeof(GpuCmdCopyBufferToTexture) == 56);

struct GpuCmdCopyTextureToTexture {
    GpuCmdHeader hdr;
    u32 src_tex;
    u32 dst_tex;
    u32 src_x, src_y, src_z;
    u32 src_mip, src_layer;
    u32 dst_x, dst_y, dst_z;
    u32 dst_mip, dst_layer;
    u32 width, height, depth;
    u16 dst_width, dst_height;  // 0 when the copy does not scale
};
static_assert(sizeof(GpuCmdCopyTextureToTexture) == 72);

// Verify all gpu_cmd.hpp packet sizes are multiples of 8 bytes
static_assert(sizeof(GpuCmdCreateBufferPool) % 8 == 0);
static_assert(sizeof(GpuCmdCreateTexture) % 8 == 0);
static_assert(sizeof(GpuCmdUploadTexture) % 8 == 0);
static_assert(sizeof(GpuCmdSetRenderTargets) % 8 == 0);
static_assert(sizeof(GpuCmdSetViewport) % 8 == 0);
static_assert(sizeof(GpuCmdSetScissor) % 8 == 0);
static_assert(sizeof(GpuCmdSetPipelineState) % 8 == 0);
static_assert(sizeof(GpuCmdBindBuffer) % 8 == 0);
static_assert(sizeof(GpuCmdBindTextureSampler) % 8 == 0);
static_assert(sizeof(GpuCmdClearColor) % 8 == 0);
static_assert(sizeof(GpuCmdClearDepthStencil) % 8 == 0);
static_assert(sizeof(GpuCmdDrawArrays) % 8 == 0);
static_assert(sizeof(GpuCmdDrawElements) % 8 == 0);
static_assert(sizeof(GpuCmdPresent) % 8 == 0);
static_assert(sizeof(GpuCmdSignalSync) % 8 == 0);

// Flat binary command stream writer (all packets strictly 8-byte aligned)
class GpuCmdWriter {
public:
    GpuCmdWriter() { Reset(); }

    void Reset() {
        buf_.clear();
        buf_.resize(sizeof(GpuCmdStreamHeader), 0);
        packet_count_ = 0;
        SyncHeader();
    }

    bool Empty() const { return packet_count_ == 0; }
    // Display frames the newest presented image stays on screen.
    u32 LastSwapInterval() const { return last_swap_interval_.load(std::memory_order_relaxed); }
    u32 PacketCount() const { return packet_count_; }
    const u8* Data() {
        SyncHeader();
        return buf_.data();
    }
    size_t Size() {
        SyncHeader();
        return buf_.size();
    }

    std::vector<u8> Drain() {
        SyncHeader();
        std::vector<u8> out = std::move(buf_);
        Reset();
        return out;
    }

    template <typename PacketT>
    void WriteFixed(GpuCmdOp op, PacketT pkt, u16 flags = 0) {
        static_assert(sizeof(PacketT) % 8 == 0, "Packet must be 8-byte aligned");
        pkt.hdr.op = static_cast<u16>(op);
        pkt.hdr.flags = flags;
        pkt.hdr.byte_size = static_cast<u32>(sizeof(PacketT));
        AppendRaw(&pkt, sizeof(PacketT));
        ++packet_count_;
    }

    void EmitCreateBufferPool(u32 pool_id, u32 flags, u64 guest_ram_offset, u64 size) {
        GpuCmdCreateBufferPool pkt{};
        pkt.pool_id = pool_id;
        pkt.flags = flags;
        pkt.guest_ram_offset = guest_ram_offset;
        pkt.size = size;
        WriteFixed(GpuCmdOp::CreateBufferPool, pkt);
    }

    void EmitDestroyBufferPool(u32 pool_id) {
        GpuCmdDestroyResource pkt{};
        pkt.id = pool_id;
        WriteFixed(GpuCmdOp::DestroyBufferPool, pkt);
    }

    void EmitUploadBufferData(u32 pool_id, u64 offset, u64 size, u64 guest_ram_offset) {
        GpuCmdUploadBufferData pkt{};
        pkt.pool_id = pool_id;
        pkt.offset = offset;
        pkt.size = size;
        pkt.guest_ram_offset = guest_ram_offset;
        WriteFixed(GpuCmdOp::UploadBufferData, pkt);
    }

    void EmitCreateTexture(const GpuCmdCreateTexture& in_pkt) {
        WriteFixed(GpuCmdOp::CreateTexture, in_pkt);
    }

    void EmitDestroyTexture(u32 tex_id) {
        GpuCmdDestroyResource pkt{};
        pkt.id = tex_id;
        WriteFixed(GpuCmdOp::DestroyTexture, pkt);
    }

    void EmitUploadTexture(const GpuCmdUploadTexture& in_pkt) {
        WriteFixed(GpuCmdOp::UploadTexture, in_pkt);
    }

    void EmitCreateSampler(const GpuCmdCreateSampler& in_pkt) {
        WriteFixed(GpuCmdOp::CreateSampler, in_pkt);
    }

    void EmitDestroySampler(u32 sampler_id) {
        GpuCmdDestroyResource pkt{};
        pkt.id = sampler_id;
        WriteFixed(GpuCmdOp::DestroySampler, pkt);
    }

    void EmitCreateShaderModule(u32 shader_id, u32 stage, std::string_view wgsl) {
        const u32 wgsl_len = static_cast<u32>(wgsl.size());
        const u32 padded_wgsl = (wgsl_len + 7u) & ~7u;
        const u32 total = static_cast<u32>(sizeof(GpuCmdCreateShaderModuleHeader)) + padded_wgsl;

        GpuCmdCreateShaderModuleHeader hdr{};
        hdr.hdr.op = static_cast<u16>(GpuCmdOp::CreateShaderModule);
        hdr.hdr.flags = 0;
        hdr.hdr.byte_size = total;
        hdr.shader_id = shader_id;
        hdr.stage = stage;
        hdr.wgsl_byte_len = wgsl_len;
        hdr.reserved = 0;

        AppendRaw(&hdr, sizeof(hdr));
        if (wgsl_len > 0) {
            AppendRaw(wgsl.data(), wgsl_len);
        }
        const u32 pad = padded_wgsl - wgsl_len;
        if (pad > 0) {
            u8 zeros[8]{};
            AppendRaw(zeros, pad);
        }
        ++packet_count_;
    }

    void EmitSetRenderTargets(const GpuCmdSetRenderTargets& in_pkt) {
        WriteFixed(GpuCmdOp::SetRenderTargets, in_pkt);
    }

    void EmitSetViewport(f32 x, f32 y, f32 w, f32 h, f32 z_near, f32 z_far) {
        GpuCmdSetViewport pkt{};
        pkt.x = x; pkt.y = y; pkt.w = w; pkt.h = h;
        pkt.z_near = z_near; pkt.z_far = z_far;
        WriteFixed(GpuCmdOp::SetViewport, pkt);
    }

    void EmitSetScissor(i32 x, i32 y, i32 w, i32 h) {
        GpuCmdSetScissor pkt{};
        pkt.x = x; pkt.y = y; pkt.w = w; pkt.h = h;
        WriteFixed(GpuCmdOp::SetScissor, pkt);
    }

    void EmitSetPipelineState(const GpuCmdSetPipelineState& in_pkt, u16 flags = 0) {
        WriteFixed(GpuCmdOp::SetPipelineState, in_pkt, flags);
    }

    void EmitSetVertexFormat(
        std::span<const GpuVertexAttrib> attribs,
        std::span<const GpuVertexStream> streams) {
        const u32 body_bytes = static_cast<u32>(
            attribs.size() * sizeof(GpuVertexAttrib) +
            streams.size() * sizeof(GpuVertexStream));
        const u32 total = static_cast<u32>(sizeof(GpuCmdSetVertexFormatHeader)) + body_bytes;

        GpuCmdSetVertexFormatHeader hdr{};
        hdr.hdr.op = static_cast<u16>(GpuCmdOp::SetVertexFormat);
        hdr.hdr.flags = 0;
        hdr.hdr.byte_size = total;
        hdr.attrib_count = static_cast<u32>(attribs.size());
        hdr.stream_count = static_cast<u32>(streams.size());

        AppendRaw(&hdr, sizeof(hdr));
        if (!attribs.empty()) {
            AppendRaw(attribs.data(), attribs.size() * sizeof(GpuVertexAttrib));
        }
        if (!streams.empty()) {
            AppendRaw(streams.data(), streams.size() * sizeof(GpuVertexStream));
        }
        ++packet_count_;
    }

    void EmitBindBuffer(GpuCmdOp op, u32 stage, u32 slot, u32 pool_id, u64 offset, u64 size, u32 extra = 0) {
        GpuCmdBindBuffer pkt{};
        pkt.stage = stage;
        pkt.slot = slot;
        pkt.pool_id = pool_id;
        pkt.extra = extra;
        pkt.offset = offset;
        pkt.size = size;
        WriteFixed(op, pkt);
    }

    void EmitBindTextureSampler(u32 stage, u32 slot, u32 tex_id, u32 sampler_id) {
        GpuCmdBindTextureSampler pkt{};
        pkt.stage = stage;
        pkt.slot = slot;
        pkt.tex_id = tex_id;
        pkt.sampler_id = sampler_id;
        WriteFixed(GpuCmdOp::BindTextureSampler, pkt);
    }

    void EmitClearColor(u32 rt_index, f32 r, f32 g, f32 b, f32 a, u32 mask = 0xFu) {
        GpuCmdClearColor pkt{};
        pkt.rt_index = rt_index;
        pkt.mask = mask & 0xFu;
        pkt.r = r; pkt.g = g; pkt.b = b; pkt.a = a;
        WriteFixed(GpuCmdOp::ClearColor, pkt);
    }

    void EmitSetBlendConstant(f32 r, f32 g, f32 b, f32 a) {
        GpuCmdSetBlendConstant pkt{};
        pkt.r = r; pkt.g = g; pkt.b = b; pkt.a = a;
        WriteFixed(GpuCmdOp::SetBlendConstant, pkt);
    }

    void EmitResetSamples() { WriteFixed(GpuCmdOp::ResetSamples, GpuCmdResetSamples{}); }

    void EmitReportSamples(u64 address, u64 estimate, u32 seq) {
        GpuCmdReportSamples pkt{};
        pkt.address = address;
        pkt.estimate = estimate;
        pkt.seq = seq;
        WriteFixed(GpuCmdOp::ReportSamples, pkt);
    }

    void EmitReadTexture(u32 tex_id, u32 width, u32 height, u32 seq) {
        GpuCmdReadTexture pkt{};
        pkt.tex_id = tex_id;
        pkt.width = width;
        pkt.height = height;
        pkt.seq = seq;
        WriteFixed(GpuCmdOp::ReadTexture, pkt);
    }

    void EmitClearDepthStencil(f32 depth, u32 stencil, u32 mask) {
        GpuCmdClearDepthStencil pkt{};
        pkt.depth = depth;
        pkt.stencil = stencil;
        pkt.mask = mask;
        WriteFixed(GpuCmdOp::ClearDepthStencil, pkt);
    }

    void EmitDrawArrays(GpuTopology topo, u32 first, u32 count, u32 base_instance, u32 instance_count) {
        GpuCmdDrawArrays pkt{};
        pkt.topology = static_cast<u32>(topo);
        pkt.first = first;
        pkt.count = count;
        pkt.base_instance = base_instance;
        pkt.instance_count = instance_count;
        WriteFixed(GpuCmdOp::DrawArrays, pkt);
    }

    void EmitDrawElements(GpuTopology topo, u32 index_type, u32 count, u64 index_offset,
                          u32 base_vertex, u32 base_instance, u32 instance_count) {
        GpuCmdDrawElements pkt{};
        pkt.topology = static_cast<u32>(topo);
        pkt.index_type = index_type;
        pkt.count = count;
        pkt.base_vertex = base_vertex;
        pkt.base_instance = base_instance;
        pkt.instance_count = instance_count;
        pkt.index_offset = index_offset;
        WriteFixed(GpuCmdOp::DrawElements, pkt);
    }

    void EmitDispatchCompute(u32 cs_id, u32 gx, u32 gy, u32 gz) {
        GpuCmdDispatchCompute pkt{};
        pkt.cs_id = cs_id;
        pkt.groups_x = gx;
        pkt.groups_y = gy;
        pkt.groups_z = gz;
        WriteFixed(GpuCmdOp::DispatchCompute, pkt);
    }

    void EmitCopyBufferToBuffer(u32 src_pool, u64 src_off, u32 dst_pool, u64 dst_off, u64 size) {
        GpuCmdCopyBufferToBuffer pkt{};
        pkt.src_pool = src_pool;
        pkt.dst_pool = dst_pool;
        pkt.src_off = src_off;
        pkt.dst_off = dst_off;
        pkt.size = size;
        WriteFixed(GpuCmdOp::CopyBufferToBuffer, pkt);
    }

    void EmitCopyBufferToTexture(const GpuCmdCopyBufferToTexture& in_pkt) {
        WriteFixed(GpuCmdOp::CopyBufferToTexture, in_pkt);
    }

    void EmitCopyTextureToTexture(const GpuCmdCopyTextureToTexture& in_pkt, u16 flags = 0) {
        WriteFixed(GpuCmdOp::CopyTextureToTexture, in_pkt, flags);
    }

    void EmitPresent(u32 tex_id, i32 crop_x, i32 crop_y, i32 crop_w, i32 crop_h,
                     u32 swap_interval, u16 flags = 0) {
        GpuCmdPresent pkt{};
        pkt.tex_id = tex_id;
        pkt.swap_interval = swap_interval;
        last_swap_interval_.store(swap_interval, std::memory_order_relaxed);
        pkt.crop_x = crop_x;
        pkt.crop_y = crop_y;
        pkt.crop_w = crop_w;
        pkt.crop_h = crop_h;
        WriteFixed(GpuCmdOp::Present, pkt, flags);
    }

    void EmitSignalSync(u32 sync_id, u64 value) {
        GpuCmdSignalSync pkt{};
        pkt.sync_id = sync_id;
        pkt.value = value;
        WriteFixed(GpuCmdOp::SignalSync, pkt);
    }

private:
    void AppendRaw(const void* data, size_t len) {
        const u8* bytes = static_cast<const u8*>(data);
        buf_.insert(buf_.end(), bytes, bytes + len);
    }

    void SyncHeader() {
        GpuCmdStreamHeader hdr{};
        hdr.magic = kGpuCmdStreamMagic;
        hdr.version = kGpuCmdStreamVersion;
        hdr.packet_count = packet_count_;
        hdr.total_bytes = static_cast<u32>(buf_.size());
        std::memcpy(buf_.data(), &hdr, sizeof(hdr));
    }

    std::vector<u8> buf_;
    u32 packet_count_ = 0;
    std::atomic<u32> last_swap_interval_{1};
};

}  // namespace wasmnx::gpu
