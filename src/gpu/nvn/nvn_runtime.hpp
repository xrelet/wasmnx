#pragma once

#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <deque>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <span>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "common/abi.hpp"
#include "common/gpu_cmd.hpp"
#include "common/types.hpp"
#include "common/yielding_mutex.hpp"
#include "gpu/nvn/gpu_cmd_writer.hpp"
#include "gpu/nvn/nvn_mem.hpp"
#include "gpu/nvn/nvn_types.hpp"
#include "gpu/nvn/slice_cache.hpp"
#include "gpu/shader/translation_cache.hpp"
#include "gpu/shader/wgsl_compiler.hpp"
#include "gpu/texture/block_linear.hpp"
#include "shader_wgsl/specialize_branches.hpp"

namespace wasmnx::gpu {

// Recorded command stream entry inside an NVNcommandBuffer
enum class RecordedOp : u16 {
    BindProgram,
    BindBlendState,
    BindColorState,
    BindChannelMaskState,
    BindDepthStencilState,
    BindPolygonState,
    BindMultisampleState,
    BindVertexAttribState,
    BindVertexStreamState,
    BindVertexBuffer,
    BindUniformBuffer,
    BindUniformBuffersDeferred,
    BindStorageBuffer,
    BindStorageBuffersDeferred,
    BindTexture,
    BindTexturesDeferred,
    BindSeparateTexture,
    BindSeparateTexturesDeferred,
    BindSeparateSampler,
    BindSeparateSamplersDeferred,
    SetTexturePool,
    SetSamplerPool,
    SetRenderTargets,
    SetViewport,
    SetViewportSwizzles,
    SetScissor,
    SetDepthRange,
    SetRasterizerDiscard,
    SetRenderEnable,
    SetRenderEnableConditional,
    ReportValue,
    ReportCounter,
    ResetCounter,
    ClearColor,
    ClearDepthStencil,
    DrawArrays,
    DrawElements,
    DispatchCompute,
    CopyBufferToBuffer,
    CopyBufferToTexture,
    CopyTextureToTexture,
    CopyTextureToBuffer,
    ClearBuffer,
    UpdateUniformBuffer,
    Barrier,
    CallCommands,
    FenceSync,
    WaitSync,
    SignalEvent,
    PushDebugGroup,
    PopDebugGroup,
    ClearTexture,
    SetBlendColor,
    SetPolygonOffset,
    SetDepthClamp,
    SetStencilRef,
    SetStencilValueMask,
    SetStencilMask,
};

struct RecordedCommand {
    RecordedOp op = RecordedOp::Barrier;
    u32 u0 = 0, u1 = 0, u2 = 0, u3 = 0;
    u32 u4 = 0, u5 = 0, u6 = 0, u7 = 0;
    u64 a0 = 0, a1 = 0, a2 = 0;
    f32 f0 = 0.0f, f1 = 0.0f, f2 = 0.0f, f3 = 0.0f;
    std::vector<u32> words;
    std::vector<u8> bytes;
    std::vector<u64> handles;
    std::string label;
};

struct NvnCommandList {
    std::vector<RecordedCommand> commands;
    u32 cmd_pool_id = 0;
    u64 cmd_start = 0;
    u64 cmd_end = 0;
    u64 ctrl_start = 0;
    u64 ctrl_end = 0;
    u64 record_seq = 0;
    u64 created_submit_seq = 0;
    u64 last_exec_submit_seq = 0;
    u64 last_used_seq = 0;
    u64 approx_bytes = 0;
    std::multimap<u64, u64>::iterator cmd_idx_it{};
    bool has_cmd_idx = false;
    std::multimap<u64, u64>::iterator ctrl_idx_it{};
    bool has_ctrl_idx = false;
};

struct NvnPoolInfo {
    u32 pool_id = 0;
    VAddr guest_pool_obj = 0;
    VAddr cpu_va = 0;
    VAddr gpu_va = 0;
    PAddr guest_ram_offset = 0;
    u64 size = 0;
    i32 flags = 0;
    bool is_virtual = false;
    bool is_shared_buffer = false;
    bool cpu_mapped = false;
    bool phys_contiguous = false;
    bool in_dirty_list = false;
    u64 cpu_flush_epoch = 0;
    struct DirtyRange { u64 offset; u64 size; };
    std::vector<DirtyRange> dirty_ranges;
    std::vector<DirtyRange> gpu_written_ranges;
    std::unordered_set<u64> uploaded_initial_slices;
    SliceCache uploaded_cpu_slices;

    bool OverlapsGpuWritten(u64 offset, u64 len) const {
        const u64 end = offset + len;
        for (const auto& r : gpu_written_ranges) {
            if (offset < r.offset + r.size && r.offset < end) return true;
        }
        return false;
    }

    void MarkGpuWritten(u64 offset, u64 len) {
        if (len == 0) return;
        const u64 end = offset + len;
        for (auto& r : gpu_written_ranges) {
            if (offset <= r.offset + r.size && r.offset <= end) {
                const u64 new_start = std::min(r.offset, offset);
                const u64 new_end = std::max(r.offset + r.size, end);
                r.offset = new_start;
                r.size = new_end - new_start;
                return;
            }
        }
        if (gpu_written_ranges.size() < 256) {
            gpu_written_ranges.push_back({offset, len});
        } else {
            gpu_written_ranges.clear();
            gpu_written_ranges.push_back({0, size});
        }
    }
};

struct NvnTextureInfo {
    u32 tex_id = 0;
    u32 pool_id = 0;
    VAddr guest_tex_obj = 0;
    u64 pool_offset = 0;
    VAddr gpu_va = 0;
    VAddr cpu_va = 0;
    PAddr guest_ram_offset = 0;
    u64 storage_size = 0;
    u32 width = 1;
    u32 height = 1;
    u32 depth = 1;
    u32 levels = 1;
    u32 layers = 1;
    i32 nvn_format = 0;
    GpuFormat gpu_format = GpuFormat::Unknown;
    i32 nvn_target = kNvnTarget2D;
    u32 gpu_target = 1;
    i32 flags = 0;
    u32 stride = 0;
    u32 gob_y_log2 = 0;
    u32 gob_z_log2 = 0;
    u32 tile_x = 0;
    u32 layer_size = 0;
    bool is_pitch = false;
    bool host_created = false;
    bool dirty_upload = false;
    bool in_dirty_list = false;
    bool initial_pool_upload = false;
    bool dirty_from_uncached_bind = false;
    bool uploaded_once = false;
    u64 last_upload_hash = 0;
    u64 last_uncached_check_seq = 0;
    u8 swizzle[4] = {2, 3, 4, 5};
    bool host_video_owned = false;
    bool gpu_rendered = false;
    u64 render_gen = 0;
    u64 last_read_back_submit = 0;
    u64 synced_render_gen = 0;
    // Same-memory aliases (identical layout, different swizzle): newest render seen by this texture.
    u64 last_render_seq = 0;
    u64 alias_synced_seq = 0;
    u64 alias_scan_gen = ~0ULL;
    std::vector<u32> alias_peers;
    // The same memory seen with another sample count: a 4 sample target is also a texture of twice the size.
    std::vector<u32> sample_peers;
    u64 sample_synced_seq = 0;
    i32 samples = 0;
    u32 base_tex_id = 0;
    u32 view_min_layer = 0;
    u32 registered_count = 0;
    u32 pool_slot_refcount = 0;
    bool finalized_by_guest = false;
};

struct NvnSamplerInfo {
    u32 sampler_id = 0;
    u32 min_filter = 0;
    u32 mag_filter = 0;
    u32 wrap_s = 0;
    u32 wrap_t = 0;
    u32 wrap_r = 0;
    f32 lod_min = 0.0f;
    f32 lod_max = 1000.0f;
    f32 max_aniso = 1.0f;
    u32 compare_mode = 0;
    u32 compare_func = 0;
};

struct NvnDescriptorPool {
    u32 pool_host_id = 0;
    VAddr memory_pool = 0;
    u64 offset = 0;
    u32 capacity = 0;
    std::unordered_map<u32, u32> slot_to_resource_id;
};

struct NvnProgramHost {
    u32 stage_mask = 0;
    std::array<u32, kNvnStageCount> shader_ids{};
    std::array<u64, kNvnStageCount> const_addrs{};
    std::array<u32, kNvnStageCount> const_sizes{};
    i32 sample_shading = 0;
    u32 workgroup_x = 1;
    u32 workgroup_y = 1;
    u32 workgroup_z = 1;
};

struct NvnCommandBufferHost {
    VAddr device = 0;
    u32 cmd_pool_id = 0;
    u64 cmd_start = 0, cmd_cur = 0, cmd_end = 0;
    u64 ctrl_start = 0, ctrl_cur = 0, ctrl_end = 0;
    u64 record_cmd_start = 0;
    u64 record_ctrl_start = 0;
    VAddr mem_callback = 0;
    VAddr mem_callback_data = 0;
    bool cmd_cb_enabled = false;
    bool ctrl_cb_enabled = false;
    bool recording = false;
    u64 copy_row_stride = 0;
    u64 copy_image_stride = 0;
    std::shared_ptr<NvnCommandList> active_list;
};

struct PendingGpuReadback {
    u32 tex_id = 0;
    u32 x = 0;
    u32 y = 0;
    u32 width = 0;
    u32 height = 0;
    u32 mip = 0;
    u32 layer = 0;
    u64 dst_cpu_va = 0;
    u64 dst_max_bytes = 0;
    u32 row_stride = 0;
    u32 flags = 0;
    u32 format = 0;
    u32 bpp = 4;
    bool reports = false;  // Only waits for the sample counts and target contents asked for so far
};

// A program too big to translate whole. Each set of uniform values that picks other paths gets its own shader.
struct NvnLargeShader {
    struct Variant {
        std::vector<UniformWord> uniforms;
        u32 shader_id = 0;
    };

    std::vector<u8> bytes;
    std::vector<u8> cb1_bytes;
    std::vector<Variant> variants;  // Last used first
    u32 fallback_id = 0;
};

struct NvnUniformBinding {
    VAddr cpu_va = 0;
    u64 size = 0;
};

struct NvnQueueState {
    u32 vs_id = 0;
    u32 fs_id = 0;
    u32 large_fs_id = 0;  // The program as bound, when fs_id is one of its variants
    std::array<NvnUniformBinding, 16> fs_uniforms{};
    u32 cs_id = 0;
    u32 cull_mode = 0;
    bool front_face_ccw = true;  // NVN default: CCW
    bool polygon_offset_fill = false;
    bool depth_clamp = false;
    f32 polygon_offset_factor = 0.0f, polygon_offset_units = 0.0f, polygon_offset_clamp = 0.0f;
    u32 depth_test = 0;
    u32 depth_write = 1;
    u32 depth_func = 1;  // 0-based gpu_cmd: LESS
    u32 stencil = 0;     // As in GpuCmdSetPipelineState
    std::array<u8, 2> stencil_ref{};  // Front, back
    std::array<u8, 2> stencil_read_mask{0xFF, 0xFF};
    std::array<u8, 2> stencil_write_mask{0xFF, 0xFF};
    u32 blend_enable = 0;
    u32 blend_src_rgb = 1;  // 0-based gpu_cmd: ONE
    u32 blend_dst_rgb = 0;  // 0-based gpu_cmd: ZERO
    u32 blend_op_rgb = 0;   // 0-based gpu_cmd: ADD
    u32 blend_src_a = 1;
    u32 blend_dst_a = 0;
    u32 blend_op_a = 0;
    u32 color_write_mask = 0xFFFFFFFFu;

    std::vector<GpuVertexAttrib> vertex_attribs;
    std::vector<GpuVertexStream> vertex_streams;

    f32 vp_x = 0.0f, vp_y = 0.0f, vp_w = 1280.0f, vp_h = 720.0f;
    std::array<u32, 4> vp_swizzle = {0, 2, 4, 6};  // +X, +Y, +Z, +W
    f32 depth_near = 0.0f, depth_far = 1.0f;
    i32 sc_x = 0, sc_y = 0, sc_w = 16384, sc_h = 16384;

    u32 active_tex_pool_id = 0;
    u32 active_samp_pool_id = 0;

    // Separate texture/sampler bindings per stage & slot
    std::array<std::array<u32, 32>, kNvnStageCount> sep_textures{};
    std::array<std::array<u32, 32>, kNvnStageCount> sep_samplers{};

    bool pipeline_dirty = true;
    bool vertex_format_dirty = true;
    bool viewport_dirty = true;
    bool scissor_dirty = true;
    bool rasterizer_discard = false;
    bool render_enable = true;
    u64 samples_passed = 0;
    GpuCmdSetRenderTargets last_rt{};
    bool has_last_rt = false;
    u32 last_topology = static_cast<u32>(GpuTopology::TriangleList);
};

struct NvnQueueHost {
    u32 queue_id = 0;
    VAddr device = 0;
    u64 fence_counter = 0;
    NvnQueueState state{};
};

struct NvnWindowHost {
    u32 window_id = 0;
    VAddr device = 0;
    VAddr native_window = 0;
    i32 num_textures = 0;
    i32 num_active_textures = 0;
    i32 present_interval = 1;
    i32 acquire_cursor = 0;
    i32 crop_x = 0, crop_y = 0, crop_w = 0, crop_h = 0;
    std::array<VAddr, 8> texture_objs{};
    std::array<u32, 8> texture_ids{};
};

class NvnRuntime {
public:
    NvnRuntime() = default;

    ShaderTranslationCache& TranslationCache() { return translation_cache_; }
    ShaderDump& Dump() { return shader_dump_; }

    // Access serialized GpuCmdStream for WebGPU consumption
    GpuCmdWriter& CmdWriter() { return cmd_writer_; }
    const GpuCmdWriter& CmdWriter() const { return cmd_writer_; }
    std::vector<u8> DrainCommands(u32& out_bank) {
        out_bank = active_staging_bank_;
        staging_bank_in_use_[out_bank] = true;
        const u32 next_bank = out_bank ^ 1u;
        if (!staging_bank_in_use_[next_bank]) {
            active_staging_bank_ = next_bank;
            upload_staging_cursor_[next_bank] = 0;
            overflow_staging_[next_bank].clear();
            overflow_slab_cursor_[next_bank] = 0;
        }
        return cmd_writer_.Drain();
    }
    void CompleteDrain(u32 bank) {
        if (bank >= 2u) return;
        staging_bank_in_use_[bank] = false;
        if (bank != active_staging_bank_) {
            overflow_staging_[bank].clear();
            overflow_slab_cursor_[bank] = 0;
            upload_staging_cursor_[bank] = 0;
            if (staging_bank_in_use_[active_staging_bank_]) {
                active_staging_bank_ = bank;
            }
        }
    }
    std::vector<u8> DrainCommands() {
        const u32 prev_bank = active_staging_bank_ ^ 1u;
        staging_bank_in_use_[prev_bank] = false;
        u32 bank = 0;
        return DrainCommands(bank);
    }

    // Inspect compiled WGSL by shader_id (useful for diagnostics & tests)
    const CompiledWgslShader* GetCompiledShader(u32 shader_id) const;

    // Fast lookup of an active NVN texture backed by the given guest VA (for zero-copy VIC GPU blit)
    u32 FindTextureIdAtGuestVa(VAddr guest_va) const;
    void MarkTextureHostVideoOwned(u32 tex_id);
    // Invalidate cached GPU textures/buffers backed by [guest_va, guest_va + size) after host writes
    void MarkRangeDirtyFromHost(VAddr guest_va, u64 size);

    // Pending GPU->CPU texture readbacks enqueued by CopyTextureToBuffer
    u32 PendingReadbackCount() const { return pending_readback_count_.load(std::memory_order_acquire); }

    // ---- Deferred submits ----
    // On the console a submit returns at once and the GPU works through it later, so games expect the
    // call to be cheap. With deferral on, submits are queued and the caller replays them afterwards.

    /// `lock` guards this runtime. A replay lets other threads take it between two commands.
    void DeferSubmits(YieldingMutex& lock) { replay_lock_ = &lock; }
    bool DefersSubmits() const { return replay_lock_ != nullptr; }
    /// Includes the submit that is being replayed.
    bool HasPendingSubmits() const { return pending_submit_count_.load(std::memory_order_acquire) != 0; }
    bool IsReplaying() const { return replaying_; }
    /// Whether the last submit has to be replayed before the call returns.
    bool MustReplayNow() const;
    void ReplayNextSubmit(const GuestMemCallbacks& mem);
    u32 QueuedPresents() const { return queued_presents_.load(std::memory_order_acquire); }
    u32 ReplayedPresents() const { return replayed_presents_.load(std::memory_order_acquire); }
    bool PopPendingReadback(PendingGpuReadback& out);
    void CompleteSampleReport(const GuestMemCallbacks& mem, u64 addr, u64 samples, u32 seq);
    // The pixels asked for by a ReadTexture command, without padding. Empty if the host has none.
    void CompleteTargetRead(const GuestMemCallbacks& mem, u32 seq, std::span<const u8> pixels);
    static std::string SerializeReadbackToJson(const PendingGpuReadback& job);

    // ---- Device ----
    void DeviceBuilderSetDefaults(const GuestMemCallbacks& mem, VAddr builder);
    void DeviceBuilderSetFlags(const GuestMemCallbacks& mem, VAddr builder, i32 flags);
    i32  DeviceBuilderGetFlags(const GuestMemCallbacks& mem, VAddr builder);
    i32  DeviceInitialize(const GuestMemCallbacks& mem, VAddr device, VAddr builder);
    void DeviceFinalize(const GuestMemCallbacks& mem, VAddr device);
    void DeviceGetInteger(const GuestMemCallbacks& mem, VAddr device, i32 pname, VAddr out_val);
    void SetDeviceInfo(i32 pname, i32 value) {
        if (pname >= 0 && static_cast<size_t>(pname) < device_info_.size()) {
            device_info_[static_cast<size_t>(pname)] = value;
        }
    }
    void EnableUploadStaging(size_t bytes) {
        const size_t per_bank = bytes > 0 ? std::max<size_t>(bytes / 2u, 4096u) : 0u;
        for (u32 b = 0; b < 2u; ++b) {
            upload_staging_[b] = {};
            upload_staging_cursor_[b] = 0;
            overflow_staging_[b].clear();
            overflow_slab_cursor_[b] = 0;
            staging_bank_in_use_[b] = false;
        }
        active_staging_bank_ = 0;
        staging_bank_bytes_ = per_bank;
        upload_staging_enabled_ = (per_bank > 0);
    }
    void DeviceSetWindowOriginMode(const GuestMemCallbacks& mem, VAddr device, i32 mode);
    i32  DeviceGetWindowOriginMode(const GuestMemCallbacks& mem, VAddr device);
    void DeviceSetDepthMode(const GuestMemCallbacks& mem, VAddr device, i32 mode);
    i32  DeviceGetDepthMode(const GuestMemCallbacks& mem, VAddr device);
    u64  DeviceGetTextureHandle(i32 tex_id, i32 samp_id);
    u64  DeviceGetTexelFetchHandle(i32 tex_id);
    u64  DeviceGetImageHandle(i32 image_id);
    u64  DeviceGetSeparateTextureHandle(i32 tex_id);
    u64  DeviceGetSeparateSamplerHandle(i32 samp_id);
    u64  DeviceGetCurrentTimestampInNanoseconds();
    i32  DeviceRegisterFastClear();
    void DeviceFinalizeCommandHandle(u64 handle);

    // ---- MemoryPool ----
    void MemoryPoolBuilderSetDevice(const GuestMemCallbacks& mem, VAddr builder, VAddr device);
    void MemoryPoolBuilderSetDefaults(const GuestMemCallbacks& mem, VAddr builder);
    void MemoryPoolBuilderSetStorage(const GuestMemCallbacks& mem, VAddr builder, VAddr memory, u64 size);
    void MemoryPoolBuilderSetNativeHandleNVX(const GuestMemCallbacks& mem, VAddr builder, u32 handle);
    u32  MemoryPoolBuilderGetNativeHandleNVX(const GuestMemCallbacks& mem, VAddr builder);
    u32  MemoryPoolGetNativeHandleNVX(const GuestMemCallbacks& mem, VAddr pool);
    void MemoryPoolBuilderSetFlags(const GuestMemCallbacks& mem, VAddr builder, i32 flags);
    VAddr MemoryPoolBuilderGetDevice(const GuestMemCallbacks& mem, VAddr builder);
    VAddr MemoryPoolBuilderGetMemory(const GuestMemCallbacks& mem, VAddr builder);
    u64   MemoryPoolBuilderGetSize(const GuestMemCallbacks& mem, VAddr builder);
    i32   MemoryPoolBuilderGetFlags(const GuestMemCallbacks& mem, VAddr builder);
    i32   MemoryPoolInitialize(const GuestMemCallbacks& mem, VAddr pool, VAddr builder);
    void  MemoryPoolFinalize(const GuestMemCallbacks& mem, VAddr pool);
    VAddr MemoryPoolMap(const GuestMemCallbacks& mem, VAddr pool);
    void  MemoryPoolFlushMappedRange(const GuestMemCallbacks& mem, VAddr pool, u64 offset, u64 size);
    void  MemoryPoolInvalidateMappedRange(const GuestMemCallbacks& mem, VAddr pool, u64 offset, u64 size);
    u64   MemoryPoolGetBufferAddress(const GuestMemCallbacks& mem, VAddr pool);
    u64   MemoryPoolGetSize(const GuestMemCallbacks& mem, VAddr pool);
    i32   MemoryPoolGetFlags(const GuestMemCallbacks& mem, VAddr pool);
    i32   MemoryPoolMapVirtual(const GuestMemCallbacks& mem, VAddr virtual_pool, i32 num_requests, VAddr requests);

    // ---- Buffer ----
    void  BufferBuilderSetDevice(const GuestMemCallbacks& mem, VAddr builder, VAddr device);
    void  BufferBuilderSetDefaults(const GuestMemCallbacks& mem, VAddr builder);
    void  BufferBuilderSetStorage(const GuestMemCallbacks& mem, VAddr builder, VAddr pool, u64 offset, u64 size);
    VAddr BufferBuilderGetDevice(const GuestMemCallbacks& mem, VAddr builder);
    VAddr BufferBuilderGetMemoryPool(const GuestMemCallbacks& mem, VAddr builder);
    u64   BufferBuilderGetMemoryOffset(const GuestMemCallbacks& mem, VAddr builder);
    u64   BufferBuilderGetSize(const GuestMemCallbacks& mem, VAddr builder);
    i32   BufferInitialize(const GuestMemCallbacks& mem, VAddr buffer, VAddr builder);
    void  BufferFinalize(const GuestMemCallbacks& mem, VAddr buffer);
    VAddr BufferMap(const GuestMemCallbacks& mem, VAddr buffer);
    u64   BufferGetAddress(const GuestMemCallbacks& mem, VAddr buffer);
    u64   BufferGetSize(const GuestMemCallbacks& mem, VAddr buffer);
    VAddr BufferGetMemoryPool(const GuestMemCallbacks& mem, VAddr buffer);
    u64   BufferGetMemoryOffset(const GuestMemCallbacks& mem, VAddr buffer);
    void  BufferFlushMappedRange(const GuestMemCallbacks& mem, VAddr buffer, u64 offset, u64 size);
    void  BufferInvalidateMappedRange(const GuestMemCallbacks& mem, VAddr buffer, u64 offset, u64 size);
    u64   BufferGetDebugID(const GuestMemCallbacks& mem, VAddr buffer);

    // ---- Texture & TextureView ----
    void  TextureBuilderSetDevice(const GuestMemCallbacks& mem, VAddr builder, VAddr device);
    void  TextureBuilderSetDefaults(const GuestMemCallbacks& mem, VAddr builder);
    void  TextureBuilderSetFlags(const GuestMemCallbacks& mem, VAddr builder, i32 flags);
    void  TextureBuilderSetTarget(const GuestMemCallbacks& mem, VAddr builder, i32 target);
    void  TextureBuilderSetWidth(const GuestMemCallbacks& mem, VAddr builder, i32 w);
    void  TextureBuilderSetHeight(const GuestMemCallbacks& mem, VAddr builder, i32 h);
    void  TextureBuilderSetDepth(const GuestMemCallbacks& mem, VAddr builder, i32 d);
    void  TextureBuilderSetSize1D(const GuestMemCallbacks& mem, VAddr builder, i32 w);
    void  TextureBuilderSetSize2D(const GuestMemCallbacks& mem, VAddr builder, i32 w, i32 h);
    void  TextureBuilderSetSize3D(const GuestMemCallbacks& mem, VAddr builder, i32 w, i32 h, i32 d);
    void  TextureBuilderSetLevels(const GuestMemCallbacks& mem, VAddr builder, i32 levels);
    void  TextureBuilderSetFormat(const GuestMemCallbacks& mem, VAddr builder, i32 format);
    void  TextureBuilderSetSamples(const GuestMemCallbacks& mem, VAddr builder, i32 samples);
    void  TextureBuilderSetSwizzle(const GuestMemCallbacks& mem, VAddr builder, i32 r, i32 g, i32 b, i32 a);
    void  TextureBuilderSetDepthStencilMode(const GuestMemCallbacks& mem, VAddr builder, i32 mode);
    void  TextureBuilderSetStorage(const GuestMemCallbacks& mem, VAddr builder, VAddr pool, u64 offset);
    void  TextureBuilderSetStride(const GuestMemCallbacks& mem, VAddr builder, u64 stride);
    void  TextureBuilderSetPackagedTextureData(const GuestMemCallbacks& mem, VAddr builder, VAddr data);
    void  TextureBuilderSetPackagedTextureLayout(const GuestMemCallbacks& mem, VAddr builder, VAddr layout);
    u64   TextureBuilderGetStorageSize(const GuestMemCallbacks& mem, VAddr builder);
    u64   TextureBuilderGetStorageAlignment(const GuestMemCallbacks& mem, VAddr builder);
    i32   TextureBuilderGetStorageClass(const GuestMemCallbacks& mem, VAddr builder);
    u64   TextureBuilderGetZCullStorageSize(const GuestMemCallbacks& mem, VAddr builder);
    i32   TextureInitialize(const GuestMemCallbacks& mem, VAddr texture, VAddr builder);
    void  TextureFinalize(const GuestMemCallbacks& mem, VAddr texture);
    i32   TextureGetFlags(const GuestMemCallbacks& mem, VAddr texture);
    void  TextureGetSwizzle(const GuestMemCallbacks& mem, VAddr texture, VAddr r, VAddr g, VAddr b, VAddr a);
    i32   TextureGetStorageClass(const GuestMemCallbacks& mem, VAddr texture);
    i32   TextureGetTarget(const GuestMemCallbacks& mem, VAddr texture);
    i32   TextureGetWidth(const GuestMemCallbacks& mem, VAddr texture);
    i32   TextureGetHeight(const GuestMemCallbacks& mem, VAddr texture);
    i32   TextureGetDepth(const GuestMemCallbacks& mem, VAddr texture);
    i32   TextureGetLevels(const GuestMemCallbacks& mem, VAddr texture);
    i32   TextureGetFormat(const GuestMemCallbacks& mem, VAddr texture);
    i32   TextureGetSamples(const GuestMemCallbacks& mem, VAddr texture);
    u64   TextureGetStride(const GuestMemCallbacks& mem, VAddr texture);
    u64   TextureGetTextureAddress(const GuestMemCallbacks& mem, VAddr texture);
    u64   TextureGetStorageSize(const GuestMemCallbacks& mem, VAddr texture);
    VAddr TextureGetMemoryPool(const GuestMemCallbacks& mem, VAddr texture);
    u64   TextureGetMemoryOffset(const GuestMemCallbacks& mem, VAddr texture);
    void  TextureWriteTexels(const GuestMemCallbacks& mem, VAddr texture, VAddr view, VAddr region, VAddr data, i64 row_stride, i64 img_stride);
    void  TextureReadTexels(const GuestMemCallbacks& mem, VAddr texture, VAddr view, VAddr region, VAddr data, i64 row_stride, i64 img_stride);
    void  TextureFlushTexels(const GuestMemCallbacks& mem, VAddr texture, VAddr view, VAddr region);
    void  TextureInvalidateTexels(const GuestMemCallbacks& mem, VAddr texture, VAddr view, VAddr region);
    i32   TextureCompare(const GuestMemCallbacks& mem, VAddr tex_a, VAddr tex_b);

    void  TextureViewSetDefaults(const GuestMemCallbacks& mem, VAddr view);
    void  TextureViewSetLevels(const GuestMemCallbacks& mem, VAddr view, i32 base_level, i32 num_levels);
    void  TextureViewSetLayers(const GuestMemCallbacks& mem, VAddr view, i32 min_layer, i32 num_layers);
    void  TextureViewSetFormat(const GuestMemCallbacks& mem, VAddr view, i32 format);
    void  TextureViewSetSwizzle(const GuestMemCallbacks& mem, VAddr view, i32 r, i32 g, i32 b, i32 a);
    void  TextureViewSetDepthStencilMode(const GuestMemCallbacks& mem, VAddr view, i32 mode);
    void  TextureViewSetTarget(const GuestMemCallbacks& mem, VAddr view, i32 target);

    // ---- TexturePool ----
    i32   TexturePoolInitialize(const GuestMemCallbacks& mem, VAddr tex_pool, VAddr mem_pool, u64 offset, i32 num_descriptors);
    void  TexturePoolFinalize(const GuestMemCallbacks& mem, VAddr tex_pool);
    void  TexturePoolRegisterTexture(const GuestMemCallbacks& mem, VAddr tex_pool, i32 id, VAddr texture, VAddr view);
    void  TexturePoolRegisterImage(const GuestMemCallbacks& mem, VAddr tex_pool, i32 id, VAddr texture, VAddr view);
    i32   TexturePoolGetSize(const GuestMemCallbacks& mem, VAddr tex_pool);
    VAddr TexturePoolGetMemoryPool(const GuestMemCallbacks& mem, VAddr tex_pool);
    u64   TexturePoolGetMemoryOffset(const GuestMemCallbacks& mem, VAddr tex_pool);

    // ---- Sampler & SamplerPool ----
    void  SamplerBuilderSetDevice(const GuestMemCallbacks& mem, VAddr builder, VAddr device);
    void  SamplerBuilderSetDefaults(const GuestMemCallbacks& mem, VAddr builder);
    void  SamplerBuilderSetMinMagFilter(const GuestMemCallbacks& mem, VAddr builder, i32 min_f, i32 mag_f);
    void  SamplerBuilderSetWrapMode(const GuestMemCallbacks& mem, VAddr builder, i32 s, i32 t, i32 r);
    void  SamplerBuilderSetLodClamp(const GuestMemCallbacks& mem, VAddr builder, f32 min_l, f32 max_l);
    void  SamplerBuilderSetLodBias(const GuestMemCallbacks& mem, VAddr builder, f32 bias);
    void  SamplerBuilderSetCompare(const GuestMemCallbacks& mem, VAddr builder, i32 mode, i32 func);
    void  SamplerBuilderSetBorderColor(const GuestMemCallbacks& mem, VAddr builder, VAddr color);
    void  SamplerBuilderSetMaxAnisotropy(const GuestMemCallbacks& mem, VAddr builder, f32 aniso);
    void  SamplerBuilderSetReductionFilter(const GuestMemCallbacks& mem, VAddr builder, i32 filter);
    void  SamplerBuilderSetLodSnap(const GuestMemCallbacks& mem, VAddr builder, f32 snap);
    i32   SamplerInitialize(const GuestMemCallbacks& mem, VAddr sampler, VAddr builder);
    void  SamplerGetMinMagFilter(const GuestMemCallbacks& mem, VAddr sampler, VAddr min_filter, VAddr mag_filter);
    void  SamplerGetWrapMode(const GuestMemCallbacks& mem, VAddr sampler, VAddr s, VAddr t, VAddr r);
    void  SamplerGetLodClamp(const GuestMemCallbacks& mem, VAddr sampler, VAddr min_lod, VAddr max_lod);
    void  SamplerGetCompare(const GuestMemCallbacks& mem, VAddr sampler, VAddr mode, VAddr func);
    void  SamplerGetBorderColor(const GuestMemCallbacks& mem, VAddr sampler, VAddr color);
    i32   SamplerGetReductionFilter(const GuestMemCallbacks& mem, VAddr sampler);
    void  SamplerFinalize(const GuestMemCallbacks& mem, VAddr sampler);

    i32   SamplerPoolInitialize(const GuestMemCallbacks& mem, VAddr samp_pool, VAddr mem_pool, u64 offset, i32 num_descriptors);
    void  SamplerPoolFinalize(const GuestMemCallbacks& mem, VAddr samp_pool);
    void  SamplerPoolRegisterSampler(const GuestMemCallbacks& mem, VAddr samp_pool, i32 id, VAddr sampler);
    void  SamplerPoolRegisterSamplerBuilder(const GuestMemCallbacks& mem, VAddr samp_pool, i32 id, VAddr builder);
    i32   SamplerPoolGetSize(const GuestMemCallbacks& mem, VAddr samp_pool);
    VAddr SamplerPoolGetMemoryPool(const GuestMemCallbacks& mem, VAddr samp_pool);
    u64   SamplerPoolGetMemoryOffset(const GuestMemCallbacks& mem, VAddr samp_pool);

    // ---- Program ----
    i32  ProgramInitialize(const GuestMemCallbacks& mem, VAddr program, VAddr device);
    void ProgramFinalize(const GuestMemCallbacks& mem, VAddr program);
    i32  ProgramSetShaders(const GuestMemCallbacks& mem, VAddr program, i32 count, VAddr stage_data, u64 stride);
    void ProgramSetSampleShading(const GuestMemCallbacks& mem, VAddr program, i32 mode);

    // ---- State Builders ----
    void BlendStateSetDefaults(const GuestMemCallbacks& mem, VAddr blend);
    void BlendStateSetBlendTarget(const GuestMemCallbacks& mem, VAddr blend, i32 target);
    void BlendStateSetBlendFunc(const GuestMemCallbacks& mem, VAddr blend, i32 src_c, i32 dst_c, i32 src_a, i32 dst_a);
    void BlendStateSetBlendEquation(const GuestMemCallbacks& mem, VAddr blend, i32 eq_rgb, i32 eq_a);

    void ColorStateSetDefaults(const GuestMemCallbacks& mem, VAddr color);
    void ColorStateSetBlendEnable(const GuestMemCallbacks& mem, VAddr color, i32 idx, i32 enable);
    void ColorStateSetLogicOp(const GuestMemCallbacks& mem, VAddr color, i32 op);
    void ColorStateSetAlphaTest(const GuestMemCallbacks& mem, VAddr color, i32 func);

    void ChannelMaskStateSetDefaults(const GuestMemCallbacks& mem, VAddr mask);
    void ChannelMaskStateSetChannelMask(const GuestMemCallbacks& mem, VAddr mask, i32 idx, i32 r, i32 g, i32 b, i32 a);

    void DepthStencilStateSetDefaults(const GuestMemCallbacks& mem, VAddr ds);
    void DepthStencilStateSetDepthTestEnable(const GuestMemCallbacks& mem, VAddr ds, i32 enable);
    void DepthStencilStateSetDepthWriteEnable(const GuestMemCallbacks& mem, VAddr ds, i32 enable);
    void DepthStencilStateSetDepthFunc(const GuestMemCallbacks& mem, VAddr ds, i32 func);
    void DepthStencilStateSetStencilTestEnable(const GuestMemCallbacks& mem, VAddr ds, i32 enable);
    void DepthStencilStateSetStencilFunc(const GuestMemCallbacks& mem, VAddr ds, i32 faces, i32 func);
    void DepthStencilStateSetStencilOp(const GuestMemCallbacks& mem, VAddr ds, i32 faces, i32 fail, i32 dfail, i32 dpass);

    void PolygonStateSetDefaults(const GuestMemCallbacks& mem, VAddr poly);
    void PolygonStateSetCullFace(const GuestMemCallbacks& mem, VAddr poly, i32 face);
    void PolygonStateSetFrontFace(const GuestMemCallbacks& mem, VAddr poly, i32 face);
    void PolygonStateSetPolygonMode(const GuestMemCallbacks& mem, VAddr poly, i32 mode);
    void PolygonStateSetPolygonOffsetEnables(const GuestMemCallbacks& mem, VAddr poly, i32 enables);

    void MultisampleStateSetDefaults(const GuestMemCallbacks& mem, VAddr ms);
    void MultisampleStateSetMultisampleEnable(const GuestMemCallbacks& mem, VAddr ms, i32 enable);
    void MultisampleStateSetSamples(const GuestMemCallbacks& mem, VAddr ms, i32 samples);
    void MultisampleStateSetAlphaToCoverageEnable(const GuestMemCallbacks& mem, VAddr ms, i32 enable);

    void VertexAttribStateSetDefaults(const GuestMemCallbacks& mem, VAddr attrib);
    void VertexAttribStateSetFormat(const GuestMemCallbacks& mem, VAddr attrib, i32 format, u64 rel_offset);
    void VertexAttribStateSetStreamIndex(const GuestMemCallbacks& mem, VAddr attrib, i32 stream_idx);

    void VertexStreamStateSetDefaults(const GuestMemCallbacks& mem, VAddr stream);
    void VertexStreamStateSetStride(const GuestMemCallbacks& mem, VAddr stream, u64 stride);
    void VertexStreamStateSetDivisor(const GuestMemCallbacks& mem, VAddr stream, i32 divisor);

    // ---- CommandBuffer ----
    i32  CommandBufferInitialize(const GuestMemCallbacks& mem, VAddr cmd_buf, VAddr device);
    void CommandBufferFinalize(const GuestMemCallbacks& mem, VAddr cmd_buf);
    void CommandBufferAddCommandMemory(const GuestMemCallbacks& mem, VAddr cmd_buf, VAddr pool, u64 offset, u64 size);
    void CommandBufferAddControlMemory(const GuestMemCallbacks& mem, VAddr cmd_buf, VAddr memory, u64 size);
    u64  CommandBufferGetCommandMemorySize(const GuestMemCallbacks& mem, VAddr cmd_buf);
    u64  CommandBufferGetCommandMemoryUsed(const GuestMemCallbacks& mem, VAddr cmd_buf);
    u64  CommandBufferGetCommandMemoryFree(const GuestMemCallbacks& mem, VAddr cmd_buf);
    u64  CommandBufferGetControlMemorySize(const GuestMemCallbacks& mem, VAddr cmd_buf);
    u64  CommandBufferGetControlMemoryUsed(const GuestMemCallbacks& mem, VAddr cmd_buf);
    u64  CommandBufferGetControlMemoryFree(const GuestMemCallbacks& mem, VAddr cmd_buf);
    void CommandBufferBeginRecording(const GuestMemCallbacks& mem, VAddr cmd_buf);
    u64  CommandBufferEndRecording(const GuestMemCallbacks& mem, VAddr cmd_buf);
    i32  CommandBufferIsRecording(const GuestMemCallbacks& mem, VAddr cmd_buf);

    void CommandBufferBindProgram(const GuestMemCallbacks& mem, VAddr cmd_buf, VAddr program, i32 stages);
    void CommandBufferBindBlendState(const GuestMemCallbacks& mem, VAddr cmd_buf, VAddr blend);
    void CommandBufferBindColorState(const GuestMemCallbacks& mem, VAddr cmd_buf, VAddr color);
    void CommandBufferBindChannelMaskState(const GuestMemCallbacks& mem, VAddr cmd_buf, VAddr mask);
    void CommandBufferBindDepthStencilState(const GuestMemCallbacks& mem, VAddr cmd_buf, VAddr ds);
    void CommandBufferBindPolygonState(const GuestMemCallbacks& mem, VAddr cmd_buf, VAddr poly);
    void CommandBufferBindMultisampleState(const GuestMemCallbacks& mem, VAddr cmd_buf, VAddr ms);
    void CommandBufferBindVertexAttribState(const GuestMemCallbacks& mem, VAddr cmd_buf, i32 count, VAddr attribs);
    void CommandBufferBindVertexStreamState(const GuestMemCallbacks& mem, VAddr cmd_buf, i32 count, VAddr streams);
    void CommandBufferBindVertexBuffer(const GuestMemCallbacks& mem, VAddr cmd_buf, i32 index, u64 buffer, u64 size);
    void CommandBufferBindVertexBuffers(const GuestMemCallbacks& mem, VAddr cmd_buf, i32 first, i32 count, VAddr buffers);
    void CommandBufferBindUniformBuffer(const GuestMemCallbacks& mem, VAddr cmd_buf, i32 stage, i32 index, u64 buffer, u64 size);
    void CommandBufferBindUniformBuffers(const GuestMemCallbacks& mem, VAddr cmd_buf, i32 stage, i32 first, i32 count, VAddr buffers);
    void CommandBufferBindUniformBuffersDeferred(const GuestMemCallbacks& mem, VAddr cmd_buf, i32 stage, i32 first, i32 count, VAddr buffers);
    void CommandBufferBindStorageBuffer(const GuestMemCallbacks& mem, VAddr cmd_buf, i32 stage, i32 index, u64 buffer, u64 size);
    void CommandBufferBindStorageBuffers(const GuestMemCallbacks& mem, VAddr cmd_buf, i32 stage, i32 first, i32 count, VAddr buffers);
    void CommandBufferBindStorageBuffersDeferred(const GuestMemCallbacks& mem, VAddr cmd_buf, i32 stage, i32 first, i32 count, VAddr buffers);
    void CommandBufferBindTexture(const GuestMemCallbacks& mem, VAddr cmd_buf, i32 stage, i32 index, u64 handle);
    void CommandBufferBindTextures(const GuestMemCallbacks& mem, VAddr cmd_buf, i32 stage, i32 first, i32 count, VAddr handles);
    void CommandBufferBindTexturesDeferred(const GuestMemCallbacks& mem, VAddr cmd_buf, i32 stage, i32 first, i32 count, VAddr handles);
    void CommandBufferBindSeparateTexture(const GuestMemCallbacks& mem, VAddr cmd_buf, i32 stage, i32 index, u64 handle);
    void CommandBufferBindSeparateTextures(const GuestMemCallbacks& mem, VAddr cmd_buf, i32 stage, i32 first, i32 count, VAddr handles);
    void CommandBufferBindSeparateTexturesDeferred(const GuestMemCallbacks& mem, VAddr cmd_buf, i32 stage, i32 first, i32 count, VAddr handles);
    void CommandBufferBindSeparateSampler(const GuestMemCallbacks& mem, VAddr cmd_buf, i32 stage, i32 index, u64 handle);
    void CommandBufferBindSeparateSamplers(const GuestMemCallbacks& mem, VAddr cmd_buf, i32 stage, i32 first, i32 count, VAddr handles);
    void CommandBufferBindSeparateSamplersDeferred(const GuestMemCallbacks& mem, VAddr cmd_buf, i32 stage, i32 first, i32 count, VAddr handles);
    void CommandBufferSetTexturePool(const GuestMemCallbacks& mem, VAddr cmd_buf, VAddr tex_pool);
    void CommandBufferSetSamplerPool(const GuestMemCallbacks& mem, VAddr cmd_buf, VAddr samp_pool);
    void CommandBufferSetRenderTargets(const GuestMemCallbacks& mem, VAddr cmd_buf, i32 num_colors, VAddr colors, VAddr color_views, VAddr depth, VAddr depth_view);
    void CommandBufferSetViewport(const GuestMemCallbacks& mem, VAddr cmd_buf, i32 x, i32 y, i32 w, i32 h);
    void CommandBufferSetViewports(const GuestMemCallbacks& mem, VAddr cmd_buf, i32 first, i32 count, VAddr ranges);
    void CommandBufferSetViewportSwizzles(const GuestMemCallbacks& mem, VAddr cmd_buf, i32 first, i32 count, VAddr swizzles);
    void CommandBufferSetScissor(const GuestMemCallbacks& mem, VAddr cmd_buf, i32 x, i32 y, i32 w, i32 h);
    void CommandBufferSetScissors(const GuestMemCallbacks& mem, VAddr cmd_buf, i32 first, i32 count, VAddr rects);
    void CommandBufferSetDepthRange(const GuestMemCallbacks& mem, VAddr cmd_buf, f32 near_v, f32 far_v);
    void CommandBufferSetDepthRanges(const GuestMemCallbacks& mem, VAddr cmd_buf, i32 first, i32 count, VAddr ranges);
    void CommandBufferSetRasterizerDiscard(const GuestMemCallbacks& mem, VAddr cmd_buf, i32 discard);
    void CommandBufferSetRenderEnable(const GuestMemCallbacks& mem, VAddr cmd_buf, i32 enable);
    void CommandBufferSetRenderEnableConditional(const GuestMemCallbacks& mem, VAddr cmd_buf, i32 mode, u64 addr);
    void CommandBufferReportValue(const GuestMemCallbacks& mem, VAddr cmd_buf, i32 value, u64 addr);
    void CommandBufferReportCounter(const GuestMemCallbacks& mem, VAddr cmd_buf, i32 counter, u64 addr);
    void CommandBufferResetCounter(const GuestMemCallbacks& mem, VAddr cmd_buf, i32 counter);
    void CommandBufferDownsample(const GuestMemCallbacks& mem, VAddr cmd_buf, VAddr src_tex, VAddr dst_tex);
    void CommandBufferDownsampleTextureView(const GuestMemCallbacks& mem, VAddr cmd_buf, VAddr src_tex, VAddr src_view, VAddr dst_tex, VAddr dst_view);
    void CommandBufferClearColor(const GuestMemCallbacks& mem, VAddr cmd_buf, i32 index, VAddr color, i32 mask);
    void CommandBufferClearDepthStencil(const GuestMemCallbacks& mem, VAddr cmd_buf, f32 depth, i32 depth_mask, i32 stencil, i32 stencil_mask);
    void CommandBufferClearTexture(const GuestMemCallbacks& mem, VAddr cmd_buf, VAddr tex, VAddr view, VAddr region, VAddr color, i32 mask);
    void CommandBufferClearTexturei(const GuestMemCallbacks& mem, VAddr cmd_buf, VAddr tex, VAddr view, VAddr region, VAddr color, i32 mask);
    void CommandBufferClearTextureui(const GuestMemCallbacks& mem, VAddr cmd_buf, VAddr tex, VAddr view, VAddr region, VAddr color, i32 mask);
    void CommandBufferSetBlendColor(const GuestMemCallbacks& mem, VAddr cmd_buf, VAddr color);
    void CommandBufferSetStencilRef(const GuestMemCallbacks& mem, VAddr cmd_buf, i32 faces, i32 ref);
    void CommandBufferSetStencilValueMask(const GuestMemCallbacks& mem, VAddr cmd_buf, i32 faces, i32 mask);
    void CommandBufferSetStencilMask(const GuestMemCallbacks& mem, VAddr cmd_buf, i32 faces, i32 mask);
    void RecordStencilValue(const GuestMemCallbacks& mem, VAddr cmd_buf, RecordedOp op, i32 faces, i32 value);
    void CommandBufferSetDepthClamp(const GuestMemCallbacks& mem, VAddr cmd_buf, i32 enable);
    void CommandBufferSetPolygonOffsetClamp(const GuestMemCallbacks& mem, VAddr cmd_buf, f32 factor, f32 units, f32 clamp);
    void CommandBufferDrawArrays(const GuestMemCallbacks& mem, VAddr cmd_buf, i32 mode, i32 first, i32 count, i32 base_inst, i32 inst_count);
    void CommandBufferDrawElements(const GuestMemCallbacks& mem, VAddr cmd_buf, i32 mode, i32 type, i32 count, u64 index_buf, i32 base_vtx, i32 base_inst, i32 inst_count);
    void CommandBufferDispatchCompute(const GuestMemCallbacks& mem, VAddr cmd_buf, i32 gx, i32 gy, i32 gz);
    void CommandBufferCopyBufferToBuffer(const GuestMemCallbacks& mem, VAddr cmd_buf, u64 src, u64 dst, u64 size, i32 flags);
    void CommandBufferCopyBufferToTexture(const GuestMemCallbacks& mem, VAddr cmd_buf, u64 src, VAddr dst_tex, VAddr dst_view, VAddr dst_region, i32 flags);
    void CommandBufferCopyTextureToTexture(const GuestMemCallbacks& mem, VAddr cmd_buf, VAddr src_tex, VAddr src_view, VAddr src_region, VAddr dst_tex, VAddr dst_view, VAddr dst_region, i32 flags);
    void CommandBufferCopyTextureToBuffer(const GuestMemCallbacks& mem, VAddr cmd_buf, VAddr src_tex, VAddr src_view, VAddr src_region, u64 dst, i32 flags);
    void CommandBufferSetCopyRowStride(const GuestMemCallbacks& mem, VAddr cmd_buf, u64 stride);
    void CommandBufferSetCopyImageStride(const GuestMemCallbacks& mem, VAddr cmd_buf, u64 stride);
    u64  CommandBufferGetCopyRowStride(const GuestMemCallbacks& mem, VAddr cmd_buf);
    u64  CommandBufferGetCopyImageStride(const GuestMemCallbacks& mem, VAddr cmd_buf);
    void CommandBufferClearBuffer(const GuestMemCallbacks& mem, VAddr cmd_buf, u64 dst, u64 size, i32 value);
    void CommandBufferUpdateUniformBuffer(const GuestMemCallbacks& mem, VAddr cmd_buf, u64 buffer, u64 buf_size, u64 update_off, u64 update_size, VAddr data);
    void CommandBufferBarrier(const GuestMemCallbacks& mem, VAddr cmd_buf, i32 barrier);
    void CommandBufferCallCommands(const GuestMemCallbacks& mem, VAddr cmd_buf, i32 num_commands, VAddr handles);
    void CommandBufferCopyCommands(const GuestMemCallbacks& mem, VAddr cmd_buf, i32 num_commands, VAddr handles);
    void CommandBufferFenceSync(const GuestMemCallbacks& mem, VAddr cmd_buf, VAddr sync, i32 cond, i32 flags);
    void CommandBufferWaitSync(const GuestMemCallbacks& mem, VAddr cmd_buf, VAddr sync);
    void CommandBufferPushDebugGroup(const GuestMemCallbacks& mem, VAddr cmd_buf, VAddr label);
    void CommandBufferPopDebugGroup(const GuestMemCallbacks& mem, VAddr cmd_buf);

    // ---- Queue ----
    void QueueBuilderSetDevice(const GuestMemCallbacks& mem, VAddr builder, VAddr device);
    void QueueBuilderSetDefaults(const GuestMemCallbacks& mem, VAddr builder);
    void QueueBuilderSetFlags(const GuestMemCallbacks& mem, VAddr builder, i32 flags);
    void QueueBuilderSetCommandMemorySize(const GuestMemCallbacks& mem, VAddr builder, u64 size);
    void QueueBuilderSetComputeMemorySize(const GuestMemCallbacks& mem, VAddr builder, u64 size);
    void QueueBuilderSetControlMemorySize(const GuestMemCallbacks& mem, VAddr builder, u64 size);
    void QueueBuilderSetCommandFlushThreshold(const GuestMemCallbacks& mem, VAddr builder, u64 size);
    void QueueBuilderSetQueueMemory(const GuestMemCallbacks& mem, VAddr builder, VAddr memory, u64 size);
    void QueueBuilderSetQueuePriority(const GuestMemCallbacks& mem, VAddr builder, i32 priority);
    u64  QueueBuilderGetQueueMemorySize(const GuestMemCallbacks& mem, VAddr builder);
    i32  QueueInitialize(const GuestMemCallbacks& mem, VAddr queue, VAddr builder);
    void QueueFinalize(const GuestMemCallbacks& mem, VAddr queue);
    void QueueSubmitCommands(const GuestMemCallbacks& mem, VAddr queue, i32 num_commands, VAddr handles);
    void QueueFlush(const GuestMemCallbacks& mem, VAddr queue);
    void QueueFinish(const GuestMemCallbacks& mem, VAddr queue);
    void QueuePresentTexture(const GuestMemCallbacks& mem, VAddr queue, VAddr window, i32 tex_index);
    void QueueFenceSync(const GuestMemCallbacks& mem, VAddr queue, VAddr sync, i32 condition, i32 flags);
    i32  QueueWaitSync(const GuestMemCallbacks& mem, VAddr queue, VAddr sync);

    // ---- Window ----
    void  WindowBuilderSetDevice(const GuestMemCallbacks& mem, VAddr builder, VAddr device);
    void  WindowBuilderSetDefaults(const GuestMemCallbacks& mem, VAddr builder);
    void  WindowBuilderSetNativeWindow(const GuestMemCallbacks& mem, VAddr builder, VAddr native_win);
    void  WindowBuilderSetTextures(const GuestMemCallbacks& mem, VAddr builder, i32 num_tex, VAddr textures);
    void  WindowBuilderSetPresentInterval(const GuestMemCallbacks& mem, VAddr builder, i32 interval);
    void  WindowBuilderSetNumActiveTextures(const GuestMemCallbacks& mem, VAddr builder, i32 num_active);
    i32   WindowInitialize(const GuestMemCallbacks& mem, VAddr window, VAddr builder);
    void  WindowFinalize(const GuestMemCallbacks& mem, VAddr window);
    i32   WindowAcquireTexture(const GuestMemCallbacks& mem, VAddr window, VAddr sync, VAddr out_tex_index);
    void  WindowSetCrop(const GuestMemCallbacks& mem, VAddr window, i32 x, i32 y, i32 w, i32 h);
    void  WindowGetCrop(const GuestMemCallbacks& mem, VAddr window, VAddr out_crop);
    void  WindowSetPresentInterval(const GuestMemCallbacks& mem, VAddr window, i32 interval);
    i32   WindowGetPresentInterval(const GuestMemCallbacks& mem, VAddr window);
    i32   WindowGetNumTextures(const GuestMemCallbacks& mem, VAddr window);
    i32   WindowGetNumActiveTextures(const GuestMemCallbacks& mem, VAddr window);
    void  WindowSetNumActiveTextures(const GuestMemCallbacks& mem, VAddr window, i32 num_active);
    VAddr WindowGetNativeWindow(const GuestMemCallbacks& mem, VAddr window);

    // ---- Sync & Event ----
    i32   SyncInitialize(const GuestMemCallbacks& mem, VAddr sync, VAddr device);
    i32   SyncInitializeFromNvRmSyncNVX(const GuestMemCallbacks& mem, VAddr sync, VAddr device, VAddr nvrm_sync);
    VAddr SyncGetNvRmSyncNVX(const GuestMemCallbacks& mem, VAddr sync);
    i32   SyncGetSyncpointsCountNVX(const GuestMemCallbacks& mem, VAddr sync, VAddr out_count);
    i32   SyncGetSyncpointsNVX(const GuestMemCallbacks& mem, VAddr sync, VAddr out_syncpoints, i32 count);
    i32   SyncSetSyncpointsNVX(const GuestMemCallbacks& mem, VAddr sync, VAddr syncpoints, i32 count);
    void  SyncFinalize(const GuestMemCallbacks& mem, VAddr sync);
    i32   SyncWait(const GuestMemCallbacks& mem, VAddr sync, u64 timeout_ns);

    // Optional /dev/nvmap native handle resolver for NVX system buffer sharing
    using ResolveNvMapCallback = std::function<bool(u32 handle, VAddr& out_va, u64& out_size)>;
    void SetResolveNvMapCallback(ResolveNvMapCallback cb) { resolve_nvmap_cb_ = std::move(cb); }

    void  EventBuilderSetDefaults(const GuestMemCallbacks& mem, VAddr builder);
    void  EventBuilderSetStorage(const GuestMemCallbacks& mem, VAddr builder, VAddr pool, u64 offset);
    i32   EventInitialize(const GuestMemCallbacks& mem, VAddr event, VAddr builder);
    void  EventFinalize(const GuestMemCallbacks& mem, VAddr event);
    i32   EventGetValue(const GuestMemCallbacks& mem, VAddr event);
    void  EventSignal(const GuestMemCallbacks& mem, VAddr event, i32 mode, i32 value);
    VAddr EventGetMemoryPool(const GuestMemCallbacks& mem, VAddr event);
    u64   EventGetMemoryOffset(const GuestMemCallbacks& mem, VAddr event);

private:
    struct ResolvedBuffer {
        u32 pool_id = 0;
        u64 offset = 0;
        u64 max_size = 0;
        PAddr ram_offset = 0;
        VAddr cpu_va = 0;
        bool cpu_accessible = false;
    };

    std::optional<ResolvedBuffer> ResolveGpuAddress(u64 gpu_va) const;
    NvnCommandBufferHost* GetCmdBuf(const GuestMemCallbacks& mem, VAddr cmd_buf);
    NvnQueueHost* GetQueue(const GuestMemCallbacks& mem, VAddr queue);
    NvnWindowHost* GetWindow(const GuestMemCallbacks& mem, VAddr window);
    NvnProgramHost* GetProgram(const GuestMemCallbacks& mem, VAddr program);

    void ComputeTextureLayoutFromBuilder(const GuestMemCallbacks& mem, VAddr builder,
                                         u64& out_size, u64& out_align,
                                         u32& out_gob_y, u32& out_gob_z, u32& out_layer_size, bool& out_pitch) const;
    u32 CompileOrCacheShader(GpuShaderStage stage, std::span<const u8> shader_bytes,
                             const ComputeShaderInfo& compute_info,
                             std::span<const u8> cb1_bytes = {},
                             std::optional<bool> flip_y_override = std::nullopt,
                             bool allow_large = false);
    void ExecuteCommandList(const GuestMemCallbacks& mem, NvnQueueHost& queue, const NvnCommandList& list, u32 depth);
    // Writes made by GPU commands: guest memory first, then the host buffer in stream order
    void WriteBufferFromGpu(const GuestMemCallbacks& mem, const ResolvedBuffer& dst, const void* data, u64 size);
    void FillBufferFromGpu(const GuestMemCallbacks& mem, const ResolvedBuffer& dst, u64 size, u32 value);
    void WriteReport(const GuestMemCallbacks& mem, u64 addr, u64 value);
    void WaitForReports(u32 seq);
    void NoteCpuReadTarget(const NvnTextureInfo& tex);
    void ReadBackCpuTargets();
    bool EvaluateRenderCondition(const GuestMemCallbacks& mem, i32 mode, u64 addr) const;
    void CopyCommandListCommands(std::vector<RecordedCommand>& dst, const NvnCommandList& src, u32 depth);
    u32 ResolveBoundTextureId(u32 tex_id);
    void MarkTextureGpuRendered(NvnTextureInfo& tex);
    void EmitCreateTextureForInfo(const NvnTextureInfo& info);
    void EnsureHostTextureCreated(NvnTextureInfo& tex);
    void EnsureHostTextureCreatedById(u32 tex_id);
    u32 FindMatchingPoolTexture(u32 pool_id, u64 pool_offset, u32 width, u32 height, u32 depth,
                                u32 levels, u32 layers, i32 nvn_format, i32 nvn_target,
                                bool is_pitch, const u8 swizzle[4]) const;
    void DestroyTextureById(u32 tex_id);
    bool HasLivePoolSlotRefs(u32 tex_id) const;
    void ReleaseTexturePoolSlotRef(u32 tex_id);
    u32 EnsureTextureAlive(const GuestMemCallbacks& mem, VAddr texture);
    void RefreshAliasPeers(u32 tex_id, NvnTextureInfo& t);
    u32 CanonicalAliasId(u32 tex_id);
    void SyncTextureAliases(u32 tex_id);
    void SyncSampleAliases(u32 tex_id);
    void RecordClearTexture(const GuestMemCallbacks& mem, VAddr cmd_buf, VAddr tex, VAddr view, VAddr region,
                            const std::array<f32, 4>& color, i32 mask);
    void FlushDirtyPoolsAndTextures(const GuestMemCallbacks& mem);
    void MarkPoolDirty(NvnPoolInfo& pool);
    void MarkTextureDirty(NvnTextureInfo& tex);
    void RegisterTextureInPoolIndex(u32 pool_id, u32 tex_id);
    void UnregisterTextureFromPoolIndex(u32 pool_id, u32 tex_id);
    // Binds triangle-list indices for a quad or triangle fan draw. index_va == 0 numbers the vertices
    // from 0. Returns the index count.
    u32 BindExpandedIndices(const GuestMemCallbacks& mem, GpuTopology topo, u32 count, VAddr index_va,
                            u32 index_bytes);
    PAddr StageOrResolveGuestRange(const GuestMemCallbacks& mem, VAddr cpu_va, u64 size, PAddr fallback_ram_offset,
                                   bool force_snapshot = false);
    void EnsureBufferSliceUploaded(const GuestMemCallbacks& mem, const ResolvedBuffer& res,
                                   u64 upload_sz, bool is_cb1 = false);
    u8* AllocUploadStaging(size_t size);
    void FlushGraphicsStateBeforeDraw(const GuestMemCallbacks& mem, NvnQueueState& st, GpuTopology topo);
    u32 ResolveLargeShader(const GuestMemCallbacks& mem, const NvnQueueState& st);

    GpuCmdWriter cmd_writer_;
    bool upload_staging_enabled_ = false;
    u32 active_staging_bank_ = 0;
    std::array<bool, 2> staging_bank_in_use_{false, false};
    size_t staging_bank_bytes_ = 0;
    std::array<std::vector<u8>, 2> upload_staging_;  // Allocated on first use
    std::array<size_t, 2> upload_staging_cursor_{0, 0};
    std::array<std::vector<std::vector<u8>>, 2> overflow_staging_;
    std::array<size_t, 2> overflow_slab_cursor_{0, 0};
    std::vector<u8> slice_scratch_;
    u64 submit_seq_ = 1;
public:
    u64 RecordedCommandListCount() const { return recorded_lists_.size(); }
    u64 RecordedCommandListBytes() const { return recorded_lists_bytes_; }

private:
    void EraseRecordedList(u64 handle);
    bool IsRecordedListReclaimable(const NvnCommandList& list) const;
    void ReclaimRecordedListsForCommandRange(u32 pool_id, u64 start, u64 end);
    void ReclaimRecordedListsForControlRange(u64 start, u64 end);
    void ReclaimRecordedListsForPool(u32 pool_id);
    void EnforceRecordedListsBudget();
    static u64 EstimateCommandListBytes(const NvnCommandList& list);

    static constexpr std::size_t kMaxRecordedLists = 65536;
    static constexpr u64 kMaxRecordedListBytes = 256ULL * 1024 * 1024;
    u64 recorded_list_record_seq_ = 0;
    u64 recorded_list_lru_seq_ = 1;
    u64 recorded_lists_bytes_ = 0;

    struct PoolCmdIndex {
        std::multimap<u64, u64> by_start;
        u64 max_span = 0;
    };
    std::unordered_map<u32, PoolCmdIndex> cmd_lists_by_pool_;
    std::multimap<u64, u64> ctrl_lists_by_start_;
    u64 max_ctrl_span_ = 0;

    struct PoolGpuRange {
        u64 gpu_start = 0;
        u64 gpu_end = 0;
        VAddr cpu_va = 0;
        PAddr ram_offset = 0;
        u32 pool_id = 0;
        bool cpu_accessible = false;
    };
    void RebuildPoolGpuRangesIfDirty() const;
    mutable std::vector<PoolGpuRange> pool_ranges_;
    mutable bool pool_ranges_dirty_ = true;
    mutable std::array<PoolGpuRange, 8> pool_mru_{};
    mutable u32 pool_mru_count_ = 0;
    mutable u32 pool_mru_next_ = 0;

    std::vector<u32> dirty_pool_ids_;
    std::vector<u32> dirty_tex_ids_;

    struct PendingFence {
        u32 sync_id = 0;
        u64 value = 0;
    };
    struct PendingPresent {
        u32 tex_id = 0;
        i32 crop_x = 0;
        i32 crop_y = 0;
        i32 crop_w = 0;
        i32 crop_h = 0;
        u32 interval = 0;
        u16 flags = 0;
    };
    struct PendingSubmit {
        u32 queue_id = 0;
        std::vector<std::shared_ptr<NvnCommandList>> lists;
        // What was dirty at the time of the submit. Later changes belong to the next one.
        std::vector<u32> dirty_pool_ids;
        std::vector<u32> dirty_tex_ids;
        std::vector<PendingFence> fences;
        std::optional<PendingPresent> present;  // Set for a present, which has no lists
    };
    void ReplaySubmit(const GuestMemCallbacks& mem, PendingSubmit& submit);
    void EndReplay();
    void YieldReplay();
    void SwapDirtyLists(PendingSubmit& submit);
    void SignalFence(const PendingFence& fence);
    void EmitPresentFor(const GuestMemCallbacks& mem, const PendingPresent& present);
    void DestroyTextureWhenIdle(u32 tex_id);
    void DestroyRetiredResources();

    static constexpr size_t kMaxPendingSubmits = 8;
    static constexpr u64 kReadbackSubmitWindow = 120;
    YieldingMutex* replay_lock_ = nullptr;
    PendingSubmit* active_submit_ = nullptr;
    bool replaying_ = false;
    std::deque<PendingSubmit> pending_submits_;
    std::atomic<u32> pending_submit_count_{0};
    std::atomic<u32> queued_presents_{0};
    std::atomic<u32> replayed_presents_{0};
    // Queued submits may still use these.
    std::vector<u32> retired_tex_ids_;
    std::vector<u32> retired_sampler_ids_;
    u64 readback_window_end_ = 0;  // Submits up to this one may copy textures back to the game
    std::unordered_map<u32, std::vector<u32>> textures_by_pool_;

    std::array<i32, 105> device_info_ = kNvnDeviceInfoValues;
    i32 window_origin_mode_ = 0;  // 0 = LowerLeft, 1 = UpperLeft
    i32 depth_mode_ = 0;          // 0 = NearIsMinusW, 1 = NearIsZero
    u64 timestamp_ns_ = 1000000ULL;
    std::unordered_set<u64> unmeasured_reports_;  // Addresses of counters without a result yet
    // Sample counts and target contents the host still has to answer, by sequence number
    std::set<u32> open_reports_;
    u32 report_seq_ = 0;
    u32 awaited_report_seq_ = 0;  // Last one that games may only read once it is answered
    std::unordered_map<u32, u32> sync_reports_;  // Sync id -> last awaited report before it
    struct TargetRead { u32 tex_id; VAddr cpu_va; u32 row_bytes; u32 stride; u32 height; };
    std::unordered_map<u32, TargetRead> target_reads_;  // By sequence number
    std::vector<u32> cpu_read_targets_;  // Drawn to since they were last read back
    std::unordered_map<u64, std::chrono::steady_clock::time_point> sample_answer_times_;  // By report address
    u64 debug_id_counter_ = 1;
    u32 fast_clear_count_ = 0;

    // Index ring for draws whose primitives host APIs lack (quads, triangle fans)
    u32 expanded_index_pool_ = 0;
    u64 expanded_index_size_ = 0;
    u64 expanded_index_cursor_ = 0;

    u32 next_pool_id_ = 1;
    u32 next_tex_id_ = 1;
    u32 next_samp_id_ = 1;
    u32 next_shader_id_ = 1;
    u32 next_desc_pool_id_ = 1;
    u32 next_prog_id_ = 1;
    u32 next_cmdbuf_id_ = 1;
    u32 next_queue_id_ = 1;
    u32 next_window_id_ = 1;
    u32 next_sync_id_ = 1;
    u64 next_cmd_handle_ = 0x10000001ULL;
    VAddr next_virtual_va_ = abi::kHeapSpareBase;

    std::unordered_map<u32, NvnPoolInfo> pools_;
    std::unordered_map<u32, NvnTextureInfo> textures_;
    std::unordered_map<u64, u32> tex_view_aliases_;
    std::unordered_map<u32, u32> tex_gpu_redirects_;
    u64 render_seq_ = 0;
    u64 texture_set_gen_ = 0;
    std::unordered_map<u32, NvnSamplerInfo> samplers_;
    std::unordered_map<u32, NvnDescriptorPool> tex_pools_;
    std::unordered_map<u32, NvnDescriptorPool> samp_pools_;
    std::unordered_map<u32, NvnProgramHost> programs_;
    std::unordered_map<u32, NvnCommandBufferHost> cmd_bufs_;
    std::unordered_map<u64, std::shared_ptr<NvnCommandList>> recorded_lists_;
    std::unordered_map<u32, NvnQueueHost> queues_;
    std::unordered_map<u32, NvnWindowHost> windows_;
    std::deque<PendingGpuReadback> pending_readbacks_;
    std::atomic<u32> pending_readback_count_{0};
    void QueueReadback(const PendingGpuReadback& job);

    // Shader cache: hash -> shader_id, plus stored CompiledWgslShader
    struct VertexShaderSource {
        std::vector<u8> shader_bytes;
        std::vector<u8> cb1_bytes;
    };
    std::unordered_map<ShaderKey, u32, ShaderKeyHash> shader_hash_to_id_;
    ShaderTranslationCache translation_cache_;
    ShaderDump shader_dump_;
    std::unordered_map<u32, CompiledWgslShader> compiled_shaders_;
    std::unordered_map<u32, NvnLargeShader> large_shaders_;
    std::unordered_map<u32, VertexShaderSource> vs_sources_;
    std::unordered_map<u32, u32> vs_neg_y_variants_;
    ResolveNvMapCallback resolve_nvmap_cb_;
};

}  // namespace wasmnx::gpu
