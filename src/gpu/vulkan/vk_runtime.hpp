#pragma once

#include <string_view>
#include <unordered_map>
#include <vector>

#include "common/abi.hpp"
#include "common/gpu_cmd.hpp"
#include "common/types.hpp"
#include "gpu/nvn/gpu_cmd_writer.hpp"
#include "gpu/nvn/nvn_mem.hpp"
#include "gpu/vulkan/spirv_to_wgsl.hpp"

namespace wasmnx::gpu {

namespace vk {
inline constexpr i32 kVkSuccess             = 0;
inline constexpr i32 kVkErrorOutOfHostMem   = -1;
inline constexpr i32 kVkErrorInitFailed     = -3;

inline constexpr u32 kVkShaderStageVertex   = 0x00000001u;
inline constexpr u32 kVkShaderStageFragment = 0x00000010u;
inline constexpr u32 kVkShaderStageCompute  = 0x00000020u;

inline constexpr u32 kVkFormatR8G8B8A8Unorm = 37;
inline constexpr u32 kVkFormatB8G8R8A8Unorm = 44;
inline constexpr u32 kVkFormatD32Sfloat     = 126;
inline constexpr u32 kVkFormatD24UnormS8    = 129;
}  // namespace vk

// Lightweight Vulkan 1.1 + VK_NN_vi_surface + VK_KHR_swapchain interpose runtime
// writing directly into wasmnx::gpu::GpuCmdWriter.
class VulkanRuntime {
public:
    VulkanRuntime();
    explicit VulkanRuntime(GpuCmdWriter& external_writer, u32 resource_id_base = 1);

    GpuCmdWriter& CmdWriter() { return *writer_; }
    const GpuCmdWriter& CmdWriter() const { return *writer_; }
    std::vector<u8> DrainCommands() { return writer_->Drain(); }

    void SetGuestScratchArena(VAddr base_va, size_t size);

    static constexpr VAddr HookIdToGuestPc(u32 hook_id) {
        return abi::kInterposeRegionBase + static_cast<VAddr>(hook_id) * 4ULL;
    }

    static u32 GetHookId(std::string_view name);
    static VAddr GetProcAddress(std::string_view name);

    // AAPCS64 Guest Dispatcher (hook IDs in abi::kHookVulkanBase .. +0xFF)
    bool Dispatch(abi::CpuContext& ctx, const GuestMemCallbacks& mem, u32 hook_id);

    const SpirvCompileResult* GetCompiledShader(u64 shader_module_handle) const;

private:
    struct VkSwapchain {
        u64 handle = 0;
        u32 width = 1280;
        u32 height = 720;
        std::vector<u64> image_handles;
        u32 acquire_cursor = 0;
    };

    struct VkBufferObj {
        u64 handle = 0;
        u32 pool_id = 0;
        u64 size = 0;
        u64 bound_mem = 0;
        u64 mem_offset = 0;
    };

    struct VkImageObj {
        u64 handle = 0;
        u32 tex_id = 0;
        u32 width = 1280;
        u32 height = 720;
        GpuFormat format = GpuFormat::RGBA8Unorm;
    };

    struct VkMemObj {
        u64 handle = 0;
        u64 size = 0;
        VAddr mapped_va = 0;
    };

    struct VkShaderObj {
        u64 handle = 0;
        u32 host_shader_id = 0;
        SpirvCompileResult compiled;
    };

    struct VkPipelineObj {
        u64 handle = 0;
        u32 vs_id = 0;
        u32 fs_id = 0;
        u32 cs_id = 0;
        bool is_compute = false;
    };

    struct VkFramebufferObj {
        u64 handle = 0;
        u32 width = 1280;
        u32 height = 720;
        std::vector<u32> color_tex_ids;
        u32 depth_tex_id = 0;
    };

    struct VkRecordedOp {
        enum class Kind : u8 {
            BeginRenderPass,
            EndRenderPass,
            BindPipeline,
            SetViewport,
            SetScissor,
            BindVertexBuffer,
            BindIndexBuffer,
            Draw,
            DrawIndexed,
            Dispatch,
            CopyBuffer,
        } kind = Kind::EndRenderPass;
        u32 u0 = 0, u1 = 0, u2 = 0, u3 = 0;
        u64 a0 = 0, a1 = 0, a2 = 0;
        f32 f0 = 0.0f, f1 = 0.0f, f2 = 0.0f, f3 = 0.0f, f4 = 0.0f, f5 = 1.0f;
        bool has_clear = false;
    };

    struct VkCmdBufferObj {
        u64 handle = 0;
        bool recording = false;
        std::vector<VkRecordedOp> ops;
    };

    void ReplayCommandBuffer(const VkCmdBufferObj& cb);

    GpuCmdWriter owned_writer_;
    GpuCmdWriter* writer_ = nullptr;

    VAddr scratch_base_ = 0;
    size_t scratch_size_ = 0;
    size_t scratch_cursor_ = 0;

    u32 next_pool_id_ = 1;
    u32 next_tex_id_ = 1;
    u32 next_samp_id_ = 1;
    u32 next_shader_id_ = 1;
    u64 next_handle_ = 0x10000ULL;

    std::unordered_map<u64, VkSwapchain> swapchains_;
    std::unordered_map<u64, VkBufferObj> buffers_;
    std::unordered_map<u64, VkImageObj> images_;
    std::unordered_map<u64, u32> image_view_to_tex_;
    std::unordered_map<u64, VkMemObj> memories_;
    std::unordered_map<u64, VkShaderObj> shaders_;
    std::unordered_map<u64, VkPipelineObj> pipelines_;
    std::unordered_map<u64, VkFramebufferObj> framebuffers_;
    std::unordered_map<u64, VkCmdBufferObj> cmd_buffers_;
    std::unordered_map<u64, u32> samplers_;
};

}  // namespace wasmnx::gpu
