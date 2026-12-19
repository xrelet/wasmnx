#include "gpu/vulkan/vk_runtime.hpp"

#include <algorithm>
#include <cstring>

#include "interpose/interpose_registry.hpp"

namespace wasmnx::gpu {

namespace {

GpuFormat VkFormatToGpu(u32 vk_fmt) {
    switch (vk_fmt) {
        case vk::kVkFormatB8G8R8A8Unorm: return GpuFormat::BGRA8Unorm;
        case vk::kVkFormatD32Sfloat:     return GpuFormat::D32Float;
        case vk::kVkFormatD24UnormS8:    return GpuFormat::D24UnormS8Uint;
        case vk::kVkFormatR8G8B8A8Unorm:
        default:                         return GpuFormat::RGBA8Unorm;
    }
}

bool IsDepthFormat(GpuFormat fmt) {
    return fmt == GpuFormat::D16Unorm || fmt == GpuFormat::D24UnormS8Uint ||
           fmt == GpuFormat::D32Float || fmt == GpuFormat::D32FloatS8Uint;
}

}  // namespace

VulkanRuntime::VulkanRuntime() : writer_(&owned_writer_) {}

VulkanRuntime::VulkanRuntime(GpuCmdWriter& external_writer, u32 resource_id_base)
    : writer_(&external_writer),
      next_pool_id_(resource_id_base),
      next_tex_id_(resource_id_base),
      next_samp_id_(resource_id_base),
      next_shader_id_(resource_id_base) {}

void VulkanRuntime::SetGuestScratchArena(VAddr base_va, size_t size) {
    scratch_base_ = base_va;
    scratch_size_ = size;
    scratch_cursor_ = 0;
}

u32 VulkanRuntime::GetHookId(std::string_view name) {
    if (auto id = interpose::FindVulkanHookId(name)) return *id;
    return 0;
}

VAddr VulkanRuntime::GetProcAddress(std::string_view name) {
    const u32 hook_id = GetHookId(name);
    return hook_id != 0 ? HookIdToGuestPc(hook_id) : 0;
}

const SpirvCompileResult* VulkanRuntime::GetCompiledShader(u64 shader_module_handle) const {
    auto it = shaders_.find(shader_module_handle);
    return it != shaders_.end() ? &it->second.compiled : nullptr;
}

void VulkanRuntime::ReplayCommandBuffer(const VkCmdBufferObj& cb) {
    u32 active_cs = 0;
    for (const auto& op : cb.ops) {
        switch (op.kind) {
            case VkRecordedOp::Kind::BeginRenderPass: {
                GpuCmdSetRenderTargets rt{};
                if (auto fit = framebuffers_.find(op.a0); fit != framebuffers_.end()) {
                    const auto& fb = fit->second;
                    rt.color_count = static_cast<u32>(std::min<size_t>(fb.color_tex_ids.size(), 8));
                    for (u32 i = 0; i < rt.color_count; ++i) rt.color_tex_ids[i] = fb.color_tex_ids[i];
                    rt.depth_tex_id = fb.depth_tex_id;
                    rt.width = fb.width;
                    rt.height = fb.height;
                } else {
                    rt.width = op.u2 > 0 ? op.u2 : 1280u;
                    rt.height = op.u3 > 0 ? op.u3 : 720u;
                }
                writer_->EmitSetRenderTargets(rt);
                if (op.has_clear) {
                    writer_->EmitClearColor(0, op.f0, op.f1, op.f2, op.f3);
                }
                break;
            }
            case VkRecordedOp::Kind::EndRenderPass:
                break;
            case VkRecordedOp::Kind::BindPipeline:
                if (auto pit = pipelines_.find(op.a0); pit != pipelines_.end()) {
                    if (pit->second.is_compute) {
                        active_cs = pit->second.cs_id;
                    } else {
                        GpuCmdSetPipelineState ps{};
                        ps.vs_id = pit->second.vs_id;
                        ps.fs_id = pit->second.fs_id;
                        ps.topology = static_cast<u32>(GpuTopology::TriangleList);
                        ps.depth_write = 1;
                        ps.depth_func = 1;
                        ps.blend_src_rgb = 1;
                        ps.blend_src_a = 1;
                        ps.color_write_mask = 0xFu;
                        writer_->EmitSetPipelineState(ps);
                    }
                }
                break;
            case VkRecordedOp::Kind::SetViewport:
                writer_->EmitSetViewport(op.f0, op.f1, op.f2, op.f3, op.f4, op.f5);
                break;
            case VkRecordedOp::Kind::SetScissor:
                writer_->EmitSetScissor(static_cast<i32>(op.u0), static_cast<i32>(op.u1),
                                        static_cast<i32>(op.u2), static_cast<i32>(op.u3));
                break;
            case VkRecordedOp::Kind::BindVertexBuffer:
                if (auto bit = buffers_.find(op.a0); bit != buffers_.end()) {
                    writer_->EmitBindBuffer(GpuCmdOp::BindVertexBuffer, 0, op.u0,
                                            bit->second.pool_id, op.a1, bit->second.size);
                }
                break;
            case VkRecordedOp::Kind::BindIndexBuffer:
                if (auto bit = buffers_.find(op.a0); bit != buffers_.end()) {
                    writer_->EmitBindBuffer(GpuCmdOp::BindIndexBuffer, 0, 0,
                                            bit->second.pool_id, op.a1, bit->second.size, op.u0);
                }
                break;
            case VkRecordedOp::Kind::Draw:
                writer_->EmitDrawArrays(GpuTopology::TriangleList, op.u2, op.u0, op.u3, std::max(1u, op.u1));
                break;
            case VkRecordedOp::Kind::DrawIndexed:
                writer_->EmitDrawElements(GpuTopology::TriangleList, 1u, op.u0, 0,
                                          op.u2, op.u3, std::max(1u, op.u1));
                break;
            case VkRecordedOp::Kind::Dispatch:
                writer_->EmitDispatchCompute(active_cs, op.u0, op.u1, op.u2);
                break;
            case VkRecordedOp::Kind::CopyBuffer:
                if (auto sit = buffers_.find(op.a0); sit != buffers_.end()) {
                    if (auto dit = buffers_.find(op.a1); dit != buffers_.end()) {
                        writer_->EmitCopyBufferToBuffer(sit->second.pool_id, 0, dit->second.pool_id, 0, op.a2);
                    }
                }
                break;
        }
    }
}

bool VulkanRuntime::Dispatch(abi::CpuContext& ctx, const GuestMemCallbacks& mem, u32 hook_id) {
    const std::string_view name = interpose::GetVulkanSymbolName(hook_id);
    if (name.empty()) return false;

    auto ret_ok = [&]() { ctx.x[0] = static_cast<u64>(static_cast<u32>(vk::kVkSuccess)); };

    // Proc address resolution
    if (name == "vkGetInstanceProcAddr" || name == "vkGetDeviceProcAddr") {
        ctx.x[0] = GetProcAddress(mem.ReadCString(ctx.x[1], 256));
        return true;
    }

    // Instance / PhysicalDevice / Device / Queue
    if (name == "vkCreateInstance") {
        if (ctx.x[2] != 0) mem.Write<u64>(ctx.x[2], next_handle_++);
        ret_ok(); return true;
    }
    if (name == "vkEnumeratePhysicalDevices") {
        if (ctx.x[2] == 0) {
            if (ctx.x[1] != 0) mem.Write<u32>(ctx.x[1], 1u);
        } else if (ctx.x[1] != 0 && mem.Read<u32>(ctx.x[1]) >= 1u) {
            mem.Write<u32>(ctx.x[1], 1u);
            mem.Write<u64>(ctx.x[2], 0x1001ULL);
        }
        ret_ok(); return true;
    }
    if (name == "vkGetPhysicalDeviceProperties") {
        if (ctx.x[1] != 0) {
            mem.WriteZeroes(ctx.x[1], 256);
            mem.Write<u32>(ctx.x[1] + 0, (1u << 22) | (1u << 12));  // Vulkan 1.1.0
            mem.Write<u32>(ctx.x[1] + 4, 1u);
            mem.Write<u32>(ctx.x[1] + 8, 0x10DEu);
            mem.Write<u32>(ctx.x[1] + 16, 1u);  // INTEGRATED_GPU
            const char dev_name[] = "WasmNX WebGPU Vulkan 1.1";
            mem.WriteBytes(ctx.x[1] + 20, dev_name, sizeof(dev_name));
        }
        return true;
    }
    if (name == "vkGetPhysicalDeviceFeatures") {
        if (ctx.x[1] != 0) mem.WriteZeroes(ctx.x[1], 220);
        return true;
    }
    if (name == "vkGetPhysicalDeviceMemoryProperties") {
        if (ctx.x[1] != 0) {
            mem.WriteZeroes(ctx.x[1], 520);
            mem.Write<u32>(ctx.x[1] + 0, 1u);     // memoryTypeCount = 1
            mem.Write<u32>(ctx.x[1] + 4, 0x07u);  // DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT
            mem.Write<u32>(ctx.x[1] + 8, 0u);     // heapIndex = 0
            mem.Write<u32>(ctx.x[1] + 260, 1u);   // memoryHeapCount = 1
            mem.Write<u64>(ctx.x[1] + 264, 1024ULL * 1024ULL * 1024ULL);
            mem.Write<u32>(ctx.x[1] + 272, 1u);   // DEVICE_LOCAL
        }
        return true;
    }
    if (name == "vkGetPhysicalDeviceQueueFamilyProperties") {
        if (ctx.x[2] == 0) {
            if (ctx.x[1] != 0) mem.Write<u32>(ctx.x[1], 1u);
        } else if (ctx.x[1] != 0 && mem.Read<u32>(ctx.x[1]) >= 1u) {
            mem.Write<u32>(ctx.x[1], 1u);
            mem.Write<u32>(ctx.x[2] + 0, 0x07u);  // GRAPHICS | COMPUTE | TRANSFER
            mem.Write<u32>(ctx.x[2] + 4, 1u);     // queueCount
            mem.Write<u32>(ctx.x[2] + 8, 64u);
            mem.Write<u32>(ctx.x[2] + 12, 1u);
            mem.Write<u32>(ctx.x[2] + 16, 1u);
            mem.Write<u32>(ctx.x[2] + 20, 1u);
        }
        return true;
    }
    if (name == "vkEnumerateInstanceExtensionProperties" || name == "vkEnumerateDeviceExtensionProperties") {
        if (ctx.x[1] != 0 && ctx.x[2] == 0) mem.Write<u32>(ctx.x[1], 0u);
        ret_ok(); return true;
    }
    if (name == "vkCreateDevice") {
        if (ctx.x[3] != 0) mem.Write<u64>(ctx.x[3], next_handle_++);
        ret_ok(); return true;
    }
    if (name == "vkGetDeviceQueue") {
        if (ctx.x[3] != 0) mem.Write<u64>(ctx.x[3], 0x2001ULL);
        return true;
    }

    // WSI: VK_NN_vi_surface + VK_KHR_surface + VK_KHR_swapchain
    if (name == "vkCreateViSurfaceNN") {
        if (ctx.x[3] != 0) mem.Write<u64>(ctx.x[3], next_handle_++);
        ret_ok(); return true;
    }
    if (name == "vkGetPhysicalDeviceSurfaceSupportKHR") {
        if (ctx.x[3] != 0) mem.Write<u32>(ctx.x[3], 1u);
        ret_ok(); return true;
    }
    if (name == "vkGetPhysicalDeviceSurfaceCapabilitiesKHR") {
        if (ctx.x[2] != 0) {
            mem.WriteZeroes(ctx.x[2], 52);
            mem.Write<u32>(ctx.x[2] + 0, 2u);     // minImageCount
            mem.Write<u32>(ctx.x[2] + 4, 4u);     // maxImageCount
            mem.Write<u32>(ctx.x[2] + 8, 1280u);  // currentExtent.w
            mem.Write<u32>(ctx.x[2] + 12, 720u);  // currentExtent.h
            mem.Write<u32>(ctx.x[2] + 16, 1u);
            mem.Write<u32>(ctx.x[2] + 20, 1u);
            mem.Write<u32>(ctx.x[2] + 24, 4096u);
            mem.Write<u32>(ctx.x[2] + 28, 4096u);
            mem.Write<u32>(ctx.x[2] + 32, 1u);    // maxImageArrayLayers
            mem.Write<u32>(ctx.x[2] + 36, 1u);    // IDENTITY
            mem.Write<u32>(ctx.x[2] + 40, 1u);
            mem.Write<u32>(ctx.x[2] + 44, 1u);
            mem.Write<u32>(ctx.x[2] + 48, 0x1Fu);
        }
        ret_ok(); return true;
    }
    if (name == "vkGetPhysicalDeviceSurfaceFormatsKHR") {
        if (ctx.x[3] == 0) {
            if (ctx.x[2] != 0) mem.Write<u32>(ctx.x[2], 1u);
        } else if (ctx.x[2] != 0 && mem.Read<u32>(ctx.x[2]) >= 1u) {
            mem.Write<u32>(ctx.x[2], 1u);
            mem.Write<u32>(ctx.x[3] + 0, vk::kVkFormatR8G8B8A8Unorm);
            mem.Write<u32>(ctx.x[3] + 4, 0u);
        }
        ret_ok(); return true;
    }
    if (name == "vkGetPhysicalDeviceSurfacePresentModesKHR") {
        if (ctx.x[3] == 0) {
            if (ctx.x[2] != 0) mem.Write<u32>(ctx.x[2], 1u);
        } else if (ctx.x[2] != 0 && mem.Read<u32>(ctx.x[2]) >= 1u) {
            mem.Write<u32>(ctx.x[2], 1u);
            mem.Write<u32>(ctx.x[3], 2u);  // FIFO
        }
        ret_ok(); return true;
    }
    if (name == "vkCreateSwapchainKHR") {
        VAddr ci = ctx.x[1];
        u32 img_count = 2;
        u32 fmt = vk::kVkFormatR8G8B8A8Unorm;
        u32 w = 1280, h = 720;
        if (ci != 0) {
            u32 mc = mem.Read<u32>(ci + 32);
            if (mc >= 1 && mc <= 8) img_count = mc;
            u32 f = mem.Read<u32>(ci + 36);
            if (f != 0) fmt = f;
            u32 ew = mem.Read<u32>(ci + 44);
            u32 eh = mem.Read<u32>(ci + 48);
            if (ew > 0 && eh > 0) { w = ew; h = eh; }
        }
        VkSwapchain sc;
        sc.handle = next_handle_++;
        sc.width = w;
        sc.height = h;
        for (u32 i = 0; i < img_count; ++i) {
            VkImageObj img;
            img.handle = next_handle_++;
            img.tex_id = next_tex_id_++;
            img.width = w;
            img.height = h;
            img.format = VkFormatToGpu(fmt);
            GpuCmdCreateTexture pkt{};
            pkt.tex_id = img.tex_id;
            pkt.width = w;
            pkt.height = h;
            pkt.depth = 1;
            pkt.levels = 1;
            pkt.layers = 1;
            pkt.format = static_cast<u32>(img.format);
            pkt.target = 1;
            writer_->EmitCreateTexture(pkt);
            images_[img.handle] = img;
            sc.image_handles.push_back(img.handle);
        }
        swapchains_[sc.handle] = sc;
        if (ctx.x[3] != 0) mem.Write<u64>(ctx.x[3], sc.handle);
        ret_ok(); return true;
    }
    if (name == "vkGetSwapchainImagesKHR") {
        auto it = swapchains_.find(ctx.x[1]);
        if (it != swapchains_.end() && ctx.x[2] != 0) {
            const u32 total = static_cast<u32>(it->second.image_handles.size());
            if (ctx.x[3] == 0) {
                mem.Write<u32>(ctx.x[2], total);
            } else {
                const u32 cap = std::min(total, mem.Read<u32>(ctx.x[2]));
                mem.Write<u32>(ctx.x[2], cap);
                for (u32 i = 0; i < cap; ++i) {
                    mem.Write<u64>(ctx.x[3] + static_cast<u64>(i) * 8ULL, it->second.image_handles[i]);
                }
            }
        }
        ret_ok(); return true;
    }
    if (name == "vkAcquireNextImageKHR") {
        auto it = swapchains_.find(ctx.x[1]);
        u32 idx = 0;
        if (it != swapchains_.end() && !it->second.image_handles.empty()) {
            idx = it->second.acquire_cursor % static_cast<u32>(it->second.image_handles.size());
            it->second.acquire_cursor++;
        }
        if (ctx.x[5] != 0) mem.Write<u32>(ctx.x[5], idx);
        ret_ok(); return true;
    }
    if (name == "vkQueuePresentKHR") {
        VAddr pi = ctx.x[1];
        if (pi != 0) {
            u32 count = mem.Read<u32>(pi + 32);
            VAddr scs = mem.Read<u64>(pi + 40);
            VAddr idxs = mem.Read<u64>(pi + 48);
            for (u32 i = 0; i < count; ++i) {
                u64 sc_h = mem.Read<u64>(scs + static_cast<u64>(i) * 8ULL);
                u32 img_idx = mem.Read<u32>(idxs + static_cast<u64>(i) * 4ULL);
                if (auto sit = swapchains_.find(sc_h); sit != swapchains_.end()) {
                    if (img_idx < sit->second.image_handles.size()) {
                        u64 img_h = sit->second.image_handles[img_idx];
                        if (auto iit = images_.find(img_h); iit != images_.end()) {
                            writer_->EmitPresent(iit->second.tex_id, 0, 0,
                                                 static_cast<i32>(iit->second.width),
                                                 static_cast<i32>(iit->second.height), 1);
                        }
                    }
                }
            }
        }
        ret_ok(); return true;
    }

    // Memory / Buffer / Image / View / Sampler
    if (name == "vkAllocateMemory") {
        VkMemObj m;
        m.handle = next_handle_++;
        m.size = ctx.x[1] != 0 ? mem.Read<u64>(ctx.x[1] + 16) : 4096ULL;
        memories_[m.handle] = m;
        if (ctx.x[3] != 0) mem.Write<u64>(ctx.x[3], m.handle);
        ret_ok(); return true;
    }
    if (name == "vkMapMemory") {
        auto it = memories_.find(ctx.x[1]);
        VAddr va = 0;
        if (it != memories_.end() && scratch_base_ != 0 && it->second.size <= scratch_size_) {
            size_t cur = (scratch_cursor_ + 15u) & ~15u;
            if (cur + it->second.size > scratch_size_) cur = 0;
            va = scratch_base_ + cur;
            scratch_cursor_ = cur + static_cast<size_t>(it->second.size);
            it->second.mapped_va = va;
        }
        if (ctx.x[5] != 0) mem.Write<u64>(ctx.x[5], va);
        ret_ok(); return true;
    }
    if (name == "vkCreateBuffer") {
        VkBufferObj b;
        b.handle = next_handle_++;
        b.pool_id = next_pool_id_++;
        b.size = ctx.x[1] != 0 ? std::max<u64>(256ULL, mem.Read<u64>(ctx.x[1] + 24)) : 256ULL;
        writer_->EmitCreateBufferPool(b.pool_id, 0, 0, b.size);
        buffers_[b.handle] = b;
        if (ctx.x[3] != 0) mem.Write<u64>(ctx.x[3], b.handle);
        ret_ok(); return true;
    }
    if (name == "vkGetBufferMemoryRequirements") {
        u64 sz = 256;
        if (auto it = buffers_.find(ctx.x[1]); it != buffers_.end()) sz = it->second.size;
        if (ctx.x[2] != 0) {
            mem.Write<u64>(ctx.x[2] + 0, sz);
            mem.Write<u64>(ctx.x[2] + 8, 256ULL);
            mem.Write<u32>(ctx.x[2] + 16, 1u);
        }
        return true;
    }
    if (name == "vkBindBufferMemory") {
        if (auto it = buffers_.find(ctx.x[1]); it != buffers_.end()) {
            it->second.bound_mem = ctx.x[2];
            it->second.mem_offset = ctx.x[3];
        }
        ret_ok(); return true;
    }
    if (name == "vkCreateImage") {
        VkImageObj img;
        img.handle = next_handle_++;
        img.tex_id = next_tex_id_++;
        if (ctx.x[1] != 0) {
            img.format = VkFormatToGpu(mem.Read<u32>(ctx.x[1] + 24));
            img.width = std::max(1u, mem.Read<u32>(ctx.x[1] + 28));
            img.height = std::max(1u, mem.Read<u32>(ctx.x[1] + 32));
        }
        GpuCmdCreateTexture pkt{};
        pkt.tex_id = img.tex_id;
        pkt.width = img.width;
        pkt.height = img.height;
        pkt.depth = 1;
        pkt.levels = 1;
        pkt.layers = 1;
        pkt.format = static_cast<u32>(img.format);
        pkt.target = 1;
        writer_->EmitCreateTexture(pkt);
        images_[img.handle] = img;
        if (ctx.x[3] != 0) mem.Write<u64>(ctx.x[3], img.handle);
        ret_ok(); return true;
    }
    if (name == "vkGetImageMemoryRequirements") {
        if (ctx.x[2] != 0) {
            mem.Write<u64>(ctx.x[2] + 0, 65536ULL);
            mem.Write<u64>(ctx.x[2] + 8, 4096ULL);
            mem.Write<u32>(ctx.x[2] + 16, 1u);
        }
        return true;
    }
    if (name == "vkCreateImageView") {
        u64 h = next_handle_++;
        if (ctx.x[1] != 0) {
            u64 img_h = mem.Read<u64>(ctx.x[1] + 24);
            if (auto it = images_.find(img_h); it != images_.end()) {
                image_view_to_tex_[h] = it->second.tex_id;
            }
        }
        if (ctx.x[3] != 0) mem.Write<u64>(ctx.x[3], h);
        ret_ok(); return true;
    }
    if (name == "vkCreateSampler") {
        u64 h = next_handle_++;
        u32 sid = next_samp_id_++;
        GpuCmdCreateSampler pkt{};
        pkt.sampler_id = sid;
        pkt.min_filter = 1;
        pkt.mag_filter = 1;
        pkt.lod_max = 1000.0f;
        pkt.max_aniso = 1.0f;
        writer_->EmitCreateSampler(pkt);
        samplers_[h] = sid;
        if (ctx.x[3] != 0) mem.Write<u64>(ctx.x[3], h);
        ret_ok(); return true;
    }

    // Shaders, RenderPasses, Framebuffers, Pipelines
    if (name == "vkCreateShaderModule") {
        VkShaderObj sh;
        sh.handle = next_handle_++;
        sh.host_shader_id = next_shader_id_++;
        if (ctx.x[1] != 0) {
            u64 code_size = mem.Read<u64>(ctx.x[1] + 24);
            VAddr code_va = mem.Read<u64>(ctx.x[1] + 32);
            if (code_size >= 20 && code_va != 0 && (code_size % 4) == 0) {
                std::vector<u8> bytes(static_cast<size_t>(code_size));
                mem.ReadBytes(code_va, bytes.data(), bytes.size());
                sh.compiled = CompileSpirvToWgsl(bytes);
                if (sh.compiled.success) {
                    writer_->EmitCreateShaderModule(sh.host_shader_id,
                                                    static_cast<u32>(sh.compiled.stage),
                                                    sh.compiled.wgsl);
                }
            }
        }
        shaders_[sh.handle] = std::move(sh);
        if (ctx.x[3] != 0) mem.Write<u64>(ctx.x[3], sh.handle);
        ret_ok(); return true;
    }
    if (name == "vkCreateFramebuffer") {
        VkFramebufferObj fb;
        fb.handle = next_handle_++;
        if (ctx.x[1] != 0) {
            u32 cnt = mem.Read<u32>(ctx.x[1] + 32);
            VAddr atts = mem.Read<u64>(ctx.x[1] + 40);
            fb.width = std::max(1u, mem.Read<u32>(ctx.x[1] + 48));
            fb.height = std::max(1u, mem.Read<u32>(ctx.x[1] + 52));
            for (u32 i = 0; i < cnt && i < 8 && atts != 0; ++i) {
                u64 iv = mem.Read<u64>(atts + static_cast<u64>(i) * 8ULL);
                if (auto it = image_view_to_tex_.find(iv); it != image_view_to_tex_.end()) {
                    bool is_depth = false;
                    for (const auto& [_, im] : images_) {
                        if (im.tex_id == it->second && IsDepthFormat(im.format)) is_depth = true;
                    }
                    if (is_depth) fb.depth_tex_id = it->second;
                    else fb.color_tex_ids.push_back(it->second);
                }
            }
        }
        framebuffers_[fb.handle] = fb;
        if (ctx.x[3] != 0) mem.Write<u64>(ctx.x[3], fb.handle);
        ret_ok(); return true;
    }
    if (name == "vkCreateGraphicsPipelines") {
        u32 count = static_cast<u32>(ctx.x[2]);
        VAddr infos = ctx.x[3];
        VAddr out_pipes = ctx.x[5];
        for (u32 i = 0; i < count; ++i) {
            VkPipelineObj p;
            p.handle = next_handle_++;
            if (infos != 0) {
                VAddr ci = infos + static_cast<u64>(i) * 144ULL;
                u32 stage_cnt = mem.Read<u32>(ci + 20);
                VAddr stages = mem.Read<u64>(ci + 24);
                for (u32 s = 0; s < stage_cnt && stages != 0; ++s) {
                    VAddr st = stages + static_cast<u64>(s) * 48ULL;
                    u32 stage_bits = mem.Read<u32>(st + 20);
                    u64 mod_h = mem.Read<u64>(st + 24);
                    if (auto sit = shaders_.find(mod_h); sit != shaders_.end()) {
                        if ((stage_bits & vk::kVkShaderStageVertex) != 0) p.vs_id = sit->second.host_shader_id;
                        if ((stage_bits & vk::kVkShaderStageFragment) != 0) p.fs_id = sit->second.host_shader_id;
                    }
                }
            }
            pipelines_[p.handle] = p;
            if (out_pipes != 0) mem.Write<u64>(out_pipes + static_cast<u64>(i) * 8ULL, p.handle);
        }
        ret_ok(); return true;
    }
    if (name == "vkCreateComputePipelines") {
        u32 count = static_cast<u32>(ctx.x[2]);
        VAddr out_pipes = ctx.x[5];
        for (u32 i = 0; i < count; ++i) {
            VkPipelineObj p;
            p.handle = next_handle_++;
            p.is_compute = true;
            pipelines_[p.handle] = p;
            if (out_pipes != 0) mem.Write<u64>(out_pipes + static_cast<u64>(i) * 8ULL, p.handle);
        }
        ret_ok(); return true;
    }
    if (name == "vkCreateRenderPass" || name == "vkCreatePipelineLayout" ||
        name == "vkCreateDescriptorSetLayout" || name == "vkCreateDescriptorPool" ||
        name == "vkCreateFence" || name == "vkCreateSemaphore" || name == "vkCreateCommandPool") {
        if (ctx.x[3] != 0) mem.Write<u64>(ctx.x[3], next_handle_++);
        ret_ok(); return true;
    }
    if (name == "vkAllocateDescriptorSets") {
        if (ctx.x[1] != 0 && ctx.x[2] != 0) {
            u32 cnt = mem.Read<u32>(ctx.x[1] + 24);
            for (u32 i = 0; i < cnt; ++i) mem.Write<u64>(ctx.x[2] + static_cast<u64>(i) * 8ULL, next_handle_++);
        }
        ret_ok(); return true;
    }

    // Command Buffers & Submission
    if (name == "vkAllocateCommandBuffers") {
        if (ctx.x[1] != 0 && ctx.x[2] != 0) {
            u32 cnt = mem.Read<u32>(ctx.x[1] + 28);
            for (u32 i = 0; i < cnt; ++i) {
                VkCmdBufferObj cb;
                cb.handle = next_handle_++;
                cmd_buffers_[cb.handle] = cb;
                mem.Write<u64>(ctx.x[2] + static_cast<u64>(i) * 8ULL, cb.handle);
            }
        }
        ret_ok(); return true;
    }
    if (name == "vkBeginCommandBuffer") {
        auto& cb = cmd_buffers_[ctx.x[0]];
        cb.handle = ctx.x[0];
        cb.recording = true;
        cb.ops.clear();
        ret_ok(); return true;
    }
    if (name == "vkEndCommandBuffer") {
        if (auto it = cmd_buffers_.find(ctx.x[0]); it != cmd_buffers_.end()) it->second.recording = false;
        ret_ok(); return true;
    }
    if (name == "vkResetCommandBuffer") {
        if (auto it = cmd_buffers_.find(ctx.x[0]); it != cmd_buffers_.end()) it->second.ops.clear();
        ret_ok(); return true;
    }
    if (name == "vkCmdBeginRenderPass") {
        if (auto it = cmd_buffers_.find(ctx.x[0]); it != cmd_buffers_.end() && ctx.x[1] != 0) {
            VkRecordedOp op;
            op.kind = VkRecordedOp::Kind::BeginRenderPass;
            op.a0 = mem.Read<u64>(ctx.x[1] + 24);  // framebuffer
            op.u2 = mem.Read<u32>(ctx.x[1] + 40);  // renderArea.extent.w
            op.u3 = mem.Read<u32>(ctx.x[1] + 44);  // renderArea.extent.h
            u32 clr_cnt = mem.Read<u32>(ctx.x[1] + 48);
            VAddr clrs = mem.Read<u64>(ctx.x[1] + 56);
            if (clr_cnt > 0 && clrs != 0) {
                op.has_clear = true;
                op.f0 = mem.Read<f32>(clrs + 0);
                op.f1 = mem.Read<f32>(clrs + 4);
                op.f2 = mem.Read<f32>(clrs + 8);
                op.f3 = mem.Read<f32>(clrs + 12);
            }
            it->second.ops.push_back(op);
        }
        return true;
    }
    if (name == "vkCmdEndRenderPass") {
        if (auto it = cmd_buffers_.find(ctx.x[0]); it != cmd_buffers_.end()) {
            it->second.ops.push_back(VkRecordedOp{VkRecordedOp::Kind::EndRenderPass});
        }
        return true;
    }
    if (name == "vkCmdBindPipeline") {
        if (auto it = cmd_buffers_.find(ctx.x[0]); it != cmd_buffers_.end()) {
            VkRecordedOp op;
            op.kind = VkRecordedOp::Kind::BindPipeline;
            op.a0 = ctx.x[2];
            it->second.ops.push_back(op);
        }
        return true;
    }
    if (name == "vkCmdSetViewport") {
        if (auto it = cmd_buffers_.find(ctx.x[0]); it != cmd_buffers_.end() && ctx.x[3] != 0) {
            VkRecordedOp op;
            op.kind = VkRecordedOp::Kind::SetViewport;
            op.f0 = mem.Read<f32>(ctx.x[3] + 0);
            op.f1 = mem.Read<f32>(ctx.x[3] + 4);
            op.f2 = mem.Read<f32>(ctx.x[3] + 8);
            op.f3 = mem.Read<f32>(ctx.x[3] + 12);
            op.f4 = mem.Read<f32>(ctx.x[3] + 16);
            op.f5 = mem.Read<f32>(ctx.x[3] + 20);
            it->second.ops.push_back(op);
        }
        return true;
    }
    if (name == "vkCmdSetScissor") {
        if (auto it = cmd_buffers_.find(ctx.x[0]); it != cmd_buffers_.end() && ctx.x[3] != 0) {
            VkRecordedOp op;
            op.kind = VkRecordedOp::Kind::SetScissor;
            op.u0 = mem.Read<u32>(ctx.x[3] + 0);
            op.u1 = mem.Read<u32>(ctx.x[3] + 4);
            op.u2 = mem.Read<u32>(ctx.x[3] + 8);
            op.u3 = mem.Read<u32>(ctx.x[3] + 12);
            it->second.ops.push_back(op);
        }
        return true;
    }
    if (name == "vkCmdBindVertexBuffers") {
        if (auto it = cmd_buffers_.find(ctx.x[0]); it != cmd_buffers_.end() && ctx.x[3] != 0) {
            u32 first = static_cast<u32>(ctx.x[1]);
            u32 cnt = static_cast<u32>(ctx.x[2]);
            for (u32 i = 0; i < cnt; ++i) {
                VkRecordedOp op;
                op.kind = VkRecordedOp::Kind::BindVertexBuffer;
                op.u0 = first + i;
                op.a0 = mem.Read<u64>(ctx.x[3] + static_cast<u64>(i) * 8ULL);
                op.a1 = ctx.x[4] != 0 ? mem.Read<u64>(ctx.x[4] + static_cast<u64>(i) * 8ULL) : 0ULL;
                it->second.ops.push_back(op);
            }
        }
        return true;
    }
    if (name == "vkCmdBindIndexBuffer") {
        if (auto it = cmd_buffers_.find(ctx.x[0]); it != cmd_buffers_.end()) {
            VkRecordedOp op;
            op.kind = VkRecordedOp::Kind::BindIndexBuffer;
            op.a0 = ctx.x[1];
            op.a1 = ctx.x[2];
            op.u0 = (ctx.x[3] == 1) ? 2u : 1u;  // VK_INDEX_TYPE_UINT32=1 -> GpuIndexType::Uint32=2
            it->second.ops.push_back(op);
        }
        return true;
    }
    if (name == "vkCmdDraw") {
        if (auto it = cmd_buffers_.find(ctx.x[0]); it != cmd_buffers_.end()) {
            VkRecordedOp op;
            op.kind = VkRecordedOp::Kind::Draw;
            op.u0 = static_cast<u32>(ctx.x[1]);
            op.u1 = static_cast<u32>(ctx.x[2]);
            op.u2 = static_cast<u32>(ctx.x[3]);
            op.u3 = static_cast<u32>(ctx.x[4]);
            it->second.ops.push_back(op);
        }
        return true;
    }
    if (name == "vkCmdDrawIndexed") {
        if (auto it = cmd_buffers_.find(ctx.x[0]); it != cmd_buffers_.end()) {
            VkRecordedOp op;
            op.kind = VkRecordedOp::Kind::DrawIndexed;
            op.u0 = static_cast<u32>(ctx.x[1]);
            op.u1 = static_cast<u32>(ctx.x[2]);
            op.u2 = static_cast<u32>(ctx.x[4]);
            op.u3 = static_cast<u32>(ctx.x[5]);
            it->second.ops.push_back(op);
        }
        return true;
    }
    if (name == "vkCmdDispatch") {
        if (auto it = cmd_buffers_.find(ctx.x[0]); it != cmd_buffers_.end()) {
            VkRecordedOp op;
            op.kind = VkRecordedOp::Kind::Dispatch;
            op.u0 = static_cast<u32>(ctx.x[1]);
            op.u1 = static_cast<u32>(ctx.x[2]);
            op.u2 = static_cast<u32>(ctx.x[3]);
            it->second.ops.push_back(op);
        }
        return true;
    }
    if (name == "vkQueueSubmit") {
        u32 submit_cnt = static_cast<u32>(ctx.x[1]);
        VAddr submits = ctx.x[2];
        for (u32 i = 0; i < submit_cnt && submits != 0; ++i) {
            VAddr si = submits + static_cast<u64>(i) * 72ULL;
            u32 cb_cnt = mem.Read<u32>(si + 40);
            VAddr cbs = mem.Read<u64>(si + 48);
            for (u32 c = 0; c < cb_cnt && cbs != 0; ++c) {
                u64 cb_h = mem.Read<u64>(cbs + static_cast<u64>(c) * 8ULL);
                if (auto it = cmd_buffers_.find(cb_h); it != cmd_buffers_.end()) {
                    ReplayCommandBuffer(it->second);
                }
            }
        }
        ret_ok(); return true;
    }

    // Safe VK_SUCCESS / no-op for destroy, wait, sync, barrier, descriptor updates
    ret_ok();
    return true;
}

}  // namespace wasmnx::gpu
