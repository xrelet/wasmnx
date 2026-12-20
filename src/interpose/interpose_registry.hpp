#pragma once

#include <array>
#include <cstddef>
#include <optional>
#include <span>
#include <string_view>
#include <vector>

#include "common/abi.hpp"
#include "common/types.hpp"
#include "interpose/libc_hooks.hpp"
#include "interpose/nvn_exports_table.hpp"

namespace wasmnx::interpose {

// Reserved hook ID bases matching common/abi.hpp.
inline constexpr u32 kHookEglGlesBase        = abi::kHookEglGlesBase;  // 0x3000..0x3FFF
inline constexpr u32 kEglGlesNoopEglHookId   = 0x3FFEu;  // Fallback no-op EGL hook (returns EGL_TRUE)
inline constexpr u32 kEglGlesNoopGlHookId    = 0x3FFFu;  // Fallback no-op GL/GLES hook (returns 0)
inline constexpr u32 kHookVulkanBase         = abi::kHookVulkanBase;   // 0x4000..0x4FFF
inline constexpr u32 kCooperativeYieldHookId = 0xFFFFu;  // Cooperative loop back-edge yield hook

// Deterministic synthetic guest PC sub-ranges inside abi::kInterposeRegionBase.
inline constexpr VAddr kInterposeNvnPcBase     = abi::kInterposeRegionBase;               // +0x00000
inline constexpr VAddr kInterposeLibcPcBase    = abi::kInterposeRegionBase + 0x10000ULL;  // +0x10000
inline constexpr VAddr kInterposeEglGlesPcBase = abi::kInterposeRegionBase + 0x20000ULL;  // +0x20000
inline constexpr VAddr kInterposeVulkanPcBase  = abi::kInterposeRegionBase + 0x30000ULL;  // +0x30000
inline constexpr u64   kInterposeStubStride    = 4;

// Strictly ASCII-sorted canonical EGL 1.5 + OpenGL ES 3.x / Desktop GL symbol catalog.
// Shared header-only so wasmnx_interpose, wasmnx_recompiler, and wasmnx_gpu (GlesRuntime)
// all agree on the exact canonical hook ID (kHookEglGlesBase + index) for every symbol.
inline constexpr std::array<std::string_view, 230> kEglGlesSymbolNames = {{
    "eglBindAPI",
    "eglBindTexImage",
    "eglChooseConfig",
    "eglCopyBuffers",
    "eglCreateContext",
    "eglCreatePbufferFromClientBuffer",
    "eglCreatePbufferSurface",
    "eglCreatePixmapSurface",
    "eglCreateWindowSurface",
    "eglDestroyContext",
    "eglDestroySurface",
    "eglGetConfigAttrib",
    "eglGetConfigs",
    "eglGetCurrentContext",
    "eglGetCurrentDisplay",
    "eglGetCurrentSurface",
    "eglGetDisplay",
    "eglGetError",
    "eglGetProcAddress",
    "eglInitialize",
    "eglMakeCurrent",
    "eglQueryAPI",
    "eglQueryContext",
    "eglQueryString",
    "eglQuerySurface",
    "eglReleaseTexImage",
    "eglReleaseThread",
    "eglSurfaceAttrib",
    "eglSwapBuffers",
    "eglSwapInterval",
    "eglTerminate",
    "eglWaitClient",
    "eglWaitGL",
    "eglWaitNative",
    "glActiveTexture",
    "glAttachShader",
    "glBindAttribLocation",
    "glBindBuffer",
    "glBindBufferBase",
    "glBindBufferRange",
    "glBindFramebuffer",
    "glBindRenderbuffer",
    "glBindSampler",
    "glBindTexture",
    "glBindVertexArray",
    "glBlendColor",
    "glBlendEquation",
    "glBlendEquationSeparate",
    "glBlendFunc",
    "glBlendFuncSeparate",
    "glBlitFramebuffer",
    "glBufferData",
    "glBufferSubData",
    "glCheckFramebufferStatus",
    "glClear",
    "glClearBufferfi",
    "glClearBufferfv",
    "glClearBufferiv",
    "glClearBufferuiv",
    "glClearColor",
    "glClearDepth",
    "glClearDepthf",
    "glClearStencil",
    "glClientWaitSync",
    "glColorMask",
    "glCompileShader",
    "glCompressedTexImage2D",
    "glCompressedTexImage3D",
    "glCompressedTexSubImage2D",
    "glCompressedTexSubImage3D",
    "glCopyBufferSubData",
    "glCopyTexImage2D",
    "glCopyTexSubImage2D",
    "glCreateProgram",
    "glCreateShader",
    "glCullFace",
    "glDebugMessageCallback",
    "glDebugMessageControl",
    "glDebugMessageInsert",
    "glDeleteBuffers",
    "glDeleteFramebuffers",
    "glDeleteProgram",
    "glDeleteRenderbuffers",
    "glDeleteSamplers",
    "glDeleteShader",
    "glDeleteSync",
    "glDeleteTextures",
    "glDeleteVertexArrays",
    "glDepthFunc",
    "glDepthMask",
    "glDepthRange",
    "glDepthRangef",
    "glDetachShader",
    "glDisable",
    "glDisableVertexAttribArray",
    "glDrawArrays",
    "glDrawArraysInstanced",
    "glDrawBuffers",
    "glDrawElements",
    "glDrawElementsBaseVertex",
    "glDrawElementsInstanced",
    "glDrawRangeElements",
    "glDrawRangeElementsBaseVertex",
    "glEnable",
    "glEnableVertexAttribArray",
    "glFenceSync",
    "glFinish",
    "glFlush",
    "glFlushMappedBufferRange",
    "glFramebufferRenderbuffer",
    "glFramebufferTexture2D",
    "glFramebufferTextureLayer",
    "glFrontFace",
    "glGenBuffers",
    "glGenFramebuffers",
    "glGenRenderbuffers",
    "glGenSamplers",
    "glGenTextures",
    "glGenVertexArrays",
    "glGenerateMipmap",
    "glGetActiveAttrib",
    "glGetActiveUniform",
    "glGetActiveUniformBlockName",
    "glGetActiveUniformBlockiv",
    "glGetAttribLocation",
    "glGetBooleanv",
    "glGetDebugMessageLog",
    "glGetError",
    "glGetFloatv",
    "glGetIntegeri_v",
    "glGetIntegerv",
    "glGetObjectLabel",
    "glGetObjectPtrLabel",
    "glGetProgramInfoLog",
    "glGetProgramiv",
    "glGetShaderInfoLog",
    "glGetShaderSource",
    "glGetShaderiv",
    "glGetString",
    "glGetStringi",
    "glGetUniformBlockIndex",
    "glGetUniformIndices",
    "glGetUniformLocation",
    "glHint",
    "glInvalidateFramebuffer",
    "glIsBuffer",
    "glIsEnabled",
    "glIsFramebuffer",
    "glIsProgram",
    "glIsRenderbuffer",
    "glIsSampler",
    "glIsShader",
    "glIsTexture",
    "glIsVertexArray",
    "glLineWidth",
    "glLinkProgram",
    "glMapBuffer",
    "glMapBufferRange",
    "glObjectLabel",
    "glObjectPtrLabel",
    "glPixelStorei",
    "glPolygonMode",
    "glPolygonOffset",
    "glPopDebugGroup",
    "glPushDebugGroup",
    "glReadBuffer",
    "glReadPixels",
    "glRenderbufferStorage",
    "glRenderbufferStorageMultisample",
    "glSampleCoverage",
    "glSamplerParameterf",
    "glSamplerParameterfv",
    "glSamplerParameteri",
    "glSamplerParameteriv",
    "glScissor",
    "glShaderSource",
    "glStencilFunc",
    "glStencilFuncSeparate",
    "glStencilMask",
    "glStencilMaskSeparate",
    "glStencilOp",
    "glStencilOpSeparate",
    "glTexImage2D",
    "glTexImage3D",
    "glTexParameterf",
    "glTexParameterfv",
    "glTexParameteri",
    "glTexParameteriv",
    "glTexStorage2D",
    "glTexStorage3D",
    "glTexSubImage2D",
    "glTexSubImage3D",
    "glUniform1f",
    "glUniform1fv",
    "glUniform1i",
    "glUniform1iv",
    "glUniform1ui",
    "glUniform1uiv",
    "glUniform2f",
    "glUniform2fv",
    "glUniform2i",
    "glUniform2iv",
    "glUniform2ui",
    "glUniform3f",
    "glUniform3fv",
    "glUniform3i",
    "glUniform3iv",
    "glUniform3ui",
    "glUniform4f",
    "glUniform4fv",
    "glUniform4i",
    "glUniform4iv",
    "glUniform4ui",
    "glUniformBlockBinding",
    "glUniformMatrix2fv",
    "glUniformMatrix3fv",
    "glUniformMatrix4fv",
    "glUnmapBuffer",
    "glUseProgram",
    "glValidateProgram",
    "glVertexAttrib1f",
    "glVertexAttrib2f",
    "glVertexAttrib3f",
    "glVertexAttrib4f",
    "glVertexAttrib4fv",
    "glVertexAttribDivisor",
    "glVertexAttribIPointer",
    "glVertexAttribPointer",
    "glViewport",
    "glWaitSync",
}};

// Strictly ASCII-sorted canonical Vulkan 1.1 + VK_KHR_surface + VK_NN_vi_surface + VK_KHR_swapchain catalog.
inline constexpr std::array<std::string_view, 90> kVulkanSymbolNames = {{
    "vkAcquireNextImageKHR",
    "vkAllocateCommandBuffers",
    "vkAllocateDescriptorSets",
    "vkAllocateMemory",
    "vkBeginCommandBuffer",
    "vkBindBufferMemory",
    "vkBindImageMemory",
    "vkCmdBeginRenderPass",
    "vkCmdBindDescriptorSets",
    "vkCmdBindIndexBuffer",
    "vkCmdBindPipeline",
    "vkCmdBindVertexBuffers",
    "vkCmdCopyBuffer",
    "vkCmdCopyBufferToImage",
    "vkCmdDispatch",
    "vkCmdDraw",
    "vkCmdDrawIndexed",
    "vkCmdEndRenderPass",
    "vkCmdPipelineBarrier",
    "vkCmdPushConstants",
    "vkCmdSetScissor",
    "vkCmdSetViewport",
    "vkCreateBuffer",
    "vkCreateCommandPool",
    "vkCreateComputePipelines",
    "vkCreateDescriptorPool",
    "vkCreateDescriptorSetLayout",
    "vkCreateDevice",
    "vkCreateFence",
    "vkCreateFramebuffer",
    "vkCreateGraphicsPipelines",
    "vkCreateImage",
    "vkCreateImageView",
    "vkCreateInstance",
    "vkCreatePipelineLayout",
    "vkCreateRenderPass",
    "vkCreateSampler",
    "vkCreateSemaphore",
    "vkCreateShaderModule",
    "vkCreateSwapchainKHR",
    "vkCreateViSurfaceNN",
    "vkDestroyBuffer",
    "vkDestroyCommandPool",
    "vkDestroyDescriptorPool",
    "vkDestroyDescriptorSetLayout",
    "vkDestroyDevice",
    "vkDestroyFence",
    "vkDestroyFramebuffer",
    "vkDestroyImage",
    "vkDestroyImageView",
    "vkDestroyInstance",
    "vkDestroyPipeline",
    "vkDestroyPipelineLayout",
    "vkDestroyRenderPass",
    "vkDestroySampler",
    "vkDestroySemaphore",
    "vkDestroyShaderModule",
    "vkDestroySurfaceKHR",
    "vkDestroySwapchainKHR",
    "vkDeviceWaitIdle",
    "vkEndCommandBuffer",
    "vkEnumerateDeviceExtensionProperties",
    "vkEnumerateInstanceExtensionProperties",
    "vkEnumeratePhysicalDevices",
    "vkFlushMappedMemoryRanges",
    "vkFreeCommandBuffers",
    "vkFreeMemory",
    "vkGetBufferMemoryRequirements",
    "vkGetDeviceProcAddr",
    "vkGetDeviceQueue",
    "vkGetImageMemoryRequirements",
    "vkGetInstanceProcAddr",
    "vkGetPhysicalDeviceFeatures",
    "vkGetPhysicalDeviceMemoryProperties",
    "vkGetPhysicalDeviceProperties",
    "vkGetPhysicalDeviceQueueFamilyProperties",
    "vkGetPhysicalDeviceSurfaceCapabilitiesKHR",
    "vkGetPhysicalDeviceSurfaceFormatsKHR",
    "vkGetPhysicalDeviceSurfacePresentModesKHR",
    "vkGetPhysicalDeviceSurfaceSupportKHR",
    "vkGetSwapchainImagesKHR",
    "vkMapMemory",
    "vkQueuePresentKHR",
    "vkQueueSubmit",
    "vkQueueWaitIdle",
    "vkResetCommandBuffer",
    "vkResetFences",
    "vkUnmapMemory",
    "vkUpdateDescriptorSets",
    "vkWaitForFences",
}};

namespace detail {
template <std::size_t N>
constexpr bool IsSortedSymbolNames(const std::array<std::string_view, N>& arr) noexcept {
    for (std::size_t i = 1; i < N; ++i) {
        if (!(arr[i - 1] < arr[i])) {
            return false;
        }
    }
    return true;
}

template <std::size_t N>
constexpr std::optional<u32> FindSymbolIndex(const std::array<std::string_view, N>& arr,
                                             std::string_view name) noexcept {
    std::size_t lo = 0;
    std::size_t hi = N;
    while (lo < hi) {
        const std::size_t mid = lo + ((hi - lo) >> 1);
        const std::string_view cur = arr[mid];
        if (cur == name) {
            return static_cast<u32>(mid);
        }
        if (cur < name) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    return std::nullopt;
}

static_assert(IsSortedSymbolNames(kEglGlesSymbolNames),
              "kEglGlesSymbolNames must be strictly ASCII-sorted");
static_assert(kHookEglGlesBase + kEglGlesSymbolNames.size() <= kEglGlesNoopEglHookId,
              "kEglGlesSymbolNames must not overlap kEglGlesNoopEglHookId");
static_assert(IsSortedSymbolNames(kVulkanSymbolNames),
              "kVulkanSymbolNames must be strictly ASCII-sorted");
}  // namespace detail

constexpr std::optional<u32> FindEglGlesHookId(std::string_view name) noexcept {
    if (auto idx = detail::FindSymbolIndex(kEglGlesSymbolNames, name)) {
        return kHookEglGlesBase + *idx;
    }
    return std::nullopt;
}

constexpr std::string_view GetEglGlesSymbolName(u32 hook_id) noexcept {
    if (hook_id >= kHookEglGlesBase && hook_id < kHookEglGlesBase + kEglGlesSymbolNames.size()) {
        return kEglGlesSymbolNames[hook_id - kHookEglGlesBase];
    }
    return {};
}

constexpr std::optional<u32> FindVulkanHookId(std::string_view name) noexcept {
    if (auto idx = detail::FindSymbolIndex(kVulkanSymbolNames, name)) {
        return kHookVulkanBase + *idx;
    }
    return std::nullopt;
}

constexpr std::string_view GetVulkanSymbolName(u32 hook_id) noexcept {
    if (hook_id >= kHookVulkanBase && hook_id < kHookVulkanBase + kVulkanSymbolNames.size()) {
        return kVulkanSymbolNames[hook_id - kHookVulkanBase];
    }
    return {};
}

enum class HookCategory : u8 {
    NvnBootstrap = 0,
    NvnProc      = 1,
    LibcMemory   = 2,
    LibcString   = 3,
    LibmMath     = 4,
    EglGlesShim  = 5,
    VulkanShim   = 6,
};

struct HookDescriptor {
    u32 hook_id = 0;
    HookCategory category = HookCategory::NvnProc;
    std::string_view name;
    bool enabled_by_default = true;
    VAddr synthetic_pc = 0;
};

// Stateless global catalog lookups (zero allocations, O(log N) by name, O(1) by ID or PC).
const HookDescriptor* LookupSymbol(std::string_view name) noexcept;
const HookDescriptor* LookupByHookId(u32 hook_id) noexcept;
const HookDescriptor* LookupBySyntheticPc(VAddr synthetic_pc) noexcept;

// Returns true if `name` looks like an EGL/GLES or Vulkan API symbol (exact catalog match or prefix).
bool IsLikelyEglGlesSymbol(std::string_view name) noexcept;
bool IsLikelyVulkanSymbol(std::string_view name) noexcept;

// Catalog inspection helpers.
std::span<const HookDescriptor> NvnHookDescriptors() noexcept;
std::span<const HookDescriptor> LibcHookDescriptors() noexcept;
std::span<const HookDescriptor> EglGlesHookDescriptors() noexcept;
std::span<const HookDescriptor> VulkanHookDescriptors() noexcept;
std::size_t TotalRegisteredHookCount() noexcept;
std::string_view HookCategoryName(HookCategory category) noexcept;

// Configurable policy layer over the static catalog for AOT recompilation & runtime execution.
// Default configuration enables NvnBootstrap, NvnProc, LibcMemory, LibcString, LibmMath,
// and keeps EglGlesShim & VulkanShim disabled (detection-only) until explicitly enabled.
class InterposeRegistry {
public:
    InterposeRegistry() noexcept;

    void SetCategoryEnabled(HookCategory category, bool enabled) noexcept;
    bool IsCategoryEnabled(HookCategory category) const noexcept;

    void SetHookEnabled(u32 hook_id, bool enabled);
    void ClearHookOverride(u32 hook_id);

    bool IsHookEnabled(const HookDescriptor& desc) const noexcept;

    // Resolves a symbol / hook ID / synthetic PC only if currently enabled by this registry.
    const HookDescriptor* ResolveSymbol(std::string_view name) const noexcept;
    const HookDescriptor* ResolveHookId(u32 hook_id) const noexcept;
    const HookDescriptor* ResolveSyntheticPc(VAddr synthetic_pc) const noexcept;

    // Executes a libc/libm hook if recognized and enabled in this registry.
    bool DispatchLibc(u32 hook_id, abi::CpuContext& ctx, MemoryAccessor& mem) const noexcept;

private:
    static constexpr u32 CategoryBit(HookCategory category) noexcept {
        return 1u << static_cast<u32>(category);
    }

    u32 category_mask_ = 0;
    std::vector<u32> enabled_overrides_;
    std::vector<u32> disabled_overrides_;
};

}  // namespace wasmnx::interpose
