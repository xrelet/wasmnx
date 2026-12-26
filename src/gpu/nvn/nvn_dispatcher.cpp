#include "gpu/nvn/nvn_dispatcher.hpp"

#include <algorithm>
#include <cstring>
#include <tuple>
#include <type_traits>

#include "interpose/nvn_exports_table.hpp"

namespace wasmnx::gpu {

namespace {

// Strict left-to-right ARM64 AAPCS64 argument reader (x0..x7, v0..v7, stack fallback for >8 int args)
template <typename T>
T ReadAapcsArg(const abi::CpuContext& ctx, const GuestMemCallbacks& mem, u32& x_idx, u32& v_idx) {
    if constexpr (std::is_same_v<T, const GuestMemCallbacks&>) {
        return mem;
    } else if constexpr (std::is_same_v<T, f32>) {
        f32 val = 0.0f;
        if (v_idx < 8) {
            std::memcpy(&val, ctx.v[v_idx++], sizeof(f32));
        }
        return val;
    } else {
        u64 raw = 0;
        if (x_idx < 8) {
            raw = ctx.x[x_idx++];
        } else {
            raw = mem.Read<u64>(ctx.sp + static_cast<u64>(x_idx - 8) * 8ULL);
            ++x_idx;
        }
        return static_cast<T>(raw);
    }
}

template <auto MemberFn>
struct MemberInvoker;

template <typename R, typename... Args, R (NvnRuntime::*MemberFn)(Args...)>
struct MemberInvoker<MemberFn> {
    static void Invoke(NvnDispatcher& d, abi::CpuContext& ctx, GuestMemCallbacks& mem) {
        u32 x_idx = 0;
        u32 v_idx = 0;
        // Braced tuple initialization evaluates arguments strictly left-to-right per C++20.
        std::tuple<Args...> args{ReadAapcsArg<Args>(ctx, mem, x_idx, v_idx)...};
        auto call = [&](Args... unpacked) -> R {
            return (d.Runtime().*MemberFn)(std::forward<Args>(unpacked)...);
        };
        if constexpr (std::is_void_v<R>) {
            std::apply(call, std::move(args));
        } else if constexpr (std::is_same_v<R, f32>) {
            const f32 ret = std::apply(call, std::move(args));
            std::memset(ctx.v[0], 0, sizeof(ctx.v[0]));
            std::memcpy(ctx.v[0], &ret, sizeof(f32));
        } else if constexpr (sizeof(R) <= 4) {
            ctx.x[0] = static_cast<u64>(static_cast<u32>(std::apply(call, std::move(args))));
        } else {
            ctx.x[0] = static_cast<u64>(std::apply(call, std::move(args)));
        }
    }
};

// Same for `const` member functions if needed
template <typename R, typename... Args, R (NvnRuntime::*MemberFn)(Args...) const>
struct MemberInvoker<MemberFn> {
    static void Invoke(NvnDispatcher& d, abi::CpuContext& ctx, GuestMemCallbacks& mem) {
        u32 x_idx = 0;
        u32 v_idx = 0;
        std::tuple<Args...> args{ReadAapcsArg<Args>(ctx, mem, x_idx, v_idx)...};
        auto call = [&](Args... unpacked) -> R {
            return (d.Runtime().*MemberFn)(std::forward<Args>(unpacked)...);
        };
        if constexpr (std::is_void_v<R>) {
            std::apply(call, std::move(args));
        } else if constexpr (std::is_same_v<R, f32>) {
            const f32 ret = std::apply(call, std::move(args));
            std::memset(ctx.v[0], 0, sizeof(ctx.v[0]));
            std::memcpy(ctx.v[0], &ret, sizeof(f32));
        } else if constexpr (sizeof(R) <= 4) {
            ctx.x[0] = static_cast<u64>(static_cast<u32>(std::apply(call, std::move(args))));
        } else {
            ctx.x[0] = static_cast<u64>(std::apply(call, std::move(args)));
        }
    }
};

template <typename FieldT, u64 Offset>
void ReadGuestFieldHandler(NvnDispatcher&, abi::CpuContext& ctx, GuestMemCallbacks& mem) {
    const FieldT val = mem.Read<FieldT>(ctx.x[0] + Offset);
    if constexpr (std::is_same_v<FieldT, f32>) {
        std::memset(ctx.v[0], 0, sizeof(ctx.v[0]));
        std::memcpy(ctx.v[0], &val, sizeof(f32));
    } else if constexpr (sizeof(FieldT) <= 4) {
        ctx.x[0] = static_cast<u64>(static_cast<u32>(val));
    } else {
        ctx.x[0] = static_cast<u64>(val);
    }
}

void NoopHandler(NvnDispatcher&, abi::CpuContext&, GuestMemCallbacks&) {}
void RetZeroHandler(NvnDispatcher&, abi::CpuContext& ctx, GuestMemCallbacks&) { ctx.x[0] = 0; }
void RetOneHandler(NvnDispatcher&, abi::CpuContext& ctx, GuestMemCallbacks&) { ctx.x[0] = 1; }

template <size_t N>
bool StartsWithAny(std::string_view name, const std::string_view (&prefixes)[N]) {
    return std::ranges::any_of(prefixes, [name](std::string_view prefix) { return name.starts_with(prefix); });
}

// Calls missing from these lists count as Idle, which is always safe.
NvnCallScope ScopeOf(std::string_view name) {
    static constexpr std::string_view kQueue[] = {
        "nvnQueueSubmitCommands", "nvnQueueFenceSync", "nvnQueueFlush", "nvnQueuePresentTexture",
    };
    static constexpr std::string_view kShared[] = {
        "nvnCommandBufferEndRecording", "nvnCommandBufferSetRenderTargets", "nvnCommandBufferClearTexture",
        "nvnCommandBufferCopyBufferToTexture", "nvnCommandBufferCopyTextureTo", "nvnCommandBufferDownsample",
        "nvnCommandBufferCopyCommands", "nvnTextureInitialize", "nvnTextureFinalize", "nvnSamplerInitialize",
        "nvnSamplerFinalize", "nvnTexturePoolRegisterTexture", "nvnSamplerPoolRegisterSampler",
        "nvnMemoryPoolMap", "nvnMemoryPoolFlushMappedRange", "nvnBufferInitialize", "nvnWindowAcquireTexture",
        "nvnDeviceGetCurrentTimestampInNanoseconds",
    };
    static constexpr std::string_view kStateless[] = {
        "nvnDeviceBuilder", "nvnMemoryPoolBuilder", "nvnBufferBuilder", "nvnTextureBuilder", "nvnSamplerBuilder",
        "nvnQueueBuilder", "nvnWindowBuilder", "nvnEventBuilder", "nvnTextureView", "nvnBlendState",
        "nvnColorState", "nvnChannelMaskState", "nvnDepthStencilState", "nvnPolygonState", "nvnMultisampleState",
        "nvnVertexAttribState", "nvnVertexStreamState", "nvnBufferMap", "nvnBufferGet",
        "nvnBufferFlushMappedRange", "nvnBufferInvalidateMappedRange", "nvnMemoryPoolGet",
        "nvnMemoryPoolInvalidateMappedRange", "nvnTextureGet", "nvnTextureCompare", "nvnSamplerGet",
        "nvnSamplerCompare", "nvnDeviceGetTextureHandle", "nvnDeviceGetTexelFetchHandle", "nvnDeviceGetImageHandle",
        "nvnDeviceGetSeparate", "nvnDeviceGetInteger", "nvnDeviceGetProcAddress",
        "nvnDeviceGetTimestampInNanoseconds",
    };
    if (StartsWithAny(name, kQueue)) return NvnCallScope::Queue;
    if (name == "nvnMemoryPoolMapVirtual") return NvnCallScope::Idle;
    if (StartsWithAny(name, kShared)) return NvnCallScope::Shared;
    if (StartsWithAny(name, kStateless)) return NvnCallScope::Stateless;
    if (name.starts_with("nvnCommandBuffer")) return NvnCallScope::Recording;
    return NvnCallScope::Idle;
}

}  // namespace

NvnDispatcher::NvnDispatcher() {
    RegisterAllExports();
}

void NvnDispatcher::Register(std::string_view name, HandlerFn handler, NvnCallScope scope) {
    const u32 idx = static_cast<u32>(exports_.size());
    const u32 hook_id = (name == "nvnBootstrapLoader")
                            ? abi::kHookNvnBootstrapLoader
                            : (abi::kHookNvnBase + idx);
    exports_.push_back(ExportEntry{name, hook_id, handler, scope});
    name_to_index_[name] = idx;
    if (hook_id == abi::kHookNvnBootstrapLoader) bootstrap_index_ = idx;
}

const NvnDispatcher::ExportEntry* NvnDispatcher::FindExport(u32 hook_id) const {
    if (hook_id == abi::kHookNvnBootstrapLoader) return &exports_[bootstrap_index_];
    const u32 idx = hook_id - abi::kHookNvnBase;
    if (idx >= exports_.size() || exports_[idx].hook_id != hook_id) return nullptr;
    return &exports_[idx];
}

NvnCallScope NvnDispatcher::CallScope(u32 hook_id) const {
    const ExportEntry* entry = FindExport(hook_id);
    return entry != nullptr ? entry->scope : NvnCallScope::Idle;
}

VAddr NvnDispatcher::GetProcAddress(std::string_view name) const {
    const u32 hook_id = GetHookId(name);
    return hook_id != 0 ? HookIdToGuestPc(hook_id) : 0;
}

u32 NvnDispatcher::GetHookId(std::string_view name) const {
    auto it = name_to_index_.find(name);
    if (it == name_to_index_.end()) return 0;
    return exports_[it->second].hook_id;
}

std::string_view NvnDispatcher::GetExportName(u32 hook_id) const {
    const ExportEntry* entry = FindExport(hook_id);
    return entry != nullptr ? entry->name : std::string_view{};
}

bool NvnDispatcher::Invoke(abi::CpuContext& ctx, GuestMemCallbacks& mem, u32 hook_id) {
    const ExportEntry* entry = FindExport(hook_id);
    if (entry == nullptr) return false;
    entry->handler(*this, ctx, mem);
    return true;
}

void NvnDispatcher::RegisterAllExports() {
#define NVN_FN(sym, method) Register(sym, &MemberInvoker<&NvnRuntime::method>::Invoke, ScopeOf(sym))
#define NVN_NOOP(sym) Register(sym, &NoopHandler, NvnCallScope::Stateless)
#define NVN_RET0(sym) Register(sym, &RetZeroHandler, NvnCallScope::Stateless)
#define NVN_RET1(sym) Register(sym, &RetOneHandler, NvnCallScope::Stateless)
#define NVN_FIELD(sym, type, off) Register(sym, &ReadGuestFieldHandler<type, off>, NvnCallScope::Stateless)
#define NVN_CUSTOM(sym, body)                                                                      \
    Register(sym, [](NvnDispatcher& d, abi::CpuContext& ctx, GuestMemCallbacks& mem) { body }, ScopeOf(sym))

    // ---- Bootstrap & Device ----
    NVN_CUSTOM("nvnBootstrapLoader", { ctx.x[0] = d.GetProcAddress(mem.ReadCString(ctx.x[0])); (void)d; });
    NVN_CUSTOM("nvnDeviceGetProcAddress", { ctx.x[0] = d.GetProcAddress(mem.ReadCString(ctx.x[1])); (void)d; });
    NVN_FN("nvnDeviceBuilderSetDefaults", DeviceBuilderSetDefaults);
    NVN_FN("nvnDeviceBuilderSetFlags", DeviceBuilderSetFlags);
    NVN_FN("nvnDeviceBuilderGetFlags", DeviceBuilderGetFlags);
    NVN_FN("nvnDeviceInitialize", DeviceInitialize);
    NVN_FN("nvnDeviceFinalize", DeviceFinalize);
    NVN_NOOP("nvnDeviceSetDebugLabel");
    NVN_NOOP("nvnDeviceInstallDebugCallback");
    NVN_NOOP("nvnDeviceSetIntermediateShaderCache");
    NVN_CUSTOM("nvnDeviceFinalizeCommandHandle", { (void)mem; d.runtime_.DeviceFinalizeCommandHandle(ctx.x[1]); });
    NVN_RET0("nvnDeviceIsExternalDebuggerAttached");
    NVN_RET0("nvnDeviceGenerateDebugDomainId");
    NVN_FN("nvnDeviceGetInteger", DeviceGetInteger);
    NVN_FN("nvnDeviceSetWindowOriginMode", DeviceSetWindowOriginMode);
    NVN_FN("nvnDeviceGetWindowOriginMode", DeviceGetWindowOriginMode);
    NVN_FN("nvnDeviceSetDepthMode", DeviceSetDepthMode);
    NVN_FN("nvnDeviceGetDepthMode", DeviceGetDepthMode);
    NVN_CUSTOM("nvnDeviceGetTextureHandle", { (void)mem; ctx.x[0] = d.runtime_.DeviceGetTextureHandle(static_cast<i32>(ctx.x[1]), static_cast<i32>(ctx.x[2])); });
    NVN_CUSTOM("nvnDeviceGetTexelFetchHandle", { (void)mem; ctx.x[0] = d.runtime_.DeviceGetTexelFetchHandle(static_cast<i32>(ctx.x[1])); });
    NVN_CUSTOM("nvnDeviceGetImageHandle", { (void)mem; ctx.x[0] = d.runtime_.DeviceGetImageHandle(static_cast<i32>(ctx.x[1])); });
    NVN_CUSTOM("nvnDeviceGetSeparateTextureHandle", { (void)mem; ctx.x[0] = d.runtime_.DeviceGetSeparateTextureHandle(static_cast<i32>(ctx.x[1])); });
    NVN_CUSTOM("nvnDeviceGetSeparateSamplerHandle", { (void)mem; ctx.x[0] = d.runtime_.DeviceGetSeparateSamplerHandle(static_cast<i32>(ctx.x[1])); });
    NVN_CUSTOM("nvnDeviceGetCurrentTimestampInNanoseconds", { (void)mem; ctx.x[0] = d.runtime_.DeviceGetCurrentTimestampInNanoseconds(); });
    NVN_CUSTOM("nvnDeviceGetTimestampInNanoseconds", {
        (void)d;
        const u64 ticks = mem.Read<u64>(ctx.x[1] + 8);
        ctx.x[0] = (ticks / 384ULL) * 625ULL + ((ticks % 384ULL) * 625ULL) / 384ULL;
    });
    NVN_CUSTOM("nvnDeviceRegisterFastClearColor",   { (void)mem; ctx.x[0] = static_cast<u32>(d.runtime_.DeviceRegisterFastClear()); });
    NVN_CUSTOM("nvnDeviceRegisterFastClearColori",  { (void)mem; ctx.x[0] = static_cast<u32>(d.runtime_.DeviceRegisterFastClear()); });
    NVN_CUSTOM("nvnDeviceRegisterFastClearColorui", { (void)mem; ctx.x[0] = static_cast<u32>(d.runtime_.DeviceRegisterFastClear()); });
    NVN_CUSTOM("nvnDeviceRegisterFastClearDepth",   { (void)mem; ctx.x[0] = static_cast<u32>(d.runtime_.DeviceRegisterFastClear()); });

    // ---- MemoryPool ----
    NVN_FN("nvnMemoryPoolBuilderSetDevice", MemoryPoolBuilderSetDevice);
    NVN_FN("nvnMemoryPoolBuilderSetDefaults", MemoryPoolBuilderSetDefaults);
    NVN_FN("nvnMemoryPoolBuilderSetStorage", MemoryPoolBuilderSetStorage);
    NVN_FN("nvnMemoryPoolBuilderSetFlags", MemoryPoolBuilderSetFlags);
    NVN_FN("nvnMemoryPoolBuilderGetDevice", MemoryPoolBuilderGetDevice);
    NVN_FN("nvnMemoryPoolBuilderGetMemory", MemoryPoolBuilderGetMemory);
    NVN_FN("nvnMemoryPoolBuilderGetSize", MemoryPoolBuilderGetSize);
    NVN_FN("nvnMemoryPoolBuilderGetFlags", MemoryPoolBuilderGetFlags);
    NVN_FN("nvnMemoryPoolInitialize", MemoryPoolInitialize);
    NVN_FN("nvnMemoryPoolFinalize", MemoryPoolFinalize);
    NVN_NOOP("nvnMemoryPoolSetDebugLabel");
    NVN_FN("nvnMemoryPoolMap", MemoryPoolMap);
    NVN_FN("nvnMemoryPoolFlushMappedRange", MemoryPoolFlushMappedRange);
    NVN_FN("nvnMemoryPoolInvalidateMappedRange", MemoryPoolInvalidateMappedRange);
    NVN_FN("nvnMemoryPoolGetBufferAddress", MemoryPoolGetBufferAddress);
    NVN_FN("nvnMemoryPoolGetSize", MemoryPoolGetSize);
    NVN_FN("nvnMemoryPoolGetFlags", MemoryPoolGetFlags);
    NVN_FN("nvnMemoryPoolMapVirtual", MemoryPoolMapVirtual);

    // ---- Buffer ----
    NVN_FN("nvnBufferBuilderSetDevice", BufferBuilderSetDevice);
    NVN_FN("nvnBufferBuilderSetDefaults", BufferBuilderSetDefaults);
    NVN_FN("nvnBufferBuilderSetStorage", BufferBuilderSetStorage);
    NVN_FN("nvnBufferBuilderGetDevice", BufferBuilderGetDevice);
    NVN_FN("nvnBufferBuilderGetMemoryPool", BufferBuilderGetMemoryPool);
    NVN_FN("nvnBufferBuilderGetMemoryOffset", BufferBuilderGetMemoryOffset);
    NVN_FN("nvnBufferBuilderGetSize", BufferBuilderGetSize);
    NVN_FN("nvnBufferInitialize", BufferInitialize);
    NVN_FN("nvnBufferFinalize", BufferFinalize);
    NVN_NOOP("nvnBufferSetDebugLabel");
    NVN_FN("nvnBufferMap", BufferMap);
    NVN_FN("nvnBufferGetAddress", BufferGetAddress);
    NVN_FN("nvnBufferGetSize", BufferGetSize);
    NVN_FN("nvnBufferGetMemoryPool", BufferGetMemoryPool);
    NVN_FN("nvnBufferGetMemoryOffset", BufferGetMemoryOffset);
    NVN_FN("nvnBufferFlushMappedRange", BufferFlushMappedRange);
    NVN_FN("nvnBufferInvalidateMappedRange", BufferInvalidateMappedRange);
    NVN_FN("nvnBufferGetDebugID", BufferGetDebugID);

    // ---- Texture & TextureView ----
    NVN_FN("nvnTextureBuilderSetDevice", TextureBuilderSetDevice);
    NVN_FN("nvnTextureBuilderSetDefaults", TextureBuilderSetDefaults);
    NVN_FN("nvnTextureBuilderSetFlags", TextureBuilderSetFlags);
    NVN_FN("nvnTextureBuilderSetTarget", TextureBuilderSetTarget);
    NVN_FN("nvnTextureBuilderSetWidth", TextureBuilderSetWidth);
    NVN_FN("nvnTextureBuilderSetHeight", TextureBuilderSetHeight);
    NVN_FN("nvnTextureBuilderSetDepth", TextureBuilderSetDepth);
    NVN_FN("nvnTextureBuilderSetSize1D", TextureBuilderSetSize1D);
    NVN_FN("nvnTextureBuilderSetSize2D", TextureBuilderSetSize2D);
    NVN_FN("nvnTextureBuilderSetSize3D", TextureBuilderSetSize3D);
    NVN_FN("nvnTextureBuilderSetLevels", TextureBuilderSetLevels);
    NVN_FN("nvnTextureBuilderSetFormat", TextureBuilderSetFormat);
    NVN_FN("nvnTextureBuilderSetSamples", TextureBuilderSetSamples);
    NVN_FN("nvnTextureBuilderSetSwizzle", TextureBuilderSetSwizzle);
    NVN_FN("nvnTextureBuilderSetDepthStencilMode", TextureBuilderSetDepthStencilMode);
    NVN_FN("nvnTextureBuilderSetStorage", TextureBuilderSetStorage);
    NVN_FN("nvnTextureBuilderSetStride", TextureBuilderSetStride);
    NVN_FN("nvnTextureBuilderSetPackagedTextureData", TextureBuilderSetPackagedTextureData);
    NVN_FN("nvnTextureBuilderSetPackagedTextureLayout", TextureBuilderSetPackagedTextureLayout);
    NVN_FN("nvnTextureBuilderGetStorageSize", TextureBuilderGetStorageSize);
    NVN_FN("nvnTextureBuilderGetStorageAlignment", TextureBuilderGetStorageAlignment);
    NVN_FN("nvnTextureBuilderGetStorageClass", TextureBuilderGetStorageClass);
    NVN_FN("nvnTextureBuilderGetZCullStorageSize", TextureBuilderGetZCullStorageSize);
    NVN_FIELD("nvnTextureBuilderGetWidth", i32, nvn_off::kTexBuilderWidth);
    NVN_FIELD("nvnTextureBuilderGetHeight", i32, nvn_off::kTexBuilderHeight);
    NVN_FIELD("nvnTextureBuilderGetDepth", i32, nvn_off::kTexBuilderDepth);
    NVN_FIELD("nvnTextureBuilderGetLevels", i32, nvn_off::kTexBuilderLevels);
    NVN_FIELD("nvnTextureBuilderGetFormat", i32, nvn_off::kTexBuilderFormat);
    NVN_FIELD("nvnTextureBuilderGetTarget", i32, nvn_off::kTexBuilderTarget);
    NVN_FIELD("nvnTextureBuilderGetFlags", i32, nvn_off::kTexBuilderFlags);
    NVN_FIELD("nvnTextureBuilderGetSamples", i32, nvn_off::kTexBuilderSamples);
    NVN_FIELD("nvnTextureBuilderGetStride", i32, nvn_off::kTexBuilderStride);
    NVN_FIELD("nvnTextureBuilderGetMemoryPool", u64, nvn_off::kTexBuilderPool);
    NVN_FIELD("nvnTextureBuilderGetMemoryOffset", u64, nvn_off::kTexBuilderOffset);

    NVN_FN("nvnTextureInitialize", TextureInitialize);
    NVN_FN("nvnTextureFinalize", TextureFinalize);
    NVN_NOOP("nvnTextureSetDebugLabel");
    NVN_FN("nvnTextureGetFlags", TextureGetFlags);
    NVN_FN("nvnTextureGetSwizzle", TextureGetSwizzle);
    NVN_FIELD("nvnTextureGetDepthStencilMode", i32, nvn_off::kTexDsMode);
    NVN_FN("nvnTextureGetStorageClass", TextureGetStorageClass);
    NVN_FN("nvnTextureGetTarget", TextureGetTarget);
    NVN_FN("nvnTextureGetWidth", TextureGetWidth);
    NVN_FN("nvnTextureGetHeight", TextureGetHeight);
    NVN_FN("nvnTextureGetDepth", TextureGetDepth);
    NVN_FN("nvnTextureGetLevels", TextureGetLevels);
    NVN_FN("nvnTextureGetFormat", TextureGetFormat);
    NVN_FN("nvnTextureGetSamples", TextureGetSamples);
    NVN_FN("nvnTextureGetStride", TextureGetStride);
    NVN_FN("nvnTextureGetTextureAddress", TextureGetTextureAddress);
    NVN_FN("nvnTextureGetStorageSize", TextureGetStorageSize);
    NVN_FN("nvnTextureGetMemoryPool", TextureGetMemoryPool);
    NVN_FN("nvnTextureGetMemoryOffset", TextureGetMemoryOffset);
    NVN_FN("nvnTextureFlushTexels", TextureFlushTexels);
    NVN_FN("nvnTextureInvalidateTexels", TextureInvalidateTexels);
    NVN_FN("nvnTextureCompare", TextureCompare);
    NVN_CUSTOM("nvnTextureWriteTexels", { d.runtime_.TextureWriteTexels(mem, ctx.x[0], ctx.x[1], ctx.x[2], ctx.x[3], 0, 0); });
    NVN_FN("nvnTextureWriteTexelsStrided", TextureWriteTexels);
    NVN_CUSTOM("nvnTextureReadTexels", { d.runtime_.TextureReadTexels(mem, ctx.x[0], ctx.x[1], ctx.x[2], ctx.x[3], 0, 0); });
    NVN_FN("nvnTextureReadTexelsStrided", TextureReadTexels);

    NVN_FN("nvnTextureViewSetDefaults", TextureViewSetDefaults);
    NVN_FN("nvnTextureViewSetLevels", TextureViewSetLevels);
    NVN_FN("nvnTextureViewSetLayers", TextureViewSetLayers);
    NVN_FN("nvnTextureViewSetFormat", TextureViewSetFormat);
    NVN_FN("nvnTextureViewSetSwizzle", TextureViewSetSwizzle);
    NVN_FN("nvnTextureViewSetDepthStencilMode", TextureViewSetDepthStencilMode);
    NVN_FN("nvnTextureViewSetTarget", TextureViewSetTarget);

    // ---- TexturePool ----
    NVN_FN("nvnTexturePoolInitialize", TexturePoolInitialize);
    NVN_FN("nvnTexturePoolFinalize", TexturePoolFinalize);
    NVN_NOOP("nvnTexturePoolSetDebugLabel");
    NVN_FN("nvnTexturePoolRegisterTexture", TexturePoolRegisterTexture);
    NVN_FN("nvnTexturePoolRegisterImage", TexturePoolRegisterImage);
    NVN_FN("nvnTexturePoolGetSize", TexturePoolGetSize);
    NVN_FN("nvnTexturePoolGetMemoryPool", TexturePoolGetMemoryPool);
    NVN_FN("nvnTexturePoolGetMemoryOffset", TexturePoolGetMemoryOffset);

    // ---- Sampler & SamplerPool ----
    NVN_FN("nvnSamplerBuilderSetDevice", SamplerBuilderSetDevice);
    NVN_FN("nvnSamplerBuilderSetDefaults", SamplerBuilderSetDefaults);
    NVN_FN("nvnSamplerBuilderSetMinMagFilter", SamplerBuilderSetMinMagFilter);
    NVN_FN("nvnSamplerBuilderSetWrapMode", SamplerBuilderSetWrapMode);
    NVN_FN("nvnSamplerBuilderSetLodClamp", SamplerBuilderSetLodClamp);
    NVN_FN("nvnSamplerBuilderSetLodBias", SamplerBuilderSetLodBias);
    NVN_FN("nvnSamplerBuilderSetCompare", SamplerBuilderSetCompare);
    NVN_FN("nvnSamplerBuilderSetBorderColor", SamplerBuilderSetBorderColor);
    NVN_FN("nvnSamplerBuilderSetBorderColori", SamplerBuilderSetBorderColor);
    NVN_FN("nvnSamplerBuilderSetBorderColorui", SamplerBuilderSetBorderColor);
    NVN_FN("nvnSamplerBuilderSetMaxAnisotropy", SamplerBuilderSetMaxAnisotropy);
    NVN_FN("nvnSamplerBuilderSetReductionFilter", SamplerBuilderSetReductionFilter);
    NVN_FN("nvnSamplerBuilderSetLodSnap", SamplerBuilderSetLodSnap);
    NVN_FN("nvnSamplerInitialize", SamplerInitialize);
    NVN_FN("nvnSamplerFinalize", SamplerFinalize);
    NVN_NOOP("nvnSamplerSetDebugLabel");
    NVN_FIELD("nvnSamplerGetMaxAnisotropy", f32, nvn_off::kSampMaxAniso);
    NVN_FIELD("nvnSamplerGetLodBias", f32, nvn_off::kSampLodBias);
    NVN_FN("nvnSamplerGetMinMagFilter", SamplerGetMinMagFilter);
    NVN_FN("nvnSamplerGetWrapMode", SamplerGetWrapMode);
    NVN_FN("nvnSamplerGetLodClamp", SamplerGetLodClamp);
    NVN_FN("nvnSamplerGetCompare", SamplerGetCompare);
    NVN_FN("nvnSamplerGetBorderColor", SamplerGetBorderColor);
    NVN_FN("nvnSamplerGetBorderColori", SamplerGetBorderColor);
    NVN_FN("nvnSamplerGetBorderColorui", SamplerGetBorderColor);
    NVN_FN("nvnSamplerGetReductionFilter", SamplerGetReductionFilter);

    NVN_FN("nvnSamplerPoolInitialize", SamplerPoolInitialize);
    NVN_FN("nvnSamplerPoolFinalize", SamplerPoolFinalize);
    NVN_NOOP("nvnSamplerPoolSetDebugLabel");
    NVN_FN("nvnSamplerPoolRegisterSampler", SamplerPoolRegisterSampler);
    NVN_FN("nvnSamplerPoolRegisterSamplerBuilder", SamplerPoolRegisterSamplerBuilder);
    NVN_FN("nvnSamplerPoolGetSize", SamplerPoolGetSize);
    NVN_FN("nvnSamplerPoolGetMemoryPool", SamplerPoolGetMemoryPool);
    NVN_FN("nvnSamplerPoolGetMemoryOffset", SamplerPoolGetMemoryOffset);

    // ---- Program ----
    NVN_FN("nvnProgramInitialize", ProgramInitialize);
    NVN_FN("nvnProgramFinalize", ProgramFinalize);
    NVN_NOOP("nvnProgramSetDebugLabel");
    NVN_CUSTOM("nvnProgramSetShaders",    { ctx.x[0] = static_cast<u32>(d.runtime_.ProgramSetShaders(mem, ctx.x[0], static_cast<i32>(ctx.x[1]), ctx.x[2], 16)); });
    NVN_CUSTOM("nvnProgramSetShadersExt", { ctx.x[0] = static_cast<u32>(d.runtime_.ProgramSetShaders(mem, ctx.x[0], static_cast<i32>(ctx.x[1]), ctx.x[2], 24)); });
    NVN_FN("nvnProgramSetSampleShading", ProgramSetSampleShading);
    NVN_RET1("nvnProgramSetSubroutineLinkage");
    NVN_RET0("nvnProgramGetSubtileSize");

    // ---- State Builders ----
    NVN_FN("nvnBlendStateSetDefaults", BlendStateSetDefaults);
    NVN_FN("nvnBlendStateSetBlendTarget", BlendStateSetBlendTarget);
    NVN_FN("nvnBlendStateSetBlendFunc", BlendStateSetBlendFunc);
    NVN_FN("nvnBlendStateSetBlendEquation", BlendStateSetBlendEquation);
    NVN_NOOP("nvnBlendStateSetAdvancedMode");
    NVN_NOOP("nvnBlendStateSetAdvancedOverlap");
    NVN_NOOP("nvnBlendStateSetAdvancedPremultipliedSrc");
    NVN_NOOP("nvnBlendStateSetAdvancedNormalizedDst");

    NVN_FN("nvnColorStateSetDefaults", ColorStateSetDefaults);
    NVN_FN("nvnColorStateSetBlendEnable", ColorStateSetBlendEnable);
    NVN_FN("nvnColorStateSetLogicOp", ColorStateSetLogicOp);
    NVN_FN("nvnColorStateSetAlphaTest", ColorStateSetAlphaTest);

    NVN_FN("nvnChannelMaskStateSetDefaults", ChannelMaskStateSetDefaults);
    NVN_FN("nvnChannelMaskStateSetChannelMask", ChannelMaskStateSetChannelMask);

    NVN_FN("nvnDepthStencilStateSetDefaults", DepthStencilStateSetDefaults);
    NVN_FN("nvnDepthStencilStateSetDepthTestEnable", DepthStencilStateSetDepthTestEnable);
    NVN_FN("nvnDepthStencilStateSetDepthWriteEnable", DepthStencilStateSetDepthWriteEnable);
    NVN_FN("nvnDepthStencilStateSetDepthFunc", DepthStencilStateSetDepthFunc);
    NVN_FN("nvnDepthStencilStateSetStencilTestEnable", DepthStencilStateSetStencilTestEnable);
    NVN_FN("nvnDepthStencilStateSetStencilFunc", DepthStencilStateSetStencilFunc);
    NVN_FN("nvnDepthStencilStateSetStencilOp", DepthStencilStateSetStencilOp);

    NVN_FN("nvnPolygonStateSetDefaults", PolygonStateSetDefaults);
    NVN_FN("nvnPolygonStateSetCullFace", PolygonStateSetCullFace);
    NVN_FN("nvnPolygonStateSetFrontFace", PolygonStateSetFrontFace);
    NVN_FN("nvnPolygonStateSetPolygonMode", PolygonStateSetPolygonMode);
    NVN_FN("nvnPolygonStateSetPolygonOffsetEnables", PolygonStateSetPolygonOffsetEnables);

    NVN_FN("nvnMultisampleStateSetDefaults", MultisampleStateSetDefaults);
    NVN_FN("nvnMultisampleStateSetMultisampleEnable", MultisampleStateSetMultisampleEnable);
    NVN_FN("nvnMultisampleStateSetSamples", MultisampleStateSetSamples);
    NVN_FN("nvnMultisampleStateSetAlphaToCoverageEnable", MultisampleStateSetAlphaToCoverageEnable);
    NVN_NOOP("nvnMultisampleStateSetAlphaToCoverageDither");
    NVN_NOOP("nvnMultisampleStateSetRasterSamples");
    NVN_NOOP("nvnMultisampleStateSetSampleLocations");
    NVN_NOOP("nvnMultisampleStateSetSampleLocationsEnable");
    NVN_NOOP("nvnMultisampleStateSetSampleLocationsGridEnable");

    NVN_FN("nvnVertexAttribStateSetDefaults", VertexAttribStateSetDefaults);
    NVN_FN("nvnVertexAttribStateSetFormat", VertexAttribStateSetFormat);
    NVN_FN("nvnVertexAttribStateSetStreamIndex", VertexAttribStateSetStreamIndex);

    NVN_FN("nvnVertexStreamStateSetDefaults", VertexStreamStateSetDefaults);
    NVN_FN("nvnVertexStreamStateSetStride", VertexStreamStateSetStride);
    NVN_FN("nvnVertexStreamStateSetDivisor", VertexStreamStateSetDivisor);

    // ---- CommandBuffer ----
    NVN_FN("nvnCommandBufferInitialize", CommandBufferInitialize);
    NVN_FN("nvnCommandBufferFinalize", CommandBufferFinalize);
    NVN_NOOP("nvnCommandBufferSetDebugLabel");
    NVN_NOOP("nvnCommandBufferSetMemoryCallback");
    NVN_NOOP("nvnCommandBufferSetMemoryCallbackData");
    NVN_NOOP("nvnCommandBufferSetCommandMemoryCallbackEnabled");
    NVN_NOOP("nvnCommandBufferSetControlMemoryCallbackEnabled");
    NVN_NOOP("nvnCommandBufferSetShaderScratchMemory");
    NVN_FN("nvnCommandBufferAddCommandMemory", CommandBufferAddCommandMemory);
    NVN_FN("nvnCommandBufferAddControlMemory", CommandBufferAddControlMemory);
    NVN_FN("nvnCommandBufferGetCommandMemorySize", CommandBufferGetCommandMemorySize);
    NVN_FN("nvnCommandBufferGetCommandMemoryUsed", CommandBufferGetCommandMemoryUsed);
    NVN_FN("nvnCommandBufferGetCommandMemoryFree", CommandBufferGetCommandMemoryFree);
    NVN_FN("nvnCommandBufferGetControlMemorySize", CommandBufferGetControlMemorySize);
    NVN_FN("nvnCommandBufferGetControlMemoryUsed", CommandBufferGetControlMemoryUsed);
    NVN_FN("nvnCommandBufferGetControlMemoryFree", CommandBufferGetControlMemoryFree);
    NVN_FN("nvnCommandBufferBeginRecording", CommandBufferBeginRecording);
    NVN_FN("nvnCommandBufferEndRecording", CommandBufferEndRecording);
    NVN_FN("nvnCommandBufferIsRecording", CommandBufferIsRecording);

    NVN_FN("nvnCommandBufferBindProgram", CommandBufferBindProgram);
    NVN_FN("nvnCommandBufferBindBlendState", CommandBufferBindBlendState);
    NVN_FN("nvnCommandBufferBindColorState", CommandBufferBindColorState);
    NVN_FN("nvnCommandBufferBindChannelMaskState", CommandBufferBindChannelMaskState);
    NVN_FN("nvnCommandBufferBindDepthStencilState", CommandBufferBindDepthStencilState);
    NVN_FN("nvnCommandBufferBindPolygonState", CommandBufferBindPolygonState);
    NVN_FN("nvnCommandBufferBindMultisampleState", CommandBufferBindMultisampleState);
    NVN_FN("nvnCommandBufferBindVertexAttribState", CommandBufferBindVertexAttribState);
    NVN_FN("nvnCommandBufferBindVertexStreamState", CommandBufferBindVertexStreamState);
    NVN_FN("nvnCommandBufferBindVertexBuffer", CommandBufferBindVertexBuffer);
    NVN_FN("nvnCommandBufferBindVertexBuffers", CommandBufferBindVertexBuffers);
    NVN_FN("nvnCommandBufferBindUniformBuffer", CommandBufferBindUniformBuffer);
    NVN_FN("nvnCommandBufferBindUniformBuffers", CommandBufferBindUniformBuffers);
    NVN_FN("nvnCommandBufferBindUniformBuffersDeferred", CommandBufferBindUniformBuffersDeferred);
    NVN_FN("nvnCommandBufferBindStorageBuffer", CommandBufferBindStorageBuffer);
    NVN_FN("nvnCommandBufferBindStorageBuffers", CommandBufferBindStorageBuffers);
    NVN_FN("nvnCommandBufferBindStorageBuffersDeferred", CommandBufferBindStorageBuffersDeferred);
    NVN_FN("nvnCommandBufferBindTexture", CommandBufferBindTexture);
    NVN_FN("nvnCommandBufferBindTextures", CommandBufferBindTextures);
    NVN_FN("nvnCommandBufferBindTexturesDeferred", CommandBufferBindTexturesDeferred);
    NVN_FN("nvnCommandBufferBindSeparateTexture", CommandBufferBindSeparateTexture);
    NVN_FN("nvnCommandBufferBindSeparateTextures", CommandBufferBindSeparateTextures);
    NVN_FN("nvnCommandBufferBindSeparateTexturesDeferred", CommandBufferBindSeparateTexturesDeferred);
    NVN_FN("nvnCommandBufferBindSeparateSampler", CommandBufferBindSeparateSampler);
    NVN_FN("nvnCommandBufferBindSeparateSamplers", CommandBufferBindSeparateSamplers);
    NVN_FN("nvnCommandBufferBindSeparateSamplersDeferred", CommandBufferBindSeparateSamplersDeferred);
    NVN_FN("nvnCommandBufferSetTexturePool", CommandBufferSetTexturePool);
    NVN_FN("nvnCommandBufferSetSamplerPool", CommandBufferSetSamplerPool);
    NVN_FN("nvnCommandBufferSetRenderTargets", CommandBufferSetRenderTargets);
    NVN_FN("nvnCommandBufferSetViewport", CommandBufferSetViewport);
    NVN_FN("nvnCommandBufferSetViewports", CommandBufferSetViewports);
    NVN_FN("nvnCommandBufferSetViewportSwizzles", CommandBufferSetViewportSwizzles);
    NVN_FN("nvnCommandBufferSetScissor", CommandBufferSetScissor);
    NVN_FN("nvnCommandBufferSetScissors", CommandBufferSetScissors);
    NVN_FN("nvnCommandBufferSetDepthRange", CommandBufferSetDepthRange);
    NVN_FN("nvnCommandBufferSetDepthRanges", CommandBufferSetDepthRanges);
    NVN_FN("nvnCommandBufferClearColor", CommandBufferClearColor);
    NVN_FN("nvnCommandBufferClearColori", CommandBufferClearColor);
    NVN_FN("nvnCommandBufferClearColorui", CommandBufferClearColor);
    NVN_FN("nvnCommandBufferClearTexture", CommandBufferClearTexture);
    NVN_FN("nvnCommandBufferClearTexturei", CommandBufferClearTexturei);
    NVN_FN("nvnCommandBufferClearTextureui", CommandBufferClearTextureui);
    NVN_CUSTOM("nvnCommandBufferClearDepthStencil", {
        d.runtime_.CommandBufferClearDepthStencil(mem, ctx.x[0], GetFloatArg(ctx, 0),
                                                  static_cast<i32>(static_cast<u8>(ctx.x[1])),
                                                  static_cast<i32>(ctx.x[2]), static_cast<i32>(ctx.x[3]));
    });
    NVN_CUSTOM("nvnCommandBufferDrawArrays", {
        d.runtime_.CommandBufferDrawArrays(mem, ctx.x[0], static_cast<i32>(ctx.x[1]),
                                           static_cast<i32>(ctx.x[2]), static_cast<i32>(ctx.x[3]), 0, 1);
    });
    NVN_FN("nvnCommandBufferDrawArraysInstanced", CommandBufferDrawArrays);
    NVN_CUSTOM("nvnCommandBufferDrawElements", {
        d.runtime_.CommandBufferDrawElements(mem, ctx.x[0], static_cast<i32>(ctx.x[1]),
                                             static_cast<i32>(ctx.x[2]), static_cast<i32>(ctx.x[3]), ctx.x[4], 0, 0, 1);
    });
    NVN_CUSTOM("nvnCommandBufferDrawElementsBaseVertex", {
        d.runtime_.CommandBufferDrawElements(mem, ctx.x[0], static_cast<i32>(ctx.x[1]),
                                             static_cast<i32>(ctx.x[2]), static_cast<i32>(ctx.x[3]),
                                             ctx.x[4], static_cast<i32>(ctx.x[5]), 0, 1);
    });
    NVN_FN("nvnCommandBufferDrawElementsInstanced", CommandBufferDrawElements);
    NVN_FN("nvnCommandBufferDispatchCompute", CommandBufferDispatchCompute);
    NVN_FN("nvnCommandBufferCopyBufferToBuffer", CommandBufferCopyBufferToBuffer);
    NVN_FN("nvnCommandBufferCopyBufferToTexture", CommandBufferCopyBufferToTexture);
    NVN_FN("nvnCommandBufferCopyTextureToTexture", CommandBufferCopyTextureToTexture);
    NVN_FN("nvnCommandBufferDownsample", CommandBufferDownsample);
    NVN_FN("nvnCommandBufferDownsampleTextureView", CommandBufferDownsampleTextureView);
    NVN_FN("nvnCommandBufferCopyTextureToBuffer", CommandBufferCopyTextureToBuffer);
    NVN_FN("nvnCommandBufferClearBuffer", CommandBufferClearBuffer);
    NVN_FN("nvnCommandBufferUpdateUniformBuffer", CommandBufferUpdateUniformBuffer);
    NVN_FN("nvnCommandBufferBarrier", CommandBufferBarrier);
    NVN_FN("nvnCommandBufferCallCommands", CommandBufferCallCommands);
    NVN_FN("nvnCommandBufferCopyCommands", CommandBufferCopyCommands);
    NVN_FN("nvnCommandBufferFenceSync", CommandBufferFenceSync);
    NVN_FN("nvnCommandBufferWaitSync", CommandBufferWaitSync);
    NVN_FN("nvnCommandBufferPushDebugGroup", CommandBufferPushDebugGroup);
    NVN_CUSTOM("nvnCommandBufferPushDebugGroupStatic",  { d.runtime_.CommandBufferPushDebugGroup(mem, ctx.x[0], ctx.x[2]); });
    NVN_CUSTOM("nvnCommandBufferPushDebugGroupDynamic", { d.runtime_.CommandBufferPushDebugGroup(mem, ctx.x[0], ctx.x[2]); });
    NVN_FN("nvnCommandBufferPopDebugGroup", CommandBufferPopDebugGroup);
    NVN_FN("nvnCommandBufferPopDebugGroupId", CommandBufferPopDebugGroup);
    NVN_NOOP("nvnCommandBufferDiscardColor");
    NVN_NOOP("nvnCommandBufferDiscardDepthStencil");
    NVN_FN("nvnCommandBufferSetBlendColor", CommandBufferSetBlendColor);
    NVN_NOOP("nvnCommandBufferSetAlphaRef");
    NVN_NOOP("nvnCommandBufferSetLineWidth");
    NVN_NOOP("nvnCommandBufferSetPointSize");
    NVN_FN("nvnCommandBufferSetDepthClamp", CommandBufferSetDepthClamp);
    NVN_FN("nvnCommandBufferSetPolygonOffsetClamp", CommandBufferSetPolygonOffsetClamp);
    NVN_NOOP("nvnCommandBufferSetDepthBounds");
    NVN_FN("nvnCommandBufferSetStencilRef", CommandBufferSetStencilRef);
    NVN_FN("nvnCommandBufferSetStencilValueMask", CommandBufferSetStencilValueMask);
    NVN_FN("nvnCommandBufferSetStencilMask", CommandBufferSetStencilMask);
    NVN_NOOP("nvnCommandBufferSetPrimitiveRestart");
    NVN_FN("nvnCommandBufferSetRasterizerDiscard", CommandBufferSetRasterizerDiscard);
    NVN_FN("nvnCommandBufferSetRenderEnable", CommandBufferSetRenderEnable);
    NVN_FN("nvnCommandBufferSetRenderEnableConditional", CommandBufferSetRenderEnableConditional);
    NVN_FN("nvnCommandBufferReportValue", CommandBufferReportValue);
    NVN_FN("nvnCommandBufferReportCounter", CommandBufferReportCounter);
    NVN_FN("nvnCommandBufferResetCounter", CommandBufferResetCounter);
    NVN_FN("nvnCommandBufferSetCopyRowStride", CommandBufferSetCopyRowStride);
    NVN_FN("nvnCommandBufferSetCopyImageStride", CommandBufferSetCopyImageStride);
    NVN_FN("nvnCommandBufferGetCopyRowStride", CommandBufferGetCopyRowStride);
    NVN_FN("nvnCommandBufferGetCopyImageStride", CommandBufferGetCopyImageStride);

    // ---- Queue ----
    NVN_FN("nvnQueueBuilderSetDevice", QueueBuilderSetDevice);
    NVN_FN("nvnQueueBuilderSetDefaults", QueueBuilderSetDefaults);
    NVN_FN("nvnQueueBuilderSetFlags", QueueBuilderSetFlags);
    NVN_FN("nvnQueueBuilderSetCommandMemorySize", QueueBuilderSetCommandMemorySize);
    NVN_FN("nvnQueueBuilderSetComputeMemorySize", QueueBuilderSetComputeMemorySize);
    NVN_FN("nvnQueueBuilderSetControlMemorySize", QueueBuilderSetControlMemorySize);
    NVN_FN("nvnQueueBuilderSetCommandFlushThreshold", QueueBuilderSetCommandFlushThreshold);
    NVN_FN("nvnQueueBuilderSetQueueMemory", QueueBuilderSetQueueMemory);
    NVN_FN("nvnQueueBuilderSetQueuePriority", QueueBuilderSetQueuePriority);
    NVN_FN("nvnQueueBuilderGetQueueMemorySize", QueueBuilderGetQueueMemorySize);
    NVN_FN("nvnQueueInitialize", QueueInitialize);
    NVN_FN("nvnQueueFinalize", QueueFinalize);
    NVN_NOOP("nvnQueueSetDebugLabel");
    NVN_FN("nvnQueueSubmitCommands", QueueSubmitCommands);
    NVN_FN("nvnQueueFlush", QueueFlush);
    NVN_FN("nvnQueueFinish", QueueFinish);
    NVN_FN("nvnQueuePresentTexture", QueuePresentTexture);
    NVN_FN("nvnQueueFenceSync", QueueFenceSync);
    NVN_FN("nvnQueueWaitSync", QueueWaitSync);
    NVN_RET0("nvnQueueGetError");
    NVN_RET0("nvnQueueGetTotalCommandMemoryUsed");
    NVN_RET0("nvnQueueGetTotalControlMemoryUsed");
    NVN_RET0("nvnQueueGetTotalComputeMemoryUsed");
    NVN_NOOP("nvnQueueResetMemoryUsageCounts");

    // ---- Window ----
    NVN_FN("nvnWindowBuilderSetDevice", WindowBuilderSetDevice);
    NVN_FN("nvnWindowBuilderSetDefaults", WindowBuilderSetDefaults);
    NVN_FN("nvnWindowBuilderSetNativeWindow", WindowBuilderSetNativeWindow);
    NVN_FN("nvnWindowBuilderSetTextures", WindowBuilderSetTextures);
    NVN_FN("nvnWindowBuilderSetPresentInterval", WindowBuilderSetPresentInterval);
    NVN_FN("nvnWindowBuilderSetNumActiveTextures", WindowBuilderSetNumActiveTextures);
    NVN_FN("nvnWindowInitialize", WindowInitialize);
    NVN_FN("nvnWindowFinalize", WindowFinalize);
    NVN_NOOP("nvnWindowSetDebugLabel");
    NVN_FN("nvnWindowAcquireTexture", WindowAcquireTexture);
    NVN_FN("nvnWindowSetCrop", WindowSetCrop);
    NVN_FN("nvnWindowGetCrop", WindowGetCrop);
    NVN_FN("nvnWindowSetPresentInterval", WindowSetPresentInterval);
    NVN_FN("nvnWindowGetPresentInterval", WindowGetPresentInterval);
    NVN_FN("nvnWindowGetNumTextures", WindowGetNumTextures);
    NVN_FN("nvnWindowGetNumActiveTextures", WindowGetNumActiveTextures);
    NVN_FN("nvnWindowSetNumActiveTextures", WindowSetNumActiveTextures);
    NVN_FN("nvnWindowGetNativeWindow", WindowGetNativeWindow);

    // ---- Sync & Event ----
    NVN_NOOP("nvnDeviceApplyDeferredFinalizes");
    // Legacy NVN 53 API: nvnQueueAcquireTexture(NVNqueue* queue, NVNwindow* window, int* textureIndex)
    NVN_CUSTOM("nvnQueueAcquireTexture", {
        ctx.x[0] = static_cast<u32>(d.runtime_.WindowAcquireTexture(mem, ctx.x[1], 0, ctx.x[2]));
    });
    NVN_FN("nvnSyncInitialize", SyncInitialize);
    NVN_FN("nvnSyncFinalize", SyncFinalize);
    NVN_NOOP("nvnSyncSetDebugLabel");
    NVN_FN("nvnSyncWait", SyncWait);

    NVN_FN("nvnEventBuilderSetDefaults", EventBuilderSetDefaults);
    NVN_FN("nvnEventBuilderSetStorage", EventBuilderSetStorage);
    NVN_FN("nvnEventInitialize", EventInitialize);
    NVN_FN("nvnEventFinalize", EventFinalize);
    NVN_FN("nvnEventGetValue", EventGetValue);
    NVN_FN("nvnEventSignal", EventSignal);
    NVN_FN("nvnEventGetMemoryPool", EventGetMemoryPool);
    NVN_FN("nvnEventGetMemoryOffset", EventGetMemoryOffset);

    // Register any remaining canonical NVN exports from the 535-entry table as safe stubs
    // so nvnDeviceGetProcAddress never returns NULL for valid NVN symbols.
    for (const auto& exp : interpose::kNvnExports) {
        if (name_to_index_.find(exp.name) == name_to_index_.end()) {
            Register(exp.name, exp.return_type == interpose::AbiType::Void ? &NoopHandler : &RetZeroHandler,
                     NvnCallScope::Stateless);
        }
    }

    // Register private NVX extensions AFTER the 535-entry canonical table so existing hook IDs never shift.
    NVN_FN("nvnMemoryPoolBuilderSetNativeHandleNVX", MemoryPoolBuilderSetNativeHandleNVX);
    NVN_FN("nvnMemoryPoolBuilderGetNativeHandleNVX", MemoryPoolBuilderGetNativeHandleNVX);
    NVN_FN("nvnMemoryPoolGetNativeHandleNVX", MemoryPoolGetNativeHandleNVX);
    NVN_FN("nvnSyncInitializeFromNvRmSyncNVX", SyncInitializeFromNvRmSyncNVX);
    NVN_FN("nvnSyncGetNvRmSyncNVX", SyncGetNvRmSyncNVX);
    NVN_FN("nvnSyncGetSyncpointsCountNVX", SyncGetSyncpointsCountNVX);
    NVN_FN("nvnSyncGetSyncpointsNVX", SyncGetSyncpointsNVX);
    NVN_FN("nvnSyncSetSyncpointsNVX", SyncSetSyncpointsNVX);

#undef NVN_CUSTOM
#undef NVN_FIELD
#undef NVN_RET1
#undef NVN_RET0
#undef NVN_NOOP
#undef NVN_FN
}

}  // namespace wasmnx::gpu

extern "C" {

void* wasmnx_gpu_create() {
    return new wasmnx::gpu::NvnDispatcher();
}

void wasmnx_gpu_destroy(void* dispatcher) {
    delete static_cast<wasmnx::gpu::NvnDispatcher*>(dispatcher);
}

wasmnx::VAddr wasmnx_gpu_get_proc_address(void* dispatcher, const char* name) {
    if (!dispatcher || !name) return 0;
    return static_cast<wasmnx::gpu::NvnDispatcher*>(dispatcher)->GetProcAddress(name);
}

int wasmnx_gpu_invoke(void* dispatcher, wasmnx::abi::CpuContext* ctx,
                      wasmnx::gpu::GuestMemCallbacks* mem, wasmnx::u32 hook_id) {
    if (!dispatcher || !ctx || !mem) return 0;
    return static_cast<wasmnx::gpu::NvnDispatcher*>(dispatcher)->Invoke(*ctx, *mem, hook_id) ? 1 : 0;
}

const wasmnx::u8* wasmnx_gpu_cmd_stream_ptr(void* dispatcher) {
    if (!dispatcher) return nullptr;
    return static_cast<wasmnx::gpu::NvnDispatcher*>(dispatcher)->Runtime().CmdWriter().Data();
}

wasmnx::u32 wasmnx_gpu_cmd_stream_size(void* dispatcher) {
    if (!dispatcher) return 0;
    return static_cast<wasmnx::gpu::NvnDispatcher*>(dispatcher)->Runtime().CmdWriter().Size();
}

void wasmnx_gpu_cmd_stream_clear(void* dispatcher) {
    if (!dispatcher) return;
    static_cast<wasmnx::gpu::NvnDispatcher*>(dispatcher)->Runtime().CmdWriter().Reset();
}

}  // extern "C"
