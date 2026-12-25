#pragma once

#include <cstring>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "common/abi.hpp"
#include "common/types.hpp"
#include "gpu/nvn/nvn_mem.hpp"
#include "gpu/nvn/nvn_runtime.hpp"

namespace wasmnx::gpu {

/// What an NVN call may run next to.
enum class NvnCallScope : u8 {
    Stateless,  // Only touches the game's memory
    Recording,  // Only touches its own command buffer
    Shared,     // Touches host objects, also while submitted work is replayed
    Queue,      // Adds to the submitted work
    Idle,       // Needs all submitted work to be done
};

class NvnDispatcher {
public:
    NvnDispatcher();

    // Synthetic guest PC <-> Interpose hook ID conversion
    static constexpr VAddr HookIdToGuestPc(u32 hook_id) {
        return abi::kInterposeRegionBase + static_cast<VAddr>(hook_id) * 4ULL;
    }

    static constexpr u32 GuestPcToHookId(VAddr pc) {
        if (pc < abi::kInterposeRegionBase ||
            pc >= abi::kInterposeRegionBase + abi::kInterposeRegionSize) {
            return 0;
        }
        return static_cast<u32>((pc - abi::kInterposeRegionBase) >> 2);
    }

    // Looks up an NVN export by C symbol name and returns its synthetic guest PC (0 if unknown).
    VAddr GetProcAddress(std::string_view name) const;
    u32   GetHookId(std::string_view name) const;
    std::string_view GetExportName(u32 hook_id) const;
    size_t ExportCount() const { return exports_.size(); }

    // Dispatches an AArch64 guest call to the NVN HLE implementation (AAPCS64).
    // Returns true if hook_id was recognized and handled.
    bool Invoke(abi::CpuContext& ctx, GuestMemCallbacks& mem, u32 hook_id);

    NvnCallScope CallScope(u32 hook_id) const;

    NvnRuntime& Runtime() { return runtime_; }
    const NvnRuntime& Runtime() const { return runtime_; }

    // Drains the serialized binary GpuCmdStream (starting with GpuCmdStreamHeader).
    std::vector<u8> DrainCommandStream() { return runtime_.DrainCommands(); }
    std::vector<u8> DrainCommandStreamBank(u32& out_bank) { return runtime_.DrainCommands(out_bank); }
    void CompleteCommandStreamDrain(u32 bank) { runtime_.CompleteDrain(bank); }

private:
    using HandlerFn = void (*)(NvnDispatcher&, abi::CpuContext&, GuestMemCallbacks&);

    struct ExportEntry {
        std::string_view name;
        u32 hook_id;
        HandlerFn handler;
        NvnCallScope scope;
    };

    void Register(std::string_view name, HandlerFn handler, NvnCallScope scope);
    const ExportEntry* FindExport(u32 hook_id) const;
    void RegisterAllExports();

    static f32 GetFloatArg(const abi::CpuContext& ctx, u32 vreg) {
        f32 val = 0.0f;
        std::memcpy(&val, ctx.v[vreg], sizeof(f32));
        return val;
    }

    static void SetFloatRet(abi::CpuContext& ctx, f32 val) {
        std::memset(ctx.v[0], 0, sizeof(ctx.v[0]));
        std::memcpy(ctx.v[0], &val, sizeof(f32));
    }

    NvnRuntime runtime_;
    std::vector<ExportEntry> exports_;
    std::unordered_map<std::string_view, u32> name_to_index_;
    u32 bootstrap_index_ = 0;
};

}  // namespace wasmnx::gpu

// C / Emscripten WASM64 zero-copy bridge for TypeScript WebGPU executor
extern "C" {
void* wasmnx_gpu_create();
void  wasmnx_gpu_destroy(void* dispatcher);
wasmnx::VAddr wasmnx_gpu_get_proc_address(void* dispatcher, const char* name);
int   wasmnx_gpu_invoke(void* dispatcher, wasmnx::abi::CpuContext* ctx,
                        wasmnx::gpu::GuestMemCallbacks* mem, wasmnx::u32 hook_id);
const wasmnx::u8* wasmnx_gpu_cmd_stream_ptr(void* dispatcher);
wasmnx::u32       wasmnx_gpu_cmd_stream_size(void* dispatcher);
void              wasmnx_gpu_cmd_stream_clear(void* dispatcher);
}
