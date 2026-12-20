#include "runtime/process_loader.hpp"

#include <algorithm>

namespace wasmnx::runtime {

namespace {

inline u64 AlignUpPage(u64 v) {
    return (v + abi::kPageMask) & ~abi::kPageMask;
}

}  // namespace

Result ProcessLoader::LoadNsos(HorizonKernel& kernel,
                               const std::vector<fs::LoadedNso>& nsos,
                               LoadedProcessInfo& out_info,
                               u64 stack_size) {
    out_info = {};
    if (nsos.empty()) return svc_result::kInvalidArgument;

    GuestMemory& mem = kernel.Memory();
    VAddr next_base = abi::kCodeRegionBase;

    for (const auto& nso : nsos) {
        const auto& hdr = nso.header;
        u64 text_end = AlignUpPage(static_cast<u64>(hdr.text.memory_offset) + hdr.text.decompressed_size);
        u64 ro_start = static_cast<u64>(hdr.ro.memory_offset);
        u64 ro_end   = AlignUpPage(ro_start + hdr.ro.decompressed_size);
        u64 data_start = static_cast<u64>(hdr.data.memory_offset);
        u64 data_bss_end = AlignUpPage(data_start + hdr.data.decompressed_size + nso.bss_size);

        u64 module_size = std::max({text_end, ro_end, data_bss_end});
        if (module_size == 0) continue;

        VAddr base = next_base;
        u64 text_va = base + hdr.text.memory_offset;
        u64 text_map_sz = AlignUpPage(hdr.text.decompressed_size);
        u64 ro_va = base + ro_start;
        u64 ro_map_sz = AlignUpPage(hdr.ro.decompressed_size);
        u64 data_va = base + data_start;
        u64 data_map_sz = AlignUpPage(hdr.data.decompressed_size + nso.bss_size);

        // Map & populate text (Code, RX)
        if (text_map_sz > 0) {
            Result r = mem.MapPages(text_va, text_map_sz, MemoryState::Code, MemoryPermission::ReadWrite);
            if (r.IsFailure()) return r;
            if (!nso.text.empty() && !mem.WriteBytes(text_va, nso.text.data(), nso.text.size())) {
                return svc_result::kInvalidPointer;
            }
            r = mem.SetPermission(text_va, text_map_sz, MemoryPermission::ReadExecute);
            if (r.IsFailure()) return r;
        }

        // Map & populate rodata (Code, R)
        if (ro_map_sz > 0) {
            Result r = mem.MapPages(ro_va, ro_map_sz, MemoryState::Code, MemoryPermission::ReadWrite);
            if (r.IsFailure()) return r;
            if (!nso.ro.empty() && !mem.WriteBytes(ro_va, nso.ro.data(), nso.ro.size())) {
                return svc_result::kInvalidPointer;
            }
            r = mem.SetPermission(ro_va, ro_map_sz, MemoryPermission::Read);
            if (r.IsFailure()) return r;
        }

        // Map & populate data + demand-zero bss (CodeData, RW)
        if (data_map_sz > 0) {
            const u64 data_only_sz = AlignUpPage(hdr.data.decompressed_size);
            const u64 bss_tail_sz = (data_map_sz > data_only_sz) ? (data_map_sz - data_only_sz) : 0;
            if (data_only_sz > 0) {
                Result r = mem.MapPages(data_va, data_only_sz, MemoryState::CodeData, MemoryPermission::ReadWrite);
                if (r.IsFailure()) return r;
                if (!nso.data.empty() && !mem.WriteBytes(data_va, nso.data.data(), nso.data.size())) {
                    return svc_result::kInvalidPointer;
                }
            }
            if (bss_tail_sz > 0) {
                Result r = mem.MapDemandZeroPages(data_va + data_only_sz, bss_tail_sz,
                                                  MemoryState::CodeData, MemoryPermission::ReadWrite);
                if (r.IsFailure()) return r;
            }
        }

        LoadedModuleLayout layout{};
        layout.name = nso.name;
        layout.base_va = base;
        layout.total_size = module_size;
        layout.text_va = text_va;
        layout.text_size = text_map_sz;
        layout.ro_va = ro_va;
        layout.ro_size = ro_map_sz;
        layout.data_va = data_va;
        layout.data_size = AlignUpPage(hdr.data.decompressed_size);
        layout.bss_va = data_va + hdr.data.decompressed_size;
        layout.bss_size = nso.bss_size;
        out_info.modules.push_back(std::move(layout));

        // Advance to next module with 1 unmapped guard page between NSOs
        next_base = AlignUpPage(base + module_size) + abi::kPageSize;
    }

    if (out_info.modules.empty()) return svc_result::kInvalidState;

    // Map main thread stack in kStackRegionBase
    u64 aligned_stack = AlignUpPage(std::max<u64>(stack_size, abi::kPageSize * 16));
    VAddr stack_base = abi::kStackRegionBase + abi::kPageSize;  // leave guard page at bottom
    Result r = mem.MapPages(stack_base, aligned_stack, MemoryState::Stack, MemoryPermission::ReadWrite);
    if (r.IsFailure()) return r;

    out_info.program_id = kernel.Process().ProgramId();
    out_info.entry_pc = out_info.modules.front().base_va;
    out_info.stack_base = stack_base;
    out_info.stack_size = aligned_stack;

    // Create main thread (entry = rtld/main base_va, arg = 0, stack_top = stack_base + aligned_stack)
    r = kernel.CreateThread(out_info.entry_pc, 0, stack_base + aligned_stack, 44, 0,
                            out_info.main_thread_handle, &out_info.main_thread);
    if (r.IsFailure()) return r;
    if (out_info.main_thread) {
        out_info.main_thread->SetState(ThreadState::Running);
    }

    return svc_result::kSuccess;
}

Result ProcessLoader::LoadNsp(HorizonKernel& kernel,
                              HorizonServices& services,
                              const fs::NspPackage& nsp,
                              LoadedProcessInfo& out_info,
                              u64 stack_size) {
    if (!nsp.IsOpen()) return svc_result::kInvalidArgument;

    kernel.Process().SetProgramId(nsp.ProgramId());

    std::vector<fs::LoadedNso> nsos;
    if (!nsp.LoadExeFsNsos(nsos)) {
        return fs_result::kDataCorrupted;
    }

    if (auto romfs_st = nsp.OpenRomFsStorage()) {
        services.MountRomFs(std::move(romfs_st));
    }

    return LoadNsos(kernel, nsos, out_info, stack_size);
}

}  // namespace wasmnx::runtime
