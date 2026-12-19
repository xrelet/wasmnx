#pragma once

#include <string>
#include <vector>

#include "common/abi.hpp"
#include "common/types.hpp"
#include "runtime/fs/nsp.hpp"
#include "runtime/kernel/kernel.hpp"
#include "runtime/services/services.hpp"

namespace wasmnx::runtime {

struct LoadedModuleLayout {
    std::string name;
    VAddr base_va = 0;
    u64 total_size = 0;
    VAddr text_va = 0;
    u64 text_size = 0;
    VAddr ro_va = 0;
    u64 ro_size = 0;
    VAddr data_va = 0;
    u64 data_size = 0;
    VAddr bss_va = 0;
    u64 bss_size = 0;
};

struct LoadedProcessInfo {
    u64 program_id = 0;
    VAddr entry_pc = 0;
    VAddr stack_base = 0;
    u64 stack_size = 0;
    Handle main_thread_handle = kInvalidHandle;
    std::shared_ptr<KThread> main_thread;
    std::vector<LoadedModuleLayout> modules;
};

class ProcessLoader {
public:
    static constexpr u64 kDefaultMainStackSize = 2ULL * 1024 * 1024;  // 2 MiB

    // Map NSOs into GuestMemory (kCodeRegionBase..), allocate main stack & create main thread
    static Result LoadNsos(HorizonKernel& kernel,
                           const std::vector<fs::LoadedNso>& nsos,
                           LoadedProcessInfo& out_info,
                           u64 stack_size = kDefaultMainStackSize);

    // Load full NSP package (ExeFS NSOs + RomFS mount + ProgramId)
    static Result LoadNsp(HorizonKernel& kernel,
                          HorizonServices& services,
                          const fs::NspPackage& nsp,
                          LoadedProcessInfo& out_info,
                          u64 stack_size = kDefaultMainStackSize);
};

}  // namespace wasmnx::runtime
