#pragma once

#include <optional>
#include <span>
#include <string>
#include <vector>

#include "common/abi.hpp"
#include "common/types.hpp"
#include "loader/nso.hpp"
#include "recompiler/cfg.hpp"
#include "recompiler/interpose.hpp"
#include "recompiler/ir_to_wasm.hpp"

namespace wasmnx::recompiler {

struct RecompileOptions {
    VAddr base_vaddr = abi::kCodeRegionBase;
    abi::MemoryMode memory_mode = abi::MemoryMode::PageTable;
    InterposeConfig interpose;
    std::vector<u64> extra_entry_offsets;
    i32 dispatch_base_slot = -1;
    bool export_symbol_names = true;
    bool emit_thin_entry_wrappers = true;
    bool run_optimizations = true;
    bool tail_call_other_modules = true;
    bool embed_metadata_section = true;
    bool compact_metadata = false;
    u32 shard_index = 0;
    u32 shard_count = 1;
};

struct RecompiledFunctionMeta {
    u32 func_index = 0;
    u32 wasm_func_index = 0;
    u64 offset = 0;
    VAddr vaddr = 0;
    std::string export_name;
    std::string dispatch_export;
    std::string symbol_name;
    u32 block_count = 0;
    bool is_interposed = false;
    u32 hook_id = 0;
};

struct RecompileResult {
    bool ok = false;
    std::string error;

    std::vector<u8> wasm_binary;
    std::string metadata_json;
    std::vector<RecompiledFunctionMeta> functions;
    EmitStats stats;

    // Module segment summary (for runtime loading)
    std::string module_name;
    u64 image_size = 0;
    u64 text_offset = 0;
    u64 text_size = 0;
    u64 ro_offset = 0;
    u64 ro_size = 0;
    u64 data_offset = 0;
    u64 data_size = 0;
    u64 bss_offset = 0;
    u64 bss_size = 0;
    std::optional<u64> nvn_bootstrap_loader_offset;
    std::optional<u64> nvn_private0_offset;
    bool static_nvn_detected = false;
};

// Recompile a pre-loaded NSO/ELF/raw module into a WASM64 binary + metadata
RecompileResult RecompileLoadedModule(const loader::LoadedModule& mod,
                                      const RecompileOptions& opts = {});

// Consuming variant: frees mod.image, mod.symbols, and lifted CFG before serializing WASM
// to minimize peak memory on large AAA NSOs.
RecompileResult RecompileLoadedModuleConsume(loader::LoadedModule&& mod,
                                             const RecompileOptions& opts = {});

// Parse & recompile a Nintendo Switch NSO0 binary
RecompileResult RecompileNso(std::span<const u8> nso_bytes,
                             const RecompileOptions& opts = {});

// Parse & recompile a 64-bit AArch64 ELF binary
RecompileResult RecompileElf64(std::span<const u8> elf_bytes,
                               const RecompileOptions& opts = {});

// Recompile a raw buffer of AArch64 machine instructions
RecompileResult RecompileRaw(std::span<const u8> code_bytes,
                             const RecompileOptions& opts = {});

}  // namespace wasmnx::recompiler
