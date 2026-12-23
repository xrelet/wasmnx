#pragma once

#include <memory>
#include <optional>
#include <span>
#include <string>
#include <unordered_map>
#include <vector>

#include "common/types.hpp"
#include "dynarmic/ir/basic_block.h"
#include "loader/nso.hpp"
#include "recompiler/interpose.hpp"

namespace wasmnx::recompiler {

struct LiftedBlock {
    VAddr pc = 0;
    VAddr end_pc = 0;
    std::unique_ptr<Dynarmic::IR::Block> ir_block;

    // Semantic classification extracted from Dynarmic IR + terminal
    bool has_push_rsb = false;
    VAddr rsb_return_pc = 0;
    bool is_svc = false;
    bool is_isb_or_fpcr = false;
    bool is_br = false;
    std::vector<VAddr> br_targets;  // Every target of a BR through a jump table with a proven bound, else empty
};

struct LiftedFunction {
    u32 func_index = 0;          // 0-based guest function index
    u64 offset = 0;              // Module-relative offset
    VAddr vaddr = 0;             // Full guest virtual address (base_vaddr + offset)
    u64 known_size = 0;          // Size hint from FDE/.dynsym (0 if unknown)
    u64 limit_offset = 0;        // Upper offset bound for jump-table recovery
    std::string symbol_name;     // Empty if unnamed
    std::string export_name;     // Thin (ctx) -> () entry wrapper export (e.g. "f_0")
    std::string dispatch_export; // Direct multi-value (ctx,x0..x3,sp)->(x0..x3,sp) export ("mv_0")

    // Guest range [catch_begin, catch_end) of the function whose C++ landing pads or setjmp calls this
    // code can resume at when a call unwinds (both 0 if it has none)
    VAddr catch_begin = 0;
    VAddr catch_end = 0;

    bool is_interposed = false;
    bool has_loop = false;       // Branches back to one of its own earlier blocks
    bool returns_flags = true;   // A caller may read the NZCV that this function returns with
    u32 hook_id = 0;
    u32 lifted_block_count = 0;  // Preserved after streaming emission releases `blocks`

    // Lifted basic blocks; blocks[0] is ALWAYS the entry block at `vaddr`
    std::vector<LiftedBlock> blocks;
    std::unordered_map<VAddr, u32> pc_to_block;
};

struct LiftedModule {
    VAddr base_vaddr = 0;
    std::vector<LiftedFunction> functions;
    std::unordered_map<VAddr, u32> vaddr_to_func;  // guest VA -> guest func_index (0..N-1)
};

struct CfgOptions {
    VAddr base_vaddr = 0;
    std::vector<u64> extra_entry_offsets;
    bool run_optimizations = true;
    u32 max_blocks_per_function = 65536;
};

// Phase 1: Discover all function entries and populate vaddr_to_func (zero IR allocated)
LiftedModule DiscoverModuleFunctions(const loader::LoadedModule& mod,
                                     const InterposeTable& interpose,
                                     const CfgOptions& options);

// Phase 2: Lift a single discovered function's intra-function CFG into Dynarmic A64 IR
void LiftSingleFunction(const loader::LoadedModule& mod,
                        const LiftedModule& module_meta,
                        LiftedFunction& fn,
                        const CfgOptions& options);

// Recover function entries and lift all intra-function CFGs into Dynarmic A64 IR
LiftedModule RecoverAndLiftCfg(const loader::LoadedModule& mod,
                               const InterposeTable& interpose,
                               const CfgOptions& options);

}  // namespace wasmnx::recompiler
