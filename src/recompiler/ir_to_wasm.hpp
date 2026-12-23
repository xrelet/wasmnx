#pragma once

#include <functional>
#include <map>
#include <string>
#include <vector>

#include "common/abi.hpp"
#include "common/types.hpp"
#include "recompiler/cfg.hpp"
#include "recompiler/wasm_writer.hpp"

namespace wasmnx::recompiler {

// Canonical import names in module "env" matching abi::HostImport (0..17)
inline constexpr const char* kHostImportNames[static_cast<size_t>(abi::HostImport::Count)] = {
    "svc",             // 0: Svc
    "resolve_pc",      // 1: ResolvePc
    "interpose",       // 2: Interpose
    "mem_read_slow",   // 3: MemReadSlow
    "mem_write_slow",  // 4: MemWriteSlow
    "mem_read_128",    // 5: MemRead128
    "mem_write_128",   // 6: MemWrite128
    "excl_read",       // 7: ExclRead
    "excl_write",      // 8: ExclWrite
    "excl_read_128",   // 9: ExclRead128
    "excl_write_128",  // 10: ExclWrite128
    "excl_clear",      // 11: ExclClear
    "get_cntpct",      // 12: GetCntpct
    "data_cache_op",   // 13: DataCacheOp
    "exception",       // 14: Exception
    "fallback_block",  // 15: FallbackBlock
    "fp_helper",       // 16: FpHelper
    "vec_helper",      // 17: VecHelper
};

struct EmitOptions {
    abi::MemoryMode memory_mode = abi::MemoryMode::PageTable;
    // If >= 0, emit an active Element segment placing guest funcs 0..N-1 into dispatch table at this offset
    i32 dispatch_base_slot = -1;
    // Export symbol names (in addition to canonical "f_<hex_offset>" exports)
    bool export_symbol_names = true;
    // Emit thin (ctx)->() entry wrappers ("f_<hex>") for every guest function.
    // Browser AOT runtime only calls run/call_fn and mv_<hex>, so disabling this halves
    // total WASM functions and exports (big RAM + instantiation speedup on huge NSOs).
    bool emit_thin_entry_wrappers = true;
    // Optional function-range sharding so huge AAA NSOs stay well under V8's 1 GiB single-module
    // WebAssembly.instantiate() limit while cross-shard calls resolve via shared env.dispatch.
    u32 shard_index = 0;
    u32 shard_count = 1;
    // Without this every block reads and writes the CPU context for every register it uses, which tests
    // compare the optimized code with
    bool run_optimizations = true;
    // Without this, calls that may reach another module at the end of a function are plain calls. WebKit
    // before 325568@main can't suspend a stack with a tail call between modules (webkit.org/b/329633).
    bool tail_call_other_modules = true;
};

inline void ComputeShardFuncRange(u32 total_funcs,
                                  u32 shard_index,
                                  u32 shard_count,
                                  u32& out_begin,
                                  u32& out_end) {
    const u32 count = shard_count == 0 ? 1u : shard_count;
    const u32 idx = shard_index >= count ? (count - 1u) : shard_index;
    out_begin = static_cast<u32>((static_cast<u64>(total_funcs) * idx) / count);
    out_end = static_cast<u32>((static_cast<u64>(total_funcs) * (idx + 1u)) / count);
}

struct EmitStats {
    u64 total_functions = 0;
    u64 interposed_functions = 0;
    u64 total_blocks = 0;
    u64 total_ir_insts = 0;
    u64 fp_helper_calls = 0;
    u64 vec_helper_calls = 0;
    std::map<std::string, u64> unimplemented_opcodes;
};

// Emit a complete WebAssembly 64-bit module for all lifted functions in `lifted`.
// Caller may attach extra custom sections before calling writer.Finish().
wasm::ModuleWriter EmitWasmModuleWriter(const LiftedModule& lifted,
                                        const EmitOptions& options,
                                        EmitStats* stats = nullptr);

// Streaming variant: lifts each function on demand via `lift_one`, emits its WASM body,
// and immediately releases its Dynarmic IR blocks to minimize peak memory on huge NSOs.
wasm::ModuleWriter EmitWasmModuleWriterStreaming(LiftedModule& lifted,
                                                 const EmitOptions& options,
                                                 const std::function<void(LiftedFunction&)>& lift_one,
                                                 EmitStats* stats = nullptr);

}  // namespace wasmnx::recompiler
