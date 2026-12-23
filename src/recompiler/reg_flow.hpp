#pragma once

#include <vector>

#include "common/types.hpp"
#include "recompiler/cfg.hpp"
#include "recompiler/structure.hpp"

namespace wasmnx::recompiler {

// Sets of guest registers: bits 0..30 are X0..X30, bit 31 is SP and bits 32..63 are V0..V31
using RegSet = u64;

inline constexpr RegSet kAllRegs = ~RegSet{0};
inline constexpr u32 kRegSp = 31;
inline constexpr u32 kRegV0 = 32;
// X0..X3 and SP travel in WASM parameters and results, so they are always in a local
inline constexpr RegSet kParamRegs = 0xFu | (RegSet{1} << kRegSp);

constexpr RegSet RegBit(u32 reg) { return RegSet{1} << reg; }

// What a block does with the registers it can cache in WASM locals
struct RegAccess {
    enum class Kind : u8 { None, Read, Write, Clobber };
    Kind kind = Kind::None;
    u32 reg = 0;
};
RegAccess GetRegAccess(const Dynarmic::IR::Inst& inst);

// Which registers are worth caching, and which stores to the CPU context are needed, at the ends of a
// block. Everything outside this function sees registers in the context: callees, SVCs, the caller, and
// other threads or the host when a yield check pauses this one.
struct BlockFlow {
    RegSet cached_in = 0;      // A local holds the current value on every way in
    RegSet live_out = 0;       // Read again from its local before anything overwrites it
    RegSet observed_out = kAllRegs;  // The value in the context is read before it is overwritten
    RegSet preload = 0;        // Loop header: to be loaded into locals before the loop
    bool flags_live_out = true;      // NZCV is read before it is overwritten
};

struct BlockExits {
    std::vector<u32> succ;     // Branch target first, then the block that follows
    bool calls = false;        // Ends with BL, BLR or SVC
    bool leaves = false;       // Can return, or continue in another function
    bool reads_flags = false;  // Branches on NZCV
};
BlockExits GetBlockExits(const LiftedFunction& fn, u32 block);

// One entry per block, for the control flow in `layout`. `yields` says if backward branches can yield.
std::vector<BlockFlow> AnalyzeRegFlow(const LiftedFunction& fn, const std::vector<BlockExits>& exits,
                                      const ControlLayout& layout, bool yields);

}  // namespace wasmnx::recompiler
