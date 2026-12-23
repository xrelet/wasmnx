#pragma once

#include <span>
#include <vector>

#include "common/types.hpp"

namespace wasmnx::recompiler {

// Order and nesting of the blocks of one function that lets WASM express its control flow with `loop`,
// `block` and `br`. Nodes 0..num_blocks-1 are the blocks. Where a loop has several entries, a dispatcher
// node (num_blocks and up) becomes its only one: jumps to an entry store the block index and go there.
struct ControlLayout {
    static constexpr u32 kNone = ~0u;

    struct Scope {
        u32 begin = 0;
        u32 end = 0;             // One past the last position inside
        u32 target = 0;          // Node a branch to this scope continues at
        bool is_loop = false;
    };

    u32 num_blocks = 0;
    std::vector<u32> order;                      // Position -> node; unreachable blocks are left out
    std::vector<u32> position;                   // Node -> position or kNone
    std::vector<std::vector<u32>> succ;          // Node -> nodes, with dispatchers in between
    std::vector<std::vector<u32>> routers;       // Block -> dispatchers a jump to it goes through, in order
    std::vector<Scope> scopes;                   // Sorted by begin, outermost first

    // The node that a jump from node `from` to `block` has to go to next
    u32 Route(u32 from, u32 block) const;
};

// `succ[b]` lists the blocks that b can continue at, the one that should follow it last. Block 0 is the
// entry. Blocks in `explicit_jumps` reach even the next block with a branch.
ControlLayout BuildControlLayout(std::vector<std::vector<u32>> succ, std::span<const u8> explicit_jumps);

}  // namespace wasmnx::recompiler
