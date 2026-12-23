#include "recompiler/reg_flow.hpp"

#include <algorithm>

#include "dynarmic/frontend/A64/a64_location_descriptor.h"
#include "dynarmic/frontend/A64/a64_types.h"
#include "dynarmic/ir/microinstruction.h"
#include "dynarmic/ir/opcodes.h"
#include "dynarmic/ir/terminal.h"

namespace wasmnx::recompiler {

namespace {

using IROp = Dynarmic::IR::Opcode;
namespace Term = Dynarmic::IR::Term;

void CollectExits(const LiftedFunction& fn, const Dynarmic::IR::Terminal& term, BlockExits& out) {
    std::visit(
        [&](const auto& t) {
            using T = std::decay_t<decltype(t)>;
            if constexpr (std::is_same_v<T, Term::LinkBlock> || std::is_same_v<T, Term::LinkBlockFast>) {
                const auto it = fn.pc_to_block.find(Dynarmic::A64::LocationDescriptor{t.next}.PC());
                if (it == fn.pc_to_block.end()) {
                    out.leaves = true;
                } else {
                    out.succ.push_back(it->second);
                }
            } else if constexpr (std::is_same_v<T, Term::RecursiveWrapper<Term::If>> ||
                                 std::is_same_v<T, Term::RecursiveWrapper<Term::CheckBit>>) {
                if constexpr (std::is_same_v<T, Term::RecursiveWrapper<Term::If>>) out.reads_flags = true;
                CollectExits(fn, t->then_, out);
                CollectExits(fn, t->else_, out);
            } else if constexpr (std::is_same_v<T, Term::RecursiveWrapper<Term::CheckHalt>>) {
                out.leaves = true;
                CollectExits(fn, t->else_, out);
            } else {
                out.leaves = true;
            }
        },
        term);
}

struct Summary {
    RegSet read_first = 0;     // Read before any write
    RegSet written = 0;
    RegSet touched = 0;
    bool clobbers = false;     // Locals are stale after the block
    bool reads_flags = false;  // Before any write
    bool writes_flags = false;
};

Summary Summarize(const LiftedBlock& lb, const BlockExits& exits) {
    Summary out;
    out.clobbers = exits.calls;
    for (const auto& inst : *lb.ir_block) {
        const RegAccess access = GetRegAccess(inst);
        switch (access.kind) {
        case RegAccess::Kind::Read:
            if (!(out.written & RegBit(access.reg))) out.read_first |= RegBit(access.reg);
            out.touched |= RegBit(access.reg);
            break;
        case RegAccess::Kind::Write:
            out.written |= RegBit(access.reg);
            out.touched |= RegBit(access.reg);
            break;
        case RegAccess::Kind::Clobber:
            out.clobbers = true;
            break;
        case RegAccess::Kind::None:
            break;
        }
        switch (inst.GetOpcode()) {
        case IROp::A64SetNZCV:
        case IROp::A64SetNZCVRaw:
            out.writes_flags = true;
            break;
        case IROp::A64GetCFlag:
        case IROp::A64GetNZCVRaw:
        case IROp::ConditionalSelect32:
        case IROp::ConditionalSelect64:
        case IROp::ConditionalSelectNZCV:
            if (!out.writes_flags) out.reads_flags = true;
            break;
        default:
            break;
        }
    }
    if (exits.reads_flags && !out.writes_flags) out.reads_flags = true;
    return out;
}

}  // namespace

RegAccess GetRegAccess(const Dynarmic::IR::Inst& inst) {
    using Kind = RegAccess::Kind;
    const auto gpr = [&](Kind kind) {
        const u32 r = static_cast<u32>(Dynarmic::A64::RegNumber(inst.GetArg(0).GetA64RegRef()));
        return r == 31 ? RegAccess{} : RegAccess{kind, r};
    };
    const auto vec = [&](Kind kind) {
        return RegAccess{kind, kRegV0 + static_cast<u32>(Dynarmic::A64::VecNumber(inst.GetArg(0).GetA64VecRef()))};
    };
    switch (inst.GetOpcode()) {
    case IROp::A64GetW:
    case IROp::A64GetX:
        return gpr(Kind::Read);
    case IROp::A64SetW:
    case IROp::A64SetX:
        return gpr(Kind::Write);
    case IROp::A64GetS:
    case IROp::A64GetD:
    case IROp::A64GetQ:
        return vec(Kind::Read);
    case IROp::A64SetS:
    case IROp::A64SetD:
    case IROp::A64SetQ:
        return vec(Kind::Write);
    case IROp::A64GetSP:
        return {Kind::Read, kRegSp};
    case IROp::A64SetSP:
        return {Kind::Write, kRegSp};
    case IROp::A64CallSupervisor:
    case IROp::A64ExceptionRaised:
        return {Kind::Clobber, 0};
    default:
        return {};
    }
}

BlockExits GetBlockExits(const LiftedFunction& fn, u32 block) {
    const LiftedBlock& lb = fn.blocks[block];
    BlockExits out;
    const auto continue_at = [&](VAddr pc) {
        const auto it = fn.pc_to_block.find(pc);
        if (it != fn.pc_to_block.end()) out.succ.push_back(it->second);
    };
    if (lb.is_svc) {
        out.calls = out.leaves = true;
        continue_at(lb.has_push_rsb ? lb.rsb_return_pc : lb.end_pc);
    } else if (lb.is_isb_or_fpcr) {
        continue_at(lb.end_pc);
        out.leaves = out.succ.empty();
    } else if (lb.has_push_rsb) {
        out.calls = out.leaves = true;
        continue_at(lb.rsb_return_pc);
    } else {
        CollectExits(fn, lb.ir_block->GetTerminal(), out);
        for (VAddr target : lb.br_targets) continue_at(target);
    }
    return out;
}

std::vector<BlockFlow> AnalyzeRegFlow(const LiftedFunction& fn, const std::vector<BlockExits>& exits,
                                      const ControlLayout& layout, bool yields) {
    const u32 count = static_cast<u32>(layout.order.size());
    const u32 num_nodes = static_cast<u32>(layout.succ.size());
    std::vector<Summary> sums(num_nodes);
    std::vector<BlockFlow> flow(num_nodes);
    std::vector<u8> yields_after(num_nodes, 0);
    for (u32 node : layout.order) {
        if (node >= layout.num_blocks) continue;
        sums[node] = Summarize(fn.blocks[node], exits[node]);
        if (yields && fn.blocks[node].is_br) yields_after[node] = 1;
        for (u32 next : exits[node].succ) {
            if (yields && fn.blocks[next].pc <= fn.blocks[node].pc) yields_after[node] = 1;
        }
    }

    // Backwards: which locals are read again, and is NZCV
    std::vector<RegSet> live_in(num_nodes, 0);
    std::vector<u8> flags_in(num_nodes, 0);
    for (bool changed = true; changed;) {
        changed = false;
        for (u32 pos = count; pos-- > 0;) {
            const u32 node = layout.order[pos];
            const Summary& sum = sums[node];
            const bool is_block = node < layout.num_blocks;
            RegSet live = 0;
            bool flags = is_block && exits[node].leaves && fn.returns_flags;
            for (u32 next : layout.succ[node]) {
                live |= live_in[next];
                flags |= flags_in[next] != 0;
            }
            if (sum.clobbers) live = 0;
            flow[node].live_out = live;
            flow[node].flags_live_out = flags;
            live = (live & ~sum.written) | sum.read_first;
            flags = sum.reads_flags || (flags && !sum.writes_flags);
            if (live != live_in[node] || flags != (flags_in[node] != 0)) {
                live_in[node] = live;
                flags_in[node] = flags;
                changed = true;
            }
        }
    }

    // A loop without calls can keep what it reads in locals for all of its iterations
    std::vector<u32> loop_end(num_nodes, 0);
    for (const auto& scope : layout.scopes) {
        if (!scope.is_loop) continue;
        RegSet read = 0;
        bool clobbers = false;
        for (u32 pos = scope.begin; pos < scope.end; ++pos) {
            read |= sums[layout.order[pos]].read_first;
            clobbers |= sums[layout.order[pos]].clobbers;
        }
        loop_end[scope.target] = scope.end;
        if (!clobbers) flow[scope.target].preload = live_in[scope.target] & read;
    }
    const auto enters_loop = [&](u32 from, u32 header) {
        const u32 pos = layout.position[from];
        return loop_end[header] != 0 && (pos < layout.position[header] || pos >= loop_end[header]);
    };

    // Forwards: what every way into a block has left in locals
    std::vector<RegSet> cached_out(num_nodes, kAllRegs);
    std::vector<std::vector<u32>> preds(num_nodes);
    for (u32 node : layout.order) {
        for (u32 next : layout.succ[node]) preds[next].push_back(node);
    }
    std::vector<RegSet> from_outside(num_nodes, kAllRegs);  // Loop headers: cached before the preload
    from_outside[layout.order[0]] = 0;
    for (bool changed = true; changed;) {
        changed = false;
        for (u32 node : layout.order) {
            RegSet cached = kAllRegs;
            RegSet outside = node == layout.order[0] ? 0 : kAllRegs;
            for (u32 pred : preds[node]) {
                if (enters_loop(pred, node)) {
                    outside &= cached_out[pred];
                } else {
                    cached &= cached_out[pred];
                }
            }
            if (loop_end[node] != 0 || node == layout.order[0]) cached &= outside | flow[node].preload;
            from_outside[node] = outside;
            flow[node].cached_in = cached | kParamRegs;
            const Summary& sum = sums[node];
            const RegSet out = sum.clobbers ? 0 : cached | sum.touched;
            if (out != cached_out[node]) {
                cached_out[node] = out;
                changed = true;
            }
        }
    }
    for (u32 node : layout.order) flow[node].preload &= ~(from_outside[node] | kParamRegs);

    // Backwards again: which context slots are read. Reads that find a cached value do not count.
    std::vector<RegSet> observed_in(num_nodes, 0);
    for (bool changed = true; changed;) {
        changed = false;
        for (u32 pos = count; pos-- > 0;) {
            const u32 node = layout.order[pos];
            const Summary& sum = sums[node];
            const bool is_block = node < layout.num_blocks;
            RegSet observed = 0;
            if ((is_block && exits[node].leaves) || sum.clobbers || yields_after[node]) observed = kAllRegs;
            for (u32 next : layout.succ[node]) {
                observed |= observed_in[next];
                if (loop_end[next] != 0 && enters_loop(node, next)) observed |= flow[next].preload;
            }
            flow[node].observed_out = observed;
            observed = (observed & ~sum.written) | (sum.read_first & ~flow[node].cached_in);
            if (observed != observed_in[node]) {
                observed_in[node] = observed;
                changed = true;
            }
        }
    }
    return flow;
}

}  // namespace wasmnx::recompiler
