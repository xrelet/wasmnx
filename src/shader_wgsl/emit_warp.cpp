#include "emit_warp.hpp"

#include <stdexcept>

#include <fmt/format.h>

#include "emit_wgsl.hpp"
#include "shader_recompiler/frontend/ir/program.h"

namespace wasmnx::gpu::wgsl {
namespace {
namespace IR = Shader::IR;
using enum Shader::IR::Opcode;
using fmt::format;

struct Shuffle {
    std::string source;
    std::string valid;
};

Shuffle ShuffleSource(const IR::Inst& inst) {
    const auto index = format("({} & 31u)", Value(inst.Arg(1)));
    const auto clamp = Value(inst.Arg(2));
    const auto mask = Value(inst.Arg(3));
    const auto limit = format("((lane & {0}) | ({1} & ~{0}))", mask, clamp);
    std::string source;
    switch (inst.GetOpcode()) {
    case ShuffleIndex: source = format("((lane & {0}) | ({1} & ~{0}))", mask, index); break;
    case ShuffleUp: source = format("(lane - {})", index); break;
    case ShuffleDown: source = format("(lane + {})", index); break;
    case ShuffleButterfly: source = format("(lane ^ {})", index); break;
    default: throw std::invalid_argument("Expected a shuffle for the in-bounds predicate");
    }
    const auto valid = inst.GetOpcode() == ShuffleUp ? format("(i32({}) >= i32({}))", source, limit)
                                                     : format("({} <= {})", source, limit);
    return {source, valid};
}
} // namespace

std::string WarpHelpers(const IR::Program& program, unsigned shared_bytes) {
    const auto& info = program.info;
    if (program.stage != Shader::Stage::Compute) {
        if (info.uses_subgroup_shuffles || info.uses_fswzadd) {
            throw std::invalid_argument("Warp operations outside compute require native subgroups");
        }
        // A warp of one thread: loops over the distinct values of a warp still visit every one.
        return "const thread_id = 0u;\nconst thread_count = 1u;\n"
               "fn ballot(idx: u32, pred: bool) -> u32 { return select(0u, 1u, pred); }\n";
    }
    if (!info.uses_subgroup_shuffles && !info.uses_subgroup_vote) {
        return {};
    }
    const auto [x, y, z] = program.workgroup_size;
    const auto threads = x * y * z;
    if (threads * 4 + shared_bytes > 16384) {
        throw std::invalid_argument("Insufficient workgroup memory for Maxwell warp operations");
    }
    // A second barrier protects outstanding reads when the next instruction
    // reuses the same scratch array. Handle partial final warps explicitly.
    std::string code = format("const thread_count = {}u;\n"
                              "var<workgroup> warp_data: array<u32, thread_count>;\n", threads);
    if (info.uses_subgroup_shuffles) {
        code += R"(fn shuffle(idx: u32, data: u32, source: u32) -> u32 {
  warp_data[idx] = data;
  workgroupBarrier();
  let src = (idx & ~31u) + source;
  let value = warp_data[select(idx, src, src < thread_count)];
  workgroupBarrier();
  return value;
}
)";
    }
    if (info.uses_subgroup_vote) {
        code += R"(fn ballot(idx: u32, pred: bool) -> u32 {
  warp_data[idx] = select(0u, 1u, pred);
  workgroupBarrier();
  let base = idx & ~31u;
  var bits = 0u;
  for (var i = 0u; i < min(32u, thread_count - base); i++) {
    bits |= warp_data[base + i] << i;
  }
  workgroupBarrier();
  return bits;
}
)";
    }
    return code;
}

std::string EmitWarp(const IR::Inst& inst) {
    const auto arg = [&](size_t i) { return Value(inst.Arg(i)); };
    switch (inst.GetOpcode()) {
    case LaneId: return "lane";
    case SubgroupEqMask: return "(1u << lane)";
    case SubgroupLtMask: return "((1u << lane) - 1u)";
    case SubgroupLeMask: return "(0xffffffffu >> (31u - lane))";
    case SubgroupGtMask: return "(~(0xffffffffu >> (31u - lane)))";
    case SubgroupGeMask: return "(0xffffffffu << lane)";
    case SubgroupBallot: return format("ballot(thread_id, {})", arg(0));
    case VoteAll: return format("(ballot(thread_id, !{}) == 0u)", arg(0));
    case VoteAny: return format("(ballot(thread_id, {}) != 0u)", arg(0));
    case VoteEqual:
        return format("(ballot(thread_id, {0}) == select(0u, 0xffffffffu >> "
                      "(32u - min(32u, thread_count - (thread_id & ~31u))), {0}))", arg(0));
    case ShuffleIndex: case ShuffleUp: case ShuffleDown: case ShuffleButterfly: {
        const auto [source, valid] = ShuffleSource(inst);
        return format("shuffle(thread_id, {}, select(lane, {}, {}))", arg(0), source, valid);
    }
    case GetInBoundsFromOp:
        if (const auto* shuffle = inst.Arg(0).TryInstRecursive()) {
            return ShuffleSource(*shuffle).valid;
        }
        break;
    case FSwizzleAdd: {
        const auto index = format("(({} >> ((lane & 3u) * 2u)) & 3u)", arg(2));
        return format("({0} * vec4<f32>(-1, 1, -1, 0)[{2}] + {1} * vec4<f32>(-1, -1, 1, -1)[{2}])",
                      arg(0), arg(1), index);
    }
    default: break;
    }
    throw std::invalid_argument(format("Unsupported warp operation {}", inst.GetOpcode()));
}

} // namespace wasmnx::gpu::wgsl
