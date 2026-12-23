#include "emit_memory.hpp"

#include <stdexcept>

#include <fmt/format.h>

namespace wasmnx::gpu::wgsl {
namespace {
namespace IR = Shader::IR;
using enum Shader::IR::Opcode;
using fmt::format;

bool IsShared(IR::Opcode op) {
    return (op >= LoadSharedU8 && op <= WriteSharedU128) ||
           (op >= SharedAtomicIAdd32 && op <= SharedAtomicExchange32x2);
}

bool IsAtomic(IR::Opcode op) {
    return (op >= SharedAtomicIAdd32 && op <= SharedAtomicExchange32x2) ||
           (op >= StorageAtomicIAdd32 && op <= StorageAtomicMaxF32x2);
}

bool IsStore(IR::Opcode op) {
    return (op >= WriteSharedU8 && op <= WriteSharedU128) ||
           (op >= WriteStorageU8 && op <= WriteStorage128);
}

unsigned Width(IR::Opcode op) {
    switch (op) {
    case GetCbufU8: case GetCbufS8:
    case LoadStorageU8: case LoadStorageS8: case WriteStorageU8: case WriteStorageS8:
    case LoadSharedU8: case LoadSharedS8: case WriteSharedU8:
        return 8;
    case GetCbufU16: case GetCbufS16:
    case LoadStorageU16: case LoadStorageS16: case WriteStorageU16: case WriteStorageS16:
    case LoadSharedU16: case LoadSharedS16: case WriteSharedU16:
        return 16;
    case GetCbufU32x2:
    case LoadStorage64: case WriteStorage64: case LoadSharedU64: case WriteSharedU64:
        return 64;
    case LoadStorage128: case WriteStorage128: case LoadSharedU128: case WriteSharedU128:
        return 128;
    default:
        return 32;
    }
}

std::string Extract(IR::Opcode op, const std::string& word, const std::string& offset) {
    const auto bits = Width(op);
    if (bits >= 32) {
        return op == GetCbufF32 ? format("bitcast<f32>({})", word) : word;
    }
    const auto shift = format("(({} & {}u) * 8u)", offset, bits == 8 ? 3 : 2);
    switch (op) {
    case GetCbufS8: case GetCbufS16:
    case LoadSharedS8: case LoadSharedS16:
    case LoadStorageS8: case LoadStorageS16:
        return format("bitcast<u32>(extractBits(bitcast<i32>({}), {}, {}u))", word, shift, bits);
    default:
        return format("extractBits({}, {}, {}u)", word, shift, bits);
    }
}

std::string Uniform(const IR::Inst& inst) {
    const auto op = inst.GetOpcode();
    const auto binding = inst.Arg(0);
    const auto offset = inst.Arg(1);
    const auto word = [&](u32 extra) {
        if (!binding.IsImmediate()) {
            return format("read_uniform({}, {} + {}u)", Value(binding), Value(offset), extra);
        }
        if (offset.IsImmediate()) {
            const u32 byte = offset.U32() + extra;
            return format("cb{}[{}u].{}", binding.U32(), byte / 16, "xyzw"[byte / 4 % 4]);
        }
        return format("cb{0}[({1} + {2}u) >> 4u][(({1} + {2}u) >> 2u) & 3u]",
                      binding.U32(), Value(offset), extra);
    };
    if (offset.IsImmediate() && offset.U32() > 65536 - Width(op) / 8) {
        throw std::invalid_argument("Constant buffer offset exceeds 64 KiB");
    }
    if (op == GetCbufU32x2) {
        return format("vec2<u32>({}, {})", word(0), word(4));
    }
    return Extract(op, word(0), Value(offset));
}

// Maxwell has 18 constant buffer banks. Storage buffers own bindings 16 to 31, so the last two banks follow them.
constexpr u32 kCbufBanks = 18;
constexpr u32 kStorageSlots = 16;
constexpr u32 kStorageBinding = 16;

u32 UniformBinding(u32 bank) {
    return bank < kStorageBinding ? bank : bank + kStorageSlots;
}

void DeclareUniforms(const Shader::Info& info, u32 full_size_cbuf_mask, CompiledWgsl& out) {
    out.cbuf_mask = info.constant_buffer_mask | full_size_cbuf_mask;
    if (out.cbuf_mask >> kCbufBanks) {
        throw std::invalid_argument("Constant buffer outside slots 0 to 17");
    }
    std::string cases;
    u32 declared_mask = 0;
    for (const auto& descriptor : info.constant_buffer_descriptors) {
        const auto i = descriptor.index;
        const bool force_full = ((full_size_cbuf_mask >> i) & 1u) != 0u;
        const auto size = force_full ? 65536u : info.constant_buffer_used_sizes.at(i);
        if (descriptor.count != 1 || size == 0 || size > 65536) {
            throw std::invalid_argument("Invalid constant buffer size or count");
        }
        out.wgsl += format("@group(0) @binding({}) var<uniform> cb{}: array<vec4<u32>, {}>;\n",
                           UniformBinding(i), i, (size + 15) / 16);
        declared_mask |= 1u << i;
        if (info.uses_cbuf_indirect) {
            cases += format("    case {0}u: {{ return cb{0}[addr >> 4u][(addr >> 2u) & 3u]; }}\n", i);
        }
    }
    for (u32 i = 0; i < kCbufBanks; ++i) {
        if (((full_size_cbuf_mask & ~declared_mask) >> i) & 1u) {
            out.wgsl += format("@group(0) @binding({}) var<uniform> cb{}: array<vec4<u32>, 4096>;\n",
                               UniformBinding(i), i);
            if (info.uses_cbuf_indirect) {
                cases += format("    case {0}u: {{ return cb{0}[addr >> 4u][(addr >> 2u) & 3u]; }}\n", i);
            }
        }
    }
    if (info.uses_cbuf_indirect) {
        out.wgsl += "fn read_uniform(bank: u32, addr: u32) -> u32 {\n  switch bank {\n" +
                    cases + "    default: { return 0u; }\n  }\n}\n";
    }
}

} // namespace

bool Memory::Handles(IR::Opcode op) {
    return (op >= GetCbufU8 && op <= GetCbufU32x2) ||
           (op >= LoadStorageU8 && op <= WriteSharedU128) || IsAtomic(op);
}

Memory::Buffer& Memory::Target(const IR::Inst& inst) {
    if (IsShared(inst.GetOpcode())) {
        return shared;
    }
    if (!inst.Arg(0).IsImmediate()) {
        throw std::invalid_argument("Dynamic storage descriptor");
    }
    return storage.at(inst.Arg(0).U32());
}

Memory::Memory(const IR::Program& program, CompiledWgsl& out) : globals{out.wgsl} {
    const auto& info = program.info;
    if (info.uses_global_memory) {
        throw std::invalid_argument("Unresolved guest global memory access");
    }

    // NVN compute shaders store user uniform buffer GPU descriptors in c0[0x210..0x30F]
    // (for UBOs past the 8 hardware QMD constant-buffer slots) and storage buffers in
    // c0[0x310..0x40F]. Map read-only compute UBO descriptors directly onto cb{3 + idx}.
    static constexpr u32 kComputeVpcUniformBase = 0x210u;
    u32 compute_vpc_cbuf_mask = 0;

    // IR numbers storage descriptors densely. The command stream still uses
    // the original NVN slot, including holes in the descriptor table.
    for (const auto& desc : info.storage_buffers_descriptors) {
        if (program.stage == Shader::Stage::Compute && desc.cbuf_index == 0 && desc.count == 1 &&
            desc.cbuf_offset >= kComputeVpcUniformBase && desc.cbuf_offset < info.nvn_buffer_base &&
            ((desc.cbuf_offset - kComputeVpcUniformBase) % 16u) == 0u && !desc.is_written) {
            const u32 ubo_idx = (desc.cbuf_offset - kComputeVpcUniformBase) / 16u;
            const u32 bank = ubo_idx + 3u;
            if (bank < kCbufBanks) {
                compute_vpc_cbuf_mask |= 1u << bank;
                storage.push_back({format("cb{}", bank), false, true, bank});
                continue;
            }
        }
        if (desc.cbuf_index != 0 || desc.count != 1 || desc.cbuf_offset < info.nvn_buffer_base) {
            throw std::invalid_argument(format("Storage buffer address in c{}[{:#x}] is outside the NVN table",
                                               desc.cbuf_index, desc.cbuf_offset));
        }
        const u32 relative = desc.cbuf_offset - info.nvn_buffer_base;
        const u32 slot = relative / 16u;
        if ((relative % 16u) != 0u || slot >= kStorageSlots || (out.ssbo_mask & (1u << slot))) {
            throw std::invalid_argument("Expected an NVN storage buffer in slots 0 to 15");
        }
        if (desc.is_written && program.stage == Shader::Stage::VertexB) {
            throw std::invalid_argument("Writable storage in vertex stage");
        }
        out.ssbo_mask |= 1u << slot;
        storage.push_back({format("sb{}", slot), false, false, slot});
    }

    DeclareUniforms(info, compute_vpc_cbuf_mask, out);

    bool uses_shared = false;
    for (const auto* block : program.blocks) {
        for (const auto& inst : *block) {
            const auto op = inst.GetOpcode();
            uses_shared |= IsShared(op);
            // Packed subword writes need a compare/exchange loop to avoid a lost
            // update if another invocation writes a different byte of this word.
            if (IsAtomic(op) || (IsStore(op) && Width(op) < 32)) {
                Target(inst).atomic = true;
            }
        }
    }
    for (size_t i = 0; i < storage.size(); ++i) {
        if (storage[i].is_uniform) {
            continue;
        }
        const auto& desc = info.storage_buffers_descriptors[i];
        globals += format("@group(0) @binding({}) var<storage, {}> {}: array<{}>;\n",
                          kStorageBinding + storage[i].slot, desc.is_written ? "read_write" : "read",
                          storage[i].name, storage[i].atomic ? "atomic<u32>" : "u32");
    }
    if (uses_shared) {
        if (program.stage != Shader::Stage::Compute || !program.shared_memory_size) {
            throw std::invalid_argument("Shared memory requires compute workgroup storage");
        }
        shared_bytes = (program.shared_memory_size + 3) & ~3u;
        globals += format("var<workgroup> scratch: array<{}, {}>;\n",
                          shared.atomic ? "atomic<u32>" : "u32", shared_bytes / 4);
    }
}

// Generate a buffer-specific helper because portable WGSL restricts passing
// pointers into storage arrays to user functions.
std::string Memory::Update(const Buffer& buffer, const IR::Inst& inst, const std::string& offset,
                           const std::string& value, std::string_view replacement) {
    const auto name = format("update_{}_{}", buffer.name, inst.GetOpcode());
    if (helpers.insert(name).second) {
        globals += format(
            "fn {0}(addr: u32, arg: u32) -> u32 {{\n"
            "  let ptr_word = &{1}[addr >> 2u];\n"
            "  var old = atomicLoad(ptr_word);\n"
            "  var wasmnx_cas_iter: u32 = 0u;\n"
            "  loop {{\n"
            "    wasmnx_cas_iter += 1u;\n"
            "    if (wasmnx_cas_iter > 4096u) {{ break; }}\n"
            "    let result = atomicCompareExchangeWeak(ptr_word, old, {2});\n"
            "    if (result.exchanged) {{ break; }}\n"
            "    old = result.old_value;\n"
            "  }}\n"
            "  return old;\n"
            "}}\n", name, buffer.name, replacement);
    }
    return format("{}({}, {})", name, offset, value);
}

std::string Memory::Emit(const IR::Inst& inst) {
    const auto op = inst.GetOpcode();
    if (op >= GetCbufU8 && op <= GetCbufU32x2) {
        return Uniform(inst);
    }
    // Local indices have already been converted to words by the frontend.
    if (op == LoadLocal || op == WriteLocal) {
        const auto word = format("local_mem[{}]", Value(inst.Arg(0)));
        return op == LoadLocal ? word : format("{} = {}", word, Value(inst.Arg(1)));
    }
    const auto& buffer = Target(inst);
    const auto addr_arg = IsShared(op) ? 0u : 1u;
    const auto offset = Value(inst.Arg(addr_arg));
    const auto word = [&](unsigned i) {
        if (buffer.is_uniform) {
            const auto w = i ? format("(({} >> 2u) + {}u)", offset, i) : format("({} >> 2u)", offset);
            return format("{}[{} >> 2u][{} & 3u]", buffer.name, w, w);
        }
        return format("{}[({} >> 2u) + {}u]", buffer.name, offset, i);
    };
    if (IsAtomic(op)) {
        const auto arg = Value(inst.Arg(addr_arg + 1));
        const auto atomic = [&](std::string_view fn) {
            return format("{}(&{}, {})", fn, word(0), arg);
        };
        switch (op) {
        case SharedAtomicIAdd32: case StorageAtomicIAdd32: return atomic("atomicAdd");
        case SharedAtomicUMin32: case StorageAtomicUMin32: return atomic("atomicMin");
        case SharedAtomicUMax32: case StorageAtomicUMax32: return atomic("atomicMax");
        case SharedAtomicAnd32: case StorageAtomicAnd32: return atomic("atomicAnd");
        case SharedAtomicOr32: case StorageAtomicOr32: return atomic("atomicOr");
        case SharedAtomicXor32: case StorageAtomicXor32: return atomic("atomicXor");
        case SharedAtomicExchange32: case StorageAtomicExchange32: return atomic("atomicExchange");
        case SharedAtomicSMin32: case StorageAtomicSMin32:
            return Update(buffer, inst, offset, arg, "select(old, arg, i32(arg) < i32(old))");
        case SharedAtomicSMax32: case StorageAtomicSMax32:
            return Update(buffer, inst, offset, arg, "select(old, arg, i32(arg) > i32(old))");
        case SharedAtomicInc32: case StorageAtomicInc32:
            return Update(buffer, inst, offset, arg, "select(old + 1u, 0u, old >= arg)");
        case SharedAtomicDec32: case StorageAtomicDec32:
            return Update(buffer, inst, offset, arg, "select(old - 1u, arg, old == 0u || old > arg)");
        case StorageAtomicAddF32:
            return format("bitcast<f32>({})", Update(buffer, inst, offset, format("bitcast<u32>({})", arg),
                          "bitcast<u32>(bitcast<f32>(old) + bitcast<f32>(arg))"));
        case StorageAtomicAddF32x2: case StorageAtomicMinF32x2: case StorageAtomicMaxF32x2: {
            const auto expr = op == StorageAtomicAddF32x2 ? "unpack2x16float(old) + unpack2x16float(arg)"
                            : op == StorageAtomicMinF32x2 ? "min(unpack2x16float(old), unpack2x16float(arg))"
                                                         : "max(unpack2x16float(old), unpack2x16float(arg))";
            return Update(buffer, inst, offset, format("pack2x16float({})", arg),
                          format("pack2x16float({})", expr));
        }
        default:
            throw std::invalid_argument(format("Unsupported atomic operation {}", op));
        }
    }

    const auto bits = Width(op);
    if (IsStore(op)) {
        const auto value = Value(inst.Arg(addr_arg + 1));
        if (bits < 32) {
            return Update(buffer, inst, offset, value,
                          format("insertBits(old, arg, (addr & {}u) * 8u, {}u)", bits == 8 ? 3 : 2, bits));
        }
        std::string writes;
        for (u32 i = 0; i < bits / 32; ++i) {
            if (i) {
                writes += "; ";
            }
            const auto lane = bits == 32 ? value : format("{}[{}]", value, i);
            writes += buffer.atomic ? format("atomicStore(&{}, {})", word(i), lane)
                                    : format("{} = {}", word(i), lane);
        }
        return writes;
    }
    const auto read = [&](unsigned i) {
        return buffer.atomic ? format("atomicLoad(&{})", word(i)) : word(i);
    };
    if (bits == 128) {
        return format("vec4<u32>({}, {}, {}, {})", read(0), read(1), read(2), read(3));
    }
    if (bits == 64) {
        return format("vec2<u32>({}, {})", read(0), read(1));
    }
    return Extract(op, read(0), offset);
}

} // namespace wasmnx::gpu::wgsl
