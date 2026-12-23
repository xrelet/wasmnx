#include "emit_wgsl.hpp"

#include <bit>
#include <cmath>
#include <stdexcept>
#include <unordered_map>

#include <fmt/format.h>

#include "emit_alu.hpp"
#include "emit_memory.hpp"
#include "emit_texture.hpp"
#include "emit_warp.hpp"

namespace wasmnx::gpu::wgsl {
namespace {
namespace IR = Shader::IR;
using Shader::Stage;
using IR::Attribute;
using IR::Inst;
using IR::Opcode;
using Node = IR::AbstractSyntaxNode;
using fmt::format;

// Private variable that is always zero, for values that must not be constant expressions
constexpr std::string_view kRuntimeZero = "wasmnx_zero";

std::string Name(const Inst& inst) {
    return format("v{}", inst.Definition<u32>());
}

std::string_view TypeName(IR::Type type) {
    using enum IR::Type;
    switch (type) {
    case U1: return "bool";
    case U8: case U16: case U32: return "u32";
    case F32: return "f32";
    case U64: case U32x2: return "vec2<u32>";
    case U32x3: return "vec3<u32>";
    case U32x4: return "vec4<u32>";
    case F32x2: return "vec2<f32>";
    case F32x3: return "vec3<f32>";
    case F32x4: return "vec4<f32>";
    default: throw std::invalid_argument(format("Cannot represent IR type {} in WGSL", type));
    }
}

std::string_view Interpolation(Shader::Interpolation interpolation) {
    switch (interpolation) {
    case Shader::Interpolation::Flat: return "@interpolate(flat) ";
    case Shader::Interpolation::NoPerspective: return "@interpolate(linear) ";
    default: return "";
    }
}

bool IsPosition(Attribute a) {
    return a >= Attribute::PositionX && a <= Attribute::PositionW;
}

std::string ReadAttribute(Attribute attr, bool integer, Stage stage) {
    std::string source;
    bool integral = false;
    if (IR::IsGeneric(attr) && stage != Stage::Compute) {
        source = format("attr{}.{}", IR::GenericAttributeIndex(attr),
                        "xyzw"[IR::GenericAttributeElement(attr)]);
    } else if (IsPosition(attr) && stage == Stage::Fragment) {
        source = format("frag_pos.{}", "xyzw"[static_cast<u32>(attr) % 4]);
    } else if (attr == Attribute::FrontFace && stage == Stage::Fragment) {
        source = "select(0u, 0xffffffffu, front_facing)";
        integral = true;
    } else if ((attr == Attribute::VertexId || attr == Attribute::InstanceId) &&
               stage == Stage::VertexB) {
        source = attr == Attribute::VertexId ? "vertex_id" : "instance_id";
        integral = true;
    } else {
        throw std::invalid_argument(format("Unsupported input attribute {}", static_cast<u32>(attr)));
    }
    return integer == integral ? source : format("bitcast<{}>({})", integer ? "u32" : "f32", source);
}

std::string WriteAttribute(Attribute attr) {
    if (IR::IsGeneric(attr)) {
        return format("result.attr{}.{}", IR::GenericAttributeIndex(attr),
                      "xyzw"[IR::GenericAttributeElement(attr)]);
    }
    if (IsPosition(attr)) {
        return format("result.position.{}", "xyzw"[static_cast<u32>(attr) % 4]);
    }
    throw std::invalid_argument(format("Unsupported output attribute {}", static_cast<u32>(attr)));
}

class Emitter {
public:
    Emitter(IR::Program& program, const MaxwellShaderOptions& options)
        : program{program}, info{program.info}, stage{program.stage}, options{options},
          memory{program, out} {}

    CompiledWgsl Run() {
        if (info.requires_layer_emulation) {
            throw std::invalid_argument("Layered rendering requires a geometry stage");
        }
        if (stage == Stage::Fragment && (info.uses_derivatives || !info.texture_descriptors.empty())) {
            // Maxwell permits implicit derivatives in divergent fragment control flow.
            out.wgsl.insert(0, "diagnostic(off, derivative_uniformity);\n");
        }
        DeclareTextures(program, out);
        BeginEntryPoint();
        NumberDefinitions();
        EmitControlFlow();
        if (body.find(kRuntimeZero) != std::string::npos) {
            out.wgsl += format("var<private> {}: u32 = 0u;\n", kRuntimeZero);
        }
        out.wgsl += body;
        out.wgsl += "}\n";
        return std::move(out);
    }

private:
    void Line(const std::string& text) {
        body.append(indent * 2, ' ');
        body += text;
        body += '\n';
    }

    void BeginEntryPoint() {
        std::string annotation;
        std::string params;
        std::string outputs;
        auto input = [&](const std::string& param) {
            if (!params.empty()) {
                params += ", ";
            }
            params += param;
        };
        const bool warp = info.uses_subgroup_vote || info.uses_subgroup_shuffles ||
                          info.uses_subgroup_invocation_id || info.uses_subgroup_mask || info.uses_fswzadd;
        if (warp) {
            out.wgsl += WarpHelpers(program, memory.SharedBytes());
            if (stage == Stage::Compute) input("@builtin(local_invocation_index) thread_id: u32");
        }
        switch (stage) {
        case Stage::VertexB:
            annotation = "@vertex";
            if (info.loads[Attribute::VertexId]) input("@builtin(vertex_index) vertex_id: u32");
            if (info.loads[Attribute::InstanceId]) input("@builtin(instance_index) instance_id: u32");
            outputs = "  @builtin(position) position: vec4<f32>,\n";
            for (u32 i = 0; i < IR::NUM_GENERICS; ++i) {
                if (info.stores.Generic(i)) {
                    outputs += format("  @location({0}) attr{0}: vec4<f32>,\n", i);
                }
            }
            break;
        case Stage::Fragment:
            annotation = "@fragment";
            if (info.loads.AnyComponent(Attribute::PositionX)) {
                input("@builtin(position) frag_pos: vec4<f32>");
            }
            if (info.loads[Attribute::FrontFace]) input("@builtin(front_facing) front_facing: bool");
            if (info.uses_sample_id) input("@builtin(sample_index) sample_id: u32");
            for (u32 i = 0; i < info.stores_frag_color.size(); ++i) {
                if (info.stores_frag_color[i]) {
                    outputs += format("  @location({0}) color{0}: vec4<f32>,\n", i);
                }
            }
            if (info.stores_sample_mask) outputs += "  @builtin(sample_mask) mask: u32,\n";
            if (info.stores_frag_depth) outputs += "  @builtin(frag_depth) depth: f32,\n";
            break;
        case Stage::Compute: {
            const auto [x, y, z] = program.workgroup_size;
            annotation = format("@compute @workgroup_size({}, {}, {})", x, y, z);
            if (info.uses_local_invocation_id) input("@builtin(local_invocation_id) local_id: vec3<u32>");
            if (info.uses_workgroup_id) input("@builtin(workgroup_id) group_id: vec3<u32>");
            break;
        }
        default:
            throw std::invalid_argument("Unsupported WGSL shader stage");
        }
        if (stage != Stage::Compute) {
            for (u32 i = 0; i < IR::NUM_GENERICS; ++i) {
                if (info.loads.Generic(i)) {
                    input(format("@location({0}) {1}attr{0}: vec4<f32>", i,
                                 Interpolation(info.interpolation[i])));
                }
            }
        }
        if (!outputs.empty()) {
            out.wgsl += "struct ShaderOutput {\n" + outputs + "}\n";
        }
        body = format("{}\nfn main({}){} {{\n", annotation, params, outputs.empty() ? "" : " -> ShaderOutput");
        if (warp) {
            Line("let lane = thread_id & 31u;");
        }
        if (!outputs.empty()) {
            Line("var result: ShaderOutput;");
            return_statement = "return result;";
        }
        if (stage == Stage::VertexB) {
            Line("result.position.w = 1.0f;");
        }
        if (info.uses_local_memory) {
            if (program.local_memory_size == 0) {
                throw std::invalid_argument("Local memory access requires a nonzero allocation");
            }
            Line(format("var local_mem: array<u32, {}>;", (program.local_memory_size + 3) / 4));
        }
        if (info.loads_indexed_attributes) {
            Line("var attrs: array<vec4<f32>, 40>;");
            for (u32 i = 0; i < IR::NUM_GENERICS; ++i) {
                if (info.loads.Generic(i)) {
                    Line(format("attrs[{}] = attr{};", i + 8, i));
                }
            }
        }
        // The executor uses automatic pipeline layouts and binds both members
        // of each pair, even for textureLoad and textureDimensions.
        for (u32 i = 0; i < out.texture_count; ++i) {
            // Separate handles can share a texture or sampler variable
            for (const auto name : {format("tex{}", i), format("samp{}", i)}) {
                if (out.wgsl.find(format("var {}:", name)) != std::string::npos) {
                    Line(format("_ = {};", name));
                }
            }
        }
    }

    void NumberDefinitions() {
        std::vector<const IR::Block*> owners{nullptr};
        for (auto* block : program.blocks) {
            for (auto& inst : *block) {
                inst.SetDefinition(static_cast<u32>(owners.size()));
                owners.push_back(block);
            }
        }
        hoisted.resize(owners.size());
        // Only values used in other blocks need function scope. A separate
        // incoming slot for each phi keeps parallel copies (e.g. swaps) intact.
        for (const auto* block : program.blocks) {
            for (const auto& inst : *block) {
                const bool phi = inst.GetOpcode() == Opcode::Phi;
                if (phi) {
                    Line(format("var incoming_{}: {};", Name(inst), TypeName(inst.Type())));
                }
                for (size_t i = 0; i < inst.NumArgs(); ++i) {
                    const auto* use = phi ? inst.PhiBlock(i) : block;
                    const auto arg = inst.Arg(i);
                    if (phi) {
                        incoming[use].emplace_back(&inst, arg);
                    }
                    const auto* source = arg.TryInstRecursive();
                    if (!source) continue;
                    const auto id = source->Definition<u32>();
                    if (owners.at(id) != use && !hoisted[id]) {
                        hoisted[id] = 1;
                        Line(format("var {}: {};", Name(*source), TypeName(source->Type())));
                    }
                }
            }
        }
    }

    void EmitBlock(const IR::Block& block) {
        for (const auto& inst : block) {
            const auto expr = Instruction(inst);
            if (expr.empty()) {
                continue;
            }
            if (inst.Type() == IR::Type::Void) {
                Line(expr + ";");
            } else {
                Line(format("{}{} = {};", hoisted[inst.Definition<u32>()] ? "" : "let ", Name(inst), expr));
            }
        }
        if (const auto it = incoming.find(&block); it != incoming.end()) {
            for (const auto& [phi, arg] : it->second) {
                Line(format("incoming_{} = {};", Name(*phi), Value(arg)));
            }
        }
    }

    void EmitControlFlow() {
        const auto& nodes = program.syntax_list;
        using enum Node::Type;
        for (size_t i = 0; i < nodes.size(); ++i) {
            const auto& node = nodes[i];
            const auto& data = node.data;
            switch (node.type) {
            case Block:
                // The ASL stores a loop's header block just before its Loop
                // node. Its phi assignments run on every trip through the loop.
                if (i + 1 < nodes.size() && nodes[i + 1].type == Loop) {
                    const u32 lid = loop_counter++;
                    Line(format("var wasmnx_loop_{}: u32 = 0u;", lid));
                    Line("loop {");
                    ++indent;
                    Line(format("wasmnx_loop_{0} += 1u; if (wasmnx_loop_{0} > 65536u) {{ break; }}", lid));
                }
                EmitBlock(*data.block);
                break;
            case If:
                Line(format("if ({}) {{", Value(data.if_node.cond)));
                ++indent;
                break;
            case Loop:
                break;
            case Repeat:
                Line(format("if (!{}) {{ break; }}", Value(data.repeat.cond)));
                [[fallthrough]];
            case EndIf:
                --indent;
                Line("}");
                break;
            case Break:
                Line(format("if ({}) {{ break; }}", Value(data.break_node.cond)));
                break;
            case Return:
            case Unreachable:
                conditional_exit |= indent > 1;
                if (stage == Stage::VertexB) {
                    if (options.flip_y) Line("result.position.y = -result.position.y;");
                    if (options.depth_minus_one_to_one) {
                        Line("result.position.z = 0.5f * (result.position.z + result.position.w);");
                    }
                }
                Line(return_statement);
                break;
            }
        }
    }

    std::string Instruction(const Inst& inst);

    IR::Program& program;
    const Shader::Info& info;
    Stage stage;
    const MaxwellShaderOptions& options;
    CompiledWgsl out;
    Memory memory;
    std::vector<u8> hoisted;
    std::unordered_map<const IR::Block*, std::vector<std::pair<const Inst*, IR::Value>>> incoming;
    size_t indent = 1;
    u32 loop_counter = 0;
    bool conditional_exit{};
    std::string body;
    std::string return_statement = "return;";
};

std::string Emitter::Instruction(const Inst& inst) {
    using enum Opcode;
    const auto op = inst.GetOpcode();
    const auto arg = [&](size_t i) { return Value(inst.Arg(i)); };
    // Outside compute a warp is a single thread, with nothing to wait for
    const bool collective = stage == Stage::Compute && ((op >= VoteAll && op <= SubgroupBallot) ||
                                                        (op >= ShuffleIndex && op <= ShuffleButterfly));
    if ((collective || (op >= Barrier && op <= DeviceMemoryBarrier)) &&
        (indent > 1 || conditional_exit)) {
        throw std::invalid_argument("Workgroup synchronization in conditional control flow");
    }
    if ((op >= LaneId && op <= FSwizzleAdd) || op == GetInBoundsFromOp) {
        return EmitWarp(inst);
    }
    if (Memory::Handles(op)) {
        return memory.Emit(inst);
    }
    if (op >= ImageSampleImplicitLod && op <= ImageGradient) {
        return EmitTexture(program, inst);
    }
    switch (op) {
    case Prologue: case Epilogue: case Join: case Void: case Reference:
        return {};
    case Phi:
        return "incoming_" + Name(inst);
    case ConditionRef: case Identity:
        return arg(0);
    case UndefU1: return "false";
    case UndefU8: case UndefU16: case UndefU32: return "0u";
    case UndefU64: return "vec2<u32>(0u)";
    case GetAttribute: case GetAttributeU32:
        return ReadAttribute(inst.Arg(0).Attribute(), op == GetAttributeU32, stage);
    case GetAttributeIndexed:
        return format("attrs[{0} >> 4u][({0} >> 2u) & 3u]", arg(0));
    case SetAttribute:
        if (stage != Stage::VertexB) break;
        return format("{} = {}", WriteAttribute(inst.Arg(0).Attribute()), arg(1));
    case SetFragColor:
        return format("result.color{}.{} = {}", inst.Arg(0).U32(), "xyzw"[inst.Arg(1).U32()], arg(2));
    case SetSampleMask: return "result.mask = " + arg(0);
    case SetFragDepth: return "result.depth = " + arg(0);
    case DemoteToHelperInvocation:
        if (stage == Stage::Fragment) return "discard";
        break;
    case SampleId:
        if (stage == Stage::Fragment) return "sample_id";
        break;
    case IsHelperInvocation:
        // WebGPU can't tell, but it already ignores what helper invocations write
        if (stage == Stage::Fragment) return "false";
        break;
    case LocalInvocationId: case WorkgroupId:
        if (stage == Stage::Compute) return op == LocalInvocationId ? "local_id" : "group_id";
        break;
    case Barrier: case WorkgroupMemoryBarrier: case DeviceMemoryBarrier:
        if (stage == Stage::Compute) {
            return op == DeviceMemoryBarrier ? "storageBarrier()" : "workgroupBarrier()";
        }
        break;
    case GetSparseFromOp: return "true"; // WebGPU textures are fully resident.
    case YDirection: return options.flip_y ? "-1.0f" : "1.0f";
    case ResolutionDownFactor: return "1.0f";
    case IsTextureScaled: case IsImageScaled: return "false";
    case DPdxFine: case DPdyFine: case DPdxCoarse: case DPdyCoarse:
        if (stage != Stage::Fragment) break;
        [[fallthrough]];
    default:
        return EmitAlu(inst);
    }
    throw std::invalid_argument(format("Invalid stage for {}", op));
}

} // namespace

std::string Value(const Shader::IR::Value& value) {
    if (const auto* inst = value.TryInstRecursive()) {
        return Name(*inst);
    }
    const auto v = value.Resolve();
    using enum Shader::IR::Type;
    switch (v.Type()) {
    case U1: return v.U1() ? "true" : "false";
    case U8: return format("{}u", v.U8());
    case U16: return format("{}u", v.U16());
    case U32: return format("{}u", v.U32());
    case U64: return format("vec2<u32>({}u, {}u)", static_cast<u32>(v.U64()), v.U64() >> 32);
    case F32:
        // Preserve the bit pattern, including signed zero and subnormals.
        if (!std::isfinite(v.F32())) {
            // WGSL rejects constant expressions that evaluate to infinity or NaN.
            return format("bitcast<f32>(0x{:08x}u | {})", std::bit_cast<u32>(v.F32()), kRuntimeZero);
        }
        return format("bitcast<f32>(0x{:08x}u)", std::bit_cast<u32>(v.F32()));
    default:
        throw std::invalid_argument(format("Invalid immediate type {}", v.Type()));
    }
}

CompiledWgsl EmitWgsl(Shader::IR::Program& program, const MaxwellShaderOptions& options) {
    return Emitter{program, options}.Run();
}

} // namespace wasmnx::gpu::wgsl
