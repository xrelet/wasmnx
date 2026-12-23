#include "emit_texture.hpp"

#include <algorithm>
#include <bit>
#include <optional>
#include <stdexcept>
#include <string_view>
#include <vector>

#include <fmt/format.h>

#include "emit_wgsl.hpp"
#include "shader_recompiler/frontend/ir/modifiers.h"
#include "shader_recompiler/frontend/ir/program.h"

namespace wasmnx::gpu::wgsl {
namespace {
namespace IR = Shader::IR;
using Shader::TextureDescriptor;
using Shader::TextureType;
using enum Shader::TextureType;
using enum Shader::IR::Opcode;
using fmt::format;

constexpr u32 kMaxTextures = 32;
constexpr u32 kMaxSamplers = 16;  // no WebGPU implementation offers more per stage
constexpr u32 kNoSampler = ~0u;
constexpr u32 kMaxHostSlots = 64;

// Where NVN keeps the handles in the driver constant buffer, 8 bytes per binding.
constexpr u32 kCombinedHandles = 0x20;
constexpr u32 kCombinedCount = 32;
constexpr u32 kSeparateTextureHandles = 0x168;
constexpr u32 kSeparateSamplerHandles = 0x568;
constexpr u32 kSeparateCount = 32;  // the runtime tracks as many separate textures as there are samplers

std::optional<u32> HandleIndex(u32 cbuf, u64 offset, u32 base, u32 count) {
    if ((cbuf != 0u && cbuf != 2u) || offset < base || ((offset - base) & 7u) != 0u) {
        return std::nullopt;
    }
    const u64 index = (offset - base) >> 3u;
    return index < count ? std::optional{static_cast<u32>(index)} : std::nullopt;
}

// A texture and sampler as the shader uses them. Host slot n holds texture binding 2n and sampler binding 2n+1.
struct TextureSlot {
    u32 tex = 0;   // number of the WGSL texture variable
    u32 samp = 0;  // number of the WGSL sampler variable
    u32 tex_host = kMaxHostSlots;
    u32 samp_host = kMaxHostSlots;
    u32 cbuf_offset = 0;
    const TextureDescriptor* desc = nullptr;
};

void ValidateDescriptor(const TextureDescriptor& desc, size_t textures_so_far) {
    if (!desc.count || desc.count > kMaxTextures - textures_so_far) {
        throw std::invalid_argument("Invalid texture count for WebGPU");
    }
    if (desc.shift_left || desc.secondary_shift_left || (desc.has_secondary && desc.count != 1)) {
        throw std::invalid_argument("Shifted or indexed separate texture handles are unsupported");
    }
    if (desc.cbuf_index >= 16 || (desc.cbuf_offset & 3u) || desc.size_shift > 15 ||
        (desc.count > 1 && desc.size_shift < 2)) {
        throw std::invalid_argument("Invalid texture handle bank, offset or stride");
    }
}

// The texture and sampler halves of a split handle are ORed together in either order.
void AssignSeparateHosts(const TextureDescriptor& desc, TextureSlot& slot) {
    const auto texture = [](u32 cbuf, u32 offset) {
        return HandleIndex(cbuf, offset, kSeparateTextureHandles, kSeparateCount);
    };
    const auto sampler = [](u32 cbuf, u32 offset) {
        return HandleIndex(cbuf, offset, kSeparateSamplerHandles, kSeparateCount);
    };
    auto tex = texture(desc.cbuf_index, desc.cbuf_offset);
    auto samp = sampler(desc.secondary_cbuf_index, desc.secondary_cbuf_offset);
    if (!tex || !samp) {
        tex = texture(desc.secondary_cbuf_index, desc.secondary_cbuf_offset);
        samp = sampler(desc.cbuf_index, desc.cbuf_offset);
    }
    if (!tex || !samp) {
        throw std::invalid_argument("Split texture handle outside the separate binding tables");
    }
    slot.tex_host = *tex;
    slot.samp_host = *samp;
}

// Which slots sample through a sampler. Texel fetches and size queries do not.
std::vector<bool> SampledSlots(const Shader::IR::Program& program, size_t slot_count) {
    const auto& descriptors = program.info.texture_descriptors;
    std::vector<bool> sampled(slot_count);
    for (const auto* block : program.blocks) {
        for (const auto& inst : *block) {
            const auto op = inst.GetOpcode();
            if (op < ImageSampleImplicitLod || op > ImageGradient || op == ImageFetch ||
                op == ImageQueryDimensions || op == ImageQueryLod) {
                continue;
            }
            const u32 index = inst.Flags<IR::TextureInstInfo>().descriptor_index.Value();
            u32 base = 0;
            for (u32 i = 0; i < index; ++i) {
                base += descriptors[i].count;
            }
            for (u32 i = 0; i < descriptors[index].count; ++i) {
                sampled[base + i] = true;
            }
        }
    }
    return sampled;
}

// Drops the samplers nothing uses. If that is not enough, the last textures share one of the others.
void LimitSamplers(const Shader::IR::Program& program, std::vector<TextureSlot>& slots) {
    if (slots.size() <= kMaxSamplers) {
        return;
    }
    const auto sampled = SampledSlots(program, slots.size());
    std::vector<u32> kept;
    std::vector<u32> replacement(slots.size(), kNoSampler);
    // Comparison samplers first, since a plain sampler cannot stand in for them
    for (const bool depth : {true, false}) {
        for (u32 i = 0; i < slots.size(); ++i) {
            if (!sampled[i] || slots[i].desc->is_depth != depth) {
                continue;
            }
            auto& target = replacement[slots[i].samp];
            if (target != kNoSampler) {
                continue;
            }
            // Always leaves room for one plain sampler
            if (kept.size() < (depth ? kMaxSamplers - 1 : kMaxSamplers)) {
                target = i;
                kept.push_back(i);
                continue;
            }
            const auto same_kind = [&](u32 k) { return slots[k].desc->is_depth == depth; };
            const auto same_type = [&](u32 k) { return same_kind(k) && slots[k].desc->type == slots[i].desc->type; };
            auto it = std::find_if(kept.rbegin(), kept.rend(), same_type);
            if (it == kept.rend()) {
                it = std::find_if(kept.rbegin(), kept.rend(), same_kind);
            }
            target = *it;
        }
    }
    for (u32 i = 0; i < slots.size(); ++i) {
        slots[i].samp = sampled[i] ? replacement[slots[i].samp] : kNoSampler;
    }
}

std::vector<TextureSlot> ResolveTextureSlots(const Shader::IR::Program& program) {
    const auto& info = program.info;
    std::vector<TextureSlot> slots;
    u32 combined_hosts = 0;
    u32 separate_hosts = 0;
    for (const auto& desc : info.texture_descriptors) {
        ValidateDescriptor(desc, slots.size());
        for (u32 i = 0; i < desc.count; ++i) {
            const auto offset = static_cast<u64>(desc.cbuf_offset) + (i << desc.size_shift);
            if (offset >= 0x10000) {
                throw std::invalid_argument("Texture handle exceeds constant buffer");
            }
            TextureSlot slot{};
            slot.tex = slot.samp = static_cast<u32>(slots.size());
            slot.cbuf_offset = static_cast<u32>(offset);
            slot.desc = &desc;
            if (desc.has_secondary) {
                AssignSeparateHosts(desc, slot);
                separate_hosts |= (1u << slot.tex_host) | (1u << slot.samp_host);
            } else if (const auto combined =
                           HandleIndex(desc.cbuf_index, offset, kCombinedHandles, kCombinedCount);
                       combined && (combined_hosts & (1u << *combined)) == 0u) {
                slot.tex_host = slot.samp_host = *combined;
                combined_hosts |= 1u << *combined;
            } else if (const auto separate =
                           HandleIndex(desc.cbuf_index, offset, kSeparateTextureHandles, kSeparateCount)) {
                // Size queries and texel fetches need no sampler.
                slot.tex_host = slot.samp_host = *separate;
                separate_hosts |= 1u << *separate;
            }
            slots.push_back(slot);
        }
    }
    if ((combined_hosts & separate_hosts) != 0u) {
        throw std::invalid_argument("Combined and separate texture bindings share a slot");
    }
    u64 used_hosts = combined_hosts | separate_hosts;

    for (size_t i = 0; i < slots.size(); ++i) {
        auto& slot = slots[i];
        if (slot.tex_host == kMaxHostSlots) {
            const auto free = static_cast<u32>(std::countr_one(used_hosts));
            slot.tex_host = slot.samp_host = free;
            used_hosts |= 1ULL << free;
            continue;
        }
        // WGSL allows one variable per binding, so repeated halves share the first one's.
        for (size_t j = 0; j < i; ++j) {
            const auto& other = slots[j];
            if (other.tex_host == slot.tex_host) {
                if (other.desc->type != slot.desc->type || other.desc->is_depth != slot.desc->is_depth ||
                    other.desc->is_multisample != slot.desc->is_multisample) {
                    throw std::invalid_argument("Texture binding used with two types");
                }
                slot.tex = other.tex;
            }
            if (other.samp_host == slot.samp_host) {
                if (other.desc->is_depth != slot.desc->is_depth) {
                    throw std::invalid_argument("Sampler binding used with and without comparison");
                }
                slot.samp = other.samp;
            }
        }
    }
    LimitSamplers(program, slots);
    return slots;
}

std::string TextureDeclaration(const TextureDescriptor& desc) {
    if (desc.is_multisample) {
        if (desc.type != Color2D || desc.is_depth) {
            throw std::invalid_argument("Unsupported multisampled texture type");
        }
        return "texture_multisampled_2d<f32>";
    }
    std::string_view dimension;
    switch (desc.type) {
    case Color1D: dimension = "1d"; break;
    case Color2D: dimension = "2d"; break;
    case ColorArray2D: dimension = "2d_array"; break;
    case Color3D: dimension = "3d"; break;
    case ColorCube: dimension = "cube"; break;
    case ColorArrayCube: dimension = "cube_array"; break;
    default:
        throw std::invalid_argument("Unsupported sampled texture dimension");
    }
    if (!desc.is_depth) {
        return format("texture_{}<f32>", dimension);
    }
    if (desc.type == Color1D || desc.type == Color3D) {
        throw std::invalid_argument("Unsupported depth texture dimension");
    }
    return format("texture_depth_{}", dimension);
}

// WGSL requires sample and gather offsets to be constant expressions. Recreate
// the vector from the folded IR components instead of referencing an SSA local.
std::string ConstantOffset(const IR::Value& offset, IR::Opcode expected, size_t first = 0) {
    const auto* vector = offset.TryInstRecursive();
    if (!vector || vector->GetOpcode() != expected) {
        throw std::invalid_argument("Expected a constant vector for texture offset");
    }
    const size_t width = expected == CompositeConstructU32x3 ? 3 : 2;
    std::string result = format(", vec{}<i32>(", width);
    for (size_t i = 0; i < width; ++i) {
        const auto component = vector->Arg(first + i).Resolve();
        if (!component.IsImmediate() || component.Type() != IR::Type::U32) {
            throw std::invalid_argument("Dynamic texture sampling offset");
        }
        const auto value = static_cast<i32>(component.U32());
        if (value < -8 || value > 7) {
            throw std::invalid_argument("Texture sampling offset is outside [-8, 7]");
        }
        result += format("{}{}", i ? ", " : "", value);
    }
    return result + ")";
}

std::string SampleOffset(TextureType type, const IR::Value& offset) {
    if (offset.IsEmpty()) {
        return {};
    }
    if (type != Color2D && type != ColorArray2D && type != Color3D) {
        throw std::invalid_argument("Unsupported sampling offset for texture dimension");
    }
    return ConstantOffset(offset, type == Color3D ? CompositeConstructU32x3 : CompositeConstructU32x2);
}

std::string Dimensions(const TextureDescriptor& desc, const IR::Inst& inst, u32 slot) {
    std::string dims = desc.is_multisample
        ? format("textureDimensions(tex{})", slot)
        : format("textureDimensions(tex{}, {})", slot, Value(inst.Arg(1)));
    switch (desc.type) {
    case Color1D:
        dims += ", 0u, 0u";
        break;
    case ColorArray2D:
    case ColorArrayCube:
        dims += format(", textureNumLayers(tex{})", slot);
        break;
    case Color3D:
        break;
    default:
        dims += ", 0u";
        break;
    }
    std::string mips = "0u";
    if (!inst.Arg(2).U1()) {
        mips = desc.is_multisample ? "1u" : format("textureNumLevels(tex{})", slot);
    }
    return format("vec4<u32>({}, {})", dims, mips);
}

std::string Fetch(const TextureDescriptor& desc, const IR::Inst& inst, u32 slot) {
    if (desc.type == ColorCube || desc.type == ColorArrayCube || desc.is_depth) {
        throw std::invalid_argument("Unsupported texel fetch on cube or comparison texture");
    }
    const auto coord = Value(inst.Arg(1));
    std::string texel = desc.type == ColorArray2D ? coord + ".xy" : coord;
    if (!inst.Arg(2).IsEmpty()) {
        // Fold literal adds here because WGSL rejects overflowing constant
        // expressions. At runtime, unsigned coordinate addition wraps.
        if (desc.type == Color1D && inst.Arg(1).IsImmediate() && inst.Arg(2).IsImmediate()) {
            texel = format("{}u", inst.Arg(1).U32() + inst.Arg(2).U32());
        } else {
            texel += " + " + Value(inst.Arg(2));
        }
    }
    if (desc.type == ColorArray2D) {
        texel += ", " + coord + ".z";
    }
    const bool has_sample_index = !inst.Arg(4).IsEmpty();
    if (desc.is_multisample != has_sample_index) {
        throw std::invalid_argument("Inconsistent multisample texture access");
    }
    const auto index = Value(inst.Arg(desc.is_multisample ? 4 : 3));
    return format("textureLoad(tex{}, {}, {})", slot, texel, index);
}

std::string Sample(const TextureDescriptor& desc, const IR::Inst& inst, const TextureSlot& slot, bool fragment) {
    const auto flags = inst.Flags<IR::TextureInstInfo>();
    const auto op = inst.GetOpcode();
    const bool compare = op == ImageSampleDrefImplicitLod || op == ImageSampleDrefExplicitLod ||
                         op == ImageGatherDref;
    if (desc.is_multisample || desc.is_depth != compare || flags.has_lod_clamp) {
        throw std::invalid_argument("Unsupported texture sampling mode");
    }
    const auto coord = Value(inst.Arg(1));
    std::string args = format("tex{}, samp{}, ", slot.tex, slot.samp);
    if (desc.type == ColorArray2D) {
        args += format("{}.xy, i32({}.z)", coord, coord);
    } else if (desc.type == ColorArrayCube) {
        args += format("{}.xyz, i32({}.w)", coord, coord);
    } else {
        args += coord;
    }
    const auto offset = [&](size_t i) { return SampleOffset(desc.type, inst.Arg(i)); };
    switch (op) {
    case ImageSampleImplicitLod:
        // Maxwell uses mip zero outside the fragment stage.
        if (!fragment) {
            return format("textureSampleLevel({}, 0.0{})", args, offset(3));
        }
        if (flags.has_bias) {
            if (desc.type == Color1D) {
                throw std::invalid_argument("Bias on a 1D texture sample");
            }
            return format("textureSampleBias({}, {}{})", args, Value(inst.Arg(2)), offset(3));
        }
        return format("textureSample({}{})", args, offset(3));
    case ImageSampleExplicitLod:
        return format("textureSampleLevel({}, {}{})", args, Value(inst.Arg(2)), offset(3));
    case ImageSampleDrefImplicitLod:
    case ImageSampleDrefExplicitLod: {
        const auto lod = inst.Arg(3).Resolve();
        const bool zero = lod.IsImmediate() && lod.Type() == IR::Type::F32 && lod.F32() == 0.0f;
        if (flags.has_bias || (op == ImageSampleDrefExplicitLod && !zero)) {
            throw std::invalid_argument("WGSL depth comparison requires implicit LOD or level zero");
        }
        const bool level_zero = !fragment || op == ImageSampleDrefExplicitLod;
        return format("textureSampleCompare{}({}, {}{})", level_zero ? "Level" : "",
                      args, Value(inst.Arg(2)), offset(4));
    }
    case ImageGather:
    case ImageGatherDref: {
        if (desc.type == Color1D || desc.type == Color3D) {
            throw std::invalid_argument("Unsupported texture gather dimension");
        }
        const auto gather = compare
            ? format("textureGatherCompare({}, {}", args, Value(inst.Arg(4)))
            : format("textureGather({}, {}", flags.gather_component.Value(), args);
        if (inst.Arg(3).IsEmpty()) {
            return gather + offset(2) + ")";
        }
        if (desc.type != Color2D && desc.type != ColorArray2D) {
            throw std::invalid_argument("Per-texel gather offsets require a 2D texture");
        }
        // TLD4.PTP selects the minimum (u,v) texel of four separate footprints.
        // WGSL puts that texel in the last component of each gather.
        std::string result = "vec4<f32>(";
        for (size_t i = 0; i < 4; ++i) {
            const auto delta = ConstantOffset(inst.Arg(2 + i / 2), CompositeConstructU32x4,
                                              2 * (i % 2));
            result += format("{}{}{}).w", i ? ", " : "", gather, delta);
        }
        return result + ")";
    }
    case ImageGradient: {
        // Maxwell packs derivatives as (du/dx, du/dy, dv/dx, dv/dy).
        const auto grad = Value(inst.Arg(2));
        if (flags.num_derivatives == 2 && (desc.type == Color2D || desc.type == ColorArray2D)) {
            return format("textureSampleGrad({}, {}.xz, {}.yw{})", args, grad, grad, offset(3));
        }
        if (flags.num_derivatives == 3 && desc.type == Color3D) {
            // The IR folding pass puts (dw/dx, dw/dy) in the offset operand.
            return format("textureSampleGrad({0}, vec3<f32>({1}.xz, {2}.x), "
                          "vec3<f32>({1}.yw, {2}.y))", args, grad, Value(inst.Arg(3)));
        }
        throw std::invalid_argument("Unsupported texture gradient dimension");
    }
    default:
        throw std::invalid_argument(format("Unsupported texture opcode {}", IR::NameOf(op)));
    }
}

std::string QueryLod(const TextureDescriptor& desc, const IR::Inst& inst, u32 slot, bool fragment) {
    if (!fragment || desc.is_multisample) {
        return "vec4<f32>(0.0f)";
    }
    const auto coord = Value(inst.Arg(1));
    const auto max_lod = format("f32(max(1u, textureNumLevels(tex{})) - 1u)", slot);
    switch (desc.type) {
    case Color1D:
        return format("wasmnx_query_lod_1d({} * f32(textureDimensions(tex{}, 0)), {})",
                      coord, slot, max_lod);
    case Color2D:
    case ColorArray2D:
        return format("wasmnx_query_lod_2d(({}).xy * vec2<f32>(textureDimensions(tex{}, 0)), {})",
                      coord, slot, max_lod);
    case Color3D:
        return format("wasmnx_query_lod_3d(({}).xyz * vec3<f32>(textureDimensions(tex{}, 0)), {})",
                      coord, slot, max_lod);
    case ColorCube:
    case ColorArrayCube:
        return format("wasmnx_query_lod_cube(({}).xyz, f32(textureDimensions(tex{}, 0).x), {})",
                      coord, slot, max_lod);
    default:
        return "vec4<f32>(0.0f)";
    }
}

} // namespace

void DeclareTextures(const Shader::IR::Program& program, CompiledWgsl& out) {
    const auto& info = program.info;
    if (!info.image_descriptors.empty() || !info.image_buffer_descriptors.empty() ||
        !info.texture_buffer_descriptors.empty()) {
        throw std::invalid_argument("No WebGPU binding for storage images or texture buffers");
    }
    const auto slots = ResolveTextureSlots(program);
    out.texture_count = static_cast<u32>(slots.size());
    out.texture_cbuf_offsets.clear();
    for (u32 i = 0; i < slots.size(); ++i) {
        const auto& slot = slots[i];
        out.texture_cbuf_offsets.push_back(slot.cbuf_offset);
        if (slot.tex == i) {
            out.wgsl += format("@group(1) @binding({}) var tex{}: {};\n", 2 * slot.tex_host, i,
                               TextureDeclaration(*slot.desc));
        }
        if (slot.samp == i) {
            out.wgsl += format("@group(1) @binding({}) var samp{}: {};\n", 2 * slot.samp_host + 1, i,
                               slot.desc->is_depth ? "sampler_comparison" : "sampler");
        }
    }

    if (program.stage == Shader::Stage::Fragment) {
        bool need_lod_1d = false;
        bool need_lod_2d = false;
        bool need_lod_3d = false;
        bool need_lod_cube = false;
        for (const auto* block : program.blocks) {
            for (const auto& inst : *block) {
                if (inst.GetOpcode() != ImageQueryLod) continue;
                const auto flags = inst.Flags<IR::TextureInstInfo>();
                const auto idx = flags.descriptor_index.Value();
                if (idx >= info.texture_descriptors.size()) continue;
                const auto& desc = info.texture_descriptors[idx];
                if (desc.is_multisample) continue;
                switch (desc.type) {
                case Color1D: need_lod_1d = true; break;
                case Color2D:
                case ColorArray2D: need_lod_2d = true; break;
                case Color3D: need_lod_3d = true; break;
                case ColorCube:
                case ColorArrayCube: need_lod_cube = true; break;
                default: break;
                }
            }
        }
        if (need_lod_1d) {
            out.wgsl +=
                "fn wasmnx_query_lod_1d(tc: f32, max_lod: f32) -> vec4<f32> {\n"
                "  let dx = abs(dpdx(tc));\n"
                "  let dy = abs(dpdy(tc));\n"
                "  let lod = log2(max(max(dx, dy), 1e-6f));\n"
                "  return vec4<f32>(clamp(lod, 0.0f, max_lod), lod, 0.0f, 0.0f);\n"
                "}\n";
        }
        if (need_lod_2d) {
            out.wgsl +=
                "fn wasmnx_query_lod_2d(tc: vec2<f32>, max_lod: f32) -> vec4<f32> {\n"
                "  let dx = dpdx(tc);\n"
                "  let dy = dpdy(tc);\n"
                "  let lod = 0.5f * log2(max(max(dot(dx, dx), dot(dy, dy)), 1e-12f));\n"
                "  return vec4<f32>(clamp(lod, 0.0f, max_lod), lod, 0.0f, 0.0f);\n"
                "}\n";
        }
        if (need_lod_3d) {
            out.wgsl +=
                "fn wasmnx_query_lod_3d(tc: vec3<f32>, max_lod: f32) -> vec4<f32> {\n"
                "  let dx = dpdx(tc);\n"
                "  let dy = dpdy(tc);\n"
                "  let lod = 0.5f * log2(max(max(dot(dx, dx), dot(dy, dy)), 1e-12f));\n"
                "  return vec4<f32>(clamp(lod, 0.0f, max_lod), lod, 0.0f, 0.0f);\n"
                "}\n";
        }
        if (need_lod_cube) {
            out.wgsl +=
                "fn wasmnx_query_lod_cube(dir: vec3<f32>, face_dim: f32, max_lod: f32) -> vec4<f32> {\n"
                "  let len = max(length(dir), 1e-6f);\n"
                "  let n = dir / len;\n"
                "  let s = face_dim * 0.5f;\n"
                "  let dx = dpdx(n) * s;\n"
                "  let dy = dpdy(n) * s;\n"
                "  let lod = 0.5f * log2(max(max(dot(dx, dx), dot(dy, dy)), 1e-12f));\n"
                "  return vec4<f32>(clamp(lod, 0.0f, max_lod), lod, 0.0f, 0.0f);\n"
                "}\n";
        }
    }
}

std::string EmitTexture(const Shader::IR::Program& program, const Shader::IR::Inst& inst) {
    const auto& descriptors = program.info.texture_descriptors;
    const auto flags = inst.Flags<IR::TextureInstInfo>();
    const auto index = flags.descriptor_index.Value();
    if (index >= descriptors.size() || descriptors[index].type != flags.type) {
        throw std::invalid_argument("Invalid texture descriptor index or dimension");
    }
    const auto& desc = descriptors[index];
    u32 base = 0;
    for (u32 i = 0; i < index; ++i) {
        base += descriptors[i].count;
    }
    const auto slots = ResolveTextureSlots(program);
    const auto emit = [&](u32 number) {
        const auto& slot = slots[number];
        switch (inst.GetOpcode()) {
        case ImageQueryDimensions: return Dimensions(desc, inst, slot.tex);
        case ImageFetch: return Fetch(desc, inst, slot.tex);
        case ImageQueryLod:
            return QueryLod(desc, inst, slot.tex, program.stage == Shader::Stage::Fragment);
        default: return Sample(desc, inst, slot, program.stage == Shader::Stage::Fragment);
        }
    };

    // Core WebGPU has no indexed sampler arrays. Sample each pair in uniform
    // control flow so a varying index does not invalidate implicit derivatives.
    auto result = emit(base);
    if (desc.count > 1) {
        const auto selector = Value(inst.Arg(0));
        for (u32 i = 1; i < desc.count; ++i) {
            result = format("select({}, {}, {} == {}u)", result, emit(base + i), selector, i);
        }
    }
    return result;
}

} // namespace wasmnx::gpu::wgsl
