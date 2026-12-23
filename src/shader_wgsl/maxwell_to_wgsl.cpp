#include "maxwell_to_wgsl.hpp"

#include <bit>
#include <cstring>
#include <stdexcept>

#include "emit_wgsl.hpp"
#include "shader_recompiler/frontend/maxwell/translate_program.h"
#include "shader_recompiler/host_translate_info.h"
#include "shader_recompiler/ir_opt/passes.h"

namespace wasmnx::gpu {
namespace {
namespace IR = Shader::IR;
namespace Flow = Shader::Maxwell::Flow;
using Shader::Stage;

static_assert(std::endian::native == std::endian::little);

// The input contains the code and graphics header, but no GPU address space.
// Keep PCs relative to the code so Location can skip the scheduler every 32 bytes.
class Environment final : public Shader::Environment {
public:
    Environment(std::span<const u8> bytes, u32 stage_id, const MaxwellShaderOptions& options)
        : code{bytes}, config{options} {
        if (stage_id > 2) {
            throw std::invalid_argument("Expected vertex, fragment or compute shader");
        }
        if (stage_id == 2) {
            stage = Stage::Compute;
            const auto [x, y, z] = config.workgroup_size;
            if (!x || !y || !z || x > 256 || y > 256 || z > 64 || x * y * z > 256 ||
                config.compute_shared_memory_size > 16384) {
                throw std::invalid_argument("Compute launch exceeds portable WebGPU limits");
            }
        } else {
            stage = stage_id == 0 ? Stage::VertexB : Stage::Fragment;
            if (code.size() < sizeof(sph)) {
                throw std::invalid_argument("Truncated shader program header");
            }
            std::memcpy(&sph, code.data(), sizeof(sph));
            code = code.subspan(sizeof(sph));
            if (sph.common0.shader_type != (stage_id == 0 ? 1u : 5u) ||
                sph.common0.sph_type != stage_id + 1) {
                throw std::invalid_argument("Maxwell program header does not match the shader stage");
            }
        }
        if (code.size() < 16 || code.size() % 8 != 0 || code.size() > 1024 * 1024) {
            throw std::invalid_argument("Invalid Maxwell code size");
        }
        const u64 local = stage == Stage::Compute ? config.compute_local_memory_size
                                                   : sph.LocalMemorySize();
        if (local > 512 * 1024) {
            throw std::invalid_argument("Excessive Maxwell local memory size");
        }
        local_size = static_cast<u32>(local);
    }

    u64 ReadInstruction(u32 address) override {
        if (address % 8 != 0 || address > code.size() - sizeof(u64)) {
            throw std::invalid_argument("Instruction outside the Maxwell shader");
        }
        u64 word;
        std::memcpy(&word, code.data() + address, sizeof(word));
        return word;
    }

    u32 ReadCbufValue(u32 cbuf_index, u32 cbuf_offset) override {
        if (building_cfg) {
            if (cbuf_index == 1u && cbuf_offset + sizeof(u32) <= config.cb1_data.size()) {
                u32 val = 0;
                std::memcpy(&val, config.cb1_data.data() + cbuf_offset, sizeof(u32));
                return val;
            }
            throw std::invalid_argument("Indirect branch requires a guest jump table");
        }
        // TexturePass asks for handle metadata even for ordinary bound TEX.
        // Leave all shader constant loads in the IR for the runtime UBOs.
        return 0;
    }

    Shader::TextureType ReadTextureType(u32) override { return Shader::TextureType::Color2D; }
    Shader::TexturePixelFormat ReadTexturePixelFormat(u32) override {
        return Shader::TexturePixelFormat::A8B8G8R8_UNORM;
    }
    bool IsTexturePixelFormatInteger(u32) override { return false; }
    u32 ReadViewportTransformState() override { return 1; }
    u32 TextureBoundBuffer() const override { return 0; }
    u32 LocalMemorySize() const override { return local_size; }
    u32 SharedMemorySize() const override { return config.compute_shared_memory_size; }
    std::array<u32, 3> WorkgroupSize() const override { return config.workgroup_size; }
    bool HasHLEMacroState() const override { return false; }
    std::optional<Shader::ReplaceConstant> GetReplaceConstBuffer(u32, u32) override {
        return std::nullopt;
    }
    void Dump(u64, u64) override {}

    bool building_cfg = true;

private:
    std::span<const u8> code;
    const MaxwellShaderOptions& config;
    u32 local_size{};
};

// Yuzu inlines calls when constructing structured control flow. Bound the
// expansion before following recursive or pathologically nested call graphs.
bool CheckCalls(std::span<const Flow::Function> functions, size_t index, u32 depth,
                size_t& remaining) {
    if (index >= functions.size() || depth > 32) {
        throw std::invalid_argument("Maxwell shader call graph is recursive");
    }
    if (functions[index].blocks.size() > remaining) {
        throw std::invalid_argument("Maxwell shader call graph is too large");
    }
    remaining -= functions[index].blocks.size();
    bool has_exit = false;
    for (const auto& block : functions[index].blocks) {
        if (block.end_class == Flow::EndClass::Call) {
            has_exit |= CheckCalls(functions, block.function_call, depth + 1, remaining);
        } else if (block.end_class == Flow::EndClass::Exit) {
            has_exit = true;
        }
    }
    return has_exit;
}

} // namespace

CompiledWgsl CompileMaxwellShaderToWgsl(std::span<const u8> bytes, u32 stage) {
    return CompileMaxwellShaderToWgsl(bytes, stage, {});
}

CompiledWgsl CompileMaxwellShaderToWgsl(std::span<const u8> bytes, u32 stage,
                                       const MaxwellShaderOptions& options) {
    Environment env{bytes, stage, options};
    Shader::ObjectPool<Flow::Block> flow_blocks{64};
    Flow::CFG cfg{env, flow_blocks, env.StartAddress()};
    env.building_cfg = false;
    size_t block_budget = 16384;
    if (!CheckCalls(cfg.Functions(), 0, 0, block_budget)) {
        throw std::invalid_argument("No reachable Maxwell EXIT");
    }

    Shader::ObjectPool<IR::Inst> instructions{1024};
    Shader::ObjectPool<IR::Block> blocks{32};
    // Lower 16/64-bit arithmetic to the portable WGSL profile. Storage bindings
    // use WebGPU's base alignment. Retain the low bits in the shader byte offset.
    constexpr Shader::HostTranslateInfo host{
        .support_snorm_render_buffer = true,
        .min_ssbo_alignment = 256,
        .support_conditional_barrier = true,
    };
    auto program = Shader::Maxwell::TranslateProgram(instructions, blocks, env, cfg, host);
    Shader::Optimization::IdentityRemovalPass(program);
    return wgsl::EmitWgsl(program, options);
}

} // namespace wasmnx::gpu
