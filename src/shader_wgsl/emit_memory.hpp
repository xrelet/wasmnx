#pragma once

#include <set>

#include "emit_wgsl.hpp"
#include "shader_recompiler/frontend/ir/program.h"

namespace wasmnx::gpu::wgsl {

class Memory {
public:
    Memory(const Shader::IR::Program& program, CompiledWgsl& out);
    std::string Emit(const Shader::IR::Inst& inst);
    static bool Handles(Shader::IR::Opcode op);
    u32 SharedBytes() const { return shared_bytes; }

private:
    struct Buffer {
        std::string name;
        bool atomic{};
        bool is_uniform{};
        u32 slot{};
    };
    Buffer& Target(const Shader::IR::Inst& inst);
    std::string Update(const Buffer& buffer, const Shader::IR::Inst& inst,
                       const std::string& offset, const std::string& value,
                       std::string_view replacement);

    std::string& globals;
    std::vector<Buffer> storage;
    Buffer shared{"scratch"};
    u32 shared_bytes{};
    std::set<std::string> helpers;
};

} // namespace wasmnx::gpu::wgsl
