#pragma once

#include <string>

namespace Shader::IR {
class Inst;
struct Program;
} // namespace Shader::IR

namespace wasmnx::gpu {
struct CompiledWgsl;

namespace wgsl {

void DeclareTextures(const Shader::IR::Program& program, CompiledWgsl& out);
[[nodiscard]] std::string EmitTexture(const Shader::IR::Program& program,
                                      const Shader::IR::Inst& inst);

} // namespace wgsl
} // namespace wasmnx::gpu
