#pragma once

#include <string>

namespace Shader::IR {
class Inst;
}

namespace wasmnx::gpu::wgsl {

// Produces one WGSL expression after the IR's numeric lowering passes.
[[nodiscard]] std::string EmitAlu(const Shader::IR::Inst& inst);

} // namespace wasmnx::gpu::wgsl
