#pragma once

#include "maxwell_to_wgsl.hpp"

namespace Shader::IR {
struct Program;
class Value;
}

namespace wasmnx::gpu::wgsl {

// Emission numbers the SSA definitions in program order, using the IR's host definition slot.
[[nodiscard]] CompiledWgsl EmitWgsl(Shader::IR::Program& program,
                                     const MaxwellShaderOptions& options = {});
[[nodiscard]] std::string Value(const Shader::IR::Value& value);

} // namespace wasmnx::gpu::wgsl
