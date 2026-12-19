#pragma once

#include <string>

namespace Shader::IR {
class Inst;
struct Program;
}

namespace wasmnx::gpu::wgsl {

// WebGPU devices need not expose native subgroups, or use 32 lanes.
std::string WarpHelpers(const Shader::IR::Program& program, unsigned shared_bytes);
std::string EmitWarp(const Shader::IR::Inst& inst);

} // namespace wasmnx::gpu::wgsl
