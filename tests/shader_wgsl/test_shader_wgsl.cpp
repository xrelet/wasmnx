#include <cstring>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>

#include "maxwell_fixtures.hpp"
#include "shader_wgsl/maxwell_to_wgsl.hpp"
#include "shader_wgsl/specialize_branches.hpp"

#ifdef __EMSCRIPTEN__
static_assert(sizeof(void*) == 8, "These tests require Emscripten MEMORY64");
#ifndef __wasm_relaxed_simd__
#error Expected relaxed SIMD
#endif
#endif

namespace {
using namespace wasmnx;
using namespace wasmnx::gpu;
using namespace wasmnx::gpu::fixtures;

constexpr MaxwellShaderOptions compute{.workgroup_size = {32, 1, 1}, .compute_shared_memory_size = 128};

void Check(bool ok, const std::string& message) {
    if (!ok) {
        throw std::runtime_error(message);
    }
}

void Translate(const std::filesystem::path& out_dir, const std::string& name,
               std::span<const u8> bytes, u32 stage, u32 cbuf, u32 ssbo,
               const std::vector<u32>& textures, std::initializer_list<std::string_view> expected,
               const MaxwellShaderOptions& options = {}) {
    std::cout << "Compiling " << name << std::endl;
    const auto out = CompileMaxwellShaderToWgsl(bytes, stage, options);
    Check(out.cbuf_mask == cbuf, name + " uniform buffer mask");
    Check(out.ssbo_mask == ssbo, name + " storage buffer mask");
    Check(out.texture_count == textures.size() && out.texture_cbuf_offsets == textures,
          name + " texture metadata");
    Check(out.wgsl.find("fn main(") != std::string::npos, name + " missing entry point");
    Check(out.wgsl == CompileMaxwellShaderToWgsl(bytes, stage, options).wgsl, name + " unstable output");
    if (!out_dir.empty()) {
        std::ofstream file{out_dir / (name + ".wgsl")};
        file << out.wgsl;
        file.close();
        Check(file.good(), name + " failed to write WGSL");
    }
    for (const auto token : expected) {
        Check(out.wgsl.find(token) != std::string::npos, name + " missing " + std::string{token});
    }
}

void Reject(std::span<const u8> bytes, u32 stage, const MaxwellShaderOptions& options = {}) {
    try {
        (void)CompileMaxwellShaderToWgsl(bytes, stage, options);
    } catch (const std::exception& e) {
        Check(*e.what() != '\0', "Missing translation diagnostic");
        return;
    }
    throw std::runtime_error("Invalid shader compiled successfully");
}

void CheckFailures() {
    Reject({}, 2);
    Reject(Vertex(), 3);
    Reject(Fragment(), 0);
    Reject(Compute(), 1);
    auto truncated = Vertex();
    truncated.pop_back();
    Reject(truncated, 0);
    Reject(Binary({0, kExit}), 2);
    Reject(Binary({0x50b0000000070f00}), 2); // No EXIT
    Reject(Binary({0xe24000004007000f}), 2); // BRA outside the shader
    Reject(Binary({0xe2400fffff07000f}), 2); // BRA to itself, no reachable EXIT
    Reject(Binary({0xe2600fffff070000, kExit}), 2); // Recursive CAL
    Reject(Vertex(18), 0); // Outside the Maxwell constant buffer table
    Reject(Compute(), 2, {.workgroup_size = {32, 32, 1}});
    Reject(SharedCompute(), 2, {.compute_shared_memory_size = 0});
    Reject(Binary({0xef9500004107ff04, 0xeedc200000070402, kExit}), 2); // NVN slot 16
}

void CheckSpecialization() {
    // Two paths picked by an integer uniform. PBK has no predicate, even though its bits look like P0.
    const auto program = Binary({
        0x50900380e007f007, // PSETP.AND.AND P0, PT, !PT, PT, PT
        0xe2a0000005000000, // PBK 0x68
        0x4c98079800070000, // MOV R0, c[0x6][0x0]
        0x366503800037000f, // ISETP.EQ.AND P1, PT, R0, 0x3, PT
        0xe24000000189000f, // @!P1 BRA 0x50
        0x010000000017f002, // MOV32I R2, 0x1
        0xe34000000007000f, // BRK
        0x010000000027f002, // MOV32I R2, 0x2
        0xe34000000007000f, // BRK
        kExit,
    });
    const auto run = [&](std::optional<u32> value) {
        return SpecializeBranches(program, 2, {}, [value](u32, u32) { return value; });
    };
    const auto word = [](const SpecializedShader& shader, size_t offset) {
        u64 insn = 0;
        std::memcpy(&insn, shader.code.data() + offset, sizeof(insn));
        return insn;
    };
    constexpr size_t kBranch = 0x30;
    const auto equal = run(3), other = run(4), unknown = run({});
    Check(equal && other && unknown, "Specialization failed");
    Check(word(*equal, kBranch) == 0x50b0000000070f00, "Branch that is never taken");
    Check((word(*other, kBranch) >> 16 & 15) == 7, "Branch that is always taken");
    Check(word(*unknown, kBranch) == word({program, {}, 0}, kBranch), "Branch on an unknown value was changed");
    Check(equal->uniforms.size() == 1 && equal->uniforms[0].bank == 6 && equal->uniforms[0].value == 3,
          "Values the choice depends on");
    Check(unknown->uniforms.empty(), "Unknown value was recorded");
    Check(equal->live_instructions < unknown->live_instructions, "Unused path was followed");
}

void Run(const std::filesystem::path& out_dir) {
    CheckSpecialization();
    Translate(out_dir, "vertex", Vertex(), 0, 8, 0, {},
              {"@vertex", "@location(1)", "@builtin(position)", "@group(0) @binding(3)",
               "array<vec4<u32>, 2>", " * ", " + ", "result.attr0.x"});
    Translate(out_dir, "vertex_last", Vertex(15), 0, 1u << 15, 0, {},
              {"@group(0) @binding(15)", "result.position.y = -result.position.y;"},
              {.flip_y = true, .depth_minus_one_to_one = false});
    // Bindings 16 to 31 belong to storage buffers
    Translate(out_dir, "vertex_bank_16", Vertex(16), 0, 1u << 16, 0, {}, {"@group(0) @binding(32) var<uniform> cb16:"});
    Translate(out_dir, "vertex_bank_17", Vertex(17), 0, 1u << 17, 0, {}, {"@group(0) @binding(33) var<uniform> cb17:"});
    Translate(out_dir, "fragment", Fragment(), 1, 0, 0, {32, 40},
              {"@fragment", "@group(1) @binding(0)", "@group(1) @binding(1)",
               "@group(1) @binding(2)", "@group(1) @binding(3)", "textureSample(tex0, samp0",
               "textureSampleLevel(tex1, samp1", "result.color0.w"});
    // Sparse NVN texture slots: word 0x10 (byte 0x40 -> slot 4 -> @binding(8,9)) and
    // word 0x1e (byte 0x78 -> slot 11 -> @binding(22,23)).
    {
        auto sparse_frag = Binary({
            0xe0000007cff7ff07, // IPA R7, a[0x7c]
            0x5080000000470707, // MUFU.RCP R7, R7
            0xe04000080077ff04, // IPA.MUL R4, a[0x80], R7
            0xe04000084077ff05, // IPA.MUL R5, a[0x84], R7
            0xc0380107aff70400, // TEX R0, R4, RZ, 0x10 (byte 0x40 = slot 4), 2D, RGBA
            0xc0b801e7aff70408, // TEX.LZ R8, R4, RZ, 0x1e (byte 0x78 = slot 11), 2D, RGBA
            0x5c68000000870000, // FMUL R0, R0, R8
            0x5c68000000970101, // FMUL R1, R1, R9
            0x5c68000000a70202, // FMUL R2, R2, R10
            0x5c68000000b70303, // FMUL R3, R3, R11
            kExit,
        }, kFragmentHeader);
        sparse_frag[0x17] = 0x80;
        sparse_frag[0x18] = 0x0a;
        sparse_frag[0x48] = 0x0f;
        Translate(out_dir, "fragment_sparse_tex", sparse_frag, 1, 0, 0, {64, 120},
                  {"@group(1) @binding(8) var tex0:", "@group(1) @binding(9) var samp0:",
                   "@group(1) @binding(22) var tex1:", "@group(1) @binding(23) var samp1:"});
    }
    Translate(out_dir, "conditional", ConditionalFragment(), 1, 0, 0, {},
              {"@interpolate(flat)", "@builtin(frag_depth)", "@builtin(sample_mask)",
               "if (", "incoming_", "1065353216u", "4294967295u"});
    Translate(out_dir, "infinity", InfinityFragment(), 1, 0, 0, {},
              {"bitcast<f32>(0xff800000u | wasmnx_zero)", "var<private> wasmnx_zero: u32 = 0u;"});
    Translate(out_dir, "discard", DiscardFragment(), 1, 0, 0, {}, {"if (", "discard;"});
    Translate(out_dir, "fetch", FetchFragment(), 1, 0, 0, {32},
              {"textureDimensions(", "textureLoad(", "_ = samp0;"});
    Translate(out_dir, "separate_samplers", SeparateSamplerFragment(), 1, 0, 0, {0x168, 0x170},
              {"@group(1) @binding(0) var tex0: texture_2d<f32>;", "@group(1) @binding(1) var samp0: sampler;",
               "@group(1) @binding(2) var tex1: texture_2d<f32>;", "textureSample(tex1, samp0,", "textureSample(tex0, samp0,"});
    Translate(out_dir, "gather", GatherFragment(), 1, 0, 0, {32}, {"textureGather(2, tex0, samp0"});
    Translate(out_dir, "depth", DepthCompareFragment(), 1, 0, 0, {32},
              {"@interpolate(linear)", "texture_depth_2d", "sampler_comparison", "textureSampleCompare"});
    // TMML (ImageQueryLod) in fragment shader -> derivative-based WGSL LOD query helper
    {
        auto query_lod_frag = Binary({
            0xe0000007cff7ff07, // IPA R7, a[0x7c]
            0x5080000000470707, // MUFU.RCP R7, R7
            0xe04000080077ff04, // IPA.MUL R4, a[0x80], R7
            0xe04000084077ff05, // IPA.MUL R5, a[0x84], R7
            0xdf580081aff70400, // TMML R0, R4, RZ, 0x08 (byte 0x20 = slot 0), 2D, RG
            kExit,
        }, kFragmentHeader);
        query_lod_frag[0x17] = 0x80;
        query_lod_frag[0x18] = 0x0a;
        query_lod_frag[0x48] = 0x0f;
        Translate(out_dir, "query_lod", query_lod_frag, 1, 0, 0, {32},
                  {"wasmnx_query_lod_2d", "dpdx(", "dpdy(", "textureDimensions(tex0, 0)",
                   "textureNumLevels(tex0)"});
    }
    Translate(out_dir, "compute", Compute(), 2, 1, 1, {},
              {"@compute @workgroup_size(32, 1, 1)", "@builtin(local_invocation_id)",
               "@builtin(workgroup_id)", "@group(0) @binding(0)", "@group(0) @binding(16)",
               "var<storage, read_write>", "sb0["}, compute);
    Translate(out_dir, "loop", LoopCompute(), 2, 1, 1, {}, {"wasmnx_loop_0", "loop {", "incoming_", "break;", "sb0["}, compute);
    Translate(out_dir, "local", LocalCompute(), 2, 3, 1, {},
              {"@binding(1)", "cb1: array<vec4<u32>, 4096>", "local_mem: array<u32, 2>", "extractBits"},
              {.workgroup_size = {32, 1, 1}, .compute_local_memory_size = 8});
    Translate(out_dir, "shared", SharedCompute(), 2, 1, 1, {},
              {"var<workgroup> scratch: array<u32, 32>", "workgroupBarrier()", " ^ "}, compute);
    // The address of a storage buffer takes a detour through shared memory
    Translate(out_dir, "shared_address", Binary({
        0x4c9807800c870000, // MOV R0, c0[0x320]
        0x4c9807800c970001, // MOV R1, c0[0x324]
        0xef5c00000007ff00, // STS [0x0], R0
        0xef5c00000047ff01, // STS [0x4], R1
        0xef4c00000007ff04, // LDS R4, [0x0]
        0xef4c00000047ff05, // LDS R5, [0x4]
        0xeedc200000070400, // STG.E [R4], R0
        kExit,
    }), 2, 1, 2, {}, {"@group(0) @binding(17) var<storage, read_write> sb1:", "scratch["}, compute);
    Translate(out_dir, "atomic", AtomicCompute(), 2, 1, 1, {},
              {"array<atomic<u32>>", "atomicAdd(&sb0["}, compute);
    Translate(out_dir, "shared_atomic", SharedAtomicCompute(), 2, 1, 1, {},
              {"var<workgroup> scratch: array<atomic<u32>", "atomicAdd(&scratch["}, compute);
    Translate(out_dir, "sparse", SparseCompute(), 2, 1, 128, {},
              {"@group(0) @binding(23)", "extractBits(bitcast<i32>", "wasmnx_cas_iter", "atomicCompareExchangeWeak", "insertBits"});
    Translate(out_dir, "storage_slot_15", Binary({0xef9500004007ff04, 0xeedc200000070402, kExit}), 2, 1, 1u << 15, {},
              {"@group(0) @binding(31) var<storage, read_write> sb15:"});
    // 20 sampled textures and a texel fetch. WebGPU has 16 samplers per stage, so the last textures share one.
    {
        std::vector<u64> code{
            0xe0000007cff7ff07, // IPA R7, a[0x7c]
            0x5080000000470707, // MUFU.RCP R7, R7
            0xe04000080077ff04, // IPA.MUL R4, a[0x80], R7
            0xe04000084077ff05, // IPA.MUL R5, a[0x84], R7
        };
        std::vector<u32> handles;
        for (u64 word = 8; word < 48; word += 2) {
            code.push_back(0xc0b80007aff70408 | word << 36); // TEX.LZ R8, R4, RZ, word, 2D, RGBA
            code.push_back(0x5c58000000870000);              // FADD R0, R0, R8
            handles.push_back(static_cast<u32>(word * 4));
        }
        code.push_back(kExit);
        auto many = Binary(code, kFragmentHeader);
        many[0x17] = 0x80;
        many[0x18] = 0x0a;
        many[0x48] = 0x0f;
        Translate(out_dir, "many_textures", many, 1, 0, 0, handles,
                  {"var samp15: sampler;", "var tex19: texture_2d<f32>;", "textureSampleLevel(tex19, samp15,"});
        const auto out = CompileMaxwellShaderToWgsl(many, 1);
        Check(out.wgsl.find("var samp16:") == std::string::npos, "many_textures uses more than 16 samplers");
    }
    Translate(out_dir, "warp", WarpCompute(), 2, 1, 1, {},
              {"@builtin(local_invocation_index)", "ballot(thread_id,", "shuffle(thread_id,"},
              {.workgroup_size = {48, 1, 1}});
    // Compute VPC uniform buffer descriptor at c0[0x270] (UBO index 6 -> cb9) read via LDG.E
    Translate(out_dir, "compute_vpc_ubo",
              Binary({0xef9500002707ff04, 0xeed4200000070402, 0xef9500003107ff06, 0xeedc200000070602, kExit}),
              2, 1u | (1u << 9), 1, {},
              {"@group(0) @binding(9) var<uniform> cb9: array<vec4<u32>, 4096>;", "cb9[", "sb0["}, compute);
    CheckFailures();
    const auto simple = CompileMaxwellShaderToWgsl(Compute(), 2);
    Check(simple.wgsl.find("@workgroup_size(1, 1, 1)") != std::string::npos,
          "Default workgroup size or recovery after failure");
}
} // namespace

int main(int argc, char** argv) {
    try {
        std::filesystem::path out_dir;
        for (int i = 1; i < argc; ++i) {
            if (std::string_view{argv[i]} == "--out-dir" && i + 1 < argc) {
                out_dir = argv[++i];
            }
        }
        Run(out_dir);
        std::cout << "Shader translation and rejection tests passed\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
