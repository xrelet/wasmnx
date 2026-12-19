#include <cmath>
#include <cstring>
#include <iostream>
#include <set>
#include <string>
#include <string_view>
#include <vector>

#include "common/abi.hpp"
#include "common/gpu_cmd.hpp"
#include "gpu/gles/gles_runtime.hpp"
#include "gpu/gles/glsl_to_wgsl.hpp"
#include "gpu/nvn/gpu_cmd_writer.hpp"
#include "gpu/nvn/nvn_mem.hpp"
#include "gpu/vulkan/spirv_to_wgsl.hpp"
#include "gpu/vulkan/vk_runtime.hpp"
#include "interpose/interpose_registry.hpp"

#ifdef WASMNX_TEST_WITH_RECOMPILER
#include "loader/nso.hpp"
#include "recompiler/recompiler.hpp"
#endif

using namespace wasmnx;
using namespace wasmnx::gpu;

namespace {

int g_failures = 0;

void CheckImpl(bool cond, const char* expr, int line) {
    if (!cond) {
        std::cerr << "FAIL [line " << line << "]: " << expr << "\n";
        ++g_failures;
    }
}

#define CHECK(expr) CheckImpl(static_cast<bool>(expr), #expr, __LINE__)

struct ParsedPacket {
    GpuCmdOp op = GpuCmdOp::Nop;
    u16 flags = 0;
    u32 byte_size = 0;
    size_t offset = 0;
};

std::vector<ParsedPacket> ParseCmdStream(const std::vector<u8>& bytes) {
    std::vector<ParsedPacket> out;
    CHECK(bytes.size() >= sizeof(GpuCmdStreamHeader));
    if (bytes.size() < sizeof(GpuCmdStreamHeader)) return out;

    GpuCmdStreamHeader hdr{};
    std::memcpy(&hdr, bytes.data(), sizeof(hdr));
    CHECK(hdr.magic == kGpuCmdStreamMagic);
    CHECK(hdr.version == kGpuCmdStreamVersion);
    CHECK(hdr.total_bytes == bytes.size());

    size_t off = sizeof(GpuCmdStreamHeader);
    while (off + sizeof(GpuCmdHeader) <= bytes.size()) {
        GpuCmdHeader ph{};
        std::memcpy(&ph, bytes.data() + off, sizeof(ph));
        CHECK(ph.byte_size >= sizeof(GpuCmdHeader));
        CHECK((ph.byte_size & 7u) == 0);
        CHECK(off + ph.byte_size <= bytes.size());
        out.push_back({static_cast<GpuCmdOp>(ph.op), ph.flags, ph.byte_size, off});
        off += ph.byte_size;
    }
    CHECK(out.size() == hdr.packet_count);
    return out;
}

bool HasOp(const std::vector<ParsedPacket>& pkts, GpuCmdOp op) {
    for (const auto& p : pkts) {
        if (p.op == op) return true;
    }
    return false;
}

u32 CountOp(const std::vector<ParsedPacket>& pkts, GpuCmdOp op) {
    u32 c = 0;
    for (const auto& p : pkts) {
        if (p.op == op) ++c;
    }
    return c;
}

void SetF32(abi::CpuContext& ctx, u32 vreg, f32 val) {
    std::memset(ctx.v[vreg], 0, 16);
    std::memcpy(ctx.v[vreg], &val, sizeof(f32));
}

// Helper to invoke a GL/EGL symbol through GlesRuntime::Dispatch using AAPCS64 CpuContext
void CallGl(GlesRuntime& rt, const GuestMemCallbacks& mem, std::string_view name, abi::CpuContext& ctx) {
    const u32 hook_id = GlesRuntime::GetHookId(name);
    CHECK(hook_id != 0);
    CHECK(rt.Dispatch(ctx, mem, hook_id));
}

void CallVk(VulkanRuntime& rt, const GuestMemCallbacks& mem, std::string_view name, abi::CpuContext& ctx) {
    const u32 hook_id = VulkanRuntime::GetHookId(name);
    CHECK(hook_id != 0);
    CHECK(rt.Dispatch(ctx, mem, hook_id));
}

// ============================================================================
// Test 1: GLSL ES 3.00 / ES 1.00 / Desktop GLSL -> WGSL
// ============================================================================
void TestGlslToWgsl() {
    // 1A: Full GLSL ES 3.00 vertex + fragment shader with UBO, loose uniforms, sampler2D, builtins
    const char* vs_src = R"GLSL(
        #version 300 es
        #define USE_SKINNING 1
        precision highp float;

        layout(location = 0) in vec3 a_pos;
        layout(location = 1) in vec2 a_uv;

        layout(std140, binding = 1) uniform SceneBlock {
            mat4 viewProj;
            vec4 cameraPos;
        } u_scene;

        uniform mat4 u_model;
        uniform vec4 u_tint;
        uniform float u_time;

        out vec2 v_uv;
        out vec4 v_color;

        void main() {
            #ifdef USE_SKINNING
            vec4 world = u_model * vec4(a_pos, 1.0);
            #else
            vec4 world = vec4(a_pos, 1.0);
            #endif
            gl_Position = u_scene.viewProj * world;
            v_uv = a_uv + vec2(fract(u_time), 0.0);
            float instScale = (gl_InstanceID > 0) ? 0.5 : 1.0;
            v_color = u_tint * instScale;
        }
    )GLSL";

    const char* fs_src = R"GLSL(
        #version 300 es
        precision mediump float;

        in vec2 v_uv;
        in vec4 v_color;

        uniform sampler2D u_albedo;
        uniform vec4 u_tint;
        uniform float u_alphaCutoff;

        out vec4 fragColor;

        vec3 toneMap(vec3 c) {
            return clamp(c * inversesqrt(dot(c, c) + 0.001), 0.0, 1.0);
        }

        void main() {
            vec4 tex = texture(u_albedo, vec2(mod(v_uv.s, 1.0), v_uv.t));
            if (tex.a < u_alphaCutoff) {
                discard;
            }
            float ang = atan(v_uv.y, v_uv.x);
            vec3 lit = mix(tex.rgb, toneMap(tex.rgb), clamp(ang, 0.0, 1.0));
            fragColor = vec4(lit, tex.a) * v_color * u_tint;
        }
    )GLSL";

    auto vs = CompileGlslToWgsl(GlslStage::Vertex, vs_src);
    CHECK(vs.success);
    CHECK(vs.wgsl.find("@vertex") != std::string::npos);
    CHECK(vs.wgsl.find("fn main(") != std::string::npos);
    CHECK(vs.wgsl.find("@location(0) a_pos: vec3<f32>") != std::string::npos);
    CHECK(vs.wgsl.find("@location(1) a_uv: vec2<f32>") != std::string::npos);
    CHECK(vs.wgsl.find("@builtin(position) gl_Position: vec4<f32>") != std::string::npos);
    CHECK(vs.wgsl.find("@builtin(instance_index)") != std::string::npos);
    CHECK(vs.wgsl.find("@group(0) @binding(0) var<uniform> u_gl: GlDefaultUniforms;") != std::string::npos);
    CHECK(vs.wgsl.find("@group(0) @binding(1) var<uniform> u_scene: SceneBlock;") != std::string::npos);
    CHECK(vs.wgsl.find("select(1.0, 0.5,") != std::string::npos);
    CHECK(vs.uniforms.count("u_model") == 1);
    CHECK(vs.uniforms.at("u_model").byte_offset == 0);
    CHECK(vs.uniforms.at("u_model").byte_size == 64);
    CHECK(vs.uniforms.count("u_tint") == 1);
    CHECK(vs.uniforms.at("u_tint").byte_offset == 64);
    CHECK(vs.uniforms.count("u_time") == 1);
    CHECK(vs.uniforms.at("u_time").byte_offset == 80);
    CHECK(vs.ubo_size == 96);

    auto fs = CompileGlslToWgsl(GlslStage::Fragment, fs_src);
    CHECK(fs.success);
    CHECK(fs.wgsl.find("@fragment") != std::string::npos);
    CHECK(fs.wgsl.find("@group(1) @binding(0) var _tex_u_albedo: texture_2d<f32>;") != std::string::npos);
    CHECK(fs.wgsl.find("@group(1) @binding(1) var _samp_u_albedo: sampler;") != std::string::npos);
    CHECK(fs.wgsl.find("textureSample(_tex_u_albedo, _samp_u_albedo,") != std::string::npos);
    CHECK(fs.wgsl.find("inverseSqrt(") != std::string::npos);
    CHECK(fs.wgsl.find("atan2(") != std::string::npos);
    CHECK(fs.wgsl.find("discard;") != std::string::npos);
    CHECK(fs.samplers.count("u_albedo") == 1);

    // 1B: Linked VS+FS share exact GlDefaultUniforms offsets & matched varying @location(N)
    auto linked = LinkGlslProgramToWgsl(vs_src, fs_src);
    CHECK(linked.success);
    CHECK(linked.uniforms.count("u_model") == 1);
    CHECK(linked.uniforms.count("u_tint") == 1);
    CHECK(linked.uniforms.count("u_alphaCutoff") == 1);
    CHECK(linked.vertex.uniforms.at("u_tint").byte_offset == linked.fragment.uniforms.at("u_tint").byte_offset);
    CHECK(linked.ubo_size >= 96);

    // 1C: Legacy GLSL ES 1.00 (`attribute`, `varying`, `texture2D`, `gl_FragColor`) + glBindAttribLocation
    const char* vs_100 = R"GLSL(
        #version 100
        attribute vec2 a_texcoord;
        attribute vec3 a_position;
        varying vec2 v_tc;
        uniform mat4 u_mvp;
        void main() {
            v_tc = a_texcoord;
            gl_Position = u_mvp * vec4(a_position, 1.0);
        }
    )GLSL";
    const char* fs_100 = R"GLSL(
        #version 100
        precision mediump float;
        varying vec2 v_tc;
        uniform sampler2D u_tex;
        uniform vec4 u_modulate;
        void main() {
            gl_FragColor = texture2D(u_tex, v_tc) * u_modulate;
        }
    )GLSL";
    GlslCompileOptions link_opts;
    link_opts.attrib_locations["a_position"] = 0;
    link_opts.attrib_locations["a_texcoord"] = 3;
    auto linked_100 = LinkGlslProgramToWgsl(vs_100, fs_100, link_opts);
    CHECK(linked_100.success);
    CHECK(linked_100.attribs.at("a_position") == 0);
    CHECK(linked_100.attribs.at("a_texcoord") == 3);
    CHECK(linked_100.vertex.wgsl.find("@location(3) a_texcoord: vec2<f32>") != std::string::npos);
    CHECK(linked_100.fragment.wgsl.find("color0: vec4<f32>") != std::string::npos);
    CHECK(linked_100.fragment.wgsl.find("textureSample(_tex_u_tex, _samp_u_tex,") != std::string::npos);

    // 1D: Desktop GLSL 330/450 with structs, uniform arrays (scalar + vec4), inout helpers,
    // mat3(mat4), mat4(1.0), dFdx/dFdy, samplerCube, sampler2DShadow, for/do-while/switch
    const char* vs_330 = R"GLSL(
        #version 330 core
        layout(location = 0) in vec3 a_pos;
        layout(location = 1) in vec3 a_normal;
        layout(location = 2) in ivec4 a_boneIds;

        struct LightInfo {
            vec4 dir;
            vec4 color;
        };

        uniform mat4 u_model;
        uniform vec4 u_bones[4];
        uniform float u_weights[4];
        uniform bool u_enableSkin;

        out vec3 v_worldNormal;
        flat out int v_matId;

        void accumulateWeight(inout vec3 p, float w) {
            p += vec3(w);
        }

        void main() {
            mat4 ident = mat4(1.0);
            vec3 pos = a_pos;
            if (u_enableSkin) {
                for (int i = 0; i < 4; ++i) {
                    pos += u_bones[i].xyz * u_weights[i];
                }
            }
            accumulateWeight(pos, 0.25);
            v_worldNormal = normalize(mat3(u_model) * a_normal);
            v_matId = a_boneIds.x + gl_VertexID;
            gl_Position = ident * u_model * vec4(pos, 1.0);
        }
    )GLSL";

    const char* fs_330 = R"GLSL(
        #version 330 core
        in vec3 v_worldNormal;
        flat in int v_matId;

        uniform samplerCube u_envMap;
        uniform sampler2DShadow u_shadowMap;
        uniform vec4 u_fogColor;

        out vec4 outColor;

        void main() {
            vec3 env = texture(u_envMap, v_worldNormal).rgb;
            float sh = texture(u_shadowMap, vec3(gl_FragCoord.xy * 0.001, 0.5));
            vec3 dx = dFdx(v_worldNormal);
            vec3 dy = dFdy(v_worldNormal);
            float faceMul = gl_FrontFacing ? 1.0 : 0.5;
            int k = 0;
            do {
                k += 1;
            } while (k < 2);
            switch (v_matId) {
                case 0:
                    outColor = vec4(env * sh * faceMul + dx + dy, 1.0);
                    break;
                default:
                    outColor = u_fogColor;
                    break;
            }
            gl_FragDepth = 0.5;
        }
    )GLSL";

    auto linked_330 = LinkGlslProgramToWgsl(vs_330, fs_330);
    CHECK(linked_330.success);
    CHECK(linked_330.vertex.wgsl.find("u_bones: array<vec4<f32>, 4>") != std::string::npos);
    CHECK(linked_330.vertex.wgsl.find("u_weights: array<vec4<f32>, 4>") != std::string::npos);
    CHECK(linked_330.vertex.wgsl.find("u_gl.u_weights[i].x") != std::string::npos);
    CHECK(linked_330.vertex.wgsl.find("u_enableSkin: u32") != std::string::npos);
    CHECK(linked_330.vertex.wgsl.find("(u_gl.u_enableSkin != 0u)") != std::string::npos);
    CHECK(linked_330.vertex.wgsl.find("ptr<function, vec3<f32>>") != std::string::npos);
    CHECK(linked_330.vertex.wgsl.find("accumulateWeight(&pos, 0.25)") != std::string::npos);
    CHECK(linked_330.vertex.wgsl.find("mat3x3<f32>((u_gl.u_model)[0].xyz") != std::string::npos);
    CHECK(linked_330.vertex.wgsl.find("@interpolate(flat) v_matId: i32") != std::string::npos);
    CHECK(linked_330.vertex.wgsl.find("i++") != std::string::npos);

    CHECK(linked_330.fragment.wgsl.find("texture_cube<f32>") != std::string::npos);
    CHECK(linked_330.fragment.wgsl.find("texture_depth_2d") != std::string::npos);
    CHECK(linked_330.fragment.wgsl.find("sampler_comparison") != std::string::npos);
    CHECK(linked_330.fragment.wgsl.find("textureSampleCompare(") != std::string::npos);
    CHECK(linked_330.fragment.wgsl.find("dpdx(") != std::string::npos);
    CHECK(linked_330.fragment.wgsl.find("dpdy(") != std::string::npos);
    CHECK(linked_330.fragment.wgsl.find("@builtin(front_facing)") != std::string::npos);
    CHECK(linked_330.fragment.wgsl.find("@builtin(frag_depth)") != std::string::npos);
    CHECK(linked_330.fragment.wgsl.find("loop {") != std::string::npos);
    CHECK(linked_330.fragment.wgsl.find("switch (") != std::string::npos);
}

// ============================================================================
// Test 2: Full GlesRuntime End-to-End Draw Sequence via AAPCS64 Dispatch
// ============================================================================
void TestGlesRuntimeEndToEnd() {
    FlatGuestMemory guest(1024 * 1024, 0x100000ULL);
    GuestMemCallbacks mem = guest.Callbacks();

    GpuCmdWriter external_writer;
    GlesRuntime gl_rt(external_writer);
    gl_rt.SetGuestScratchArena(0x180000ULL, 256 * 1024);

    // Helper to place C strings in guest RAM
    VAddr str_cursor = 0x110000ULL;
    auto put_str = [&](std::string_view s) -> VAddr {
        VAddr va = str_cursor;
        mem.WriteBytes(va, s.data(), s.size());
        const u8 nul = 0;
        mem.WriteBytes(va + s.size(), &nul, 1);
        str_cursor += ((s.size() + 16) & ~15ULL);
        return va;
    };

    // 1. EGL setup
    abi::CpuContext ctx{};
    ctx.x[0] = 0;
    CallGl(gl_rt, mem, "eglGetDisplay", ctx);
    const u64 dpy = ctx.x[0];
    CHECK(dpy != 0);

    const VAddr maj_va = 0x101000ULL, min_va = 0x101004ULL;
    ctx = {}; ctx.x[0] = dpy; ctx.x[1] = maj_va; ctx.x[2] = min_va;
    CallGl(gl_rt, mem, "eglInitialize", ctx);
    CHECK(ctx.x[0] == gl::kEglTrue);
    CHECK(mem.Read<i32>(maj_va) == 1);
    CHECK(mem.Read<i32>(min_va) == 5);

    const VAddr cfg_va = 0x101010ULL, num_cfg_va = 0x101018ULL;
    ctx = {}; ctx.x[0] = dpy; ctx.x[1] = 0; ctx.x[2] = cfg_va; ctx.x[3] = 1; ctx.x[4] = num_cfg_va;
    CallGl(gl_rt, mem, "eglChooseConfig", ctx);
    CHECK(ctx.x[0] == gl::kEglTrue);
    const u64 cfg = mem.Read<u64>(cfg_va);
    CHECK(cfg != 0);

    ctx = {}; ctx.x[0] = dpy; ctx.x[1] = cfg; ctx.x[2] = 0; ctx.x[3] = 0;
    CallGl(gl_rt, mem, "eglCreateWindowSurface", ctx);
    const u64 surf = ctx.x[0];
    CHECK(surf != 0);

    ctx = {}; ctx.x[0] = dpy; ctx.x[1] = cfg; ctx.x[2] = 0; ctx.x[3] = 0;
    CallGl(gl_rt, mem, "eglCreateContext", ctx);
    const u64 egl_ctx = ctx.x[0];
    CHECK(egl_ctx != 0);

    ctx = {}; ctx.x[0] = dpy; ctx.x[1] = surf; ctx.x[2] = surf; ctx.x[3] = egl_ctx;
    CallGl(gl_rt, mem, "eglMakeCurrent", ctx);
    CHECK(ctx.x[0] == gl::kEglTrue);

    // Verify eglGetProcAddress + EXT/OES suffix alias resolution
    ctx = {}; ctx.x[0] = put_str("glDrawArrays");
    CallGl(gl_rt, mem, "eglGetProcAddress", ctx);
    CHECK(ctx.x[0] == GlesRuntime::HookIdToGuestPc(GlesRuntime::GetHookId("glDrawArrays")));

    ctx = {}; ctx.x[0] = put_str("glBindVertexArrayOES");
    CallGl(gl_rt, mem, "eglGetProcAddress", ctx);
    CHECK(ctx.x[0] == GlesRuntime::HookIdToGuestPc(GlesRuntime::GetHookId("glBindVertexArray")));

    // Verify glGetString returns guest-readable WasmNX identity strings
    ctx = {}; ctx.x[0] = gl::kGlVendor;
    CallGl(gl_rt, mem, "glGetString", ctx);
    CHECK(mem.ReadCString(ctx.x[0]) == "WasmNX");

    ctx = {}; ctx.x[0] = gl::kGlRenderer;
    CallGl(gl_rt, mem, "glGetString", ctx);
    CHECK(mem.ReadCString(ctx.x[0]) == "WasmNX WebGPU GLES 3.2");

    // 2. Shaders & Program
    const char* vs_code = R"GLSL(
        #version 300 es
        layout(location = 0) in vec3 a_pos;
        layout(location = 1) in vec2 a_uv;
        out vec2 v_uv;
        uniform mat4 u_mvp;
        void main() {
            v_uv = a_uv;
            gl_Position = u_mvp * vec4(a_pos, 1.0);
        }
    )GLSL";
    const char* fs_code = R"GLSL(
        #version 300 es
        precision mediump float;
        in vec2 v_uv;
        uniform vec4 u_color;
        uniform sampler2D u_tex;
        out vec4 outColor;
        void main() {
            outColor = texture(u_tex, v_uv) * u_color;
        }
    )GLSL";

    ctx = {}; ctx.x[0] = gl::kGlVertexShader;
    CallGl(gl_rt, mem, "glCreateShader", ctx);
    const u32 vs_id = static_cast<u32>(ctx.x[0]);
    CHECK(vs_id != 0);

    const VAddr vs_str_va = put_str(vs_code);
    const VAddr ptr_arr_va = 0x101100ULL;
    mem.Write<u64>(ptr_arr_va, vs_str_va);
    ctx = {}; ctx.x[0] = vs_id; ctx.x[1] = 1; ctx.x[2] = ptr_arr_va; ctx.x[3] = 0;
    CallGl(gl_rt, mem, "glShaderSource", ctx);
    ctx = {}; ctx.x[0] = vs_id;
    CallGl(gl_rt, mem, "glCompileShader", ctx);
    const VAddr status_va = 0x101110ULL;
    ctx = {}; ctx.x[0] = vs_id; ctx.x[1] = gl::kGlCompileStatus; ctx.x[2] = status_va;
    CallGl(gl_rt, mem, "glGetShaderiv", ctx);
    CHECK(mem.Read<i32>(status_va) == 1);

    ctx = {}; ctx.x[0] = gl::kGlFragmentShader;
    CallGl(gl_rt, mem, "glCreateShader", ctx);
    const u32 fs_id = static_cast<u32>(ctx.x[0]);
    const VAddr fs_str_va = put_str(fs_code);
    mem.Write<u64>(ptr_arr_va, fs_str_va);
    ctx = {}; ctx.x[0] = fs_id; ctx.x[1] = 1; ctx.x[2] = ptr_arr_va; ctx.x[3] = 0;
    CallGl(gl_rt, mem, "glShaderSource", ctx);
    ctx = {}; ctx.x[0] = fs_id;
    CallGl(gl_rt, mem, "glCompileShader", ctx);
    ctx = {}; ctx.x[0] = fs_id; ctx.x[1] = gl::kGlCompileStatus; ctx.x[2] = status_va;
    CallGl(gl_rt, mem, "glGetShaderiv", ctx);
    CHECK(mem.Read<i32>(status_va) == 1);

    ctx = {};
    CallGl(gl_rt, mem, "glCreateProgram", ctx);
    const u32 prog = static_cast<u32>(ctx.x[0]);
    ctx = {}; ctx.x[0] = prog; ctx.x[1] = vs_id;
    CallGl(gl_rt, mem, "glAttachShader", ctx);
    ctx = {}; ctx.x[0] = prog; ctx.x[1] = fs_id;
    CallGl(gl_rt, mem, "glAttachShader", ctx);
    ctx = {}; ctx.x[0] = prog;
    CallGl(gl_rt, mem, "glLinkProgram", ctx);
    ctx = {}; ctx.x[0] = prog; ctx.x[1] = gl::kGlLinkStatus; ctx.x[2] = status_va;
    CallGl(gl_rt, mem, "glGetProgramiv", ctx);
    CHECK(mem.Read<i32>(status_va) == 1);

    ctx = {}; ctx.x[0] = prog;
    CallGl(gl_rt, mem, "glUseProgram", ctx);

    // 3. VAO + VBO + Vertex Attributes
    const VAddr id_out_va = 0x101120ULL;
    ctx = {}; ctx.x[0] = 1; ctx.x[1] = id_out_va;
    CallGl(gl_rt, mem, "glGenVertexArrays", ctx);
    const u32 vao = mem.Read<u32>(id_out_va);
    ctx = {}; ctx.x[0] = vao;
    CallGl(gl_rt, mem, "glBindVertexArray", ctx);

    ctx = {}; ctx.x[0] = 1; ctx.x[1] = id_out_va;
    CallGl(gl_rt, mem, "glGenBuffers", ctx);
    const u32 vbo = mem.Read<u32>(id_out_va);
    ctx = {}; ctx.x[0] = gl::kGlArrayBuffer; ctx.x[1] = vbo;
    CallGl(gl_rt, mem, "glBindBuffer", ctx);

    const VAddr verts_va = 0x120000ULL;
    const f32 tri_verts[15] = {
        0.0f,  0.5f, 0.0f, 0.5f, 1.0f,
       -0.5f, -0.5f, 0.0f, 0.0f, 0.0f,
        0.5f, -0.5f, 0.0f, 1.0f, 0.0f,
    };
    mem.WriteBytes(verts_va, tri_verts, sizeof(tri_verts));
    ctx = {}; ctx.x[0] = gl::kGlArrayBuffer; ctx.x[1] = sizeof(tri_verts); ctx.x[2] = verts_va; ctx.x[3] = 0x88E4;
    CallGl(gl_rt, mem, "glBufferData", ctx);

    ctx = {}; ctx.x[0] = 0; CallGl(gl_rt, mem, "glEnableVertexAttribArray", ctx);
    ctx = {}; ctx.x[0] = 0; ctx.x[1] = 3; ctx.x[2] = gl::kGlFloat; ctx.x[3] = 0; ctx.x[4] = 20; ctx.x[5] = 0;
    CallGl(gl_rt, mem, "glVertexAttribPointer", ctx);

    ctx = {}; ctx.x[0] = 1; CallGl(gl_rt, mem, "glEnableVertexAttribArray", ctx);
    ctx = {}; ctx.x[0] = 1; ctx.x[1] = 2; ctx.x[2] = gl::kGlFloat; ctx.x[3] = 0; ctx.x[4] = 20; ctx.x[5] = 12;
    CallGl(gl_rt, mem, "glVertexAttribPointer", ctx);

    // 4. Texture (RGB8 -> RGBA8 auto-expansion + mipmaps + Sampler object)
    ctx = {}; ctx.x[0] = 1; ctx.x[1] = id_out_va;
    CallGl(gl_rt, mem, "glGenTextures", ctx);
    const u32 tex = mem.Read<u32>(id_out_va);
    ctx = {}; ctx.x[0] = gl::kGlTexture0;
    CallGl(gl_rt, mem, "glActiveTexture", ctx);
    ctx = {}; ctx.x[0] = gl::kGlTexture2D; ctx.x[1] = tex;
    CallGl(gl_rt, mem, "glBindTexture", ctx);

    // Test GL_UNPACK_ALIGNMENT=1 with a 4x4 RGB8 texture (9th arg passed on AArch64 stack!)
    ctx = {}; ctx.x[0] = gl::kGlUnpackAlignment; ctx.x[1] = 1;
    CallGl(gl_rt, mem, "glPixelStorei", ctx);

    const VAddr pix_va = 0x121000ULL;
    std::vector<u8> rgb_4x4(4 * 4 * 3, 200);
    mem.WriteBytes(pix_va, rgb_4x4.data(), rgb_4x4.size());

    const VAddr stack_va = 0x130000ULL;
    mem.Write<u64>(stack_va, pix_va);  // 9th argument on AArch64 stack!
    ctx = {};
    ctx.sp = stack_va;
    ctx.x[0] = gl::kGlTexture2D;
    ctx.x[1] = 0;
    ctx.x[2] = gl::kGlRgb8;
    ctx.x[3] = 4;
    ctx.x[4] = 4;
    ctx.x[5] = 0;
    ctx.x[6] = gl::kGlRgb;
    ctx.x[7] = gl::kGlUnsignedByte;
    CallGl(gl_rt, mem, "glTexImage2D", ctx);

    ctx = {}; ctx.x[0] = gl::kGlTexture2D;
    CallGl(gl_rt, mem, "glGenerateMipmap", ctx);

    // Dedicated Sampler Object
    ctx = {}; ctx.x[0] = 1; ctx.x[1] = id_out_va;
    CallGl(gl_rt, mem, "glGenSamplers", ctx);
    const u32 samp = mem.Read<u32>(id_out_va);
    ctx = {}; ctx.x[0] = samp; ctx.x[1] = gl::kGlTextureMinFilter; ctx.x[2] = gl::kGlLinearMipmapLinear;
    CallGl(gl_rt, mem, "glSamplerParameteri", ctx);
    ctx = {}; ctx.x[0] = 0; ctx.x[1] = samp;
    CallGl(gl_rt, mem, "glBindSampler", ctx);

    // 5. Uniforms
    ctx = {}; ctx.x[0] = prog; ctx.x[1] = put_str("u_color");
    CallGl(gl_rt, mem, "glGetUniformLocation", ctx);
    const i32 color_loc = static_cast<i32>(static_cast<u32>(ctx.x[0]));
    CHECK(color_loc >= 0);

    ctx = {}; ctx.x[0] = static_cast<u32>(color_loc);
    SetF32(ctx, 0, 1.0f); SetF32(ctx, 1, 0.5f); SetF32(ctx, 2, 0.25f); SetF32(ctx, 3, 1.0f);
    CallGl(gl_rt, mem, "glUniform4f", ctx);

    ctx = {}; ctx.x[0] = prog; ctx.x[1] = put_str("u_tex");
    CallGl(gl_rt, mem, "glGetUniformLocation", ctx);
    const i32 tex_loc = static_cast<i32>(static_cast<u32>(ctx.x[0]));
    CHECK(tex_loc >= 0);
    ctx = {}; ctx.x[0] = static_cast<u32>(tex_loc); ctx.x[1] = 0;
    CallGl(gl_rt, mem, "glUniform1i", ctx);

    // 6. State + Clear + Draw + SwapBuffers
    ctx = {}; ctx.x[0] = 0; ctx.x[1] = 0; ctx.x[2] = 1280; ctx.x[3] = 720;
    CallGl(gl_rt, mem, "glViewport", ctx);
    ctx = {}; ctx.x[0] = gl::kGlBlend;
    CallGl(gl_rt, mem, "glEnable", ctx);
    ctx = {}; ctx.x[0] = gl::kGlSrcAlpha; ctx.x[1] = gl::kGlOneMinusSrcAlpha;
    CallGl(gl_rt, mem, "glBlendFunc", ctx);
    ctx = {}; SetF32(ctx, 0, 0.1f); SetF32(ctx, 1, 0.2f); SetF32(ctx, 2, 0.3f); SetF32(ctx, 3, 1.0f);
    CallGl(gl_rt, mem, "glClearColor", ctx);
    ctx = {}; ctx.x[0] = gl::kGlColorBufferBit | gl::kGlDepthBufferBit;
    CallGl(gl_rt, mem, "glClear", ctx);

    ctx = {}; ctx.x[0] = gl::kGlTriangles; ctx.x[1] = 0; ctx.x[2] = 3;
    CallGl(gl_rt, mem, "glDrawArrays", ctx);

    ctx = {}; ctx.x[0] = dpy; ctx.x[1] = surf;
    CallGl(gl_rt, mem, "eglSwapBuffers", ctx);
    CHECK(ctx.x[0] == gl::kEglTrue);

    // Verify all expected packets were emitted into the shared external GpuCmdWriter!
    auto stream = external_writer.Drain();
    auto pkts = ParseCmdStream(stream);
    CHECK(HasOp(pkts, GpuCmdOp::CreateBufferPool));
    CHECK(HasOp(pkts, GpuCmdOp::UploadBufferData));
    CHECK(HasOp(pkts, GpuCmdOp::CreateTexture));
    CHECK(CountOp(pkts, GpuCmdOp::UploadTexture) >= 3);  // Mip 0 + generated mips 1 & 2!
    CHECK(HasOp(pkts, GpuCmdOp::CreateSampler));
    CHECK(CountOp(pkts, GpuCmdOp::CreateShaderModule) == 2);
    CHECK(HasOp(pkts, GpuCmdOp::SetRenderTargets));
    CHECK(HasOp(pkts, GpuCmdOp::SetViewport));
    CHECK(HasOp(pkts, GpuCmdOp::SetScissor));
    CHECK(HasOp(pkts, GpuCmdOp::SetPipelineState));
    CHECK(HasOp(pkts, GpuCmdOp::SetVertexFormat));
    CHECK(HasOp(pkts, GpuCmdOp::BindVertexBuffer));
    CHECK(HasOp(pkts, GpuCmdOp::BindUniformBuffer));
    CHECK(HasOp(pkts, GpuCmdOp::BindTextureSampler));
    CHECK(HasOp(pkts, GpuCmdOp::ClearColor));
    CHECK(HasOp(pkts, GpuCmdOp::ClearDepthStencil));
    CHECK(HasOp(pkts, GpuCmdOp::DrawArrays));
    CHECK(HasOp(pkts, GpuCmdOp::Present));
}

// ============================================================================
// Test 3: Advanced GLES3 Engine Calls (MapBufferRange, CompressedTex, FBO/Blit, UBO, DrawElementsBaseVertex)
// ============================================================================
void TestGlesAdvancedEngineFeatures() {
    FlatGuestMemory guest(1024 * 1024, 0x200000ULL);
    GuestMemCallbacks mem = guest.Callbacks();
    GlesRuntime gl_rt;
    gl_rt.SetGuestScratchArena(0x280000ULL, 256 * 1024);

    // Init EGL window
    u64 dpy = gl_rt.EglGetDisplay(0);
    gl_rt.EglInitialize(mem, dpy, 0, 0);
    u64 surf = gl_rt.EglCreateWindowSurface(mem, dpy, 1, 0, 0);
    u64 ctx_h = gl_rt.EglCreateContext(mem, dpy, 1, 0, 0);
    gl_rt.EglMakeCurrent(dpy, surf, surf, ctx_h);
    gl_rt.DrainCommands();

    // 3A: glMapBufferRange + guest write + glUnmapBuffer -> UploadBufferData
    const VAddr id_va = 0x201000ULL;
    gl_rt.GlGenBuffers(mem, 1, id_va);
    const u32 ebo = mem.Read<u32>(id_va);
    gl_rt.GlBindBuffer(gl::kGlElementArrayBuffer, ebo);
    gl_rt.GlBufferData(mem, gl::kGlElementArrayBuffer, 64, 0, 0x88E8);
    VAddr mapped = gl_rt.GlMapBufferRange(mem, gl::kGlElementArrayBuffer, 0, 12,
                                          gl::kGlMapWriteBit | gl::kGlMapInvalidateRangeBit);
    CHECK(mapped != 0);
    const u16 indices[6] = {0, 1, 2, 2, 3, 0};
    mem.WriteBytes(mapped, indices, sizeof(indices));
    CHECK(gl_rt.GlUnmapBuffer(mem, gl::kGlElementArrayBuffer) == 1);

    // 3B: Compressed textures (DXT5/BC3 & ASTC 4x4) + partial glTexSubImage2D + GL_UNPACK_ROW_LENGTH + PBO
    gl_rt.GlGenTextures(mem, 1, id_va);
    const u32 ctex = mem.Read<u32>(id_va);
    gl_rt.GlBindTexture(gl::kGlTexture2D, ctex);
    const VAddr comp_va = 0x210000ULL;
    gl_rt.GlCompressedTexImage2D(mem, gl::kGlTexture2D, 0, gl::kGlCompressedRgbaS3tcDxt5, 8, 8, 0, 64, comp_va);

    gl_rt.GlGenTextures(mem, 1, id_va);
    const u32 astc_tex = mem.Read<u32>(id_va);
    gl_rt.GlBindTexture(gl::kGlTexture2D, astc_tex);
    gl_rt.GlCompressedTexImage2D(mem, gl::kGlTexture2D, 0, gl::kGlCompressedRgbaAstc4x4, 8, 8, 0, 64, comp_va);

    // Partial sub-image update with GL_UNPACK_ROW_LENGTH & GL_UNPACK_SKIP_PIXELS
    gl_rt.GlGenTextures(mem, 1, id_va);
    const u32 atlas_tex = mem.Read<u32>(id_va);
    gl_rt.GlBindTexture(gl::kGlTexture2D, atlas_tex);
    gl_rt.GlTexStorage2D(gl::kGlTexture2D, 1, gl::kGlRgba8, 16, 16);
    gl_rt.GlPixelStorei(gl::kGlUnpackRowLength, 8);
    gl_rt.GlPixelStorei(gl::kGlUnpackSkipPixels, 2);
    gl_rt.GlPixelStorei(gl::kGlUnpackSkipRows, 1);
    const VAddr sub_pix_va = 0x211000ULL;
    std::vector<u8> atlas_src(8 * 8 * 4, 0x7F);
    mem.WriteBytes(sub_pix_va, atlas_src.data(), atlas_src.size());
    gl_rt.GlTexSubImage2D(mem, gl::kGlTexture2D, 0, 4, 4, 4, 4, gl::kGlRgba, gl::kGlUnsignedByte, sub_pix_va);
    gl_rt.GlPixelStorei(gl::kGlUnpackRowLength, 0);
    gl_rt.GlPixelStorei(gl::kGlUnpackSkipPixels, 0);
    gl_rt.GlPixelStorei(gl::kGlUnpackSkipRows, 0);

    // 3B2: Explicit UBO block binding (`glGetUniformBlockIndex` + `glUniformBlockBinding` + `glBindBufferRange`)
    //      plus transposed `glUniformMatrix4fv` verification
    const char* vs_ubo = R"GLSL(
        #version 300 es
        layout(location = 0) in vec3 a_pos;
        layout(std140, binding = 0) uniform CameraBlock { mat4 vp; };
        uniform mat4 u_xform;
        void main() { gl_Position = vp * u_xform * vec4(a_pos, 1.0); }
    )GLSL";
    const char* fs_ubo = R"GLSL(
        #version 300 es
        precision mediump float;
        out vec4 fragColor;
        void main() { fragColor = vec4(1.0); }
    )GLSL";
    auto put_cstr = [&](VAddr va, std::string_view s) {
        mem.WriteBytes(va, s.data(), s.size());
        const u8 nul = 0;
        mem.WriteBytes(va + s.size(), &nul, 1);
    };
    const u32 sh_vs = gl_rt.GlCreateShader(gl::kGlVertexShader);
    const u32 sh_fs = gl_rt.GlCreateShader(gl::kGlFragmentShader);
    put_cstr(0x220000ULL, vs_ubo);
    mem.Write<u64>(0x221000ULL, 0x220000ULL);
    gl_rt.GlShaderSource(mem, sh_vs, 1, 0x221000ULL, 0);
    gl_rt.GlCompileShader(sh_vs);
    put_cstr(0x220800ULL, fs_ubo);
    mem.Write<u64>(0x221008ULL, 0x220800ULL);
    gl_rt.GlShaderSource(mem, sh_fs, 1, 0x221008ULL, 0);
    gl_rt.GlCompileShader(sh_fs);
    const u32 ubo_prog = gl_rt.GlCreateProgram();
    gl_rt.GlAttachShader(ubo_prog, sh_vs);
    gl_rt.GlAttachShader(ubo_prog, sh_fs);
    gl_rt.GlLinkProgram(ubo_prog);
    gl_rt.GlUseProgram(ubo_prog);

    put_cstr(0x221100ULL, "CameraBlock");
    const u32 blk_idx = gl_rt.GlGetUniformBlockIndex(mem, ubo_prog, 0x221100ULL);
    CHECK(blk_idx != gl::kGlInvalidIndex);
    gl_rt.GlUniformBlockBinding(ubo_prog, blk_idx, 2);

    gl_rt.GlGenBuffers(mem, 1, id_va);
    const u32 ubo_buf = mem.Read<u32>(id_va);
    gl_rt.GlBindBuffer(gl::kGlUniformBuffer, ubo_buf);
    gl_rt.GlBufferData(mem, gl::kGlUniformBuffer, 256, 0, 0x88E8);
    gl_rt.GlBindBufferRange(gl::kGlUniformBuffer, 2, ubo_buf, 0, 256);

    put_cstr(0x221140ULL, "u_xform");
    const i32 xform_loc = gl_rt.GlGetUniformLocation(mem, ubo_prog, 0x221140ULL);
    CHECK(xform_loc >= 0);
    const f32 mat_row_major[16] = {
        1.0f, 2.0f, 3.0f, 4.0f,
        5.0f, 6.0f, 7.0f, 8.0f,
        9.0f, 10.0f, 11.0f, 12.0f,
        13.0f, 14.0f, 15.0f, 16.0f,
    };
    mem.WriteBytes(0x221200ULL, mat_row_major, sizeof(mat_row_major));
    gl_rt.GlUniformMatrix4fv(mem, xform_loc, 1, 1 /*transpose*/, 0x221200ULL);

    // Sync fence + CopyBufferSubData
    gl_rt.GlGenBuffers(mem, 1, id_va);
    const u32 dst_buf = mem.Read<u32>(id_va);
    gl_rt.GlBindBuffer(gl::kGlCopyReadBuffer, ubo_buf);
    gl_rt.GlBindBuffer(gl::kGlCopyWriteBuffer, dst_buf);
    gl_rt.GlBufferData(mem, gl::kGlCopyWriteBuffer, 256, 0, 0x88E8);
    gl_rt.GlCopyBufferSubData(gl::kGlCopyReadBuffer, gl::kGlCopyWriteBuffer, 0, 0, 64);
    const u64 sync = gl_rt.GlFenceSync(gl::kGlSyncGpuCommandsComplete, 0);
    CHECK(gl_rt.GlClientWaitSync(sync, 0, 0) == gl::kGlAlreadySignaled);
    gl_rt.GlDeleteSync(sync);

    // 3C: Offscreen FBO + RBO + glClearBufferfv + glDrawElementsBaseVertex + glBlitFramebuffer
    gl_rt.GlGenTextures(mem, 1, id_va);
    const u32 rt_tex = mem.Read<u32>(id_va);
    gl_rt.GlBindTexture(gl::kGlTexture2D, rt_tex);
    gl_rt.GlTexStorage2D(gl::kGlTexture2D, 1, gl::kGlRgba8, 512, 512);

    gl_rt.GlGenRenderbuffers(mem, 1, id_va);
    const u32 rbo = mem.Read<u32>(id_va);
    gl_rt.GlBindRenderbuffer(gl::kGlRenderbuffer, rbo);
    gl_rt.GlRenderbufferStorage(gl::kGlRenderbuffer, gl::kGlDepth24Stencil8, 512, 512);

    gl_rt.GlGenFramebuffers(mem, 1, id_va);
    const u32 fbo = mem.Read<u32>(id_va);
    gl_rt.GlBindFramebuffer(gl::kGlFramebuffer, fbo);
    gl_rt.GlFramebufferTexture2D(gl::kGlFramebuffer, gl::kGlColorAttachment0, gl::kGlTexture2D, rt_tex, 0);
    gl_rt.GlFramebufferRenderbuffer(gl::kGlFramebuffer, gl::kGlDepthStencilAttach, gl::kGlRenderbuffer, rbo);
    CHECK(gl_rt.GlCheckFramebufferStatus(gl::kGlFramebuffer) == gl::kGlFramebufferComplete);

    const VAddr clr_va = 0x201020ULL;
    const f32 clr[4] = {0.25f, 0.5f, 0.75f, 1.0f};
    mem.WriteBytes(clr_va, clr, sizeof(clr));
    gl_rt.GlClearBufferfv(mem, gl::kGlColor, 0, clr_va);

    gl_rt.GlDrawElementsBaseVertex(mem, gl::kGlTriangles, 6, gl::kGlUnsignedShort, 0, 4);

    // Blit offscreen FBO -> default framebuffer 0
    gl_rt.GlBindFramebuffer(gl::kGlReadFramebuffer, fbo);
    gl_rt.GlBindFramebuffer(gl::kGlDrawFramebuffer, 0);
    gl_rt.GlBlitFramebuffer(0, 0, 512, 512, 0, 0, 512, 512, gl::kGlColorBufferBit, gl::kGlLinear);

    auto stream = gl_rt.DrainCommands();
    auto pkts = ParseCmdStream(stream);
    CHECK(HasOp(pkts, GpuCmdOp::UploadBufferData));
    CHECK(HasOp(pkts, GpuCmdOp::CreateTexture));
    CHECK(HasOp(pkts, GpuCmdOp::UploadTexture));
    CHECK(HasOp(pkts, GpuCmdOp::SetRenderTargets));
    CHECK(HasOp(pkts, GpuCmdOp::ClearColor));
    CHECK(HasOp(pkts, GpuCmdOp::BindIndexBuffer));
    CHECK(HasOp(pkts, GpuCmdOp::DrawElements));
    CHECK(HasOp(pkts, GpuCmdOp::CopyTextureToTexture));
    CHECK(HasOp(pkts, GpuCmdOp::CopyBufferToTexture));
    CHECK(HasOp(pkts, GpuCmdOp::CopyBufferToBuffer));
    CHECK(HasOp(pkts, GpuCmdOp::BindUniformBuffer));
    CHECK(HasOp(pkts, GpuCmdOp::SignalSync));

    // Verify BC3 & ASTC 4x4 compressed formats + explicit UBO binding slot 1 (non-colliding with u_gl slot 0!)
    bool found_bc3 = false;
    bool found_astc = false;
    bool found_explicit_ubo_slot1 = false;
    for (const auto& p : pkts) {
        if (p.op == GpuCmdOp::CreateTexture) {
            GpuCmdCreateTexture pkt{};
            std::memcpy(&pkt, stream.data() + p.offset, sizeof(pkt));
            if (pkt.format == static_cast<u32>(GpuFormat::BC3RgbaUnorm)) found_bc3 = true;
            if (pkt.format == static_cast<u32>(GpuFormat::ASTC4x4Unorm)) found_astc = true;
        } else if (p.op == GpuCmdOp::BindUniformBuffer) {
            GpuCmdBindBuffer pkt{};
            std::memcpy(&pkt, stream.data() + p.offset, sizeof(pkt));
            if (pkt.slot == 1) found_explicit_ubo_slot1 = true;
        }
    }
    CHECK(found_bc3);
    CHECK(found_astc);
    CHECK(found_explicit_ubo_slot1);
}

// ============================================================================
// Helper: Build valid minimal binary SPIR-V Vertex & Fragment modules
// ============================================================================
void EmitSpvInst(std::vector<u32>& out, u16 op, std::initializer_list<u32> args) {
    const u16 wc = static_cast<u16>(1 + args.size());
    out.push_back((static_cast<u32>(wc) << 16) | op);
    for (u32 a : args) out.push_back(a);
}

void EmitSpvStringInst(std::vector<u32>& out, u16 op, std::initializer_list<u32> prefix, std::string_view str) {
    const size_t str_words = (str.size() + 4) / 4;
    const u16 wc = static_cast<u16>(1 + prefix.size() + str_words);
    out.push_back((static_cast<u32>(wc) << 16) | op);
    for (u32 a : prefix) out.push_back(a);
    for (size_t w = 0; w < str_words; ++w) {
        u32 word = 0;
        for (size_t b = 0; b < 4; ++b) {
            const size_t idx = w * 4 + b;
            if (idx < str.size()) word |= static_cast<u32>(static_cast<u8>(str[idx])) << (b * 8);
        }
        out.push_back(word);
    }
}

std::vector<u32> BuildTestSpirvVertex() {
    std::vector<u32> spv = {0x07230203u, 0x00010000u, 0u, 32u, 0u};
    // OpEntryPoint Vertex %main "main" %inPos %outPos
    EmitSpvStringInst(spv, 15, {0, 4}, "main");
    EmitSpvStringInst(spv, 5, {10}, "in_pos");
    EmitSpvStringInst(spv, 5, {11}, "out_pos");
    EmitSpvInst(spv, 71, {10, 30, 0});   // OpDecorate %10 Location 0
    EmitSpvInst(spv, 71, {11, 11, 0});   // OpDecorate %11 BuiltIn Position

    EmitSpvInst(spv, 19, {1});           // %1 = OpTypeVoid
    EmitSpvInst(spv, 33, {2, 1});        // %2 = OpTypeFunction %1
    EmitSpvInst(spv, 22, {3, 32});       // %3 = OpTypeFloat 32
    EmitSpvInst(spv, 23, {5, 3, 4});     // %5 = OpTypeVector %3 4
    EmitSpvInst(spv, 32, {6, 1, 5});     // %6 = OpTypePointer Input %5
    EmitSpvInst(spv, 32, {7, 3, 5});     // %7 = OpTypePointer Output %5
    EmitSpvInst(spv, 59, {6, 10, 1});    // %10 = OpVariable %6 Input
    EmitSpvInst(spv, 59, {7, 11, 3});    // %11 = OpVariable %7 Output

    EmitSpvInst(spv, 54, {1, 4, 0, 2});  // OpFunction
    EmitSpvInst(spv, 248, {12});         // OpLabel
    EmitSpvInst(spv, 61, {5, 13, 10});   // %13 = OpLoad %5 %10
    EmitSpvInst(spv, 62, {11, 13});      // OpStore %11 %13
    EmitSpvInst(spv, 253, {});           // OpReturn
    EmitSpvInst(spv, 56, {});            // OpFunctionEnd
    return spv;
}

std::vector<u32> BuildTestSpirvFragment() {
    std::vector<u32> spv = {0x07230203u, 0x00010000u, 0u, 32u, 0u};
    EmitSpvStringInst(spv, 15, {4, 4}, "main");  // Fragment
    EmitSpvStringInst(spv, 5, {10}, "out_color");
    EmitSpvInst(spv, 71, {10, 30, 0});   // Location 0

    EmitSpvInst(spv, 19, {1});           // void
    EmitSpvInst(spv, 33, {2, 1});        // fn() -> void
    EmitSpvInst(spv, 22, {3, 32});       // f32
    EmitSpvInst(spv, 23, {5, 3, 4});     // vec4<f32>
    EmitSpvInst(spv, 32, {7, 3, 5});     // Output ptr
    u32 f1 = 0x3F800000u;                // 1.0f
    u32 f0 = 0x00000000u;                // 0.0f
    EmitSpvInst(spv, 43, {3, 8, f1});    // %8 = 1.0
    EmitSpvInst(spv, 43, {3, 9, f0});    // %9 = 0.0
    EmitSpvInst(spv, 44, {5, 11, 8, 9, 9, 8});  // %11 = vec4(1, 0, 0, 1)
    EmitSpvInst(spv, 59, {7, 10, 3});    // %10 = Output var

    EmitSpvInst(spv, 54, {1, 4, 0, 2});
    EmitSpvInst(spv, 248, {12});
    EmitSpvInst(spv, 62, {10, 11});      // out_color = vec4(1, 0, 0, 1)
    EmitSpvInst(spv, 253, {});
    EmitSpvInst(spv, 56, {});
    return spv;
}

// ============================================================================
// Test 4: SPIR-V -> WGSL & Lightweight VulkanRuntime End-to-End Draw Sequence
// ============================================================================
void TestSpirvAndVulkanRuntime() {
    auto vs_spv = BuildTestSpirvVertex();
    auto fs_spv = BuildTestSpirvFragment();

    auto vs_res = CompileSpirvToWgsl(vs_spv);
    CHECK(vs_res.success);
    CHECK(vs_res.stage == SpirvStage::Vertex);
    CHECK(vs_res.wgsl.find("@vertex") != std::string::npos);
    CHECK(vs_res.wgsl.find("@location(0) in_pos: vec4<f32>") != std::string::npos);
    CHECK(vs_res.wgsl.find("_out.gl_Position = _in.in_pos;") != std::string::npos);

    auto fs_res = CompileSpirvToWgsl(fs_spv);
    CHECK(fs_res.success);
    CHECK(fs_res.stage == SpirvStage::Fragment);
    CHECK(fs_res.wgsl.find("@fragment") != std::string::npos);
    CHECK(fs_res.wgsl.find("@location(0) out_color: vec4<f32>") != std::string::npos);

    // End-to-end VulkanRuntime sequence via AAPCS64 Dispatch
    FlatGuestMemory guest(512 * 1024, 0x300000ULL);
    GuestMemCallbacks mem = guest.Callbacks();
    VulkanRuntime vk_rt;
    vk_rt.SetGuestScratchArena(0x340000ULL, 128 * 1024);

    // vkGetInstanceProcAddr
    const VAddr proc_str = 0x301000ULL;
    const char kCreateVi[] = "vkCreateViSurfaceNN";
    mem.WriteBytes(proc_str, kCreateVi, sizeof(kCreateVi));
    abi::CpuContext ctx{};
    ctx.x[0] = 0; ctx.x[1] = proc_str;
    CallVk(vk_rt, mem, "vkGetInstanceProcAddr", ctx);
    CHECK(ctx.x[0] == VulkanRuntime::GetProcAddress("vkCreateViSurfaceNN"));

    // vkCreateInstance -> vkEnumeratePhysicalDevices -> vkCreateDevice -> vkGetDeviceQueue
    const VAddr out_h = 0x302000ULL;
    ctx = {}; ctx.x[2] = out_h;
    CallVk(vk_rt, mem, "vkCreateInstance", ctx);
    const u64 inst = mem.Read<u64>(out_h);
    CHECK(inst != 0);

    const VAddr cnt_va = 0x302010ULL, pd_va = 0x302018ULL;
    mem.Write<u32>(cnt_va, 1);
    ctx = {}; ctx.x[0] = inst; ctx.x[1] = cnt_va; ctx.x[2] = pd_va;
    CallVk(vk_rt, mem, "vkEnumeratePhysicalDevices", ctx);
    const u64 pd = mem.Read<u64>(pd_va);
    CHECK(pd != 0);

    ctx = {}; ctx.x[0] = pd; ctx.x[3] = out_h;
    CallVk(vk_rt, mem, "vkCreateDevice", ctx);
    const u64 dev = mem.Read<u64>(out_h);
    CHECK(dev != 0);

    ctx = {}; ctx.x[0] = dev; ctx.x[3] = out_h;
    CallVk(vk_rt, mem, "vkGetDeviceQueue", ctx);
    const u64 queue = mem.Read<u64>(out_h);
    CHECK(queue != 0);

    // VK_NN_vi_surface + VK_KHR_swapchain
    ctx = {}; ctx.x[0] = inst; ctx.x[3] = out_h;
    CallVk(vk_rt, mem, "vkCreateViSurfaceNN", ctx);
    const u64 surface = mem.Read<u64>(out_h);
    CHECK(surface != 0);

    const VAddr sc_ci = 0x302100ULL;
    mem.Write<u64>(sc_ci + 24, surface);
    mem.Write<u32>(sc_ci + 32, 2);
    mem.Write<u32>(sc_ci + 36, vk::kVkFormatR8G8B8A8Unorm);
    mem.Write<u32>(sc_ci + 44, 1280);
    mem.Write<u32>(sc_ci + 48, 720);
    ctx = {}; ctx.x[0] = dev; ctx.x[1] = sc_ci; ctx.x[3] = out_h;
    CallVk(vk_rt, mem, "vkCreateSwapchainKHR", ctx);
    const u64 swapchain = mem.Read<u64>(out_h);
    CHECK(swapchain != 0);

    const VAddr imgs_va = 0x302200ULL;
    mem.Write<u32>(cnt_va, 2);
    ctx = {}; ctx.x[0] = dev; ctx.x[1] = swapchain; ctx.x[2] = cnt_va; ctx.x[3] = imgs_va;
    CallVk(vk_rt, mem, "vkGetSwapchainImagesKHR", ctx);
    const u64 sc_img0 = mem.Read<u64>(imgs_va);
    CHECK(sc_img0 != 0);

    const VAddr iv_ci = 0x302240ULL;
    mem.Write<u64>(iv_ci + 24, sc_img0);
    ctx = {}; ctx.x[0] = dev; ctx.x[1] = iv_ci; ctx.x[3] = out_h;
    CallVk(vk_rt, mem, "vkCreateImageView", ctx);
    const u64 iv0 = mem.Read<u64>(out_h);

    const VAddr fb_ci = 0x302280ULL;
    const VAddr att_va = 0x3022E0ULL;
    mem.Write<u64>(att_va, iv0);
    mem.Write<u32>(fb_ci + 32, 1);
    mem.Write<u64>(fb_ci + 40, att_va);
    mem.Write<u32>(fb_ci + 48, 1280);
    mem.Write<u32>(fb_ci + 52, 720);
    ctx = {}; ctx.x[0] = dev; ctx.x[1] = fb_ci; ctx.x[3] = out_h;
    CallVk(vk_rt, mem, "vkCreateFramebuffer", ctx);
    const u64 fb = mem.Read<u64>(out_h);

    // Shader modules + graphics pipeline
    const VAddr vs_spv_va = 0x310000ULL, fs_spv_va = 0x311000ULL;
    mem.WriteBytes(vs_spv_va, vs_spv.data(), vs_spv.size() * 4);
    mem.WriteBytes(fs_spv_va, fs_spv.data(), fs_spv.size() * 4);

    const VAddr sm_ci = 0x302300ULL;
    mem.Write<u64>(sm_ci + 24, vs_spv.size() * 4);
    mem.Write<u64>(sm_ci + 32, vs_spv_va);
    ctx = {}; ctx.x[0] = dev; ctx.x[1] = sm_ci; ctx.x[3] = out_h;
    CallVk(vk_rt, mem, "vkCreateShaderModule", ctx);
    const u64 vs_mod = mem.Read<u64>(out_h);

    mem.Write<u64>(sm_ci + 24, fs_spv.size() * 4);
    mem.Write<u64>(sm_ci + 32, fs_spv_va);
    ctx = {}; ctx.x[0] = dev; ctx.x[1] = sm_ci; ctx.x[3] = out_h;
    CallVk(vk_rt, mem, "vkCreateShaderModule", ctx);
    const u64 fs_mod = mem.Read<u64>(out_h);

    const VAddr stages_va = 0x302400ULL;
    mem.Write<u32>(stages_va + 20, vk::kVkShaderStageVertex);
    mem.Write<u64>(stages_va + 24, vs_mod);
    mem.Write<u32>(stages_va + 48 + 20, vk::kVkShaderStageFragment);
    mem.Write<u64>(stages_va + 48 + 24, fs_mod);

    const VAddr pipe_ci = 0x302500ULL;
    mem.Write<u32>(pipe_ci + 20, 2);
    mem.Write<u64>(pipe_ci + 24, stages_va);
    ctx = {}; ctx.x[0] = dev; ctx.x[2] = 1; ctx.x[3] = pipe_ci; ctx.x[5] = out_h;
    CallVk(vk_rt, mem, "vkCreateGraphicsPipelines", ctx);
    const u64 pipeline = mem.Read<u64>(out_h);
    CHECK(pipeline != 0);

    // Command buffer recording + submit + present
    const VAddr cb_ai = 0x302600ULL;
    mem.Write<u32>(cb_ai + 28, 1);
    ctx = {}; ctx.x[0] = dev; ctx.x[1] = cb_ai; ctx.x[2] = out_h;
    CallVk(vk_rt, mem, "vkAllocateCommandBuffers", ctx);
    const u64 cb = mem.Read<u64>(out_h);
    CHECK(cb != 0);

    ctx = {}; ctx.x[0] = cb; CallVk(vk_rt, mem, "vkBeginCommandBuffer", ctx);

    const VAddr rp_bi = 0x302700ULL;
    const VAddr clr_va = 0x302760ULL;
    const f32 clr[4] = {0.0f, 0.25f, 0.5f, 1.0f};
    mem.WriteBytes(clr_va, clr, sizeof(clr));
    mem.Write<u64>(rp_bi + 24, fb);
    mem.Write<u32>(rp_bi + 40, 1280);
    mem.Write<u32>(rp_bi + 44, 720);
    mem.Write<u32>(rp_bi + 48, 1);
    mem.Write<u64>(rp_bi + 56, clr_va);
    ctx = {}; ctx.x[0] = cb; ctx.x[1] = rp_bi; CallVk(vk_rt, mem, "vkCmdBeginRenderPass", ctx);

    ctx = {}; ctx.x[0] = cb; ctx.x[1] = 0; ctx.x[2] = pipeline; CallVk(vk_rt, mem, "vkCmdBindPipeline", ctx);
    ctx = {}; ctx.x[0] = cb; ctx.x[1] = 3; ctx.x[2] = 1; ctx.x[3] = 0; ctx.x[4] = 0;
    CallVk(vk_rt, mem, "vkCmdDraw", ctx);
    ctx = {}; ctx.x[0] = cb; CallVk(vk_rt, mem, "vkCmdEndRenderPass", ctx);
    ctx = {}; ctx.x[0] = cb; CallVk(vk_rt, mem, "vkEndCommandBuffer", ctx);

    const VAddr submit_va = 0x302800ULL, cb_arr_va = 0x302860ULL;
    mem.Write<u64>(cb_arr_va, cb);
    mem.Write<u32>(submit_va + 40, 1);
    mem.Write<u64>(submit_va + 48, cb_arr_va);
    ctx = {}; ctx.x[0] = queue; ctx.x[1] = 1; ctx.x[2] = submit_va;
    CallVk(vk_rt, mem, "vkQueueSubmit", ctx);

    const VAddr img_idx_va = 0x302880ULL;
    ctx = {}; ctx.x[0] = dev; ctx.x[1] = swapchain; ctx.x[5] = img_idx_va;
    CallVk(vk_rt, mem, "vkAcquireNextImageKHR", ctx);

    const VAddr pres_va = 0x302900ULL, sc_arr_va = 0x302960ULL;
    mem.Write<u64>(sc_arr_va, swapchain);
    mem.Write<u32>(pres_va + 32, 1);
    mem.Write<u64>(pres_va + 40, sc_arr_va);
    mem.Write<u64>(pres_va + 48, img_idx_va);
    ctx = {}; ctx.x[0] = queue; ctx.x[1] = pres_va;
    CallVk(vk_rt, mem, "vkQueuePresentKHR", ctx);

    auto stream = vk_rt.DrainCommands();
    auto pkts = ParseCmdStream(stream);
    CHECK(CountOp(pkts, GpuCmdOp::CreateTexture) == 2);
    CHECK(CountOp(pkts, GpuCmdOp::CreateShaderModule) == 2);
    CHECK(HasOp(pkts, GpuCmdOp::SetRenderTargets));
    CHECK(HasOp(pkts, GpuCmdOp::ClearColor));
    CHECK(HasOp(pkts, GpuCmdOp::SetPipelineState));
    CHECK(HasOp(pkts, GpuCmdOp::DrawArrays));
    CHECK(HasOp(pkts, GpuCmdOp::Present));
}

#ifdef WASMNX_TEST_WITH_RECOMPILER
// ============================================================================
// Test 5: Recompiler Auto-Hook Recognition for EGL / GL / Vulkan alongside NVN
// ============================================================================
void TestRecompilerAutoHooks() {
    // 6 AArch64 RET instructions (0xD65F03C0), one per exported symbol
    constexpr u32 kRet = 0xD65F03C0u;
    std::vector<u8> code(6 * 4);
    for (size_t i = 0; i < 6; ++i) {
        std::memcpy(code.data() + i * 4, &kRet, 4);
    }

    loader::LoadedModule mod = loader::LoadRawCode(code, "gl_vk_nvn_test");
    const char* syms[6] = {
        "nvnBootstrapLoader",
        "eglInitialize",
        "eglSwapBuffers",
        "glDrawArrays",
        "vkGetInstanceProcAddr",
        "vkCreateViSurfaceNN",
    };
    for (u32 i = 0; i < 6; ++i) {
        loader::Symbol s;
        s.name = syms[i];
        s.offset = static_cast<u64>(i) * 4ULL;
        s.size = 4;
        s.type = 2;   // STT_FUNC
        s.bind = 1;   // STB_GLOBAL
        s.shndx = 1;  // defined
        s.index = i;
        mod.symbols.push_back(s);
        mod.symbol_by_name[s.name] = i;
    }

    auto res = recompiler::RecompileLoadedModule(mod);
    CHECK(res.ok);
    CHECK(res.functions.size() == 6);

    auto find_fn = [&](std::string_view name) -> const recompiler::RecompiledFunctionMeta* {
        for (const auto& f : res.functions) {
            if (f.symbol_name == name) return &f;
        }
        return nullptr;
    };

    const auto* f_nvn = find_fn("nvnBootstrapLoader");
    CHECK(f_nvn && f_nvn->is_interposed && f_nvn->hook_id == abi::kHookNvnBootstrapLoader);

    const auto* f_egl_init = find_fn("eglInitialize");
    CHECK(f_egl_init && f_egl_init->is_interposed &&
          f_egl_init->hook_id == interpose::FindEglGlesHookId("eglInitialize").value());

    const auto* f_egl_swap = find_fn("eglSwapBuffers");
    CHECK(f_egl_swap && f_egl_swap->is_interposed &&
          f_egl_swap->hook_id == interpose::FindEglGlesHookId("eglSwapBuffers").value());

    const auto* f_gl_draw = find_fn("glDrawArrays");
    CHECK(f_gl_draw && f_gl_draw->is_interposed &&
          f_gl_draw->hook_id == interpose::FindEglGlesHookId("glDrawArrays").value());

    const auto* f_vk_gpa = find_fn("vkGetInstanceProcAddr");
    CHECK(f_vk_gpa && f_vk_gpa->is_interposed &&
          f_vk_gpa->hook_id == interpose::FindVulkanHookId("vkGetInstanceProcAddr").value());

    const auto* f_vk_vi = find_fn("vkCreateViSurfaceNN");
    CHECK(f_vk_vi && f_vk_vi->is_interposed &&
          f_vk_vi->hook_id == interpose::FindVulkanHookId("vkCreateViSurfaceNN").value());
}
#endif

}  // namespace

int main() {
    TestGlslToWgsl();
    TestGlesRuntimeEndToEnd();
    TestGlesAdvancedEngineFeatures();
    TestSpirvAndVulkanRuntime();
#ifdef WASMNX_TEST_WITH_RECOMPILER
    TestRecompilerAutoHooks();
#endif

    if (g_failures != 0) {
        std::cerr << "FAILED: " << g_failures << " assertion(s) failed\n";
        return 1;
    }
    std::cout << "PASS: test_gles_vk (GLSL->WGSL, EGL+GLES3 runtime, SPIR-V->WGSL, Vulkan runtime, recompiler auto-hooks)\n";
    return 0;
}
