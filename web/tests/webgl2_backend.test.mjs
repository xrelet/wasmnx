import assert from 'node:assert/strict';
import test from 'node:test';

import {
  GPU_PRESENT_FLAG_FLIP_Y,
  GpuCmdOp,
  GpuCmdStreamBuilder,
  GpuFormat,
  GpuIndexType,
  GpuShaderStage,
  GpuTextureTarget,
  GpuTopology,
} from '../src/gpu/gpu_cmd_types.ts';
import { WebGl2Executor } from '../src/gpu/webgl2_executor.ts';
import { translateWgslToGlsl300 } from '../src/gpu/wgsl_to_glsl.ts';

function createMockWebGl2Context(options = {}) {
  const uboAlign = options.uboAlign ?? 256;
  const created = {
    buffers: new Set(),
    textures: new Set(),
    samplers: new Set(),
    shaders: new Set(),
    programs: new Set(),
    framebuffers: new Set(),
    vaos: new Set(),
  };
  const deleted = {
    buffers: new Set(),
    textures: new Set(),
    samplers: new Set(),
    shaders: new Set(),
    programs: new Set(),
    framebuffers: new Set(),
    vaos: new Set(),
  };
  let nextId = 1;
  const calls = {
    shaderSources: [],
    linkedPrograms: [],
    uniformBlockBindings: [],
    bindBufferRanges: [],
    copyBufferSubData: [],
    drawArrays: [],
    drawElements: [],
    uniform1i: [],
    uniform4f: [],
    texParameteri: [],
    texSubImage2D: [],
    clearBufferfv: [],
    blitFramebuffer: [],
  };

  const makeHandle = (kind, set) => {
    const h = { kind, id: nextId++ };
    set.add(h);
    return h;
  };

  const gl = {
    drawingBufferWidth: 1280,
    drawingBufferHeight: 720,

    // Constants
    VERTEX_SHADER: 0x8b31,
    FRAGMENT_SHADER: 0x8b30,
    COMPILE_STATUS: 0x8b81,
    LINK_STATUS: 0x8b82,
    INVALID_INDEX: 0xffffffff,
    RENDERER: 0x1f01,
    UNIFORM_BUFFER_OFFSET_ALIGNMENT: 0x8a34,
    MAX_TEXTURE_SIZE: 0x0d33,
    MAX_COLOR_ATTACHMENTS: 0x8cdf,
    MAX_VERTEX_ATTRIBS: 0x8869,
    MAX_COMBINED_TEXTURE_IMAGE_UNITS: 0x8b4d,
    MAX_UNIFORM_BUFFER_BINDINGS: 0x8a2f,

    ARRAY_BUFFER: 0x8892,
    ELEMENT_ARRAY_BUFFER: 0x8893,
    UNIFORM_BUFFER: 0x8a11,
    COPY_READ_BUFFER: 0x8f36,
    COPY_WRITE_BUFFER: 0x8f37,
    PIXEL_UNPACK_BUFFER: 0x88ec,
    STATIC_DRAW: 0x88e4,
    DYNAMIC_DRAW: 0x88e8,
    DYNAMIC_COPY: 0x88ea,

    TEXTURE0: 0x84c0,
    TEXTURE_2D: 0x0de1,
    TEXTURE_3D: 0x806f,
    TEXTURE_CUBE_MAP: 0x8513,
    TEXTURE_CUBE_MAP_POSITIVE_X: 0x8515,
    TEXTURE_2D_ARRAY: 0x8c1a,
    TEXTURE_MIN_FILTER: 0x2801,
    TEXTURE_MAG_FILTER: 0x2800,
    TEXTURE_WRAP_S: 0x2802,
    TEXTURE_WRAP_T: 0x2803,
    TEXTURE_WRAP_R: 0x8072,
    TEXTURE_MIN_LOD: 0x813a,
    TEXTURE_MAX_LOD: 0x813b,
    TEXTURE_MAX_LEVEL: 0x813d,
    TEXTURE_COMPARE_MODE: 0x884c,
    TEXTURE_COMPARE_FUNC: 0x884d,
    COMPARE_REF_TO_TEXTURE: 0x884e,
    NEAREST: 0x2600,
    LINEAR: 0x2601,
    NEAREST_MIPMAP_NEAREST: 0x2700,
    LINEAR_MIPMAP_NEAREST: 0x2701,
    NEAREST_MIPMAP_LINEAR: 0x2702,
    LINEAR_MIPMAP_LINEAR: 0x2703,
    REPEAT: 0x2901,
    MIRRORED_REPEAT: 0x8370,
    CLAMP_TO_EDGE: 0x812f,
    UNPACK_ALIGNMENT: 0x0cf5,
    UNPACK_ROW_LENGTH: 0x0cf2,

    RGBA: 0x1908,
    RGBA8: 0x8058,
    SRGB8_ALPHA8: 0x8c43,
    RGBA8_SNORM: 0x8f97,
    RGBA8UI: 0x8d7c,
    RGBA8I: 0x8d8e,
    RGBA_INTEGER: 0x8d99,
    RGB: 0x1907,
    RED: 0x1903,
    RED_INTEGER: 0x8d94,
    RG: 0x8227,
    RG_INTEGER: 0x8228,
    R8: 0x8229,
    R8_SNORM: 0x8f94,
    R8UI: 0x8232,
    R8I: 0x8231,
    RG8: 0x822b,
    RG8_SNORM: 0x8f95,
    RG8UI: 0x8238,
    RG8I: 0x8237,
    R16F: 0x822d,
    R16UI: 0x8234,
    R16I: 0x8233,
    RG16F: 0x822f,
    RG16UI: 0x823a,
    RG16I: 0x8239,
    R32F: 0x822e,
    R32UI: 0x8236,
    R32I: 0x8235,
    RG32F: 0x8230,
    RG32UI: 0x823c,
    RG32I: 0x823b,
    RGBA16F: 0x881a,
    RGBA16UI: 0x8d76,
    RGBA16I: 0x8d88,
    RGBA32F: 0x8814,
    RGBA32UI: 0x8d70,
    RGBA32I: 0x8d82,
    RGB10_A2: 0x8059,
    R11F_G11F_B10F: 0x8c3a,
    DEPTH_COMPONENT16: 0x81a5,
    DEPTH24_STENCIL8: 0x88f0,
    DEPTH_COMPONENT32F: 0x8cac,
    DEPTH32F_STENCIL8: 0x8cad,
    DEPTH_COMPONENT: 0x1902,
    DEPTH_STENCIL: 0x84f9,

    BYTE: 0x1400,
    UNSIGNED_BYTE: 0x1401,
    SHORT: 0x1402,
    UNSIGNED_SHORT: 0x1403,
    INT: 0x1404,
    UNSIGNED_INT: 0x1405,
    FLOAT: 0x1406,
    HALF_FLOAT: 0x140b,
    UNSIGNED_INT_2_10_10_10_REV: 0x8368,
    UNSIGNED_INT_10F_11F_11F_REV: 0x8c3b,
    UNSIGNED_INT_24_8: 0x84fa,
    FLOAT_32_UNSIGNED_INT_24_8_REV: 0x8dad,

    FRAMEBUFFER: 0x8d40,
    READ_FRAMEBUFFER: 0x8ca8,
    DRAW_FRAMEBUFFER: 0x8ca9,
    COLOR_ATTACHMENT0: 0x8ce0,
    DEPTH_ATTACHMENT: 0x8d00,
    DEPTH_STENCIL_ATTACHMENT: 0x821a,
    NONE: 0,
    COLOR: 0x1800,
    DEPTH: 0x1801,
    STENCIL: 0x1802,
    COLOR_BUFFER_BIT: 0x4000,
    DEPTH_BUFFER_BIT: 0x0100,
    STENCIL_BUFFER_BIT: 0x0400,

    SCISSOR_TEST: 0x0c11,
    DEPTH_TEST: 0x0b71,
    CULL_FACE: 0x0b44,
    BLEND: 0x0be2,
    FRONT: 0x0404,
    BACK: 0x0405,
    CW: 0x0900,
    CCW: 0x0901,
    NEVER: 0x0200,
    LESS: 0x0201,
    EQUAL: 0x0202,
    LEQUAL: 0x0203,
    GREATER: 0x0204,
    NOTEQUAL: 0x0205,
    GEQUAL: 0x0206,
    ALWAYS: 0x0207,
    ZERO: 0,
    ONE: 1,
    SRC_COLOR: 0x0300,
    ONE_MINUS_SRC_COLOR: 0x0301,
    SRC_ALPHA: 0x0302,
    ONE_MINUS_SRC_ALPHA: 0x0303,
    DST_ALPHA: 0x0304,
    ONE_MINUS_DST_ALPHA: 0x0305,
    DST_COLOR: 0x0306,
    ONE_MINUS_DST_COLOR: 0x0307,
    SRC_ALPHA_SATURATE: 0x0308,
    CONSTANT_COLOR: 0x8001,
    ONE_MINUS_CONSTANT_COLOR: 0x8002,
    FUNC_ADD: 0x8006,
    FUNC_SUBTRACT: 0x800a,
    FUNC_REVERSE_SUBTRACT: 0x800b,
    MIN: 0x8007,
    MAX: 0x8008,

    POINTS: 0,
    LINES: 1,
    LINE_STRIP: 3,
    TRIANGLES: 4,
    TRIANGLE_STRIP: 5,
    TRIANGLE_FAN: 6,

    // Methods
    getExtension(name) {
      if (name === 'WEBGL_compressed_texture_s3tc' && options.supportsBc) {
        return {
          COMPRESSED_RGBA_S3TC_DXT1_EXT: 0x83f1,
          COMPRESSED_RGBA_S3TC_DXT3_EXT: 0x83f2,
          COMPRESSED_RGBA_S3TC_DXT5_EXT: 0x83f3,
        };
      }
      if (name === 'EXT_color_buffer_float') return {};
      return null;
    },
    getParameter(p) {
      if (p === gl.UNIFORM_BUFFER_OFFSET_ALIGNMENT) return uboAlign;
      if (p === gl.MAX_TEXTURE_SIZE) return 4096;
      if (p === gl.MAX_COLOR_ATTACHMENTS) return 4;
      if (p === gl.MAX_VERTEX_ATTRIBS) return 16;
      if (p === gl.MAX_COMBINED_TEXTURE_IMAGE_UNITS) return 16;
      if (p === gl.MAX_UNIFORM_BUFFER_BINDINGS) return 24;
      if (p === gl.RENDERER) return 'Mock WebGL2';
      return 0;
    },

    createBuffer: () => makeHandle('buffer', created.buffers),
    deleteBuffer: (h) => { if (h) deleted.buffers.add(h); },
    bindBuffer() {},
    bufferData() {},
    bufferSubData() {},
    copyBufferSubData(readTarget, writeTarget, readOffset, writeOffset, size) {
      calls.copyBufferSubData.push({ readTarget, writeTarget, readOffset, writeOffset, size });
    },
    bindBufferRange(target, index, buffer, offset, size) {
      assert.equal(offset % uboAlign, 0, `Unaligned UBO offset ${offset} (align ${uboAlign})`);
      assert.ok(size > 0, `UBO bind size must be > 0, got ${size}`);
      calls.bindBufferRanges.push({ target, index, buffer, offset, size });
    },

    createTexture: () => makeHandle('texture', created.textures),
    deleteTexture: (h) => { if (h) deleted.textures.add(h); },
    activeTexture() {},
    bindTexture() {},
    texStorage2D() {},
    texStorage3D() {},
    texImage2D() {},
    texSubImage2D(target, level, x, y, w, h, fmt, type, data) {
      calls.texSubImage2D.push({ target, level, x, y, w, h, fmt, type, data });
    },
    texSubImage3D() {},
    compressedTexSubImage2D() {},
    compressedTexSubImage3D() {},
    texParameteri(target, pname, param) {
      calls.texParameteri.push({ target, pname, param });
    },
    pixelStorei() {},

    createSampler: () => makeHandle('sampler', created.samplers),
    deleteSampler: (h) => { if (h) deleted.samplers.add(h); },
    bindSampler() {},
    samplerParameteri() {},
    samplerParameterf() {},

    createShader: (type) => {
      const h = makeHandle('shader', created.shaders);
      h.type = type;
      return h;
    },
    deleteShader: (h) => { if (h) deleted.shaders.add(h); },
    shaderSource(shader, src) {
      shader.source = src;
      calls.shaderSources.push({ type: shader.type, source: src });
    },
    compileShader(shader) {
      assert.ok(shader.source?.startsWith('#version 300 es'), 'Shader must start with #version 300 es');
      shader.compiled = true;
    },
    getShaderParameter(shader, pname) {
      if (pname === gl.COMPILE_STATUS) return Boolean(shader.compiled);
      return null;
    },
    getShaderInfoLog: () => '',

    createProgram: () => {
      const h = makeHandle('program', created.programs);
      h.shaders = [];
      return h;
    },
    deleteProgram: (h) => { if (h) deleted.programs.add(h); },
    attachShader(prog, shader) {
      prog.shaders.push(shader);
    },
    linkProgram(prog) {
      assert.equal(prog.shaders.length, 2, 'Program must attach VS and FS');
      prog.linked = true;
      calls.linkedPrograms.push(prog);
    },
    getProgramParameter(prog, pname) {
      if (pname === gl.LINK_STATUS) return Boolean(prog.linked);
      return null;
    },
    getProgramInfoLog: () => '',
    useProgram() {},
    getUniformBlockIndex(_prog, name) {
      const m = /^ubo_(?:vs|fs)_b(\d+)$/.exec(name);
      return m ? Number(m[1]) : gl.INVALID_INDEX;
    },
    uniformBlockBinding(prog, blockIdx, binding) {
      calls.uniformBlockBindings.push({ progId: prog.id, blockIdx, binding });
    },
    getUniformLocation(_prog, name) {
      return { name };
    },
    uniform1i(loc, value) {
      calls.uniform1i.push({ name: loc?.name, value });
    },
    uniform4f(loc, x, y, z, w) {
      calls.uniform4f.push({ name: loc?.name, values: [x, y, z, w] });
    },

    createFramebuffer: () => makeHandle('framebuffer', created.framebuffers),
    deleteFramebuffer: (h) => { if (h) deleted.framebuffers.add(h); },
    bindFramebuffer() {},
    framebufferTexture2D() {},
    framebufferTextureLayer() {},
    drawBuffers() {},
    blitFramebuffer(...args) {
      calls.blitFramebuffer.push(args);
    },

    createVertexArray: () => makeHandle('vao', created.vaos),
    deleteVertexArray: (h) => { if (h) deleted.vaos.add(h); },
    bindVertexArray() {},
    enableVertexAttribArray() {},
    disableVertexAttribArray() {},
    vertexAttribPointer() {},
    vertexAttribIPointer() {},
    vertexAttribDivisor() {},
    vertexAttrib4f() {},
    vertexAttribI4ui() {},
    vertexAttribI4i() {},

    viewport() {},
    depthRange() {},
    scissor() {},
    enable() {},
    disable() {},
    cullFace() {},
    frontFace() {},
    depthFunc() {},
    depthMask() {},
    blendFuncSeparate() {},
    blendEquationSeparate() {},
    colorMask() {},
    clearColor() {},
    clear() {},
    clearBufferfv(buf, drawbuf, values) {
      calls.clearBufferfv.push({ buf, drawbuf, values: [...values] });
    },
    clearBufferfi() {},
    clearBufferiv() {},
    drawArrays(mode, first, count) {
      calls.drawArrays.push({ mode, first, count });
    },
    drawArraysInstanced(mode, first, count, instances) {
      calls.drawArrays.push({ mode, first, count, instances });
    },
    drawElements(mode, count, type, offset) {
      calls.drawElements.push({ mode, count, type, offset });
    },
    drawElementsInstanced(mode, count, type, offset, instances) {
      calls.drawElements.push({ mode, count, type, offset, instances });
    },
  };

  return { gl, created, deleted, calls };
}

test('translateWgslToGlsl300 translates self-test VS and FS shaders to valid GLSL ES 3.00', () => {
  const vsWgsl = `
    struct VsIn {
      @location(0) pos: vec2<f32>,
      @location(1) color: vec3<f32>,
    };
    struct VsOut {
      @builtin(position) pos: vec4<f32>,
      @location(0) color: vec3<f32>,
    };
    @vertex
    fn vs_main(input: VsIn) -> VsOut {
      var out: VsOut;
      out.pos = vec4<f32>(input.pos, 0.0, 1.0);
      out.color = input.color;
      return out;
    }
  `;
  const fsWgsl = `
    @fragment
    fn fs_main(@location(0) color: vec3<f32>) -> @location(0) vec4<f32> {
      return vec4<f32>(color, 1.0);
    }
  `;

  const vsRes = translateWgslToGlsl300(vsWgsl, GpuShaderStage.Vertex);
  assert.equal(vsRes.ok, true, vsRes.error);
  assert.equal(vsRes.hasUnsupportedFeatures, false);
  assert.equal(vsRes.hasStorageBuffers, false);
  assert.match(vsRes.glsl, /^#version 300 es/);
  assert.match(vsRes.glsl, /precision highp float;/);
  assert.match(vsRes.glsl, /layout\(location = 0\) in vec2 _in_loc0;/);
  assert.match(vsRes.glsl, /layout\(location = 1\) in vec3 _in_loc1;/);
  assert.match(vsRes.glsl, /out vec3 _v_loc0;/);
  assert.match(vsRes.glsl, /gl_Position = _w_out\.pos;/);
  assert.match(vsRes.glsl, /_v_loc0 = _w_out\.color;/);
  // Ensure GLSL reserved words `input` and `out` were sanitized
  assert.doesNotMatch(vsRes.glsl, /\bVsIn input;/);
  assert.doesNotMatch(vsRes.glsl, /\bVsOut out;/);

  const fsRes = translateWgslToGlsl300(fsWgsl, GpuShaderStage.Fragment);
  assert.equal(fsRes.ok, true, fsRes.error);
  assert.match(fsRes.glsl, /^#version 300 es/);
  assert.match(fsRes.glsl, /\bin vec3 _v_loc0;/);
  assert.match(fsRes.glsl, /layout\(location = 0\) out vec4 _frag_out0;/);
  assert.match(fsRes.glsl, /_frag_out0 = vec4\(_v_loc0, 1\.0\);/);
});

test('translateWgslToGlsl300 translates NVN/Maxwell 2D shader with UBOs, textures, bitcast, select, fma, saturate, flat varyings', () => {
  const maxwellFsWgsl = `
    diagnostic(off, derivative_uniformity);
    struct Cb1 {
      data: array<vec4<f32>, 8>,
    };
    @group(0) @binding(1) var<uniform> cb1: Cb1;
    @group(0) @binding(3) var<uniform> cb3: array<vec4<u32>, 2>;
    @group(1) @binding(0) var t_0: texture_2d<f32>;
    @group(1) @binding(1) var s_0: sampler;

    struct FragIn {
      @builtin(position) frag_coord: vec4<f32>,
      @location(0) uv: vec4<f32>,
      @location(1) @interpolate(flat) flags: u32,
    };
    struct FragOut {
      @location(0) color0: vec4<f32>,
    };

    @fragment
    fn main(in: FragIn) -> FragOut {
      _ = t_0;
      _ = s_0;
      var r0: u32 = cb3[0u].x;
      let scale = bitcast<f32>(r0);
      let tint = cb1.data[0u];
      let sample_col = textureSample(t_0, s_0, in.uv.xy);
      let fma_r = fma(sample_col.x, scale, tint.x);
      let clamped = saturate(fma_r);
      let picked = select(0.0f, clamped, (in.flags & 1u) != 0u);
      var out: FragOut;
      out.color0 = vec4f(picked, sample_col.y, sample_col.z, 1.0f);
      return out;
    }
  `;

  const res = translateWgslToGlsl300(maxwellFsWgsl, GpuShaderStage.Fragment);
  assert.equal(res.ok, true, res.error);
  assert.equal(res.hasUnsupportedFeatures, false);
  assert.equal(res.hasStorageBuffers, false);
  assert.deepEqual(
    res.uniformBindings.map((u) => ({ binding: u.binding, name: u.name, blockName: u.blockName })),
    [
      { binding: 1, name: 'cb1', blockName: 'ubo_fs_b1' },
      { binding: 3, name: 'cb3', blockName: 'ubo_fs_b3' },
    ],
  );
  assert.deepEqual(
    res.textureBindings.map((t) => ({ binding: t.binding, slot: t.slot, name: t.name })),
    [{ binding: 0, slot: 0, name: 't_0' }],
  );

  assert.match(res.glsl, /layout\(std140\) uniform ubo_fs_b1 \{/);
  assert.match(res.glsl, /layout\(std140\) uniform ubo_fs_b3 \{/);
  assert.match(res.glsl, /uniform highp sampler2D t_0;/);
  assert.match(res.glsl, /flat in uint _v_loc1;/);
  assert.match(res.glsl, /uintBitsToFloat\(r0\)/);
  assert.match(res.glsl, /texture\(t_0, _w_in\.uv\.xy\)/);
  assert.match(res.glsl, /clamp\(fma_r, 0\.0, 1\.0\)/);
  assert.match(res.glsl, /\?\s*\(clamped\)\s*:\s*\(0\.0\)/);
  assert.match(res.glsl, /_frag_out0 = _w_out\.color0;/);
  assert.doesNotMatch(res.glsl, /\bs_0\b/);
});

test('translateWgslToGlsl300 translates switch/loop CFG and GLSL-originated ptr<function> helper', () => {
  const cfgVsWgsl = `
    @vertex
    fn main(@builtin(vertex_index) vid: u32, @builtin(instance_index) iid: u32) -> @builtin(position) vec4<f32> {
      var pc: u32 = 8u;
      var x: f32 = 0.0;
      loop {
        switch (pc) {
          case 8u: {
            x = f32(vid + iid);
            pc = 16u;
            continue;
          }
          default: {
            break;
          }
        }
        break;
      }
      return vec4<f32>(x, 0.0, 0.0, 1.0);
    }
  `;

  const res = translateWgslToGlsl300(cfgVsWgsl, GpuShaderStage.Vertex, { flipY: true });
  assert.equal(res.ok, true, res.error);
  assert.match(res.glsl, /uint\(gl_VertexID\)/);
  assert.match(res.glsl, /uint\(gl_InstanceID\)/);
  assert.match(res.glsl, /while \(true\) \{/);
  assert.match(res.glsl, /switch \(pc\) \{/);
  assert.match(res.glsl, /case 8u:/);
  assert.match(res.glsl, /gl_Position\.y = -gl_Position\.y;/);

  const glesHelperWgsl = `
    struct GlDefaultUniforms {
      uMvp: mat4x4<f32>,
    };
    @group(0) @binding(0) var<uniform> u_gl: GlDefaultUniforms;
    fn scalePos(p: ptr<function, vec4<f32>>, k: f32) {
      (*p) = (*p) * k;
    }
    @vertex
    fn main(@location(0) aPos: vec3<f32>) -> @builtin(position) vec4<f32> {
      var pos: vec4<f32> = u_gl.uMvp * vec4<f32>(aPos, 1.0);
      scalePos(&pos, 0.5);
      return pos;
    }
  `;
  const glesRes = translateWgslToGlsl300(glesHelperWgsl, GpuShaderStage.Vertex);
  assert.equal(glesRes.ok, true, glesRes.error);
  assert.match(glesRes.glsl, /void scalePos\(inout vec4 p, float k\)/);
  assert.match(glesRes.glsl, /scalePos\(pos, 0\.5\);/);
  assert.match(glesRes.glsl, /layout\(std140\) uniform ubo_vs_b0 \{\s*mat4 uMvp;\s*\} u_gl;/);
});

test('translateWgslToGlsl300 flags compute shaders, storage buffers, and 3D/cube-array textures cleanly', () => {
  const computeWgsl = `
    @group(0) @binding(16) var<storage, read_write> outBuf: array<u32>;
    @compute @workgroup_size(8, 8, 1)
    fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
      outBuf[gid.x] = gid.y;
    }
  `;
  const csRes = translateWgslToGlsl300(computeWgsl, GpuShaderStage.Compute);
  assert.equal(csRes.ok, false);
  assert.equal(csRes.hasUnsupportedFeatures, true);
  assert.ok(csRes.warnings.length > 0);
  assert.ok(csRes.error && csRes.error.length > 0);

  const rwSsboFsWgsl = `
    @group(0) @binding(16) var<storage, read_write> sb0: array<u32>;
    @fragment
    fn main() -> @location(0) vec4<f32> {
      sb0[0u] = 1u;
      return vec4<f32>(f32(sb0[0u]), 0.0, 0.0, 1.0);
    }
  `;
  const sbRes = translateWgslToGlsl300(rwSsboFsWgsl, GpuShaderStage.Fragment);
  assert.equal(sbRes.ok, false);
  assert.equal(sbRes.hasStorageBuffers, true);
  assert.equal(sbRes.hasUnsupportedFeatures, true);
  assert.ok(sbRes.warnings.some((w) => w.includes('var<storage, read_write>')));

  const roSsboVsWgsl = `
    @group(0) @binding(16) var<storage, read> sb0: array<u32>;
    @vertex
    fn main(@builtin(vertex_index) vid: u32) -> @builtin(position) vec4<f32> {
      let w = sb0[vid];
      return vec4<f32>(bitcast<f32>(w), 0.0, 0.0, 1.0);
    }
  `;
  const roRes = translateWgslToGlsl300(roSsboVsWgsl, GpuShaderStage.Vertex);
  assert.equal(roRes.ok, true, roRes.error);
  assert.equal(roRes.hasStorageBuffers, true);
  assert.equal(roRes.hasUnsupportedFeatures, false);
  assert.equal(roRes.readStorageBindings.length, 1);
  assert.equal(roRes.readStorageBindings[0].slot, 0);
  assert.equal(roRes.readStorageBindings[0].name, '_ssbo_vs_s0');
  assert.match(roRes.glsl, /uniform highp usampler2D _ssbo_vs_s0;/);
  assert.match(roRes.glsl, /uint _read_ssbo_vs_s0\(uint idx\)/);
  assert.doesNotMatch(roRes.glsl, /__/);

  const tex3dFsWgsl = `
    @group(1) @binding(0) var tex0: texture_3d<f32>;
    @group(1) @binding(1) var samp0: sampler;
    @fragment
    fn main() -> @location(0) vec4<f32> {
      return textureSample(tex0, samp0, vec3<f32>(0.5));
    }
  `;
  const t3Res = translateWgslToGlsl300(tex3dFsWgsl, GpuShaderStage.Fragment);
  assert.equal(t3Res.ok, true, t3Res.error);
  assert.equal(t3Res.hasUnsupportedFeatures, false);
  assert.match(t3Res.glsl, /uniform highp sampler3D tex0;/);

  const storageTexFsWgsl = `
    @group(1) @binding(0) var tex0: texture_storage_2d<rgba8unorm, write>;
    @fragment
    fn main() -> @location(0) vec4<f32> {
      return vec4<f32>(1.0);
    }
  `;
  const stRes = translateWgslToGlsl300(storageTexFsWgsl, GpuShaderStage.Fragment);
  assert.equal(stRes.ok, false);
  assert.equal(stRes.hasUnsupportedFeatures, true);
  assert.ok(stRes.warnings.some((w) => w.includes('texture_storage_2d')));
});

test('WebGl2Executor runSelfTest executes full WGSL -> GLSL -> WebGL2 path with zero errors', () => {
  const { gl, calls } = createMockWebGl2Context();
  const syncEvents = [];
  const errors = [];
  const executor = new WebGl2Executor(
    { width: 1280, height: 720 },
    (id, val) => syncEvents.push({ id, val }),
    (msg) => errors.push(msg),
  );

  const initStats = executor.initializeWithContext(gl, 'Mock WebGL2 Adapter');
  assert.equal(initStats.backend, 'webgl2');
  assert.equal(initStats.initialized, true);
  assert.equal(executor.backend, 'webgl2');
  assert.equal(executor.isReady, true);

  const stats1 = executor.runSelfTest(0);
  assert.deepEqual(errors, []);
  assert.equal(stats1.backend, 'webgl2');
  assert.equal(stats1.lastError, null);
  assert.equal(stats1.frameCount, 1);
  assert.equal(stats1.drawsLastFrame, 1);
  assert.equal(stats1.totalDraws, 1);
  assert.equal(stats1.bufferPools, 1);
  assert.equal(stats1.textures, 1);
  assert.equal(stats1.shaders, 2);
  assert.equal(stats1.renderPipelines, 1);
  assert.deepEqual(syncEvents, [{ id: 1, val: 1n }]);

  // Verify drawArrays was invoked for both the triangle draw AND Present fullscreen blit
  assert.equal(calls.drawArrays.length, 2);
  assert.equal(calls.drawArrays[0].count, 3);
  assert.equal(calls.drawArrays[1].count, 3);
  assert.equal(calls.clearBufferfv.length, 1);

  // Second frame reuses cached shader/program and uploads new vertex positions
  const stats2 = executor.runSelfTest(0.5);
  assert.deepEqual(errors, []);
  assert.equal(stats2.frameCount, 2);
  assert.equal(stats2.totalDraws, 2);
  assert.equal(stats2.renderPipelines, 1);
  assert.equal(syncEvents.length, 2);
  assert.equal(syncEvents[1].val, 2n);

  executor.destroy();
});

test('WebGl2Executor defers pool allocation, stages unaligned UBO offsets, and cleans up on resetGuestResources', () => {
  const { gl, created, deleted, calls } = createMockWebGl2Context({ uboAlign: 256 });
  const errors = [];
  const executor = new WebGl2Executor({ width: 1280, height: 720 }, undefined, (msg) =>
    errors.push(msg),
  );
  executor.initializeWithContext(gl, 'Mock WebGL2');

  const internalCounts = {
    buffers: created.buffers.size,
    textures: created.textures.size,
    samplers: created.samplers.size,
    shaders: created.shaders.size,
    programs: created.programs.size,
    framebuffers: created.framebuffers.size,
    vaos: created.vaos.size,
  };

  const vsWgsl = `
    @vertex
    fn main(@location(0) pos: vec4<f32>) -> @builtin(position) vec4<f32> {
      return pos;
    }
  `;
  const fsWgsl = `
    @group(0) @binding(1) var<uniform> cb1: array<vec4<u32>, 1>;
    @group(1) @binding(0) var tex0: texture_2d<f32>;
    @group(1) @binding(1) var samp0: sampler;
    @fragment
    fn main() -> @location(0) vec4<f32> {
      return textureSample(tex0, samp0, vec2<f32>(f32(cb1[0u].x), 0.5));
    }
  `;

  const ram = new Uint8Array(65536);
  const builder = new GpuCmdStreamBuilder(4096, true);
  builder
    // Virtual (0x200) and physical (0x100) NVN pools must NEVER allocate WebGLBuffers
    .createBufferPool(10, 0n, 16n * 1024n * 1024n, 0x200)
    .createBufferPool(11, 0n, 16n * 1024n * 1024n, 0x100)
    // Regular unused pool must also remain deferred (zero WebGLBuffer created!)
    .createBufferPool(12, 0n, 4096n, 0)
    // Active pools: UBO pool (1) + vertex/index pool (2)
    .createBufferPool(1, 0n, 4096n, 0)
    .createBufferPool(2, 0n, 4096n, 0)
    .createTexture({
      texId: 1,
      poolId: 1,
      poolOffset: 0n,
      width: 640,
      height: 360,
      format: GpuFormat.RGBA8Unorm,
      target: GpuTextureTarget.Tex2D,
    })
    .createTexture({
      texId: 2,
      poolId: 1,
      poolOffset: 0n,
      width: 16,
      height: 16,
      format: GpuFormat.RGB565Unorm,
      target: GpuTextureTarget.Tex2D,
    })
    .uploadTexture({
      texId: 2,
      guestRamOffset: 0n,
      byteSize: 16n * 16n * 2n,
    })
    .createSampler({ samplerId: 1 })
    .createShaderModule(1, GpuShaderStage.Vertex, vsWgsl)
    .createShaderModule(2, GpuShaderStage.Fragment, fsWgsl)
    .setRenderTargets([1], 0, 640, 360)
    .setViewport(0, 0, 640, 360, 0, 1)
    .setVertexFormat(
      [{ location: 0, stream: 0, offset: 0, format: GpuFormat.RGBA32Float }],
      [{ stride: 16, divisor: 0 }],
    )
    .setPipelineState({ vsId: 1, fsId: 2, topology: GpuTopology.TriangleList })
    .bindBuffer(GpuCmdOp.BindVertexBuffer, 0, 0, 2, 0n, 64n)
    .bindBuffer(GpuCmdOp.BindIndexBuffer, 0, 0, 2, 128n, 12n, GpuIndexType.Uint16)
    // Unaligned UBO offset (64 % 256 !== 0) -> must copy into 256-aligned staging buffer!
    .bindBuffer(GpuCmdOp.BindUniformBuffer, GpuShaderStage.Fragment, 1, 1, 64n, 16n)
    .bindTextureSampler(GpuShaderStage.Fragment, 0, 2, 1)
    .drawElements(GpuTopology.TriangleList, GpuIndexType.Uint16, 3, 0n, 0, 0, 1)
    .present(1, 0, 0, 640, 360, 1, GPU_PRESENT_FLAG_FLIP_Y);

  const stream = builder.finish();
  executor.executeStream(stream.buffer, ram, stream.byteOffset, stream.byteLength);

  assert.deepEqual(errors, []);
  // Only 2 guest WebGLBuffers allocated (pools 1 and 2); virtual/physical/unused pools (10,11,12) skipped!
  assert.equal(created.buffers.size - internalCounts.buffers, 2);
  // Verify unaligned UBO offset 64 triggered copyBufferSubData -> 256-aligned bindBufferRange!
  assert.equal(calls.copyBufferSubData.length, 1);
  assert.equal(calls.copyBufferSubData[0].readOffset, 64);
  assert.equal(calls.copyBufferSubData[0].writeOffset, 0);
  assert.equal(calls.bindBufferRanges.length, 1);
  assert.equal(calls.bindBufferRanges[0].index, 1);
  assert.equal(calls.bindBufferRanges[0].offset, 0);
  // Verify Present FLIP_Y wrote uv_rect = [0, 1, 1, -1]
  assert.deepEqual(calls.uniform4f[0].values, [0, 1, 1, -1]);
  assert.equal(calls.drawElements.length, 1);
  assert.equal(executor.getStats().frameCount, 1);

  // Verify resetGuestResources frees ALL guest GL resources cleanly
  const guestBuffersBefore = created.buffers.size - internalCounts.buffers;
  const guestTexturesBefore = created.textures.size - internalCounts.textures;
  const guestSamplersBefore = created.samplers.size - internalCounts.samplers;
  const guestProgramsBefore = created.programs.size - internalCounts.programs;
  const guestFbosBefore = created.framebuffers.size - internalCounts.framebuffers;
  const guestShadersBefore = created.shaders.size - internalCounts.shaders;

  executor.resetGuestResources();
  assert.ok(deleted.buffers.size >= guestBuffersBefore);
  assert.equal(deleted.textures.size, guestTexturesBefore);
  assert.equal(deleted.samplers.size, guestSamplersBefore);
  assert.equal(deleted.programs.size, guestProgramsBefore);
  assert.equal(deleted.framebuffers.size, guestFbosBefore);
  assert.equal(deleted.shaders.size - internalCounts.shaders, guestShadersBefore);

  const afterReset = executor.getStats();
  assert.equal(afterReset.bufferPools, 0);
  assert.equal(afterReset.textures, 0);
  assert.equal(afterReset.samplers, 0);
  assert.equal(afterReset.shaders, 0);
  assert.equal(afterReset.renderPipelines, 0);

  // Full destroy deletes all remaining internal GL resources too
  executor.destroy();
  assert.equal(deleted.buffers.size, created.buffers.size);
  assert.equal(deleted.textures.size, created.textures.size);
  assert.equal(deleted.samplers.size, created.samplers.size);
  assert.equal(deleted.programs.size, created.programs.size);
  assert.equal(deleted.framebuffers.size, created.framebuffers.size);
  assert.equal(deleted.vaos.size, created.vaos.size);
});

test('WebGl2Executor handles sRGB present encoding, mip level clamping, and attachment feedback copies', () => {
  const { gl, created, deleted, calls } = createMockWebGl2Context({ uboAlign: 256 });
  const errors = [];
  const executor = new WebGl2Executor({ width: 1280, height: 720 }, undefined, (msg) =>
    errors.push(msg),
  );
  executor.initializeWithContext(gl, 'Mock WebGL2');

  const vsWgsl = `
    @vertex
    fn main(@location(0) pos: vec4<f32>) -> @builtin(position) vec4<f32> {
      return pos;
    }
  `;
  const fsWgsl = `
    @group(1) @binding(0) var tex0: texture_2d<f32>;
    @group(1) @binding(1) var samp0: sampler;
    @fragment
    fn main() -> @location(0) vec4<f32> {
      return textureSample(tex0, samp0, vec2<f32>(0.5, 0.5));
    }
  `;

  const ram = new Uint8Array(65536);
  const b = new GpuCmdStreamBuilder(4096, true);
  b.createBufferPool(1, 0n, 4096n, 0)
    .createTexture({
      texId: 27,
      poolId: 1,
      poolOffset: 0n,
      width: 256,
      height: 256,
      levels: 4,
      format: GpuFormat.RGBA8UnormSrgb,
      target: GpuTextureTarget.Tex2D,
    })
    .uploadTexture({
      texId: 27,
      mipLevel: 1,
      guestRamOffset: 0n,
      byteSize: 128n * 128n * 4n,
    })
    .createSampler({ samplerId: 1 })
    .createShaderModule(1, GpuShaderStage.Vertex, vsWgsl)
    .createShaderModule(2, GpuShaderStage.Fragment, fsWgsl)
    .setRenderTargets([27], 0, 256, 256)
    .setViewport(0, 0, 256, 256, 0, 1)
    .setVertexFormat(
      [{ location: 0, stream: 0, offset: 0, format: GpuFormat.RGBA32Float }],
      [{ stride: 16, divisor: 0 }],
    )
    .setPipelineState({ vsId: 1, fsId: 2, topology: GpuTopology.TriangleList })
    .bindBuffer(GpuCmdOp.BindVertexBuffer, 0, 0, 1, 0n, 64n)
    // Feedback hazard: sample tex-27 while tex-27 is active FBO color attachment
    .bindTextureSampler(GpuShaderStage.Fragment, 0, 27, 1)
    .drawArrays(GpuTopology.TriangleList, 0, 3, 0, 1)
    // Present sRGB tex-27 -> must set u_encode_srgb = 1
    .present(27, 0, 0, 256, 256, 1, 0);

  const stream = b.finish();
  executor.executeStream(stream.buffer, ram, stream.byteOffset, stream.byteLength);

  assert.deepEqual(errors, []);
  // Mip clamping: initially set TEXTURE_MAX_LEVEL=0, then expanded to 1 upon mip 1 upload
  const maxLevelCalls = calls.texParameteri.filter((c) => c.pname === gl.TEXTURE_MAX_LEVEL);
  assert.equal(maxLevelCalls[0].param, 0);
  assert.ok(maxLevelCalls.some((c) => c.param === 1));
  // Feedback loop resolved via blitFramebuffer into lazily-created feedbackCopy
  assert.equal(calls.blitFramebuffer.length, 1);
  // sRGB Present enabled linear->sRGB encoding in BLIT_FS_GLSL
  const encodeSrgbCalls = calls.uniform1i.filter((c) => c.name === 'u_encode_srgb');
  assert.deepEqual(encodeSrgbCalls.map((c) => c.value), [1]);

  // Destroy cleans up all textures including feedbackCopy
  executor.destroy();
  assert.equal(deleted.textures.size, created.textures.size);
});

test('WebGl2Executor bounces overlapping same-buffer CopyBufferToBuffer through scratch buffer', () => {
  const { gl, created, deleted, calls } = createMockWebGl2Context({ uboAlign: 256 });
  const errors = [];
  const executor = new WebGl2Executor({ width: 1280, height: 720 }, undefined, (msg) =>
    errors.push(msg),
  );
  executor.initializeWithContext(gl, 'Mock WebGL2');

  const ram = new Uint8Array(65536);
  const b = new GpuCmdStreamBuilder(1024, true)
    .createBufferPool(1, 0n, 4096n, 0)
    // Overlapping same-buffer copy: must bounce via scratch buffer (2 copyBufferSubData calls)
    .copyBufferToBuffer(1, 64n, 1, 96n, 112n)
    // Non-overlapping same-buffer copy: single direct copyBufferSubData
    .copyBufferToBuffer(1, 512n, 1, 256n, 112n)
    // Same-offset no-op: 0 calls
    .copyBufferToBuffer(1, 256n, 1, 256n, 112n);

  const stream = b.finish();
  executor.executeStream(stream.buffer, ram, stream.byteOffset, stream.byteLength);

  assert.deepEqual(errors, []);
  assert.equal(calls.copyBufferSubData.length, 3);
  assert.equal(calls.copyBufferSubData[0].readOffset, 64);
  assert.equal(calls.copyBufferSubData[0].writeOffset, 0);
  assert.equal(calls.copyBufferSubData[0].size, 112);
  assert.equal(calls.copyBufferSubData[1].readOffset, 0);
  assert.equal(calls.copyBufferSubData[1].writeOffset, 96);
  assert.equal(calls.copyBufferSubData[1].size, 112);
  assert.equal(calls.copyBufferSubData[2].readOffset, 512);
  assert.equal(calls.copyBufferSubData[2].writeOffset, 256);
  assert.equal(calls.copyBufferSubData[2].size, 112);

  executor.destroy();
  assert.equal(deleted.buffers.size, created.buffers.size);
});

test('WebGl2Executor executes read-only storage buffer draws via R32UI backing texture and cleans up cleanly', () => {
  const { gl, created, deleted, calls } = createMockWebGl2Context({ uboAlign: 256 });
  const errors = [];
  const executor = new WebGl2Executor({ width: 1280, height: 720 }, undefined, (msg) =>
    errors.push(msg),
  );
  executor.initializeWithContext(gl, 'Mock WebGL2');

  const vsWgsl = `
    @group(0) @binding(16) var<storage, read> sb0: array<u32>;
    @vertex
    fn main(@builtin(vertex_index) vid: u32, @builtin(instance_index) iid: u32) -> @builtin(position) vec4<f32> {
      let off = iid * 4u + vid;
      let val = bitcast<f32>(sb0[off]);
      return vec4<f32>(val, 0.0, 0.0, 1.0);
    }
  `;
  const fsWgsl = `
    @group(1) @binding(0) var tex0: texture_2d_array<f32>;
    @group(1) @binding(1) var samp0: sampler;
    @fragment
    fn main() -> @location(0) vec4<f32> {
      return textureSample(tex0, samp0, vec2<f32>(0.5, 0.5), 0);
    }
  `;

  const ram = new Uint8Array(65536);
  const f32 = new Float32Array(ram.buffer, 256, 4);
  f32.set([0.25, 0.5, 0.75, 1.0]);

  const b = new GpuCmdStreamBuilder(4096, true)
    .createBufferPool(1, 0n, 8192n, 0)
    .createTexture({
      texId: 1,
      poolId: 0,
      poolOffset: 0n,
      width: 1280,
      height: 720,
      format: GpuFormat.RGBA8Unorm,
      target: GpuTextureTarget.Tex2D,
    })
    .createTexture({
      texId: 2,
      poolId: 0,
      poolOffset: 0n,
      width: 64,
      height: 64,
      format: GpuFormat.RGBA8Unorm,
      target: GpuTextureTarget.Tex2D,
    })
    .createShaderModule(1, GpuShaderStage.Vertex, vsWgsl)
    .createShaderModule(2, GpuShaderStage.Fragment, fsWgsl)
    .setRenderTargets([1], 0, 1280, 720)
    .setPipelineState({ vsId: 1, fsId: 2, topology: GpuTopology.TriangleList })
    .bindBuffer(GpuCmdOp.BindStorageBuffer, GpuShaderStage.Vertex, 0, 1, 256n, 512n)
    .bindTextureSampler(GpuShaderStage.Fragment, 0, 2, 0)
    .drawArrays(GpuTopology.TriangleList, 0, 3, 0, 2);

  const stream = b.finish();
  executor.executeStream(stream.buffer, ram, stream.byteOffset, stream.byteLength);

  assert.deepEqual(errors, []);
  assert.equal(calls.drawArrays.length, 1);
  assert.equal(calls.drawArrays[0].instances, 2);
  assert.ok(
    calls.texSubImage2D.some((c) => c.fmt === gl.RED_INTEGER && c.type === gl.UNSIGNED_INT && c.data === 256),
    'read-only storage buffer must upload into R32UI backing texture via PBO offset 256',
  );
  assert.equal(
    calls.blitFramebuffer.length,
    1,
    '2D texture sampled via sampler2DArray must blit into 1-layer array2dProxy',
  );

  executor.resetGuestResources();
  executor.destroy();
  assert.equal(deleted.textures.size, created.textures.size);
  assert.equal(deleted.buffers.size, created.buffers.size);
  assert.equal(deleted.samplers.size, created.samplers.size);
});

test('WebGl2Executor patches integer vertex attributes for float Maxwell VS inputs and uses vertexAttribIPointer', () => {
  const { gl, calls } = createMockWebGl2Context({ uboAlign: 256 });
  gl.RGB9_E5 = 0x8c3d;
  gl.UNSIGNED_INT_5_9_9_9_REV = 0x8c3e;
  const iPointerCalls = [];
  const fPointerCalls = [];
  gl.vertexAttribIPointer = (loc, size, type, stride, offset) => {
    iPointerCalls.push({ loc, size, type, stride, offset });
  };
  gl.vertexAttribPointer = (loc, size, type, normalized, stride, offset) => {
    fPointerCalls.push({ loc, size, type, normalized, stride, offset });
  };
  const shaderSources = [];
  const origShaderSource = gl.shaderSource.bind(gl);
  gl.shaderSource = (sh, src) => {
    shaderSources.push(src);
    origShaderSource(sh, src);
  };

  const errors = [];
  const executor = new WebGl2Executor({ width: 1280, height: 720 }, undefined, (msg) =>
    errors.push(msg),
  );
  executor.initializeWithContext(gl, 'Mock WebGL2');

  const vsWgsl = `
    @vertex
    fn main(@location(0) pos: vec4<f32>, @location(4) wt: vec4<f32>, @location(6) bone: vec4<f32>) -> @builtin(position) vec4<f32> {
      let b = bitcast<u32>(bone.x);
      return pos + wt + vec4<f32>(f32(b), 0.0, 0.0, 0.0);
    }
  `;
  const fsWgsl = `
    @fragment
    fn main() -> @location(0) vec4<f32> {
      return vec4<f32>(1.0, 0.5, 0.25, 1.0);
    }
  `;

  const ram = new Uint8Array(65536);
  const b = new GpuCmdStreamBuilder(4096, true)
    .createBufferPool(1, 0n, 4096n, 0)
    .createTexture({
      texId: 1,
      poolId: 0,
      poolOffset: 0n,
      width: 640,
      height: 360,
      format: GpuFormat.RGBA8Unorm,
      target: GpuTextureTarget.Tex2D,
    })
    .createTexture({
      texId: 2,
      poolId: 0,
      poolOffset: 0n,
      width: 32,
      height: 32,
      format: GpuFormat.RGB9E5Ufloat,
      target: GpuTextureTarget.Tex2D,
    })
    .createShaderModule(1, GpuShaderStage.Vertex, vsWgsl)
    .createShaderModule(2, GpuShaderStage.Fragment, fsWgsl)
    .setRenderTargets([1], 0, 640, 360)
    .setPipelineState({ vsId: 1, fsId: 2, topology: GpuTopology.TriangleList })
    .setVertexFormat(
      [
        { location: 0, stream: 0, offset: 0, format: GpuFormat.RGBA32Float },
        { location: 4, stream: 1, offset: 0, format: GpuFormat.RGBA8Uscaled },
        { location: 6, stream: 2, offset: 0, format: GpuFormat.RG8Uint },
      ],
      [
        { stride: 16, divisor: 0 },
        { stride: 4, divisor: 0 },
        { stride: 2, divisor: 0 },
      ],
    )
    .bindBuffer(GpuCmdOp.BindVertexBuffer, 0, 0, 1, 0n, 256n)
    .bindBuffer(GpuCmdOp.BindVertexBuffer, 0, 1, 1, 256n, 256n)
    .bindBuffer(GpuCmdOp.BindVertexBuffer, 0, 2, 1, 512n, 256n)
    .drawArrays(GpuTopology.TriangleList, 0, 3, 0, 1);

  const stream = b.finish();
  executor.executeStream(stream.buffer, ram, stream.byteOffset, stream.byteLength);

  assert.deepEqual(errors, []);
  assert.equal(calls.drawArrays.length, 1);
  // Location 6 (RG8Uint) must use vertexAttribIPointer + uintBitsToFloat in patched GLSL
  assert.equal(iPointerCalls.length, 1);
  assert.equal(iPointerCalls[0].loc, 6);
  assert.equal(iPointerCalls[0].size, 2);
  assert.equal(iPointerCalls[0].stride, 2);
  assert.ok(
    shaderSources.some((s) => s.includes('in uvec4 _wasmnx_vi_6;') && s.includes('uintBitsToFloat(_wasmnx_vi_6)')),
    'VS GLSL must patch float input at location 6 to uvec4 + uintBitsToFloat',
  );
  // Location 4 (RGBA8Uscaled) must use non-normalized vertexAttribPointer
  const wtCall = fPointerCalls.find((c) => c.loc === 4);
  assert.ok(wtCall && wtCall.normalized === false && wtCall.size === 4);

  executor.destroy();
});

test('translateWgslToGlsl300 downgrades texture_cube_array and texture_depth_cube_array to samplerCube', () => {
  const wgsl = `
    @group(1) @binding(0) var tex0: texture_cube_array<f32>;
    @group(1) @binding(1) var samp0: sampler;
    @group(1) @binding(2) var tex1: texture_depth_cube_array;
    @group(1) @binding(3) var samp1: sampler_comparison;
    @fragment
    fn main(@location(0) dir: vec3<f32>) -> @location(0) vec4<f32> {
      let c = textureSampleLevel(tex0, samp0, dir, 1u, 2.0);
      let s = textureSampleCompareLevel(tex1, samp1, dir, 0u, 0.5);
      let n = f32(textureNumLayers(tex0));
      return vec4<f32>(c.rgb * s, n);
    }
  `;
  const res = translateWgslToGlsl300(wgsl, GpuShaderStage.Fragment);
  assert.equal(res.ok, true, res.error);
  assert.equal(res.hasUnsupportedFeatures, false, res.unsupportedReason);
  assert.ok(res.glsl.includes('uniform highp samplerCube tex0;'));
  assert.ok(res.glsl.includes('uniform highp samplerCubeShadow tex1;'));
  assert.match(res.glsl, /textureLod\(tex0,\s*_v_loc0,\s*float\(2\.0\)\)/);
  assert.match(res.glsl, /texture\(tex1,\s*vec4\(_v_loc0,\s*float\(0\.5\)\)\)/);
  assert.ok(!res.glsl.includes('textureSize(tex0, 0).z'));

  const gatherWgsl = `
    @group(1) @binding(0) var td: texture_depth_2d;
    @group(1) @binding(1) var sd: sampler;
    @group(1) @binding(2) var ta: texture_2d_array<f32>;
    @group(1) @binding(3) var sa: sampler;
    @fragment
    fn main(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> {
      let a = textureGather(td, sd, uv, vec2<i32>(1, 0));
      let b = textureGather(0, ta, sa, uv, 2i);
      return a + b;
    }
  `;
  const gRes = translateWgslToGlsl300(gatherWgsl, GpuShaderStage.Fragment);
  assert.equal(gRes.ok, true, gRes.error);
  assert.match(gRes.glsl, /vec4\(texture\(td,\s*vec3\(_v_loc0,\s*0\.5\)\)\)/);
  assert.match(gRes.glsl, /vec4\(texture\(ta,\s*vec3\(_v_loc0,\s*float\(2\)\)\)\[int\(0\)\]\)/);
});

test('WebGl2Executor masks drawBuffers to fragment shader outputs on MRT FBOs and restores for ClearColor', () => {
  const { gl, calls } = createMockWebGl2Context({ uboAlign: 256 });
  const drawBufferHistory = [];
  const origDrawBuffers = gl.drawBuffers.bind(gl);
  gl.drawBuffers = (bufs) => {
    drawBufferHistory.push([...bufs]);
    origDrawBuffers(bufs);
  };

  const errors = [];
  const executor = new WebGl2Executor({ width: 1280, height: 720 }, undefined, (msg) =>
    errors.push(msg),
  );
  executor.initializeWithContext(gl, 'Mock WebGL2');

  const vsWgsl = `
    @vertex
    fn main(@builtin(vertex_index) vid: u32) -> @builtin(position) vec4<f32> {
      return vec4<f32>(0.0, 0.0, 0.0, 1.0);
    }
  `;
  const fsSingleOutWgsl = `
    @fragment
    fn main() -> @location(0) vec4<f32> {
      return vec4<f32>(1.0, 0.0, 0.0, 1.0);
    }
  `;

  const ram = new Uint8Array(64 * 1024);
  const b = new GpuCmdStreamBuilder(4096, true);
  b.createTexture({
    texId: 1,
    poolId: 0,
    poolOffset: 0n,
    width: 480,
    height: 272,
    format: GpuFormat.RGBA8Unorm,
    target: GpuTextureTarget.Tex2D,
  })
    .createTexture({
      texId: 2,
      poolId: 0,
      poolOffset: 0n,
      width: 480,
      height: 272,
      format: GpuFormat.RGBA8Unorm,
      target: GpuTextureTarget.Tex2D,
    })
    .createShaderModule(1, GpuShaderStage.Vertex, vsWgsl)
    .createShaderModule(2, GpuShaderStage.Fragment, fsSingleOutWgsl)
    .setRenderTargets([1, 2], 0, 480, 272)
    .setPipelineState({ vsId: 1, fsId: 2, topology: GpuTopology.TriangleList })
    .drawArrays(GpuTopology.TriangleList, 0, 3, 0, 1)
    .clearColor(1, 0xf, 0.0, 1.0, 0.0, 1.0);

  const stream = b.finish();
  executor.executeStream(stream.buffer, ram, stream.byteOffset, stream.byteLength);

  assert.deepEqual(errors, []);
  assert.equal(calls.drawArrays.length, 1);
  // 1st: FBO creation attaches both C0 and C1
  // 2nd: single-output FS masks C1 to NONE to prevent ANGLE GL_INVALID_OPERATION
  // 3rd: ClearColor(rtIndex=1) restores both C0 and C1
  assert.deepEqual(drawBufferHistory, [
    [gl.COLOR_ATTACHMENT0, gl.COLOR_ATTACHMENT0 + 1],
    [gl.COLOR_ATTACHMENT0, gl.NONE],
    [gl.COLOR_ATTACHMENT0, gl.COLOR_ATTACHMENT0 + 1],
  ]);

  executor.destroy();
});

test('WebGl2Executor isolates VS and FS textures bound to the same slot (e.g. slot 0)', () => {
  const { gl, calls } = createMockWebGl2Context({ uboAlign: 256 });
  const boundUnits = new Map();
  let curUnit = 0;
  const origActiveTex = gl.activeTexture.bind(gl);
  gl.activeTexture = (u) => {
    curUnit = u - gl.TEXTURE0;
    origActiveTex(u);
  };
  const origBindTex = gl.bindTexture.bind(gl);
  gl.bindTexture = (tgt, tex) => {
    if (tgt === gl.TEXTURE_2D && tex) boundUnits.set(curUnit, tex);
    origBindTex(tgt, tex);
  };
  const uniformLocations = new Map();
  let nextLoc = 1;
  gl.getUniformLocation = (_prog, name) => {
    const loc = { id: nextLoc++, name };
    uniformLocations.set(name, loc);
    return loc;
  };
  const assignedUnits = new Map();
  gl.uniform1i = (loc, val) => {
    if (loc && loc.name) assignedUnits.set(loc.name, val);
  };

  const errors = [];
  const executor = new WebGl2Executor({ width: 1280, height: 720 }, undefined, (msg) =>
    errors.push(msg),
  );
  executor.initializeWithContext(gl, 'Mock WebGL2');

  const vsWgsl = `
    @group(1) @binding(0) var tex0: texture_2d<f32>;
    @group(1) @binding(1) var samp0: sampler;
    @vertex
    fn main(@builtin(vertex_index) vid: u32) -> @builtin(position) vec4<f32> {
      let c = textureSampleLevel(tex0, samp0, vec2<f32>(0.5, 0.5), 0.0);
      return vec4<f32>(c.xy, 0.0, 1.0);
    }
  `;
  const fsWgsl = `
    @group(1) @binding(0) var tex0: texture_2d<f32>;
    @group(1) @binding(1) var samp0: sampler;
    @fragment
    fn main() -> @location(0) vec4<f32> {
      return textureSample(tex0, samp0, vec2<f32>(0.5, 0.5));
    }
  `;

  const ram = new Uint8Array(64 * 1024);
  const b = new GpuCmdStreamBuilder(4096, true);
  b.createTexture({ texId: 1, poolId: 0, poolOffset: 0n, width: 64, height: 64, format: GpuFormat.RGBA8Unorm, target: GpuTextureTarget.Tex2D })
    .createTexture({ texId: 10, poolId: 0, poolOffset: 0n, width: 4, height: 4, format: GpuFormat.RGBA8Unorm, target: GpuTextureTarget.Tex2D })
    .createTexture({ texId: 20, poolId: 0, poolOffset: 0n, width: 64, height: 64, format: GpuFormat.RGBA8Unorm, target: GpuTextureTarget.Tex2D })
    .createShaderModule(1, GpuShaderStage.Vertex, vsWgsl)
    .createShaderModule(2, GpuShaderStage.Fragment, fsWgsl)
    .setRenderTargets([1], 0, 64, 64)
    .setPipelineState({ vsId: 1, fsId: 2, topology: GpuTopology.TriangleList })
    .bindTextureSampler(GpuShaderStage.Vertex, 0, 10, 0)
    .bindTextureSampler(GpuShaderStage.Fragment, 0, 20, 0)
    .drawArrays(GpuTopology.TriangleList, 0, 3, 0, 1);

  const stream = b.finish();
  executor.executeStream(stream.buffer, ram, stream.byteOffset, stream.byteLength);

  assert.deepEqual(errors, []);
  assert.equal(calls.drawArrays.length, 1);
  assert.ok(assignedUnits.has('_vs_tex0'), 'VS tex0 must be renamed to _vs_tex0');
  assert.ok(assignedUnits.has('tex0'), 'FS tex0 must keep name tex0');
  assert.notEqual(assignedUnits.get('_vs_tex0'), assignedUnits.get('tex0'));
  assert.notEqual(
    boundUnits.get(assignedUnits.get('_vs_tex0')),
    boundUnits.get(assignedUnits.get('tex0')),
    'VS slot 0 and FS slot 0 must bind their own distinct WebGLTexture handles',
  );

  executor.destroy();
});

test('WebGl2Executor attaches cubemap faces and mip levels in SetRenderTargets', () => {
  const { gl, calls } = createMockWebGl2Context({ uboAlign: 256 });
  const fbAttachments = [];
  const origFbTex2D = gl.framebufferTexture2D.bind(gl);
  gl.framebufferTexture2D = (target, attachment, textarget, texture, level) => {
    fbAttachments.push({ target, attachment, textarget, texture, level });
    origFbTex2D(target, attachment, textarget, texture, level);
  };

  const errors = [];
  const executor = new WebGl2Executor({ width: 1280, height: 720 }, undefined, (msg) =>
    errors.push(msg),
  );
  executor.initializeWithContext(gl, 'Mock WebGL2');

  const vsWgsl = `
    @vertex
    fn main(@builtin(vertex_index) vid: u32) -> @builtin(position) vec4<f32> {
      return vec4<f32>(0.0, 0.0, 0.0, 1.0);
    }
  `;
  const fsWgsl = `
    @fragment
    fn main() -> @location(0) vec4<f32> {
      return vec4<f32>(0.5, 0.5, 0.5, 1.0);
    }
  `;

  const ram = new Uint8Array(64 * 1024);
  const b = new GpuCmdStreamBuilder(4096, true);
  b.createTexture({
    texId: 7,
    poolId: 0,
    poolOffset: 0n,
    width: 32,
    height: 32,
    levels: 4,
    layers: 6,
    format: GpuFormat.RGBA8Unorm,
    target: GpuTextureTarget.TexCube,
  })
    .createShaderModule(1, GpuShaderStage.Vertex, vsWgsl)
    .createShaderModule(2, GpuShaderStage.Fragment, fsWgsl)
    .setRenderTargets([7], 0, 16, 16, [0], [1], [3])
    .setPipelineState({ vsId: 1, fsId: 2, topology: GpuTopology.TriangleList })
    .drawArrays(GpuTopology.TriangleList, 0, 3, 0, 1);

  const stream = b.finish();
  executor.executeStream(stream.buffer, ram, stream.byteOffset, stream.byteLength);

  assert.deepEqual(errors, []);
  assert.equal(calls.drawArrays.length, 1);
  assert.ok(
    fbAttachments.some(
      (a) =>
        a.attachment === gl.COLOR_ATTACHMENT0 &&
        a.textarget === gl.TEXTURE_CUBE_MAP_POSITIVE_X + 3 &&
        a.level === 1,
    ),
    'cubemap RT must attach TEXTURE_CUBE_MAP_POSITIVE_X + face at requested mip level',
  );

  executor.destroy();
});

test('WebGl2Executor draws indexed geometry from pools larger than the guest data it is given', () => {
  const { gl, calls } = createMockWebGl2Context();
  const executor = new WebGl2Executor({ width: 1280, height: 720 });
  executor.initializeWithContext(gl, 'Mock WebGL2');
  const indexOffset = 70n * 1024n * 1024n;
  const stream = new GpuCmdStreamBuilder(4096, true)
    .createBufferPool(1, 0n, 80n * 1024n * 1024n, 0)
    .uploadBufferData(1, indexOffset, 12n, 0n)
    .createTexture({
      texId: 1,
      poolId: 1,
      poolOffset: 0n,
      width: 64,
      height: 64,
      format: GpuFormat.RGBA8Unorm,
      target: GpuTextureTarget.Tex2D,
    })
    .createShaderModule(
      1,
      GpuShaderStage.Vertex,
      '@vertex\nfn main(@location(0) pos: vec4<f32>) -> @builtin(position) vec4<f32> {\n  return pos;\n}\n',
    )
    .createShaderModule(
      2,
      GpuShaderStage.Fragment,
      '@fragment\nfn main() -> @location(0) vec4<f32> {\n  return vec4<f32>(1.0);\n}\n',
    )
    .setRenderTargets([1], 0, 64, 64)
    .setViewport(0, 0, 64, 64, 0, 1)
    .setPipelineState({ vsId: 1, fsId: 2, topology: GpuTopology.TriangleList })
    .bindBuffer(GpuCmdOp.BindIndexBuffer, 0, 0, 1, indexOffset, 12n, GpuIndexType.Uint16)
    .drawElements(GpuTopology.TriangleList, GpuIndexType.Uint16, 6, 0n, 0, 0, 1)
    .finish();
  executor.executeStream(stream.buffer, new Uint8Array(4096), stream.byteOffset, stream.byteLength);
  assert.equal(calls.drawElements.length, 1);
});
