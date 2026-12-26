import {
  GPU_CMD_OFFSETS,
  GPU_COPY_FLAG_LINEAR_FILTER,
  GPU_CMD_SIZES,
  GPU_PIPELINE_FLAG_PER_RT_WRITE_MASK,
  GPU_PRESENT_FLAG_FLIP_Y,
  GpuCmdOp,
  GpuCmdStreamBuilder,
  GpuCmdStreamReader,
  GpuFormat,
  GpuIndexType,
  GpuShaderStage,
  uniformBank,
  GpuTextureTarget,
  GpuTopology,
  getGpuFormatInfo,
  type StreamPacketCursor,
} from './gpu_cmd_types.ts';
import {
  type AstcRecompressMode,
  type BcnEncodeFn,
  type GpuBackendKind,
  type GpuErrorCallback,
  type GpuExecutor,
  type GpuExecutorStats,
  type GpuSyncCallback,
  type VideoCropRect,
} from './gpu_executor.ts';
import type { SampleReportCallback } from './sample_counter.ts';
import type { TargetPixelsCallback } from './target_reader.ts';
import { decodeAstcToRgba8 } from './astc_decode.ts';
import {
  convert16BitToRgba8,
  decodeBc4ToRgba8,
  decodeBc5ToRgba8,
  deswizzleTegraBlockLinear,
  expandUnormToSwizzledRgba8,
  type NvnSwizzleQuad,
  unpackNvnSwizzle,
} from './tegra_swizzle.ts';
import {
  type GlslReadStorageBinding,
  type GlslStageVarInfo,
  type GlslTextureBinding,
  type GlslUniformBinding,
  translateWgslToGlsl300,
} from './wgsl_to_glsl.ts';

const BLIT_VS_GLSL = `#version 300 es
precision highp float;
uniform vec4 u_uv_rect;
out vec2 v_uv;
void main() {
  vec2 positions[3] = vec2[3](
    vec2(-1.0, -1.0),
    vec2(3.0, -1.0),
    vec2(-1.0, 3.0)
  );
  vec2 uvs[3] = vec2[3](
    vec2(0.0, 1.0),
    vec2(2.0, 1.0),
    vec2(0.0, -1.0)
  );
  gl_Position = vec4(positions[gl_VertexID], 0.0, 1.0);
  v_uv = u_uv_rect.xy + uvs[gl_VertexID] * u_uv_rect.zw;
}
`;

const BLIT_FS_GLSL = `#version 300 es
precision highp float;
uniform highp sampler2D u_tex;
uniform int u_encode_srgb;
in vec2 v_uv;
layout(location = 0) out vec4 o_color;
vec3 linearToSrgb(vec3 c) {
  vec3 clamped = clamp(c, vec3(0.0), vec3(1.0));
  vec3 lo = clamped * 12.92;
  vec3 hi = 1.055 * pow(max(clamped, vec3(0.0031308)), vec3(1.0 / 2.4)) - 0.055;
  return mix(lo, hi, step(vec3(0.0031308), clamped));
}
void main() {
  vec4 c = texture(u_tex, clamp(v_uv, vec2(0.0), vec2(1.0)));
  if (u_encode_srgb != 0) {
    c.rgb = linearToSrgb(c.rgb);
  }
  o_color = c;
}
`;

const SELF_TEST_VS_WGSL = /* wgsl */ `
struct VsIn {
  @location(0) pos: vec2<f32>,
  @location(1) color: vec3<f32>,
};

struct VsOut {
  @builtin(position) pos: vec4<f32>,
  @location(0) color: vec3<f32>,
};

@vertex
fn main(input: VsIn) -> VsOut {
  var out: VsOut;
  out.pos = vec4<f32>(input.pos, 0.0, 1.0);
  out.color = input.color;
  return out;
}
`;

const SELF_TEST_FS_WGSL = /* wgsl */ `
@fragment
fn main(@location(0) color: vec3<f32>) -> @location(0) vec4<f32> {
  return vec4<f32>(color, 1.0);
}
`;

const DUMMY_UNIFORM_BYTES = 65536;
const INITIAL_UNIFORM_STAGING_BYTES = 65536;
const MAX_UNIFORM_BINDING_BYTES = 65536;
const MAX_BUFFER_ALLOC_BYTES = 256 * 1024 * 1024;
const MAX_UNIFORM_STAGING_BYTES = 16 * 1024 * 1024;
const MAX_SINGLE_TEXTURE_BYTES = 128 * 1024 * 1024;
const SSBO_TEX_WIDTH = 1024;
const SSBO_ROW_BYTES = SSBO_TEX_WIDTH * 4;
const MAX_SSBO_TEX_ROWS = 4096;
const NVN_POOL_FLAG_PHYSICAL = 0x100;
const NVN_POOL_FLAG_VIRTUAL = 0x200;

interface GlPoolEntry {
  id: number;
  buffer: WebGLBuffer | null;
  cpuShadow: Uint8Array | null;
  guestRamOffset: number;
  rawSize: number;
  size: number;
  allocatedSize: number;
  flags: number;
  needsInitialUpload: boolean;
  mutationGen: number;
}

interface GlSsboBackingTexture {
  texture: WebGLTexture;
  rows: number;
  lastSlotId: string;
  lastPoolId: number;
  lastOffset: number;
  lastBytes: number;
  lastMutationGen: number;
}

interface GlFormatSpec {
  internalFormat: number;
  format: number;
  type: number;
  isCompressed: boolean;
  isFallbackCompressed: boolean;
  isDepth: boolean;
  isStencil: boolean;
  isInteger: boolean;
  isBgraSwizzle: boolean;
  isSrgb?: boolean;
  renderable: boolean;
}

interface GlDepthProxyEntry {
  texture: WebGLTexture;
  width: number;
  height: number;
  syncedDepthClearGen: number;
  syncedStencilClearGen: number;
}

interface GlTextureEntry {
  id: number;
  texture: WebGLTexture;
  feedbackCopy: WebGLTexture | null;
  array2dProxy: WebGLTexture | null;
  array2dProxySyncedGen: number;
  contentGen: number;
  glTarget: number;
  width: number;
  height: number;
  depth: number;
  levels: number;
  highestUploadedMip: number;
  layers: number;
  guestFormat: GpuFormat;
  target: GpuTextureTarget;
  spec: GlFormatSpec;
  swizzle: NvnSwizzleQuad | null;
  swizzleToRgba8: boolean;
  decodeAstcToRgba8: boolean;
  recompressAstcToBcn: 'bc3' | 'bc7' | null;
  depthClearGen: number;
  stencilClearGen: number;
  syncedDepthClearGen: number;
  syncedStencilClearGen: number;
  lastDepthClearValue: number;
  lastStencilClearValue: number;
  depthProxies: Map<string, GlDepthProxyEntry> | null;
}

interface GlSamplerEntry {
  sampler: WebGLSampler;
  isComparison: boolean;
}

interface GlShaderEntry {
  id: number;
  stage: GpuShaderStage;
  shader: WebGLShader | null;
  glsl: string;
  uniformBindings: GlslUniformBinding[];
  textureBindings: GlslTextureBinding[];
  readStorageBindings: GlslReadStorageBinding[];
  vertexInputs: GlslStageVarInfo[];
  stageOutputs: GlslStageVarInfo[];
  stageInputs: GlslStageVarInfo[];
  failed: boolean;
  patchedShaders: Map<string, WebGLShader>;
}

interface MergedUniformBinding {
  guestSlot: number;
  glBinding: number;
  blockName: string;
  minBytes: number;
  stage: GpuShaderStage;
}

interface MergedTextureBinding {
  unit: number;
  slot: number;
  name: string;
  samplerType: string;
  isDepth: boolean;
  stages: GpuShaderStage[];
}

interface MergedReadStorageBinding {
  unit: number;
  slot: number;
  name: string;
  stage: GpuShaderStage;
}

interface GlProgramEntry {
  key: string;
  program: WebGLProgram | null;
  failed: boolean;
  vsInputs: GlslStageVarInfo[];
  fsOutputMask: number;
  uniformBindings: MergedUniformBinding[];
  textureBindings: MergedTextureBinding[];
  readStorageBindings: MergedReadStorageBinding[];
}

interface GlFramebufferEntry {
  key: string;
  fbo: WebGLFramebuffer;
  colorTexIds: number[];
  depthTexId: number;
  depthProxy: GlDepthProxyEntry | null;
  colorCount: number;
  attachedColorMask: number;
  activeDrawBuffersMask: number;
  hasDepth: boolean;
  hasStencil: boolean;
  width: number;
  height: number;
}

interface VertexAttribDesc {
  location: number;
  stream: number;
  offset: number;
  format: GpuFormat;
}

interface VertexStreamDesc {
  stride: number;
  divisor: number;
}

interface BufferBinding {
  poolId: number;
  offset: number;
  size: number;
}

interface TextureSamplerBinding {
  texId: number;
  samplerId: number;
}

interface PipelineStateSnapshot {
  vsId: number;
  fsId: number;
  topology: GpuTopology;
  cullMode: number;
  frontFace: number;
  depthTest: number;
  depthWrite: number;
  depthFunc: number;
  blendEnable: number;
  blendSrcRgb: number;
  blendDstRgb: number;
  blendOpRgb: number;
  blendSrcA: number;
  blendDstA: number;
  blendOpA: number;
  colorWriteMask: number;
  perRtWriteMask: boolean;
  depthBias: number;
  depthBiasSlope: number;
  depthBiasClamp: number;
  /** Packed as in GpuCmdSetPipelineState, 0 when the test is off. */
  stencil: number;
  stencilMasks: number;
  stencilRef: number;
}

interface RenderTargetState {
  colorCount: number;
  colorTexIds: number[];
  colorViewFormats: number[];
  colorViewMips: number[];
  colorViewLayers: number[];
  depthTexId: number;
  depthViewMip: number;
  depthViewLayer: number;
  width: number;
  height: number;
}

interface GlProcessSlot {
  id: string;
  pools: Map<number, GlPoolEntry>;
  textures: Map<number, GlTextureEntry>;
  samplers: Map<number, GlSamplerEntry>;
  shaders: Map<number, GlShaderEntry>;
  programs: Map<string, GlProgramEntry>;
  framebuffers: Map<string, GlFramebufferEntry>;
  vertexAttribs: VertexAttribDesc[];
  vertexStreams: VertexStreamDesc[];
  vertexBuffers: Map<number, BufferBinding>;
  indexBuffer: (BufferBinding & { indexType: GpuIndexType }) | null;
  uniformBuffers: Map<number, BufferBinding>;
  storageBuffers: Map<number, BufferBinding>;
  textureSamplers: Map<number, TextureSamplerBinding>;
  rtState: RenderTargetState;
  viewport: { x: number; y: number; w: number; h: number; zNear: number; zFar: number };
  scissor: { x: number; y: number; w: number; h: number; active: boolean };
  pipelineState: PipelineStateSnapshot;
  lastPresentedTexId: number;
  lastPresentedFlipY: boolean;
  lastPresentedCropX: number;
  lastPresentedCropY: number;
  lastPresentedCropW: number;
  lastPresentedCropH: number;
}

interface GlVertexAttribFormat {
  size: 1 | 2 | 3 | 4;
  type: number;
  normalized: boolean;
  integer: boolean;
}

interface S3tcExt {
  COMPRESSED_RGBA_S3TC_DXT1_EXT: number;
  COMPRESSED_RGBA_S3TC_DXT3_EXT: number;
  COMPRESSED_RGBA_S3TC_DXT5_EXT: number;
}

interface S3tcSrgbExt {
  COMPRESSED_SRGB_ALPHA_S3TC_DXT1_EXT: number;
  COMPRESSED_SRGB_ALPHA_S3TC_DXT3_EXT: number;
  COMPRESSED_SRGB_ALPHA_S3TC_DXT5_EXT: number;
}

interface RgtcExt {
  COMPRESSED_RED_RGTC1_EXT: number;
  COMPRESSED_SIGNED_RED_RGTC1_EXT: number;
  COMPRESSED_RED_GREEN_RGTC2_EXT: number;
  COMPRESSED_SIGNED_RED_GREEN_RGTC2_EXT: number;
}

interface BptcExt {
  COMPRESSED_RGB_BPTC_UNSIGNED_FLOAT_EXT: number;
  COMPRESSED_RGB_BPTC_SIGNED_FLOAT_EXT: number;
  COMPRESSED_RGBA_BPTC_UNORM_EXT: number;
  COMPRESSED_SRGB_ALPHA_BPTC_UNORM_EXT: number;
}

interface AstcExt {
  COMPRESSED_RGBA_ASTC_4x4_KHR: number;
  COMPRESSED_RGBA_ASTC_5x4_KHR: number;
  COMPRESSED_RGBA_ASTC_5x5_KHR: number;
  COMPRESSED_RGBA_ASTC_6x5_KHR: number;
  COMPRESSED_RGBA_ASTC_6x6_KHR: number;
  COMPRESSED_RGBA_ASTC_8x5_KHR: number;
  COMPRESSED_RGBA_ASTC_8x6_KHR: number;
  COMPRESSED_RGBA_ASTC_8x8_KHR: number;
  COMPRESSED_RGBA_ASTC_10x5_KHR: number;
  COMPRESSED_RGBA_ASTC_10x6_KHR: number;
  COMPRESSED_RGBA_ASTC_10x8_KHR: number;
  COMPRESSED_RGBA_ASTC_10x10_KHR: number;
  COMPRESSED_RGBA_ASTC_12x10_KHR: number;
  COMPRESSED_RGBA_ASTC_12x12_KHR: number;
  COMPRESSED_SRGB8_ALPHA8_ASTC_4x4_KHR: number;
  COMPRESSED_SRGB8_ALPHA8_ASTC_5x4_KHR: number;
  COMPRESSED_SRGB8_ALPHA8_ASTC_5x5_KHR: number;
  COMPRESSED_SRGB8_ALPHA8_ASTC_6x5_KHR: number;
  COMPRESSED_SRGB8_ALPHA8_ASTC_6x6_KHR: number;
  COMPRESSED_SRGB8_ALPHA8_ASTC_8x5_KHR: number;
  COMPRESSED_SRGB8_ALPHA8_ASTC_8x6_KHR: number;
  COMPRESSED_SRGB8_ALPHA8_ASTC_8x8_KHR: number;
  COMPRESSED_SRGB8_ALPHA8_ASTC_10x5_KHR: number;
  COMPRESSED_SRGB8_ALPHA8_ASTC_10x6_KHR: number;
  COMPRESSED_SRGB8_ALPHA8_ASTC_10x8_KHR: number;
  COMPRESSED_SRGB8_ALPHA8_ASTC_10x10_KHR: number;
  COMPRESSED_SRGB8_ALPHA8_ASTC_12x10_KHR: number;
  COMPRESSED_SRGB8_ALPHA8_ASTC_12x12_KHR: number;
}

interface AnisoExt {
  TEXTURE_MAX_ANISOTROPY_EXT: number;
  MAX_TEXTURE_MAX_ANISOTROPY_EXT: number;
}

interface DebugRendererExt {
  UNMASKED_VENDOR_WEBGL: number;
  UNMASKED_RENDERER_WEBGL: number;
}

function toSafeNumber(value: bigint): number {
  return Number(value);
}

function alignUp(value: number, alignment: number): number {
  const mask = alignment - 1;
  return (value + mask) & ~mask;
}

function mapStencilOp(gl: WebGL2RenderingContext, code: number): number {
  switch (code) {
    case 1:
      return gl.ZERO;
    case 2:
      return gl.REPLACE;
    case 3:
      return gl.INCR;
    case 4:
      return gl.DECR;
    case 5:
      return gl.INVERT;
    case 6:
      return gl.INCR_WRAP;
    case 7:
      return gl.DECR_WRAP;
    default:
      return gl.KEEP;
  }
}

function mapCompareFunc(gl: WebGL2RenderingContext, code: number): number {
  switch (code) {
    case 0:
      return gl.NEVER;
    case 1:
      return gl.LESS;
    case 2:
      return gl.EQUAL;
    case 3:
      return gl.LEQUAL;
    case 4:
      return gl.GREATER;
    case 5:
      return gl.NOTEQUAL;
    case 6:
      return gl.GEQUAL;
    case 7:
      return gl.ALWAYS;
    default:
      return gl.LESS;
  }
}

function mapBlendFactor(gl: WebGL2RenderingContext, code: number): number {
  switch (code) {
    case 0:
      return gl.ZERO;
    case 1:
      return gl.ONE;
    case 2:
      return gl.SRC_COLOR;
    case 3:
      return gl.ONE_MINUS_SRC_COLOR;
    case 4:
      return gl.SRC_ALPHA;
    case 5:
      return gl.ONE_MINUS_SRC_ALPHA;
    case 6:
      return gl.DST_ALPHA;
    case 7:
      return gl.ONE_MINUS_DST_ALPHA;
    case 8:
      return gl.DST_COLOR;
    case 9:
      return gl.ONE_MINUS_DST_COLOR;
    case 10:
      return gl.SRC_ALPHA_SATURATE;
    case 11:
      return gl.CONSTANT_COLOR;
    case 12:
      return gl.ONE_MINUS_CONSTANT_COLOR;
    default:
      return gl.ONE;
  }
}

function mapBlendOp(gl: WebGL2RenderingContext, code: number): number {
  switch (code) {
    case 0:
      return gl.FUNC_ADD;
    case 1:
      return gl.FUNC_SUBTRACT;
    case 2:
      return gl.FUNC_REVERSE_SUBTRACT;
    case 3:
      return gl.MIN;
    case 4:
      return gl.MAX;
    default:
      return gl.FUNC_ADD;
  }
}

function mapAddressMode(gl: WebGL2RenderingContext, code: number): number {
  switch (code) {
    case 0:
      return gl.REPEAT;
    case 1:
      return gl.MIRRORED_REPEAT;
    case 2:
    default:
      return gl.CLAMP_TO_EDGE;
  }
}

function mapTopology(gl: WebGL2RenderingContext, topology: GpuTopology): number {
  switch (topology) {
    case GpuTopology.PointList:
      return gl.POINTS;
    case GpuTopology.LineList:
      return gl.LINES;
    case GpuTopology.LineStrip:
      return gl.LINE_STRIP;
    case GpuTopology.TriangleStrip:
      return gl.TRIANGLE_STRIP;
    case GpuTopology.TriangleFan:
      return gl.TRIANGLE_FAN;
    case GpuTopology.TriangleList:
    case GpuTopology.Quads:
    default:
      return gl.TRIANGLES;
  }
}

function mapVertexAttribFormat(
  gl: WebGL2RenderingContext,
  format: GpuFormat,
): GlVertexAttribFormat {
  switch (format) {
    case GpuFormat.R8Unorm:
      return { size: 1, type: gl.UNSIGNED_BYTE, normalized: true, integer: false };
    case GpuFormat.R8Snorm:
      return { size: 1, type: gl.BYTE, normalized: true, integer: false };
    case GpuFormat.R8Uint:
      return { size: 1, type: gl.UNSIGNED_BYTE, normalized: false, integer: true };
    case GpuFormat.R8Sint:
      return { size: 1, type: gl.BYTE, normalized: false, integer: true };
    case GpuFormat.RG8Unorm:
      return { size: 2, type: gl.UNSIGNED_BYTE, normalized: true, integer: false };
    case GpuFormat.RG8Snorm:
      return { size: 2, type: gl.BYTE, normalized: true, integer: false };
    case GpuFormat.RG8Uint:
      return { size: 2, type: gl.UNSIGNED_BYTE, normalized: false, integer: true };
    case GpuFormat.RG8Sint:
      return { size: 2, type: gl.BYTE, normalized: false, integer: true };
    case GpuFormat.RGB8Unorm:
      return { size: 3, type: gl.UNSIGNED_BYTE, normalized: true, integer: false };
    case GpuFormat.RGB8Snorm:
      return { size: 3, type: gl.BYTE, normalized: true, integer: false };
    case GpuFormat.RGB8Uint:
      return { size: 3, type: gl.UNSIGNED_BYTE, normalized: false, integer: true };
    case GpuFormat.RGB8Sint:
      return { size: 3, type: gl.BYTE, normalized: false, integer: true };
    case GpuFormat.RGBA8Unorm:
    case GpuFormat.RGBA8UnormSrgb:
    case GpuFormat.BGRA8Unorm:
    case GpuFormat.BGRA8UnormSrgb:
      return { size: 4, type: gl.UNSIGNED_BYTE, normalized: true, integer: false };
    case GpuFormat.RGBA8Snorm:
      return { size: 4, type: gl.BYTE, normalized: true, integer: false };
    case GpuFormat.RGBA8Uint:
      return { size: 4, type: gl.UNSIGNED_BYTE, normalized: false, integer: true };
    case GpuFormat.RGBA8Sint:
      return { size: 4, type: gl.BYTE, normalized: false, integer: true };
    case GpuFormat.R16Unorm:
      return { size: 1, type: gl.UNSIGNED_SHORT, normalized: true, integer: false };
    case GpuFormat.R16Snorm:
      return { size: 1, type: gl.SHORT, normalized: true, integer: false };
    case GpuFormat.R16Uint:
      return { size: 1, type: gl.UNSIGNED_SHORT, normalized: false, integer: true };
    case GpuFormat.R16Sint:
      return { size: 1, type: gl.SHORT, normalized: false, integer: true };
    case GpuFormat.R16Float:
      return { size: 1, type: gl.HALF_FLOAT, normalized: false, integer: false };
    case GpuFormat.RG16Unorm:
      return { size: 2, type: gl.UNSIGNED_SHORT, normalized: true, integer: false };
    case GpuFormat.RG16Snorm:
      return { size: 2, type: gl.SHORT, normalized: true, integer: false };
    case GpuFormat.RG16Uint:
      return { size: 2, type: gl.UNSIGNED_SHORT, normalized: false, integer: true };
    case GpuFormat.RG16Sint:
      return { size: 2, type: gl.SHORT, normalized: false, integer: true };
    case GpuFormat.RG16Float:
      return { size: 2, type: gl.HALF_FLOAT, normalized: false, integer: false };
    case GpuFormat.RGB16Unorm:
      return { size: 3, type: gl.UNSIGNED_SHORT, normalized: true, integer: false };
    case GpuFormat.RGB16Snorm:
      return { size: 3, type: gl.SHORT, normalized: true, integer: false };
    case GpuFormat.RGB16Uint:
      return { size: 3, type: gl.UNSIGNED_SHORT, normalized: false, integer: true };
    case GpuFormat.RGB16Sint:
      return { size: 3, type: gl.SHORT, normalized: false, integer: true };
    case GpuFormat.RGB16Float:
      return { size: 3, type: gl.HALF_FLOAT, normalized: false, integer: false };
    case GpuFormat.RGBA16Unorm:
      return { size: 4, type: gl.UNSIGNED_SHORT, normalized: true, integer: false };
    case GpuFormat.RGBA16Snorm:
      return { size: 4, type: gl.SHORT, normalized: true, integer: false };
    case GpuFormat.RGBA16Uint:
      return { size: 4, type: gl.UNSIGNED_SHORT, normalized: false, integer: true };
    case GpuFormat.RGBA16Sint:
      return { size: 4, type: gl.SHORT, normalized: false, integer: true };
    case GpuFormat.RGBA16Float:
      return { size: 4, type: gl.HALF_FLOAT, normalized: false, integer: false };
    case GpuFormat.RGB10A2Unorm:
      return { size: 4, type: gl.UNSIGNED_INT_2_10_10_10_REV, normalized: true, integer: false };
    case GpuFormat.RGB10A2Snorm:
      return { size: 4, type: gl.INT_2_10_10_10_REV, normalized: true, integer: false };
    case GpuFormat.RGB10A2Uscaled:
      return { size: 4, type: gl.UNSIGNED_INT_2_10_10_10_REV, normalized: false, integer: false };
    case GpuFormat.RGB10A2Sscaled:
      return { size: 4, type: gl.INT_2_10_10_10_REV, normalized: false, integer: false };
    case GpuFormat.RGB10A2Uint:
    case GpuFormat.RGB10A2Sint:
      // WebGL2 vertexAttribIPointer does not accept *_2_10_10_10_REV; bind raw u32 and unpack in VS.
      return { size: 1, type: gl.UNSIGNED_INT, normalized: false, integer: true };
    case GpuFormat.R8Uscaled:
      return { size: 1, type: gl.UNSIGNED_BYTE, normalized: false, integer: false };
    case GpuFormat.R8Sscaled:
      return { size: 1, type: gl.BYTE, normalized: false, integer: false };
    case GpuFormat.RG8Uscaled:
      return { size: 2, type: gl.UNSIGNED_BYTE, normalized: false, integer: false };
    case GpuFormat.RG8Sscaled:
      return { size: 2, type: gl.BYTE, normalized: false, integer: false };
    case GpuFormat.RGB8Uscaled:
      return { size: 3, type: gl.UNSIGNED_BYTE, normalized: false, integer: false };
    case GpuFormat.RGB8Sscaled:
      return { size: 3, type: gl.BYTE, normalized: false, integer: false };
    case GpuFormat.RGBA8Uscaled:
      return { size: 4, type: gl.UNSIGNED_BYTE, normalized: false, integer: false };
    case GpuFormat.RGBA8Sscaled:
      return { size: 4, type: gl.BYTE, normalized: false, integer: false };
    case GpuFormat.R16Uscaled:
      return { size: 1, type: gl.UNSIGNED_SHORT, normalized: false, integer: false };
    case GpuFormat.R16Sscaled:
      return { size: 1, type: gl.SHORT, normalized: false, integer: false };
    case GpuFormat.RG16Uscaled:
      return { size: 2, type: gl.UNSIGNED_SHORT, normalized: false, integer: false };
    case GpuFormat.RG16Sscaled:
      return { size: 2, type: gl.SHORT, normalized: false, integer: false };
    case GpuFormat.RGB16Uscaled:
      return { size: 3, type: gl.UNSIGNED_SHORT, normalized: false, integer: false };
    case GpuFormat.RGB16Sscaled:
      return { size: 3, type: gl.SHORT, normalized: false, integer: false };
    case GpuFormat.RGBA16Uscaled:
      return { size: 4, type: gl.UNSIGNED_SHORT, normalized: false, integer: false };
    case GpuFormat.RGBA16Sscaled:
      return { size: 4, type: gl.SHORT, normalized: false, integer: false };
    case GpuFormat.R32Uscaled:
      return { size: 1, type: gl.UNSIGNED_INT, normalized: false, integer: false };
    case GpuFormat.R32Sscaled:
      return { size: 1, type: gl.INT, normalized: false, integer: false };
    case GpuFormat.RG32Uscaled:
      return { size: 2, type: gl.UNSIGNED_INT, normalized: false, integer: false };
    case GpuFormat.RG32Sscaled:
      return { size: 2, type: gl.INT, normalized: false, integer: false };
    case GpuFormat.RGB32Uscaled:
      return { size: 3, type: gl.UNSIGNED_INT, normalized: false, integer: false };
    case GpuFormat.RGB32Sscaled:
      return { size: 3, type: gl.INT, normalized: false, integer: false };
    case GpuFormat.RGBA32Uscaled:
      return { size: 4, type: gl.UNSIGNED_INT, normalized: false, integer: false };
    case GpuFormat.RGBA32Sscaled:
      return { size: 4, type: gl.INT, normalized: false, integer: false };
    case GpuFormat.R32Float:
      return { size: 1, type: gl.FLOAT, normalized: false, integer: false };
    case GpuFormat.R32Uint:
      return { size: 1, type: gl.UNSIGNED_INT, normalized: false, integer: true };
    case GpuFormat.R32Sint:
      return { size: 1, type: gl.INT, normalized: false, integer: true };
    case GpuFormat.RG32Float:
      return { size: 2, type: gl.FLOAT, normalized: false, integer: false };
    case GpuFormat.RG32Uint:
      return { size: 2, type: gl.UNSIGNED_INT, normalized: false, integer: true };
    case GpuFormat.RG32Sint:
      return { size: 2, type: gl.INT, normalized: false, integer: true };
    case GpuFormat.RGB32Float:
      return { size: 3, type: gl.FLOAT, normalized: false, integer: false };
    case GpuFormat.RGB32Uint:
      return { size: 3, type: gl.UNSIGNED_INT, normalized: false, integer: true };
    case GpuFormat.RGB32Sint:
      return { size: 3, type: gl.INT, normalized: false, integer: true };
    case GpuFormat.RGBA32Float:
      return { size: 4, type: gl.FLOAT, normalized: false, integer: false };
    case GpuFormat.RGBA32Uint:
      return { size: 4, type: gl.UNSIGNED_INT, normalized: false, integer: true };
    case GpuFormat.RGBA32Sint:
      return { size: 4, type: gl.INT, normalized: false, integer: true };
    case GpuFormat.Unknown:
    default:
      return { size: 3, type: gl.FLOAT, normalized: false, integer: false };
  }
}

function glslZeroValue(glslType: string): string {
  switch (glslType) {
    case 'float':
      return '0.0';
    case 'int':
      return '0';
    case 'uint':
      return '0u';
    case 'bool':
      return 'false';
    case 'vec2':
      return 'vec2(0.0)';
    case 'vec3':
      return 'vec3(0.0)';
    case 'vec4':
      return 'vec4(0.0, 0.0, 0.0, 1.0)';
    case 'ivec2':
      return 'ivec2(0)';
    case 'ivec3':
      return 'ivec3(0)';
    case 'ivec4':
      return 'ivec4(0)';
    case 'uvec2':
      return 'uvec2(0u)';
    case 'uvec3':
      return 'uvec3(0u)';
    case 'uvec4':
      return 'uvec4(0u)';
    default:
      return `${glslType}(0)`;
  }
}

interface GlIntVertexInputPatch {
  location: number;
  signed: boolean;
  unpack?: 'uint10x3a2' | 'sint10x3a2';
}

function isSignedIntGpuFormat(format: GpuFormat): boolean {
  switch (format) {
    case GpuFormat.R8Sint:
    case GpuFormat.RG8Sint:
    case GpuFormat.RGB8Sint:
    case GpuFormat.RGBA8Sint:
    case GpuFormat.R16Sint:
    case GpuFormat.RG16Sint:
    case GpuFormat.RGB16Sint:
    case GpuFormat.RGBA16Sint:
    case GpuFormat.R32Sint:
    case GpuFormat.RG32Sint:
    case GpuFormat.RGB32Sint:
    case GpuFormat.RGBA32Sint:
    case GpuFormat.RGB10A2Sint:
      return true;
    default:
      return false;
  }
}

function glslIntInputType(floatType: string, signed: boolean): string {
  const prefix = signed ? 'i' : 'u';
  switch (floatType) {
    case 'float':
      return signed ? 'int' : 'uint';
    case 'vec2':
      return `${prefix}vec2`;
    case 'vec3':
      return `${prefix}vec3`;
    case 'vec4':
      return `${prefix}vec4`;
    default:
      return floatType;
  }
}

export function patchVertexGlslForIntInputs(
  vsGlsl: string,
  patches: readonly GlIntVertexInputPatch[],
): string {
  if (patches.length === 0) return vsGlsl;
  let out = vsGlsl;
  const inits: string[] = [];

  for (const p of patches) {
    const declRe = new RegExp(
      `layout\\s*\\(\\s*location\\s*=\\s*${p.location}\\s*\\)\\s*in\\s+(float|vec2|vec3|vec4)\\s+([A-Za-z_][A-Za-z0-9_]*)\\s*;`,
    );
    const m = declRe.exec(out);
    if (!m) continue;
    const origType = m[1]!;
    const varName = m[2]!;
    const synName = `_wasmnx_vi_${p.location}`;
    if (p.unpack === 'uint10x3a2' || p.unpack === 'sint10x3a2') {
      const swiz =
        origType === 'vec4' ? '' : origType === 'vec3' ? '.xyz' : origType === 'vec2' ? '.xy' : '.x';
      out = out.replace(
        declRe,
        `layout(location = ${p.location}) in uint ${synName};\n${origType} ${varName};`,
      );
      if (p.unpack === 'uint10x3a2') {
        inits.push(
          `  { uvec4 _u10 = uvec4(${synName} & 0x3FFu, (${synName} >> 10u) & 0x3FFu, (${synName} >> 20u) & 0x3FFu, (${synName} >> 30u) & 0x3u); ${varName} = uintBitsToFloat(_u10${swiz}); }`,
        );
      } else {
        inits.push(
          `  { int _s = int(${synName}); ivec4 _i10 = ivec4((_s << 22) >> 22, (_s << 12) >> 22, (_s << 2) >> 22, _s >> 30); ${varName} = intBitsToFloat(_i10${swiz}); }`,
        );
      }
    } else {
      const intType = glslIntInputType(origType, p.signed);
      const castFn = p.signed ? 'intBitsToFloat' : 'uintBitsToFloat';
      out = out.replace(
        declRe,
        `layout(location = ${p.location}) in ${intType} ${synName};\n${origType} ${varName};`,
      );
      inits.push(`  ${varName} = ${castFn}(${synName});`);
    }
  }

  if (inits.length === 0) return vsGlsl;
  const mainIdx = out.indexOf('void main() {');
  if (mainIdx < 0) return vsGlsl;
  const braceIdx = mainIdx + 'void main() {'.length;
  return `${out.slice(0, braceIdx)}\n${inits.join('\n')}${out.slice(braceIdx)}`;
}

function patchVertexGlslForMissingOutputs(
  vsGlsl: string,
  missing: readonly GlslStageVarInfo[],
): string {
  if (missing.length === 0) return vsGlsl;
  const mainIdx = vsGlsl.indexOf('void main() {');
  if (mainIdx < 0) return vsGlsl;
  const decls = missing
    .map((m) => `${m.flat ? 'flat ' : ''}out ${m.glslType} _v_loc${m.location};`)
    .join('\n');
  const inits = missing
    .map((m) => `  _v_loc${m.location} = ${glslZeroValue(m.glslType)};`)
    .join('\n');
  const braceIdx = mainIdx + 'void main() {'.length;
  return `${vsGlsl.slice(0, mainIdx)}${decls}\n\n${vsGlsl.slice(mainIdx, braceIdx)}\n${inits}${vsGlsl.slice(braceIdx)}`;
}

export class WebGl2Executor implements GpuExecutor {
  readonly backend: GpuBackendKind = 'webgl2';

  #canvas: HTMLCanvasElement;
  #gl: WebGL2RenderingContext | null = null;
  #contextLost = false;
  #contextLostHandler: ((event: Event) => void) | null = null;
  #adapterDescription = 'Uninitialized';
  #supportsBc = false;
  #supportsAstc = false;
  #extS3tc: S3tcExt | null = null;
  #extS3tcSrgb: S3tcSrgbExt | null = null;
  #extRgtc: RgtcExt | null = null;
  #extBptc: BptcExt | null = null;
  #extAstc: AstcExt | null = null;
  #extColorBufferFloat = false;
  #extAniso: AnisoExt | null = null;
  #maxAniso = 1;
  #uboAlign = 256;
  #maxTextureSize = 4096;
  #maxColorAttachments = 4;
  #maxVertexAttribs = 16;
  #maxTextureUnits = 16;
  #maxUniformBindings = 24;
  #lastError: string | null = null;
  #reportedComputeWarn = false;
  #currentGuestRam: Uint8Array | null = null;

  #slots = new Map<string, GlProcessSlot>();
  #activeSlotId = 'default';
  #sampleReportCallback: SampleReportCallback | null = null;
  #targetPixelsCallback: TargetPixelsCallback | null = null;
  #foregroundSlotId = 'default';
  #partialSlotId: string | null = null;
  #partialVisible = false;
  #overlaySlotId: string | null = null;
  #overlayVisible = false;
  #astcRecompressMode: AstcRecompressMode = 'bc7';
  #bcnEncoder: BcnEncodeFn | null = null;

  #pools = new Map<number, GlPoolEntry>();
  #textures = new Map<number, GlTextureEntry>();
  #samplers = new Map<number, GlSamplerEntry>();
  #shaders = new Map<number, GlShaderEntry>();
  #programs = new Map<string, GlProgramEntry>();
  #framebuffers = new Map<string, GlFramebufferEntry>();

  #blitProgram: WebGLProgram | null = null;
  #blitUvRectLoc: WebGLUniformLocation | null = null;
  #blitTexLoc: WebGLUniformLocation | null = null;
  #blitEncodeSrgbLoc: WebGLUniformLocation | null = null;
  #blitVao: WebGLVertexArrayObject | null = null;
  #drawVao: WebGLVertexArrayObject | null = null;
  #enabledAttribs = new Set<number>();

  #dummyTexture2D: WebGLTexture | null = null;
  #dummyDepthTexture2D: WebGLTexture | null = null;
  #dummyTextureCube: WebGLTexture | null = null;
  #dummyTexture2DArray: WebGLTexture | null = null;
  #dummyTexture3D: WebGLTexture | null = null;
  #dummySsboTexture: WebGLTexture | null = null;
  #ssboBackingTextures = new Map<string, GlSsboBackingTexture>();
  #ssboUploadScratch = new Uint32Array(0);
  #dummyUniformBuffer: WebGLBuffer | null = null;
  #uniformStagingBuffer: WebGLBuffer | null = null;
  #uniformStagingCapacity = 0;
  #uniformStagingCursor = 0;
  #defaultSampler: WebGLSampler | null = null;
  #dummyComparisonSampler: WebGLSampler | null = null;
  #ssboSampler: WebGLSampler | null = null;
  #copySrcFbo: WebGLFramebuffer | null = null;
  #copyDstFbo: WebGLFramebuffer | null = null;
  #videoFbo: WebGLFramebuffer | null = null;
  #videoTempTex: WebGLTexture | null = null;
  #zeroScratch = new Uint8Array(65536);
  #uploadScratch = new Uint8Array(0);
  #texUploadScratch = new Uint8Array(0);
  #indexStagingBuffer: WebGLBuffer | null = null;
  #indexStagingSize = 0;
  #copyBufferScratch: WebGLBuffer | null = null;
  #copyBufferScratchSize = 0;
  #indexUploadScratch = new Uint8Array(0);
  #clearColorScratch = new Float32Array(4);
  #clearDepthScratch = new Float32Array(1);
  #clearStencilScratch = new Int32Array(1);
  #textDecoder = new TextDecoder('utf-8');

  #rtState: RenderTargetState = {
    colorCount: 0,
    colorTexIds: [0, 0, 0, 0, 0, 0, 0, 0],
    colorViewFormats: [0, 0, 0, 0, 0, 0, 0, 0],
    colorViewMips: [0, 0, 0, 0, 0, 0, 0, 0],
    colorViewLayers: [0, 0, 0, 0, 0, 0, 0, 0],
    depthTexId: 0,
    depthViewMip: 0,
    depthViewLayer: 0,
    width: 1280,
    height: 720,
  };
  #activeFbo: GlFramebufferEntry | null = null;
  #fboDirty = true;
  #viewport = { x: 0, y: 0, w: 1280, h: 720, zNear: 0, zFar: 1 };
  #scissor = { x: 0, y: 0, w: 1280, h: 720, active: false };
  #pipelineState: PipelineStateSnapshot = {
    vsId: 0,
    fsId: 0,
    topology: GpuTopology.TriangleList,
    cullMode: 0,
    frontFace: 0,
    depthTest: 0,
    depthWrite: 0,
    depthFunc: 1,
    blendEnable: 0,
    blendSrcRgb: 1,
    blendDstRgb: 0,
    blendOpRgb: 0,
    blendSrcA: 1,
    blendDstA: 0,
    blendOpA: 0,
    colorWriteMask: 0xf,
    perRtWriteMask: false,
    depthBias: 0,
    depthBiasSlope: 0,
    depthBiasClamp: 0,
    stencil: 0,
    stencilMasks: 0xffff,
    stencilRef: 0,
  };

  #vertexAttribs: VertexAttribDesc[] = [];
  #vertexStreams: VertexStreamDesc[] = [];
  #vertexBuffers = new Map<number, BufferBinding>();
  #indexBuffer: (BufferBinding & { indexType: GpuIndexType }) | null = null;
  #uniformBuffers = new Map<number, BufferBinding>();
  #storageBuffers = new Map<number, BufferBinding>();
  #textureSamplers = new Map<number, TextureSamplerBinding>();

  #frameCount = 0;
  #drawsCurrentFrame = 0;
  #drawsLastFrame = 0;
  #totalDraws = 0;
  #packetsLastStream = 0;
  #syncCallback: GpuSyncCallback | null = null;
  #errorCallback: GpuErrorCallback | null = null;

  #selfTestInitialized = false;
  #selfTestRam = new Uint8Array(64 * 1024);

  constructor(canvas: HTMLCanvasElement, onSync?: GpuSyncCallback, onError?: GpuErrorCallback) {
    this.#canvas = canvas;
    this.#syncCallback = onSync ?? null;
    this.#errorCallback = onError ?? null;
    const defaultSlot = this.#createEmptySlot('default');
    this.#slots.set('default', defaultSlot);
    this.#loadSlot(defaultSlot);
  }

  get isReady(): boolean {
    return this.#gl !== null && !this.#contextLost;
  }

  setErrorCallback(onError: GpuErrorCallback | null): void {
    this.#errorCallback = onError;
  }

  setSampleReportCallback(onReports: SampleReportCallback | null): void {
    this.#sampleReportCallback = onReports;
  }

  setTargetPixelsCallback(onPixels: TargetPixelsCallback | null): void {
    this.#targetPixelsCallback = onPixels;
  }

  async finishReports(): Promise<void> {}

  #reportError(message: string): void {
    this.#lastError = message;
    if (this.#errorCallback) {
      this.#errorCallback(message);
    }
  }

  async initialize(): Promise<GpuExecutorStats> {
    const gl = this.#canvas.getContext('webgl2', {
      alpha: false,
      antialias: false,
      depth: false,
      stencil: false,
      preserveDrawingBuffer: false,
      powerPreference: 'high-performance',
    });
    if (!gl) {
      this.#lastError = 'WebGL2 is not available in this browser.';
      throw new Error(this.#lastError);
    }

    let desc = 'WebGL2';
    const dbg = gl.getExtension('WEBGL_debug_renderer_info') as DebugRendererExt | null;
    if (dbg) {
      const vendor = gl.getParameter(dbg.UNMASKED_VENDOR_WEBGL);
      const renderer = gl.getParameter(dbg.UNMASKED_RENDERER_WEBGL);
      const parts = [vendor, renderer].filter(
        (part): part is string => typeof part === 'string' && part.length > 0,
      );
      if (parts.length > 0) {
        desc = parts.join(' / ');
      }
    } else {
      const renderer = gl.getParameter(gl.RENDERER);
      if (typeof renderer === 'string' && renderer.length > 0) {
        desc = renderer;
      }
    }

    if (typeof this.#canvas.addEventListener === 'function') {
      if (this.#contextLostHandler && typeof this.#canvas.removeEventListener === 'function') {
        this.#canvas.removeEventListener('webglcontextlost', this.#contextLostHandler);
      }
      this.#contextLostHandler = (event: Event) => {
        if (typeof event.preventDefault === 'function') {
          event.preventDefault();
        }
        this.#contextLost = true;
        this.#reportError('WebGL2 context lost');
      };
      this.#canvas.addEventListener('webglcontextlost', this.#contextLostHandler);
    }

    return this.initializeWithContext(gl, desc);
  }

  initializeWithContext(
    gl: WebGL2RenderingContext,
    adapterDescription = 'WebGL2 Context',
  ): GpuExecutorStats {
    this.#gl = gl;
    this.#contextLost = false;
    this.#adapterDescription = adapterDescription;
    this.#lastError = null;
    this.#reportedComputeWarn = false;

    this.#extS3tc = (gl.getExtension('WEBGL_compressed_texture_s3tc') as S3tcExt | null) ?? null;
    this.#extS3tcSrgb =
      (gl.getExtension('WEBGL_compressed_texture_s3tc_srgb') as S3tcSrgbExt | null) ?? null;
    this.#extRgtc = (gl.getExtension('EXT_texture_compression_rgtc') as RgtcExt | null) ?? null;
    this.#extBptc = (gl.getExtension('EXT_texture_compression_bptc') as BptcExt | null) ?? null;
    this.#extAstc = (gl.getExtension('WEBGL_compressed_texture_astc') as AstcExt | null) ?? null;
    this.#extColorBufferFloat = gl.getExtension('EXT_color_buffer_float') !== null;
    gl.getExtension('OES_texture_float_linear');
    this.#extAniso =
      (gl.getExtension('EXT_texture_filter_anisotropic') as AnisoExt | null) ?? null;

    this.#supportsBc = this.#extS3tc !== null;
    this.#supportsAstc = this.#extAstc !== null;
    this.#maxAniso = this.#extAniso
      ? Math.max(1, Number(gl.getParameter(this.#extAniso.MAX_TEXTURE_MAX_ANISOTROPY_EXT)) || 1)
      : 1;
    this.#uboAlign = Math.max(
      16,
      Number(gl.getParameter(gl.UNIFORM_BUFFER_OFFSET_ALIGNMENT)) || 256,
    );
    this.#maxTextureSize = Math.max(256, Number(gl.getParameter(gl.MAX_TEXTURE_SIZE)) || 4096);
    this.#maxColorAttachments = Math.max(
      1,
      Math.min(8, Number(gl.getParameter(gl.MAX_COLOR_ATTACHMENTS)) || 4),
    );
    this.#maxVertexAttribs = Math.max(
      8,
      Number(gl.getParameter(gl.MAX_VERTEX_ATTRIBS)) || 16,
    );
    this.#maxTextureUnits = Math.max(
      8,
      Number(gl.getParameter(gl.MAX_COMBINED_TEXTURE_IMAGE_UNITS)) || 16,
    );
    this.#maxUniformBindings = Math.max(
      12,
      Number(gl.getParameter(gl.MAX_UNIFORM_BUFFER_BINDINGS)) || 24,
    );

    this.#initInternalResources(gl);
    return this.getStats();
  }

  #initInternalResources(gl: WebGL2RenderingContext): void {
    // Fullscreen Present / video blit program
    const blitVs = this.#compileGlShader(gl, gl.VERTEX_SHADER, BLIT_VS_GLSL, 'blit-vs');
    const blitFs = this.#compileGlShader(gl, gl.FRAGMENT_SHADER, BLIT_FS_GLSL, 'blit-fs');
    if (blitVs && blitFs) {
      const prog = gl.createProgram();
      if (prog) {
        gl.attachShader(prog, blitVs);
        gl.attachShader(prog, blitFs);
        gl.linkProgram(prog);
        if (gl.getProgramParameter(prog, gl.LINK_STATUS)) {
          this.#blitProgram = prog;
          this.#blitUvRectLoc = gl.getUniformLocation(prog, 'u_uv_rect');
          this.#blitTexLoc = gl.getUniformLocation(prog, 'u_tex');
          this.#blitEncodeSrgbLoc = gl.getUniformLocation(prog, 'u_encode_srgb');
        } else {
          gl.deleteProgram(prog);
        }
      }
      gl.deleteShader(blitVs);
      gl.deleteShader(blitFs);
    }

    this.#blitVao = gl.createVertexArray();
    this.#drawVao = gl.createVertexArray();
    this.#copySrcFbo = gl.createFramebuffer();
    this.#copyDstFbo = gl.createFramebuffer();
    this.#videoFbo = gl.createFramebuffer();
    this.#videoTempTex = gl.createTexture();

    // Dummy 1x1 2D texture
    this.#dummyTexture2D = gl.createTexture();
    if (this.#dummyTexture2D) {
      gl.bindTexture(gl.TEXTURE_2D, this.#dummyTexture2D);
      gl.texStorage2D(gl.TEXTURE_2D, 1, gl.RGBA8, 1, 1);
      gl.texSubImage2D(
        gl.TEXTURE_2D,
        0,
        0,
        0,
        1,
        1,
        gl.RGBA,
        gl.UNSIGNED_BYTE,
        new Uint8Array([0, 0, 0, 255]),
      );
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
      gl.bindTexture(gl.TEXTURE_2D, null);
    }

    // Dummy 1x1 depth texture
    this.#dummyDepthTexture2D = gl.createTexture();
    if (this.#dummyDepthTexture2D) {
      gl.bindTexture(gl.TEXTURE_2D, this.#dummyDepthTexture2D);
      gl.texStorage2D(gl.TEXTURE_2D, 1, gl.DEPTH_COMPONENT16, 1, 1);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_COMPARE_MODE, gl.COMPARE_REF_TO_TEXTURE);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_COMPARE_FUNC, gl.LESS);
      gl.bindTexture(gl.TEXTURE_2D, null);
    }

    // Dummy 1x1 cube texture
    this.#dummyTextureCube = gl.createTexture();
    if (this.#dummyTextureCube) {
      gl.bindTexture(gl.TEXTURE_CUBE_MAP, this.#dummyTextureCube);
      gl.texStorage2D(gl.TEXTURE_CUBE_MAP, 1, gl.RGBA8, 1, 1);
      gl.texParameteri(gl.TEXTURE_CUBE_MAP, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
      gl.texParameteri(gl.TEXTURE_CUBE_MAP, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
      gl.bindTexture(gl.TEXTURE_CUBE_MAP, null);
    }

    // Dummy 1x1x1 2D array texture
    this.#dummyTexture2DArray = gl.createTexture();
    if (this.#dummyTexture2DArray) {
      gl.bindTexture(gl.TEXTURE_2D_ARRAY, this.#dummyTexture2DArray);
      gl.texStorage3D(gl.TEXTURE_2D_ARRAY, 1, gl.RGBA8, 1, 1, 1);
      gl.texParameteri(gl.TEXTURE_2D_ARRAY, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
      gl.texParameteri(gl.TEXTURE_2D_ARRAY, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
      gl.bindTexture(gl.TEXTURE_2D_ARRAY, null);
    }

    // Dummy 1x1x1 3D texture
    this.#dummyTexture3D = gl.createTexture();
    if (this.#dummyTexture3D) {
      gl.bindTexture(gl.TEXTURE_3D, this.#dummyTexture3D);
      gl.texStorage3D(gl.TEXTURE_3D, 1, gl.RGBA8, 1, 1, 1);
      gl.texParameteri(gl.TEXTURE_3D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
      gl.texParameteri(gl.TEXTURE_3D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
      gl.bindTexture(gl.TEXTURE_3D, null);
    }

    // Dummy 1x1 R32UI texture for unbound read-only storage buffers
    this.#dummySsboTexture = gl.createTexture();
    if (this.#dummySsboTexture) {
      gl.bindTexture(gl.TEXTURE_2D, this.#dummySsboTexture);
      gl.texStorage2D(gl.TEXTURE_2D, 1, gl.R32UI, 1, 1);
      gl.texSubImage2D(
        gl.TEXTURE_2D,
        0,
        0,
        0,
        1,
        1,
        gl.RED_INTEGER,
        gl.UNSIGNED_INT,
        new Uint32Array(1),
      );
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAX_LEVEL, 0);
      gl.bindTexture(gl.TEXTURE_2D, null);
    }

    // Dummy UBO + staging UBO
    this.#dummyUniformBuffer = gl.createBuffer();
    if (this.#dummyUniformBuffer) {
      gl.bindBuffer(gl.UNIFORM_BUFFER, this.#dummyUniformBuffer);
      gl.bufferData(gl.UNIFORM_BUFFER, DUMMY_UNIFORM_BYTES, gl.STATIC_DRAW);
      gl.bindBuffer(gl.UNIFORM_BUFFER, null);
    }

    this.#uniformStagingCapacity = INITIAL_UNIFORM_STAGING_BYTES;
    this.#uniformStagingCursor = 0;
    this.#uniformStagingBuffer = gl.createBuffer();
    if (this.#uniformStagingBuffer) {
      gl.bindBuffer(gl.COPY_WRITE_BUFFER, this.#uniformStagingBuffer);
      gl.bufferData(gl.COPY_WRITE_BUFFER, this.#uniformStagingCapacity, gl.DYNAMIC_COPY);
      gl.bindBuffer(gl.COPY_WRITE_BUFFER, null);
    }

    // Dedicated ELEMENT_ARRAY_BUFFER-only staging buffer (never bound to any other GL target)
    this.#indexStagingSize = 65536;
    this.#indexStagingBuffer = gl.createBuffer();
    if (this.#indexStagingBuffer) {
      gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, this.#indexStagingBuffer);
      gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, this.#indexStagingSize, gl.DYNAMIC_DRAW);
      gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, null);
    }

    // Default & comparison samplers
    this.#defaultSampler = gl.createSampler();
    if (this.#defaultSampler) {
      gl.samplerParameteri(this.#defaultSampler, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
      gl.samplerParameteri(this.#defaultSampler, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
      gl.samplerParameteri(this.#defaultSampler, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
      gl.samplerParameteri(this.#defaultSampler, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
      gl.samplerParameteri(this.#defaultSampler, gl.TEXTURE_WRAP_R, gl.CLAMP_TO_EDGE);
    }

    this.#dummyComparisonSampler = gl.createSampler();
    if (this.#dummyComparisonSampler) {
      gl.samplerParameteri(this.#dummyComparisonSampler, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
      gl.samplerParameteri(this.#dummyComparisonSampler, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
      gl.samplerParameteri(
        this.#dummyComparisonSampler,
        gl.TEXTURE_COMPARE_MODE,
        gl.COMPARE_REF_TO_TEXTURE,
      );
      gl.samplerParameteri(this.#dummyComparisonSampler, gl.TEXTURE_COMPARE_FUNC, gl.LESS);
    }

    this.#ssboSampler = gl.createSampler();
    if (this.#ssboSampler) {
      gl.samplerParameteri(this.#ssboSampler, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
      gl.samplerParameteri(this.#ssboSampler, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
      gl.samplerParameteri(this.#ssboSampler, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
      gl.samplerParameteri(this.#ssboSampler, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
      gl.samplerParameteri(this.#ssboSampler, gl.TEXTURE_WRAP_R, gl.CLAMP_TO_EDGE);
    }
  }

  async ensureDeviceReady(): Promise<boolean> {
    if (this.isReady) {
      return true;
    }
    try {
      this.destroy();
      await this.initialize();
      return this.isReady;
    } catch {
      return false;
    }
  }

  #createEmptySlot(id: string): GlProcessSlot {
    return {
      id,
      pools: new Map(),
      textures: new Map(),
      samplers: new Map(),
      shaders: new Map(),
      programs: new Map(),
      framebuffers: new Map(),
      vertexAttribs: [],
      vertexStreams: [],
      vertexBuffers: new Map(),
      indexBuffer: null,
      uniformBuffers: new Map(),
      storageBuffers: new Map(),
      textureSamplers: new Map(),
      rtState: {
        colorCount: 0,
        colorTexIds: [0, 0, 0, 0, 0, 0, 0, 0],
        colorViewFormats: [0, 0, 0, 0, 0, 0, 0, 0],
        colorViewMips: [0, 0, 0, 0, 0, 0, 0, 0],
        colorViewLayers: [0, 0, 0, 0, 0, 0, 0, 0],
        depthTexId: 0,
        depthViewMip: 0,
        depthViewLayer: 0,
        width: 1280,
        height: 720,
      },
      viewport: { x: 0, y: 0, w: 1280, h: 720, zNear: 0, zFar: 1 },
      scissor: { x: 0, y: 0, w: 1280, h: 720, active: false },
      pipelineState: {
        vsId: 0,
        fsId: 0,
        topology: GpuTopology.TriangleList,
        cullMode: 0,
        frontFace: 0,
        depthTest: 0,
        depthWrite: 0,
        depthFunc: 1,
        blendEnable: 0,
        blendSrcRgb: 1,
        blendDstRgb: 0,
        blendOpRgb: 0,
        blendSrcA: 1,
        blendDstA: 0,
        blendOpA: 0,
        colorWriteMask: 0xf,
        perRtWriteMask: false,
        depthBias: 0,
        depthBiasSlope: 0,
        depthBiasClamp: 0,
        stencil: 0,
        stencilMasks: 0xffff,
        stencilRef: 0,
      },
      lastPresentedTexId: 0,
      lastPresentedFlipY: false,
      lastPresentedCropX: 0,
      lastPresentedCropY: 0,
      lastPresentedCropW: 0,
      lastPresentedCropH: 0,
    };
  }

  #saveActiveSlot(): void {
    const slot = this.#slots.get(this.#activeSlotId);
    if (!slot) {
      return;
    }
    slot.pools = this.#pools;
    slot.textures = this.#textures;
    slot.samplers = this.#samplers;
    slot.shaders = this.#shaders;
    slot.programs = this.#programs;
    slot.framebuffers = this.#framebuffers;
    slot.vertexAttribs = this.#vertexAttribs;
    slot.vertexStreams = this.#vertexStreams;
    slot.vertexBuffers = this.#vertexBuffers;
    slot.indexBuffer = this.#indexBuffer;
    slot.uniformBuffers = this.#uniformBuffers;
    slot.storageBuffers = this.#storageBuffers;
    slot.textureSamplers = this.#textureSamplers;
    slot.rtState = this.#rtState;
    slot.viewport = this.#viewport;
    slot.scissor = this.#scissor;
    slot.pipelineState = this.#pipelineState;
  }

  #loadSlot(slot: GlProcessSlot): void {
    this.#activeSlotId = slot.id;
    this.#pools = slot.pools;
    this.#textures = slot.textures;
    this.#samplers = slot.samplers;
    this.#shaders = slot.shaders;
    this.#programs = slot.programs;
    this.#framebuffers = slot.framebuffers;
    this.#vertexAttribs = slot.vertexAttribs;
    this.#vertexStreams = slot.vertexStreams;
    this.#vertexBuffers = slot.vertexBuffers;
    this.#indexBuffer = slot.indexBuffer;
    this.#uniformBuffers = slot.uniformBuffers;
    this.#storageBuffers = slot.storageBuffers;
    this.#textureSamplers = slot.textureSamplers;
    this.#rtState = slot.rtState;
    this.#viewport = slot.viewport;
    this.#scissor = slot.scissor;
    this.#pipelineState = slot.pipelineState;
  }

  #getOrCreateSlot(slotId: string): GlProcessSlot {
    let slot = this.#slots.get(slotId);
    if (!slot) {
      slot = this.#createEmptySlot(slotId);
      this.#slots.set(slotId, slot);
    }
    return slot;
  }

  #ensureActiveSlotRegistered(): GlProcessSlot {
    let slot = this.#slots.get(this.#activeSlotId);
    if (!slot) {
      slot = this.#createEmptySlot(this.#activeSlotId);
      this.#slots.set(this.#activeSlotId, slot);
      this.#saveActiveSlot();
    }
    return slot;
  }

  #destroySlotGlResources(gl: WebGL2RenderingContext | null, slot: GlProcessSlot): void {
    if (gl) {
      for (const pool of slot.pools.values()) {
        if (pool.buffer) gl.deleteBuffer(pool.buffer);
      }
      for (const tex of slot.textures.values()) {
        gl.deleteTexture(tex.texture);
        if (tex.feedbackCopy) {
          gl.deleteTexture(tex.feedbackCopy);
        }
        if (tex.array2dProxy) {
          gl.deleteTexture(tex.array2dProxy);
        }
        if (tex.depthProxies) {
          for (const proxy of tex.depthProxies.values()) {
            gl.deleteTexture(proxy.texture);
          }
          tex.depthProxies.clear();
        }
      }
      for (const samp of slot.samplers.values()) {
        gl.deleteSampler(samp.sampler);
      }
      for (const prog of slot.programs.values()) {
        if (prog.program) gl.deleteProgram(prog.program);
      }
      for (const sh of slot.shaders.values()) {
        if (sh.shader) gl.deleteShader(sh.shader);
        for (const ps of sh.patchedShaders.values()) {
          gl.deleteShader(ps);
        }
      }
      for (const fbo of slot.framebuffers.values()) {
        gl.deleteFramebuffer(fbo.fbo);
      }
    }
    slot.pools.clear();
    slot.textures.clear();
    slot.samplers.clear();
    slot.shaders.clear();
    slot.programs.clear();
    slot.framebuffers.clear();
    slot.vertexAttribs = [];
    slot.vertexStreams = [];
    slot.vertexBuffers.clear();
    slot.indexBuffer = null;
    slot.uniformBuffers.clear();
    slot.storageBuffers.clear();
    slot.textureSamplers.clear();
    slot.lastPresentedTexId = 0;
    slot.lastPresentedFlipY = false;
    slot.lastPresentedCropX = 0;
    slot.lastPresentedCropY = 0;
    slot.lastPresentedCropW = 0;
    slot.lastPresentedCropH = 0;
  }

  setActiveSlot(slotId: string): void {
    if (slotId === this.#activeSlotId && this.#slots.has(slotId)) {
      return;
    }
    this.#saveActiveSlot();
    const next = this.#getOrCreateSlot(slotId);
    this.#loadSlot(next);
    this.#activeFbo = null;
    this.#fboDirty = true;
  }

  setForegroundSlot(slotId: string): void {
    this.#foregroundSlotId = slotId;
  }

  setPartialSlot(slotId: string | null, visible: boolean): void {
    this.#partialSlotId = slotId;
    this.#partialVisible = visible && slotId !== null;
  }

  setOverlaySlot(slotId: string | null, visible: boolean): void {
    this.#overlaySlotId = slotId;
    this.#overlayVisible = visible && slotId !== null;
  }

  setAstcRecompression(mode: AstcRecompressMode, encoder: BcnEncodeFn | null): void {
    this.#astcRecompressMode = mode;
    this.#bcnEncoder = encoder;
  }

  resetSlot(slotId: string): void {
    if (slotId === this.#activeSlotId) {
      this.#saveActiveSlot();
    }
    const slot = this.#slots.get(slotId);
    if (slot) {
      if (this.#activeFbo && slot.framebuffers.get(this.#activeFbo.key) === this.#activeFbo) {
        this.#activeFbo = null;
        this.#fboDirty = true;
      }
      this.#destroySlotGlResources(this.#gl, slot);
    }
    if (slotId === 'default') {
      const fresh = this.#createEmptySlot('default');
      this.#slots.set('default', fresh);
      if (this.#activeSlotId === 'default') {
        this.#loadSlot(fresh);
        this.#activeFbo = null;
        this.#fboDirty = true;
        this.#selfTestInitialized = false;
      }
    } else {
      this.#slots.delete(slotId);
      if (slotId === this.#activeSlotId) {
        const fresh = this.#createEmptySlot(slotId);
        this.#loadSlot(fresh);
        this.#activeFbo = null;
        this.#fboDirty = true;
      }
    }
  }

  compositeNow(): void {
    const gl = this.#gl;
    if (!gl || this.#contextLost) {
      return;
    }
    this.#compositeToCanvas(gl);
  }

  getStats(): GpuExecutorStats {
    let bufferPools = 0;
    let textures = 0;
    let samplers = 0;
    let shaders = 0;
    let renderPipelines = 0;
    for (const slot of this.#slots.values()) {
      bufferPools += slot.pools.size;
      textures += slot.textures.size;
      samplers += slot.samplers.size;
      shaders += slot.shaders.size;
      renderPipelines += slot.programs.size;
    }
    return {
      backend: 'webgl2',
      initialized: this.isReady,
      adapterDescription: this.#adapterDescription,
      canvasFormat: 'rgba8unorm',
      supportsBc: this.#supportsBc,
      supportsAstc: this.#supportsAstc,
      frameCount: this.#frameCount,
      drawsLastFrame: this.#drawsLastFrame,
      totalDraws: this.#totalDraws,
      packetsLastStream: this.#packetsLastStream,
      bufferPools,
      textures,
      samplers,
      shaders,
      renderPipelines,
      computePipelines: 0,
      lastError: this.#lastError,
    };
  }

  #toUnsharedView(src: Uint8Array, scratchKind: 'buf' | 'tex'): Uint8Array {
    if (typeof SharedArrayBuffer === 'undefined' || !(src.buffer instanceof SharedArrayBuffer)) {
      return src;
    }
    if (scratchKind === 'buf') {
      if (this.#uploadScratch.byteLength < src.byteLength) {
        this.#uploadScratch = new Uint8Array(Math.max(src.byteLength, 65536));
      }
      const view = this.#uploadScratch.subarray(0, src.byteLength);
      view.set(src);
      return view;
    }
    if (this.#texUploadScratch.byteLength < src.byteLength) {
      this.#texUploadScratch = new Uint8Array(Math.max(src.byteLength, 65536));
    }
    const view = this.#texUploadScratch.subarray(0, src.byteLength);
    view.set(src);
    return view;
  }

  #ensurePoolBuffer(
    gl: WebGL2RenderingContext,
    pool: GlPoolEntry,
    guestRam?: Uint8Array | null,
  ): WebGLBuffer | null {
    if (pool.buffer) {
      return pool.buffer;
    }
    if ((pool.flags & (NVN_POOL_FLAG_VIRTUAL | NVN_POOL_FLAG_PHYSICAL)) !== 0) {
      return null;
    }
    const allocSize = Math.max(256, Math.min(pool.size, MAX_BUFFER_ALLOC_BYTES)) & ~3;
    const buf = gl.createBuffer();
    if (!buf) {
      return null;
    }
    gl.bindBuffer(gl.COPY_WRITE_BUFFER, buf);
    gl.bufferData(gl.COPY_WRITE_BUFFER, allocSize, gl.DYNAMIC_DRAW);

    const ram = guestRam ?? this.#currentGuestRam;
    if (
      pool.needsInitialUpload &&
      ram &&
      pool.rawSize > 0 &&
      pool.guestRamOffset < ram.byteLength
    ) {
      const avail = ram.byteLength - pool.guestRamOffset;
      const uploadBytes = Math.min(pool.rawSize, allocSize, avail);
      if (uploadBytes > 0) {
        const slice = this.#toUnsharedView(
          ram.subarray(pool.guestRamOffset, pool.guestRamOffset + uploadBytes),
          'buf',
        );
        gl.bufferSubData(gl.COPY_WRITE_BUFFER, 0, slice);
        if (!pool.cpuShadow || pool.cpuShadow.byteLength < allocSize) {
          pool.cpuShadow = new Uint8Array(allocSize);
        }
        pool.cpuShadow.set(slice, 0);
      }
    }
    gl.bindBuffer(gl.COPY_WRITE_BUFFER, null);

    pool.buffer = buf;
    pool.allocatedSize = allocSize;
    pool.needsInitialUpload = false;
    return buf;
  }

  #resolveGlFormat(gl: WebGL2RenderingContext, format: GpuFormat): GlFormatSpec {
    const fallbackRgba8 = (isFallbackCompressed = false): GlFormatSpec => ({
      internalFormat: gl.RGBA8,
      format: gl.RGBA,
      type: gl.UNSIGNED_BYTE,
      isCompressed: false,
      isFallbackCompressed,
      isDepth: false,
      isStencil: false,
      isInteger: false,
      isBgraSwizzle: false,
      renderable: !isFallbackCompressed,
    });

    switch (format) {
      case GpuFormat.R8Unorm:
        return {
          internalFormat: gl.R8,
          format: gl.RED,
          type: gl.UNSIGNED_BYTE,
          isCompressed: false,
          isFallbackCompressed: false,
          isDepth: false,
          isStencil: false,
          isInteger: false,
          isBgraSwizzle: false,
          renderable: true,
        };
      case GpuFormat.R8Snorm:
        return {
          internalFormat: gl.R8_SNORM,
          format: gl.RED,
          type: gl.BYTE,
          isCompressed: false,
          isFallbackCompressed: false,
          isDepth: false,
          isStencil: false,
          isInteger: false,
          isBgraSwizzle: false,
          renderable: false,
        };
      case GpuFormat.R8Uint:
        return {
          internalFormat: gl.R8UI,
          format: gl.RED_INTEGER,
          type: gl.UNSIGNED_BYTE,
          isCompressed: false,
          isFallbackCompressed: false,
          isDepth: false,
          isStencil: false,
          isInteger: true,
          isBgraSwizzle: false,
          renderable: true,
        };
      case GpuFormat.R8Sint:
        return {
          internalFormat: gl.R8I,
          format: gl.RED_INTEGER,
          type: gl.BYTE,
          isCompressed: false,
          isFallbackCompressed: false,
          isDepth: false,
          isStencil: false,
          isInteger: true,
          isBgraSwizzle: false,
          renderable: true,
        };
      case GpuFormat.RG8Unorm:
        return {
          internalFormat: gl.RG8,
          format: gl.RG,
          type: gl.UNSIGNED_BYTE,
          isCompressed: false,
          isFallbackCompressed: false,
          isDepth: false,
          isStencil: false,
          isInteger: false,
          isBgraSwizzle: false,
          renderable: true,
        };
      case GpuFormat.RG8Snorm:
        return {
          internalFormat: gl.RG8_SNORM,
          format: gl.RG,
          type: gl.BYTE,
          isCompressed: false,
          isFallbackCompressed: false,
          isDepth: false,
          isStencil: false,
          isInteger: false,
          isBgraSwizzle: false,
          renderable: false,
        };
      case GpuFormat.RG8Uint:
        return {
          internalFormat: gl.RG8UI,
          format: gl.RG_INTEGER,
          type: gl.UNSIGNED_BYTE,
          isCompressed: false,
          isFallbackCompressed: false,
          isDepth: false,
          isStencil: false,
          isInteger: true,
          isBgraSwizzle: false,
          renderable: true,
        };
      case GpuFormat.RG8Sint:
        return {
          internalFormat: gl.RG8I,
          format: gl.RG_INTEGER,
          type: gl.BYTE,
          isCompressed: false,
          isFallbackCompressed: false,
          isDepth: false,
          isStencil: false,
          isInteger: true,
          isBgraSwizzle: false,
          renderable: true,
        };
      case GpuFormat.R16Float:
      case GpuFormat.R16Unorm:
      case GpuFormat.R16Snorm:
        return {
          internalFormat: gl.R16F,
          format: gl.RED,
          type: gl.HALF_FLOAT,
          isCompressed: false,
          isFallbackCompressed: false,
          isDepth: false,
          isStencil: false,
          isInteger: false,
          isBgraSwizzle: false,
          renderable: this.#extColorBufferFloat,
        };
      case GpuFormat.R16Uint:
        return {
          internalFormat: gl.R16UI,
          format: gl.RED_INTEGER,
          type: gl.UNSIGNED_SHORT,
          isCompressed: false,
          isFallbackCompressed: false,
          isDepth: false,
          isStencil: false,
          isInteger: true,
          isBgraSwizzle: false,
          renderable: true,
        };
      case GpuFormat.R16Sint:
        return {
          internalFormat: gl.R16I,
          format: gl.RED_INTEGER,
          type: gl.SHORT,
          isCompressed: false,
          isFallbackCompressed: false,
          isDepth: false,
          isStencil: false,
          isInteger: true,
          isBgraSwizzle: false,
          renderable: true,
        };
      case GpuFormat.RG16Float:
      case GpuFormat.RG16Unorm:
      case GpuFormat.RG16Snorm:
        return {
          internalFormat: gl.RG16F,
          format: gl.RG,
          type: gl.HALF_FLOAT,
          isCompressed: false,
          isFallbackCompressed: false,
          isDepth: false,
          isStencil: false,
          isInteger: false,
          isBgraSwizzle: false,
          renderable: this.#extColorBufferFloat,
        };
      case GpuFormat.RG16Uint:
        return {
          internalFormat: gl.RG16UI,
          format: gl.RG_INTEGER,
          type: gl.UNSIGNED_SHORT,
          isCompressed: false,
          isFallbackCompressed: false,
          isDepth: false,
          isStencil: false,
          isInteger: true,
          isBgraSwizzle: false,
          renderable: true,
        };
      case GpuFormat.RG16Sint:
        return {
          internalFormat: gl.RG16I,
          format: gl.RG_INTEGER,
          type: gl.SHORT,
          isCompressed: false,
          isFallbackCompressed: false,
          isDepth: false,
          isStencil: false,
          isInteger: true,
          isBgraSwizzle: false,
          renderable: true,
        };
      case GpuFormat.R32Float:
        return {
          internalFormat: gl.R32F,
          format: gl.RED,
          type: gl.FLOAT,
          isCompressed: false,
          isFallbackCompressed: false,
          isDepth: false,
          isStencil: false,
          isInteger: false,
          isBgraSwizzle: false,
          renderable: this.#extColorBufferFloat,
        };
      case GpuFormat.R32Uint:
        return {
          internalFormat: gl.R32UI,
          format: gl.RED_INTEGER,
          type: gl.UNSIGNED_INT,
          isCompressed: false,
          isFallbackCompressed: false,
          isDepth: false,
          isStencil: false,
          isInteger: true,
          isBgraSwizzle: false,
          renderable: true,
        };
      case GpuFormat.R32Sint:
        return {
          internalFormat: gl.R32I,
          format: gl.RED_INTEGER,
          type: gl.INT,
          isCompressed: false,
          isFallbackCompressed: false,
          isDepth: false,
          isStencil: false,
          isInteger: true,
          isBgraSwizzle: false,
          renderable: true,
        };
      case GpuFormat.RG32Float:
        return {
          internalFormat: gl.RG32F,
          format: gl.RG,
          type: gl.FLOAT,
          isCompressed: false,
          isFallbackCompressed: false,
          isDepth: false,
          isStencil: false,
          isInteger: false,
          isBgraSwizzle: false,
          renderable: this.#extColorBufferFloat,
        };
      case GpuFormat.RG32Uint:
        return {
          internalFormat: gl.RG32UI,
          format: gl.RG_INTEGER,
          type: gl.UNSIGNED_INT,
          isCompressed: false,
          isFallbackCompressed: false,
          isDepth: false,
          isStencil: false,
          isInteger: true,
          isBgraSwizzle: false,
          renderable: true,
        };
      case GpuFormat.RG32Sint:
        return {
          internalFormat: gl.RG32I,
          format: gl.RG_INTEGER,
          type: gl.INT,
          isCompressed: false,
          isFallbackCompressed: false,
          isDepth: false,
          isStencil: false,
          isInteger: true,
          isBgraSwizzle: false,
          renderable: true,
        };
      case GpuFormat.RGBA8Unorm:
      case GpuFormat.RGB565Unorm:
      case GpuFormat.RGBA4Unorm:
      case GpuFormat.ABGR4Unorm:
      case GpuFormat.RGB5A1Unorm:
      case GpuFormat.BGR565Unorm:
      case GpuFormat.BGR5A1Unorm:
      case GpuFormat.A1BGR5Unorm:
        return fallbackRgba8(false);
      case GpuFormat.BGRA8Unorm:
        return { ...fallbackRgba8(false), isBgraSwizzle: true };
      case GpuFormat.RGBA8UnormSrgb:
        return {
          internalFormat: gl.SRGB8_ALPHA8,
          format: gl.RGBA,
          type: gl.UNSIGNED_BYTE,
          isCompressed: false,
          isFallbackCompressed: false,
          isDepth: false,
          isStencil: false,
          isInteger: false,
          isBgraSwizzle: false,
          isSrgb: true,
          renderable: true,
        };
      case GpuFormat.BGRA8UnormSrgb:
        return {
          internalFormat: gl.SRGB8_ALPHA8,
          format: gl.RGBA,
          type: gl.UNSIGNED_BYTE,
          isCompressed: false,
          isFallbackCompressed: false,
          isDepth: false,
          isStencil: false,
          isInteger: false,
          isBgraSwizzle: true,
          isSrgb: true,
          renderable: true,
        };
      case GpuFormat.RGBA8Snorm:
        return {
          internalFormat: gl.RGBA8_SNORM,
          format: gl.RGBA,
          type: gl.BYTE,
          isCompressed: false,
          isFallbackCompressed: false,
          isDepth: false,
          isStencil: false,
          isInteger: false,
          isBgraSwizzle: false,
          renderable: false,
        };
      case GpuFormat.RGBA8Uint:
        return {
          internalFormat: gl.RGBA8UI,
          format: gl.RGBA_INTEGER,
          type: gl.UNSIGNED_BYTE,
          isCompressed: false,
          isFallbackCompressed: false,
          isDepth: false,
          isStencil: false,
          isInteger: true,
          isBgraSwizzle: false,
          renderable: true,
        };
      case GpuFormat.RGBA8Sint:
        return {
          internalFormat: gl.RGBA8I,
          format: gl.RGBA_INTEGER,
          type: gl.BYTE,
          isCompressed: false,
          isFallbackCompressed: false,
          isDepth: false,
          isStencil: false,
          isInteger: true,
          isBgraSwizzle: false,
          renderable: true,
        };
      case GpuFormat.RGB10A2Unorm:
        return {
          internalFormat: gl.RGB10_A2,
          format: gl.RGBA,
          type: gl.UNSIGNED_INT_2_10_10_10_REV,
          isCompressed: false,
          isFallbackCompressed: false,
          isDepth: false,
          isStencil: false,
          isInteger: false,
          isBgraSwizzle: false,
          renderable: true,
        };
      case GpuFormat.RG11B10Float:
        return {
          internalFormat: gl.R11F_G11F_B10F,
          format: gl.RGB,
          type: gl.UNSIGNED_INT_10F_11F_11F_REV,
          isCompressed: false,
          isFallbackCompressed: false,
          isDepth: false,
          isStencil: false,
          isInteger: false,
          isBgraSwizzle: false,
          renderable: this.#extColorBufferFloat,
        };
      case GpuFormat.RGB9E5Ufloat:
        return {
          internalFormat: gl.RGB9_E5,
          format: gl.RGB,
          type: gl.UNSIGNED_INT_5_9_9_9_REV,
          isCompressed: false,
          isFallbackCompressed: false,
          isDepth: false,
          isStencil: false,
          isInteger: false,
          isBgraSwizzle: false,
          renderable: false,
        };
      case GpuFormat.RGBA16Float:
      case GpuFormat.RGBA16Unorm:
      case GpuFormat.RGBA16Snorm:
        return {
          internalFormat: gl.RGBA16F,
          format: gl.RGBA,
          type: gl.HALF_FLOAT,
          isCompressed: false,
          isFallbackCompressed: false,
          isDepth: false,
          isStencil: false,
          isInteger: false,
          isBgraSwizzle: false,
          renderable: this.#extColorBufferFloat,
        };
      case GpuFormat.RGBA16Uint:
        return {
          internalFormat: gl.RGBA16UI,
          format: gl.RGBA_INTEGER,
          type: gl.UNSIGNED_SHORT,
          isCompressed: false,
          isFallbackCompressed: false,
          isDepth: false,
          isStencil: false,
          isInteger: true,
          isBgraSwizzle: false,
          renderable: true,
        };
      case GpuFormat.RGBA16Sint:
        return {
          internalFormat: gl.RGBA16I,
          format: gl.RGBA_INTEGER,
          type: gl.SHORT,
          isCompressed: false,
          isFallbackCompressed: false,
          isDepth: false,
          isStencil: false,
          isInteger: true,
          isBgraSwizzle: false,
          renderable: true,
        };
      case GpuFormat.RGBA32Float:
      case GpuFormat.RGB32Float:
        return {
          internalFormat: gl.RGBA32F,
          format: gl.RGBA,
          type: gl.FLOAT,
          isCompressed: false,
          isFallbackCompressed: false,
          isDepth: false,
          isStencil: false,
          isInteger: false,
          isBgraSwizzle: false,
          renderable: this.#extColorBufferFloat,
        };
      case GpuFormat.RGBA32Uint:
      case GpuFormat.RGB32Uint:
        return {
          internalFormat: gl.RGBA32UI,
          format: gl.RGBA_INTEGER,
          type: gl.UNSIGNED_INT,
          isCompressed: false,
          isFallbackCompressed: false,
          isDepth: false,
          isStencil: false,
          isInteger: true,
          isBgraSwizzle: false,
          renderable: true,
        };
      case GpuFormat.RGBA32Sint:
      case GpuFormat.RGB32Sint:
        return {
          internalFormat: gl.RGBA32I,
          format: gl.RGBA_INTEGER,
          type: gl.INT,
          isCompressed: false,
          isFallbackCompressed: false,
          isDepth: false,
          isStencil: false,
          isInteger: true,
          isBgraSwizzle: false,
          renderable: true,
        };
      case GpuFormat.D16Unorm:
        return {
          internalFormat: gl.DEPTH_COMPONENT16,
          format: gl.DEPTH_COMPONENT,
          type: gl.UNSIGNED_SHORT,
          isCompressed: false,
          isFallbackCompressed: false,
          isDepth: true,
          isStencil: false,
          isInteger: false,
          isBgraSwizzle: false,
          renderable: true,
        };
      case GpuFormat.D24UnormS8Uint:
        return {
          internalFormat: gl.DEPTH24_STENCIL8,
          format: gl.DEPTH_STENCIL,
          type: gl.UNSIGNED_INT_24_8,
          isCompressed: false,
          isFallbackCompressed: false,
          isDepth: true,
          isStencil: true,
          isInteger: false,
          isBgraSwizzle: false,
          renderable: true,
        };
      case GpuFormat.D32Float:
        return {
          internalFormat: gl.DEPTH_COMPONENT32F,
          format: gl.DEPTH_COMPONENT,
          type: gl.FLOAT,
          isCompressed: false,
          isFallbackCompressed: false,
          isDepth: true,
          isStencil: false,
          isInteger: false,
          isBgraSwizzle: false,
          renderable: true,
        };
      case GpuFormat.D32FloatS8Uint:
        return {
          internalFormat: gl.DEPTH32F_STENCIL8,
          format: gl.DEPTH_STENCIL,
          type: gl.FLOAT_32_UNSIGNED_INT_24_8_REV,
          isCompressed: false,
          isFallbackCompressed: false,
          isDepth: true,
          isStencil: true,
          isInteger: false,
          isBgraSwizzle: false,
          renderable: true,
        };
      case GpuFormat.BC1RgbaUnorm:
        return this.#extS3tc
          ? this.#compressedSpec(this.#extS3tc.COMPRESSED_RGBA_S3TC_DXT1_EXT)
          : fallbackRgba8(true);
      case GpuFormat.BC1RgbaSrgb:
        return this.#extS3tcSrgb
          ? this.#compressedSpec(this.#extS3tcSrgb.COMPRESSED_SRGB_ALPHA_S3TC_DXT1_EXT)
          : fallbackRgba8(true);
      case GpuFormat.BC2RgbaUnorm:
        return this.#extS3tc
          ? this.#compressedSpec(this.#extS3tc.COMPRESSED_RGBA_S3TC_DXT3_EXT)
          : fallbackRgba8(true);
      case GpuFormat.BC2RgbaSrgb:
        return this.#extS3tcSrgb
          ? this.#compressedSpec(this.#extS3tcSrgb.COMPRESSED_SRGB_ALPHA_S3TC_DXT3_EXT)
          : fallbackRgba8(true);
      case GpuFormat.BC3RgbaUnorm:
        return this.#extS3tc
          ? this.#compressedSpec(this.#extS3tc.COMPRESSED_RGBA_S3TC_DXT5_EXT)
          : fallbackRgba8(true);
      case GpuFormat.BC3RgbaSrgb:
        return this.#extS3tcSrgb
          ? this.#compressedSpec(this.#extS3tcSrgb.COMPRESSED_SRGB_ALPHA_S3TC_DXT5_EXT)
          : fallbackRgba8(true);
      case GpuFormat.BC4RUnorm:
        return this.#extRgtc
          ? this.#compressedSpec(this.#extRgtc.COMPRESSED_RED_RGTC1_EXT)
          : fallbackRgba8(true);
      case GpuFormat.BC4RSnorm:
        return this.#extRgtc
          ? this.#compressedSpec(this.#extRgtc.COMPRESSED_SIGNED_RED_RGTC1_EXT)
          : fallbackRgba8(true);
      case GpuFormat.BC5RGUnorm:
        return this.#extRgtc
          ? this.#compressedSpec(this.#extRgtc.COMPRESSED_RED_GREEN_RGTC2_EXT)
          : fallbackRgba8(true);
      case GpuFormat.BC5RGSnorm:
        return this.#extRgtc
          ? this.#compressedSpec(this.#extRgtc.COMPRESSED_SIGNED_RED_GREEN_RGTC2_EXT)
          : fallbackRgba8(true);
      case GpuFormat.BC6HRgbUfloat:
        return this.#extBptc
          ? this.#compressedSpec(this.#extBptc.COMPRESSED_RGB_BPTC_UNSIGNED_FLOAT_EXT)
          : fallbackRgba8(true);
      case GpuFormat.BC6HRgbFloat:
        return this.#extBptc
          ? this.#compressedSpec(this.#extBptc.COMPRESSED_RGB_BPTC_SIGNED_FLOAT_EXT)
          : fallbackRgba8(true);
      case GpuFormat.BC7RgbaUnorm:
        return this.#extBptc
          ? this.#compressedSpec(this.#extBptc.COMPRESSED_RGBA_BPTC_UNORM_EXT)
          : fallbackRgba8(true);
      case GpuFormat.BC7RgbaSrgb:
        return this.#extBptc
          ? this.#compressedSpec(this.#extBptc.COMPRESSED_SRGB_ALPHA_BPTC_UNORM_EXT)
          : fallbackRgba8(true);
      case GpuFormat.ASTC4x4Unorm:
        return this.#extAstc
          ? this.#compressedSpec(this.#extAstc.COMPRESSED_RGBA_ASTC_4x4_KHR)
          : fallbackRgba8(false);
      case GpuFormat.ASTC4x4Srgb:
        return this.#extAstc
          ? this.#compressedSpec(this.#extAstc.COMPRESSED_SRGB8_ALPHA8_ASTC_4x4_KHR)
          : fallbackRgba8(false);
      case GpuFormat.ASTC5x4Unorm:
        return this.#extAstc
          ? this.#compressedSpec(this.#extAstc.COMPRESSED_RGBA_ASTC_5x4_KHR)
          : fallbackRgba8(false);
      case GpuFormat.ASTC5x4Srgb:
        return this.#extAstc
          ? this.#compressedSpec(this.#extAstc.COMPRESSED_SRGB8_ALPHA8_ASTC_5x4_KHR)
          : fallbackRgba8(false);
      case GpuFormat.ASTC5x5Unorm:
        return this.#extAstc
          ? this.#compressedSpec(this.#extAstc.COMPRESSED_RGBA_ASTC_5x5_KHR)
          : fallbackRgba8(false);
      case GpuFormat.ASTC5x5Srgb:
        return this.#extAstc
          ? this.#compressedSpec(this.#extAstc.COMPRESSED_SRGB8_ALPHA8_ASTC_5x5_KHR)
          : fallbackRgba8(false);
      case GpuFormat.ASTC6x5Unorm:
        return this.#extAstc
          ? this.#compressedSpec(this.#extAstc.COMPRESSED_RGBA_ASTC_6x5_KHR)
          : fallbackRgba8(false);
      case GpuFormat.ASTC6x5Srgb:
        return this.#extAstc
          ? this.#compressedSpec(this.#extAstc.COMPRESSED_SRGB8_ALPHA8_ASTC_6x5_KHR)
          : fallbackRgba8(false);
      case GpuFormat.ASTC6x6Unorm:
        return this.#extAstc
          ? this.#compressedSpec(this.#extAstc.COMPRESSED_RGBA_ASTC_6x6_KHR)
          : fallbackRgba8(false);
      case GpuFormat.ASTC6x6Srgb:
        return this.#extAstc
          ? this.#compressedSpec(this.#extAstc.COMPRESSED_SRGB8_ALPHA8_ASTC_6x6_KHR)
          : fallbackRgba8(false);
      case GpuFormat.ASTC8x5Unorm:
        return this.#extAstc
          ? this.#compressedSpec(this.#extAstc.COMPRESSED_RGBA_ASTC_8x5_KHR)
          : fallbackRgba8(false);
      case GpuFormat.ASTC8x5Srgb:
        return this.#extAstc
          ? this.#compressedSpec(this.#extAstc.COMPRESSED_SRGB8_ALPHA8_ASTC_8x5_KHR)
          : fallbackRgba8(false);
      case GpuFormat.ASTC8x6Unorm:
        return this.#extAstc
          ? this.#compressedSpec(this.#extAstc.COMPRESSED_RGBA_ASTC_8x6_KHR)
          : fallbackRgba8(false);
      case GpuFormat.ASTC8x6Srgb:
        return this.#extAstc
          ? this.#compressedSpec(this.#extAstc.COMPRESSED_SRGB8_ALPHA8_ASTC_8x6_KHR)
          : fallbackRgba8(false);
      case GpuFormat.ASTC8x8Unorm:
        return this.#extAstc
          ? this.#compressedSpec(this.#extAstc.COMPRESSED_RGBA_ASTC_8x8_KHR)
          : fallbackRgba8(false);
      case GpuFormat.ASTC8x8Srgb:
        return this.#extAstc
          ? this.#compressedSpec(this.#extAstc.COMPRESSED_SRGB8_ALPHA8_ASTC_8x8_KHR)
          : fallbackRgba8(false);
      case GpuFormat.ASTC10x5Unorm:
        return this.#extAstc
          ? this.#compressedSpec(this.#extAstc.COMPRESSED_RGBA_ASTC_10x5_KHR)
          : fallbackRgba8(false);
      case GpuFormat.ASTC10x5Srgb:
        return this.#extAstc
          ? this.#compressedSpec(this.#extAstc.COMPRESSED_SRGB8_ALPHA8_ASTC_10x5_KHR)
          : fallbackRgba8(false);
      case GpuFormat.ASTC10x6Unorm:
        return this.#extAstc
          ? this.#compressedSpec(this.#extAstc.COMPRESSED_RGBA_ASTC_10x6_KHR)
          : fallbackRgba8(false);
      case GpuFormat.ASTC10x6Srgb:
        return this.#extAstc
          ? this.#compressedSpec(this.#extAstc.COMPRESSED_SRGB8_ALPHA8_ASTC_10x6_KHR)
          : fallbackRgba8(false);
      case GpuFormat.ASTC10x8Unorm:
        return this.#extAstc
          ? this.#compressedSpec(this.#extAstc.COMPRESSED_RGBA_ASTC_10x8_KHR)
          : fallbackRgba8(false);
      case GpuFormat.ASTC10x8Srgb:
        return this.#extAstc
          ? this.#compressedSpec(this.#extAstc.COMPRESSED_SRGB8_ALPHA8_ASTC_10x8_KHR)
          : fallbackRgba8(false);
      case GpuFormat.ASTC10x10Unorm:
        return this.#extAstc
          ? this.#compressedSpec(this.#extAstc.COMPRESSED_RGBA_ASTC_10x10_KHR)
          : fallbackRgba8(false);
      case GpuFormat.ASTC10x10Srgb:
        return this.#extAstc
          ? this.#compressedSpec(this.#extAstc.COMPRESSED_SRGB8_ALPHA8_ASTC_10x10_KHR)
          : fallbackRgba8(false);
      case GpuFormat.ASTC12x10Unorm:
        return this.#extAstc
          ? this.#compressedSpec(this.#extAstc.COMPRESSED_RGBA_ASTC_12x10_KHR)
          : fallbackRgba8(false);
      case GpuFormat.ASTC12x10Srgb:
        return this.#extAstc
          ? this.#compressedSpec(this.#extAstc.COMPRESSED_SRGB8_ALPHA8_ASTC_12x10_KHR)
          : fallbackRgba8(false);
      case GpuFormat.ASTC12x12Unorm:
        return this.#extAstc
          ? this.#compressedSpec(this.#extAstc.COMPRESSED_RGBA_ASTC_12x12_KHR)
          : fallbackRgba8(false);
      case GpuFormat.ASTC12x12Srgb:
        return this.#extAstc
          ? this.#compressedSpec(this.#extAstc.COMPRESSED_SRGB8_ALPHA8_ASTC_12x12_KHR)
          : fallbackRgba8(false);
      default:
        return fallbackRgba8(false);
    }
  }

  #compressedSpec(internalFormat: number): GlFormatSpec {
    return {
      internalFormat,
      format: internalFormat,
      type: 0,
      isCompressed: true,
      isFallbackCompressed: false,
      isDepth: false,
      isStencil: false,
      isInteger: false,
      isBgraSwizzle: false,
      renderable: false,
    };
  }

  #compileGlShader(
    gl: WebGL2RenderingContext,
    shaderType: number,
    source: string,
    label: string,
  ): WebGLShader | null {
    const shader = gl.createShader(shaderType);
    if (!shader) return null;
    gl.shaderSource(shader, source);
    gl.compileShader(shader);
    if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) {
      const log = gl.getShaderInfoLog(shader) || 'Unknown GLSL compile error';
      this.#reportError(`WebGL2 GLSL compile error (${label}): ${log.trim()}`);
      gl.deleteShader(shader);
      return null;
    }
    return shader;
  }

  #invalidateFramebuffersForTexture(gl: WebGL2RenderingContext, texId: number): void {
    for (const [key, entry] of this.#framebuffers) {
      if (entry.depthTexId === texId || entry.colorTexIds.includes(texId)) {
        gl.deleteFramebuffer(entry.fbo);
        this.#framebuffers.delete(key);
        if (this.#activeFbo === entry) {
          this.#activeFbo = null;
          this.#fboDirty = true;
        }
      }
    }
  }

  #clearProgramsForShader(gl: WebGL2RenderingContext, shaderId: number): void {
    const prefixVs = `v${shaderId}-`;
    const suffixFs = `-f${shaderId}`;
    for (const [key, entry] of this.#programs) {
      if (key.startsWith(prefixVs) || key.endsWith(suffixFs)) {
        if (entry.program) {
          gl.deleteProgram(entry.program);
        }
        this.#programs.delete(key);
      }
    }
  }

  executeStream(
    streamBuffer: ArrayBufferLike,
    guestRam: Uint8Array,
    byteOffset = 0,
    byteLength = streamBuffer.byteLength - byteOffset,
  ): number {
    const gl = this.#gl;
    if (!gl || this.#contextLost) {
      throw new Error('WebGl2Executor is not initialized.');
    }

    this.#ensureActiveSlotRegistered();
    const reader = new GpuCmdStreamReader(streamBuffer, byteOffset, byteLength);
    const view = reader.view;
    const cursor: StreamPacketCursor = { op: GpuCmdOp.Nop, flags: 0, byteSize: 0, offset: 0 };

    this.#uniformStagingCursor = 0;
    this.#currentGuestRam = guestRam;

    try {
      while (reader.next(cursor)) {
        this.#dispatchPacket(gl, view, guestRam, cursor);
      }
    } finally {
      this.#currentGuestRam = null;
    }

    this.#packetsLastStream = reader.packetCount;
    return reader.packetCount;
  }

  #dispatchPacket(
    gl: WebGL2RenderingContext,
    view: DataView,
    guestRam: Uint8Array,
    pkt: StreamPacketCursor,
  ): void {
    const base = pkt.offset;

    switch (pkt.op) {
      case GpuCmdOp.Nop:
        return;

      case GpuCmdOp.CreateBufferPool: {
        const o = GPU_CMD_OFFSETS.CreateBufferPool;
        const poolId = view.getUint32(base + o.poolId, true);
        const flags = view.getUint32(base + o.flags, true);
        const guestRamOffset = toSafeNumber(view.getBigUint64(base + o.guestRamOffset, true));
        const rawSize = toSafeNumber(view.getBigUint64(base + o.size, true));
        const alignedSize = Math.max(256, Math.ceil(Math.max(0, rawSize) / 4) * 4);

        const existing = this.#pools.get(poolId);
        if (existing?.buffer) {
          gl.deleteBuffer(existing.buffer);
        }

        const isVirtualOrPhysical =
          (flags & (NVN_POOL_FLAG_VIRTUAL | NVN_POOL_FLAG_PHYSICAL)) !== 0;

        this.#pools.set(poolId, {
          id: poolId,
          buffer: null,
          cpuShadow: null,
          guestRamOffset,
          rawSize,
          size: alignedSize,
          allocatedSize: 0,
          flags,
          needsInitialUpload: !isVirtualOrPhysical && rawSize > 0,
          mutationGen: 1,
        });
        return;
      }

      case GpuCmdOp.DestroyBufferPool: {
        const poolId = view.getUint32(base + GPU_CMD_OFFSETS.DestroyBufferPool.poolId, true);
        const entry = this.#pools.get(poolId);
        if (entry) {
          if (entry.buffer) {
            gl.deleteBuffer(entry.buffer);
          }
          this.#pools.delete(poolId);
        }
        return;
      }

      case GpuCmdOp.UploadBufferData: {
        const o = GPU_CMD_OFFSETS.UploadBufferData;
        const poolId = view.getUint32(base + o.poolId, true);
        const poolOffset = toSafeNumber(view.getBigUint64(base + o.offset, true));
        const size = toSafeNumber(view.getBigUint64(base + o.size, true));
        const ramOffset = toSafeNumber(view.getBigUint64(base + o.guestRamOffset, true));
        const pool = this.#pools.get(poolId);
        if (!pool || size <= 0 || ramOffset + size > guestRam.byteLength) {
          return;
        }
        const buf = this.#ensurePoolBuffer(gl, pool, guestRam);
        if (!buf || poolOffset >= pool.allocatedSize) {
          return;
        }
        const copyLen = Math.min(size, pool.allocatedSize - poolOffset);
        if (copyLen <= 0) {
          return;
        }
        const slice = this.#toUnsharedView(
          guestRam.subarray(ramOffset, ramOffset + copyLen),
          'buf',
        );
        if (!pool.cpuShadow || pool.cpuShadow.byteLength < pool.allocatedSize) {
          pool.cpuShadow = new Uint8Array(pool.allocatedSize);
        }
        pool.cpuShadow.set(slice, poolOffset);
        gl.bindBuffer(gl.COPY_WRITE_BUFFER, buf);
        gl.bufferSubData(gl.COPY_WRITE_BUFFER, poolOffset, slice);
        gl.bindBuffer(gl.COPY_WRITE_BUFFER, null);
        pool.mutationGen += 1;
        return;
      }

      case GpuCmdOp.CreateTexture: {
        const o = GPU_CMD_OFFSETS.CreateTexture;
        const texId = view.getUint32(base + o.texId, true);
        const width = Math.max(1, view.getUint32(base + o.width, true));
        const height = Math.max(1, view.getUint32(base + o.height, true));
        const depth = Math.max(1, view.getUint32(base + o.depth, true));
        const levels = Math.max(1, view.getUint32(base + o.levels, true));
        const layers = Math.max(1, view.getUint32(base + o.layers, true));
        const guestFormat = view.getUint32(base + o.format, true) as GpuFormat;
        const target = view.getUint32(base + o.target, true) as GpuTextureTarget;
        const texFlags = view.getUint32(base + o.flags, true);
        const swizzle = unpackNvnSwizzle(texFlags);

        const existing = this.#textures.get(texId);
        if (existing) {
          this.#invalidateFramebuffersForTexture(gl, texId);
          gl.deleteTexture(existing.texture);
          if (existing.feedbackCopy) {
            gl.deleteTexture(existing.feedbackCopy);
          }
          if (existing.array2dProxy) {
            gl.deleteTexture(existing.array2dProxy);
          }
          if (existing.depthProxies) {
            for (const proxy of existing.depthProxies.values()) {
              gl.deleteTexture(proxy.texture);
            }
            existing.depthProxies.clear();
          }
          this.#textures.delete(texId);
        }

        const fmtInfo = getGpuFormatInfo(guestFormat);
        const swizzleToRgba8 =
          (swizzle !== null &&
            (guestFormat === GpuFormat.BC4RUnorm ||
              guestFormat === GpuFormat.BC5RGUnorm ||
              guestFormat === GpuFormat.R8Unorm ||
              guestFormat === GpuFormat.RG8Unorm ||
              guestFormat === GpuFormat.RGBA8Unorm ||
              guestFormat === GpuFormat.RGBA8UnormSrgb ||
              guestFormat === GpuFormat.BGRA8Unorm ||
              guestFormat === GpuFormat.BGRA8UnormSrgb)) ||
          (!this.#extRgtc &&
            (guestFormat === GpuFormat.BC4RUnorm || guestFormat === GpuFormat.BC5RGUnorm));
        const decodeAstc = fmtInfo.astc !== undefined && (!this.#extAstc || swizzle !== null);
        const canRecompressDims =
          target !== GpuTextureTarget.Tex1D &&
          target !== GpuTextureTarget.Tex3D &&
          width >= 4 &&
          height >= 4 &&
          (width & 3) === 0 &&
          (height & 3) === 0;
        let recompressAstcToBcn: 'bc3' | 'bc7' | null = null;
        let recompressGlInternalFormat = 0;
        if (
          decodeAstc &&
          fmtInfo.astc &&
          canRecompressDims &&
          this.#astcRecompressMode !== 'off' &&
          this.#bcnEncoder !== null
        ) {
          const isSrgbAstc = fmtInfo.astc.srgb;
          if (this.#astcRecompressMode === 'bc7' && this.#extBptc) {
            recompressAstcToBcn = 'bc7';
            recompressGlInternalFormat = isSrgbAstc
              ? this.#extBptc.COMPRESSED_SRGB_ALPHA_BPTC_UNORM_EXT
              : this.#extBptc.COMPRESSED_RGBA_BPTC_UNORM_EXT;
          } else if (
            this.#extS3tc &&
            (!isSrgbAstc || this.#extS3tcSrgb !== null)
          ) {
            recompressAstcToBcn = 'bc3';
            recompressGlInternalFormat = isSrgbAstc
              ? this.#extS3tcSrgb!.COMPRESSED_SRGB_ALPHA_S3TC_DXT5_EXT
              : this.#extS3tc.COMPRESSED_RGBA_S3TC_DXT5_EXT;
          }
        }
        const isSwizzledSrgb =
          guestFormat === GpuFormat.RGBA8UnormSrgb || guestFormat === GpuFormat.BGRA8UnormSrgb;
        const spec = swizzleToRgba8
          ? {
              internalFormat: isSwizzledSrgb ? gl.SRGB8_ALPHA8 : gl.RGBA8,
              format: gl.RGBA,
              type: gl.UNSIGNED_BYTE,
              isCompressed: false,
              isFallbackCompressed: false,
              isDepth: false,
              isStencil: false,
              isInteger: false,
              isBgraSwizzle: false,
              isSrgb: isSwizzledSrgb,
              renderable: true,
            }
          : recompressAstcToBcn && fmtInfo.astc
            ? {
                internalFormat: recompressGlInternalFormat,
                format: gl.RGBA,
                type: gl.UNSIGNED_BYTE,
                isCompressed: true,
                isFallbackCompressed: false,
                isDepth: false,
                isStencil: false,
                isInteger: false,
                isBgraSwizzle: false,
                isSrgb: fmtInfo.astc.srgb,
                renderable: false,
              }
            : decodeAstc && fmtInfo.astc
              ? {
                  internalFormat: fmtInfo.astc.srgb ? gl.SRGB8_ALPHA8 : gl.RGBA8,
                  format: gl.RGBA,
                  type: gl.UNSIGNED_BYTE,
                  isCompressed: false,
                  isFallbackCompressed: false,
                  isDepth: false,
                  isStencil: false,
                  isInteger: false,
                  isBgraSwizzle: false,
                  isSrgb: fmtInfo.astc.srgb,
                  renderable: true,
                }
              : this.#resolveGlFormat(gl, guestFormat);
        const glTarget =
          target === GpuTextureTarget.TexCube || target === GpuTextureTarget.TexCubeArray
            ? gl.TEXTURE_CUBE_MAP
            : target === GpuTextureTarget.Tex2DArray
              ? gl.TEXTURE_2D_ARRAY
              : target === GpuTextureTarget.Tex3D
                ? gl.TEXTURE_3D
                : gl.TEXTURE_2D;

        let texWidth = Math.min(
          this.#maxTextureSize,
          spec.isCompressed
            ? Math.ceil(width / fmtInfo.blockWidth) * fmtInfo.blockWidth
            : width,
        );
        let texHeight =
          target === GpuTextureTarget.Tex1D
            ? 1
            : Math.min(
                this.#maxTextureSize,
                spec.isCompressed
                  ? Math.ceil(height / fmtInfo.blockHeight) * fmtInfo.blockHeight
                  : height,
              );
        let depthOrLayers =
          target === GpuTextureTarget.Tex3D
            ? Math.min(depth, 256)
            : target === GpuTextureTarget.TexCube || target === GpuTextureTarget.TexCubeArray
              ? 6
              : target === GpuTextureTarget.Tex2DArray
                ? Math.min(layers, 256)
                : 1;

        const estBpp = spec.isCompressed
          ? fmtInfo.bytesPerBlock / (fmtInfo.blockWidth * fmtInfo.blockHeight)
          : Math.max(4, fmtInfo.bytesPerBlock);
        while (
          texWidth * texHeight * depthOrLayers * estBpp > MAX_SINGLE_TEXTURE_BYTES &&
          (texWidth > 64 || texHeight > 64)
        ) {
          texWidth = Math.max(
            fmtInfo.blockWidth,
            Math.floor((texWidth >> 1) / fmtInfo.blockWidth) * fmtInfo.blockWidth,
          );
          if (target !== GpuTextureTarget.Tex1D) {
            texHeight = Math.max(
              fmtInfo.blockHeight,
              Math.floor((texHeight >> 1) / fmtInfo.blockHeight) * fmtInfo.blockHeight,
            );
          }
        }

        const maxMipLevels =
          target === GpuTextureTarget.Tex1D
            ? 1
            : Math.floor(Math.log2(Math.max(texWidth, texHeight))) + 1;
        const clampedLevels = Math.max(1, Math.min(levels, maxMipLevels));

        const texture = gl.createTexture();
        if (!texture) {
          return;
        }
        gl.bindTexture(glTarget, texture);
        if (glTarget === gl.TEXTURE_2D_ARRAY || glTarget === gl.TEXTURE_3D) {
          gl.texStorage3D(
            glTarget,
            clampedLevels,
            spec.internalFormat,
            texWidth,
            texHeight,
            depthOrLayers,
          );
        } else {
          gl.texStorage2D(glTarget, clampedLevels, spec.internalFormat, texWidth, texHeight);
        }
        const defaultFilter = spec.isInteger || spec.isDepth ? gl.NEAREST : gl.LINEAR;
        gl.texParameteri(glTarget, gl.TEXTURE_MIN_FILTER, defaultFilter);
        gl.texParameteri(glTarget, gl.TEXTURE_MAG_FILTER, defaultFilter);
        gl.texParameteri(glTarget, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
        gl.texParameteri(glTarget, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
        gl.texParameteri(glTarget, gl.TEXTURE_MAX_LEVEL, 0);
        gl.bindTexture(glTarget, null);

        this.#textures.set(texId, {
          id: texId,
          texture,
          feedbackCopy: null,
          array2dProxy: null,
          array2dProxySyncedGen: 0,
          contentGen: 1,
          glTarget,
          width: texWidth,
          height: texHeight,
          depth,
          levels: clampedLevels,
          highestUploadedMip: 0,
          layers: depthOrLayers,
          guestFormat,
          target,
          spec,
          swizzle,
          swizzleToRgba8,
          decodeAstcToRgba8: decodeAstc,
          recompressAstcToBcn,
          depthClearGen: 0,
          stencilClearGen: 0,
          syncedDepthClearGen: 0,
          syncedStencilClearGen: 0,
          lastDepthClearValue: 1.0,
          lastStencilClearValue: 0,
          depthProxies: null,
        });
        return;
      }

      case GpuCmdOp.DestroyTexture: {
        const texId = view.getUint32(base + GPU_CMD_OFFSETS.DestroyTexture.texId, true);
        const entry = this.#textures.get(texId);
        if (entry) {
          this.#invalidateFramebuffersForTexture(gl, texId);
          gl.deleteTexture(entry.texture);
          if (entry.feedbackCopy) {
            gl.deleteTexture(entry.feedbackCopy);
          }
          if (entry.array2dProxy) {
            gl.deleteTexture(entry.array2dProxy);
          }
          if (entry.depthProxies) {
            for (const proxy of entry.depthProxies.values()) {
              gl.deleteTexture(proxy.texture);
            }
            entry.depthProxies.clear();
          }
          this.#textures.delete(texId);
          const activeSlot = this.#slots.get(this.#activeSlotId);
          if (activeSlot && activeSlot.lastPresentedTexId === texId) {
            activeSlot.lastPresentedTexId = 0;
          }
        }
        return;
      }

      case GpuCmdOp.UploadTexture: {
        const o = GPU_CMD_OFFSETS.UploadTexture;
        const texId = view.getUint32(base + o.texId, true);
        const mipLevel = view.getUint32(base + o.mipLevel, true);
        const arrayLayer = view.getUint32(base + o.arrayLayer, true);
        const isBlockLinear = view.getUint32(base + o.isBlockLinear, true) !== 0;
        const gobHeightLog2 = view.getUint32(base + o.gobHeightLog2, true);
        const rowStride = view.getUint32(base + o.rowStride, true);
        const ramOffset = toSafeNumber(view.getBigUint64(base + o.guestRamOffset, true));
        const byteSize = toSafeNumber(view.getBigUint64(base + o.byteSize, true));

        const tex = this.#textures.get(texId);
        if (
          !tex ||
          tex.spec.isDepth ||
          tex.spec.isStencil ||
          tex.spec.isFallbackCompressed ||
          mipLevel >= tex.levels ||
          arrayLayer >= tex.layers ||
          byteSize <= 0 ||
          ramOffset + byteSize > guestRam.byteLength
        ) {
          return;
        }

        const mipW = Math.max(1, tex.width >> mipLevel);
        const mipH =
          tex.target === GpuTextureTarget.Tex1D ? 1 : Math.max(1, tex.height >> mipLevel);
        const fmtInfo = getGpuFormatInfo(tex.guestFormat);
        const blocksX = Math.ceil(mipW / fmtInfo.blockWidth);
        const blocksY = Math.ceil(mipH / fmtInfo.blockHeight);

        let data: Uint8Array = guestRam.subarray(ramOffset, ramOffset + byteSize);
        let bytesPerRow = rowStride > 0 ? rowStride : blocksX * fmtInfo.bytesPerBlock;

        if (isBlockLinear) {
          data = deswizzleTegraBlockLinear(
            data,
            blocksX,
            blocksY,
            fmtInfo.bytesPerBlock,
            gobHeightLog2,
          );
          bytesPerRow = blocksX * fmtInfo.bytesPerBlock;
        }

        let outBpb = fmtInfo.bytesPerBlock;
        let outBlocksX = blocksX;
        let outBlocksY = blocksY;
        if (tex.swizzleToRgba8) {
          if (tex.guestFormat === GpuFormat.BC4RUnorm) {
            data = decodeBc4ToRgba8(data, mipW, mipH, tex.swizzle);
          } else if (tex.guestFormat === GpuFormat.BC5RGUnorm) {
            data = decodeBc5ToRgba8(data, mipW, mipH, tex.swizzle);
          } else if (tex.swizzle) {
            const ch: 1 | 2 | 4 =
              tex.guestFormat === GpuFormat.R8Unorm
                ? 1
                : tex.guestFormat === GpuFormat.RG8Unorm
                  ? 2
                  : 4;
            const isBgra =
              tex.guestFormat === GpuFormat.BGRA8Unorm ||
              tex.guestFormat === GpuFormat.BGRA8UnormSrgb;
            data = expandUnormToSwizzledRgba8(data, mipW, mipH, bytesPerRow, ch, isBgra, tex.swizzle);
          }
          bytesPerRow = mipW * 4;
          outBpb = 4;
          outBlocksX = mipW;
          outBlocksY = mipH;
        } else if (tex.decodeAstcToRgba8 && fmtInfo.astc) {
          data = decodeAstcToRgba8(
            data,
            mipW,
            mipH,
            fmtInfo.astc.blockWidth,
            fmtInfo.astc.blockHeight,
            fmtInfo.astc.srgb,
            tex.swizzle,
            bytesPerRow,
          );
          if (tex.recompressAstcToBcn && this.#bcnEncoder) {
            const encoded = this.#bcnEncoder(tex.recompressAstcToBcn, data, mipW, mipH);
            if (!encoded) {
              return;
            }
            data = encoded;
            outBlocksX = Math.ceil(mipW / 4);
            outBlocksY = Math.ceil(mipH / 4);
            outBpb = 16;
            bytesPerRow = outBlocksX * 16;
          } else {
            bytesPerRow = mipW * 4;
            outBpb = 4;
            outBlocksX = mipW;
            outBlocksY = mipH;
          }
        } else if (fmtInfo.softwareConvert) {
          const tightRow = mipW * fmtInfo.bytesPerBlock;
          if (!isBlockLinear && bytesPerRow > tightRow) {
            const repacked = new Uint8Array(tightRow * mipH);
            for (let row = 0; row < mipH; row += 1) {
              const srcOff = row * bytesPerRow;
              if (srcOff + tightRow <= data.byteLength) {
                repacked.set(data.subarray(srcOff, srcOff + tightRow), row * tightRow);
              }
            }
            data = repacked;
          }
          data = convert16BitToRgba8(data, mipW * mipH, fmtInfo.softwareConvert);
          if (tex.swizzle) {
            data = expandUnormToSwizzledRgba8(data, mipW, mipH, mipW * 4, 4, false, tex.swizzle);
          }
          bytesPerRow = mipW * 4;
          outBpb = 4;
          outBlocksX = mipW;
          outBlocksY = mipH;
        }

        const tightRowBytes = outBlocksX * outBpb;
        const tightTotalBytes = tightRowBytes * outBlocksY;

        if (this.#texUploadScratch.byteLength < tightTotalBytes) {
          this.#texUploadScratch = new Uint8Array(Math.max(tightTotalBytes, 65536));
        }
        const packed = this.#texUploadScratch.subarray(0, tightTotalBytes);
        if (bytesPerRow === tightRowBytes) {
          const copyBytes = Math.min(data.byteLength, tightTotalBytes);
          packed.set(data.subarray(0, copyBytes), 0);
          if (copyBytes < tightTotalBytes) {
            packed.fill(0, copyBytes, tightTotalBytes);
          }
        } else {
          packed.fill(0);
          for (let row = 0; row < outBlocksY; row += 1) {
            const srcOff = row * bytesPerRow;
            if (srcOff >= data.byteLength) break;
            const copyLen = Math.min(tightRowBytes, data.byteLength - srcOff);
            packed.set(data.subarray(srcOff, srcOff + copyLen), row * tightRowBytes);
          }
        }

        if (tex.spec.isBgraSwizzle) {
          for (let i = 0; i + 3 < tightTotalBytes; i += 4) {
            const b = packed[i]!;
            packed[i] = packed[i + 2]!;
            packed[i + 2] = b;
          }
        }

        gl.bindTexture(tex.glTarget, tex.texture);
        gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
        gl.pixelStorei(gl.UNPACK_ROW_LENGTH, 0);

        if (tex.spec.isCompressed) {
          const compW = tex.recompressAstcToBcn !== null ? mipW : blocksX * fmtInfo.blockWidth;
          const compH = tex.recompressAstcToBcn !== null ? mipH : blocksY * fmtInfo.blockHeight;
          if (tex.glTarget === gl.TEXTURE_CUBE_MAP) {
            if (arrayLayer < 6) {
              const face = gl.TEXTURE_CUBE_MAP_POSITIVE_X + arrayLayer;
              gl.compressedTexSubImage2D(
                face,
                mipLevel,
                0,
                0,
                compW,
                compH,
                tex.spec.internalFormat,
                packed,
              );
            }
          } else if (tex.glTarget === gl.TEXTURE_2D_ARRAY || tex.glTarget === gl.TEXTURE_3D) {
            gl.compressedTexSubImage3D(
              tex.glTarget,
              mipLevel,
              0,
              0,
              arrayLayer,
              compW,
              compH,
              1,
              tex.spec.internalFormat,
              packed,
            );
          } else {
            gl.compressedTexSubImage2D(
              gl.TEXTURE_2D,
              mipLevel,
              0,
              0,
              compW,
              compH,
              tex.spec.internalFormat,
              packed,
            );
          }
        } else {
          const uploadView = this.#typedTexUploadView(tex.spec.type, packed);
          if (tex.glTarget === gl.TEXTURE_CUBE_MAP) {
            if (arrayLayer < 6) {
              const face = gl.TEXTURE_CUBE_MAP_POSITIVE_X + arrayLayer;
              gl.texSubImage2D(
                face,
                mipLevel,
                0,
                0,
                mipW,
                mipH,
                tex.spec.format,
                tex.spec.type,
                uploadView,
              );
            }
          } else if (tex.glTarget === gl.TEXTURE_2D_ARRAY || tex.glTarget === gl.TEXTURE_3D) {
            gl.texSubImage3D(
              tex.glTarget,
              mipLevel,
              0,
              0,
              arrayLayer,
              mipW,
              mipH,
              1,
              tex.spec.format,
              tex.spec.type,
              uploadView,
            );
          } else {
            gl.texSubImage2D(
              gl.TEXTURE_2D,
              mipLevel,
              0,
              0,
              mipW,
              mipH,
              tex.spec.format,
              tex.spec.type,
              uploadView,
            );
          }
        }
        if (mipLevel > tex.highestUploadedMip && mipLevel < tex.levels) {
          tex.highestUploadedMip = mipLevel;
          gl.texParameteri(tex.glTarget, gl.TEXTURE_MAX_LEVEL, mipLevel);
        }
        tex.contentGen += 1;
        gl.bindTexture(tex.glTarget, null);
        return;
      }

      case GpuCmdOp.CreateSampler: {
        const o = GPU_CMD_OFFSETS.CreateSampler;
        const samplerId = view.getUint32(base + o.samplerId, true);
        const minIsNearest = view.getUint32(base + o.minFilter, true) === 0;
        const magIsNearest = view.getUint32(base + o.magFilter, true) === 0;
        const wrapS = mapAddressMode(gl, view.getUint32(base + o.wrapS, true));
        const wrapT = mapAddressMode(gl, view.getUint32(base + o.wrapT, true));
        const wrapR = mapAddressMode(gl, view.getUint32(base + o.wrapR, true));
        const rawLodMin = view.getFloat32(base + o.lodMin, true);
        const lodMin = Number.isFinite(rawLodMin) ? Math.max(0, rawLodMin) : 0;
        const rawLodMax = view.getFloat32(base + o.lodMax, true);
        const lodMax = Number.isFinite(rawLodMax) ? Math.max(lodMin, rawLodMax) : Math.max(lodMin, 32);
        const rawAniso = view.getFloat32(base + o.maxAniso, true);
        const maxAniso = Number.isFinite(rawAniso)
          ? Math.min(this.#maxAniso, Math.max(1, Math.round(rawAniso)))
          : 1;
        const compareMode = view.getUint32(base + o.compareMode, true);
        const compareFunc = view.getUint32(base + o.compareFunc, true);
        const mipIsNearest =
          pkt.byteSize >= GPU_CMD_SIZES.CreateSampler &&
          view.getUint32(base + o.mipFilter, true) === 0;

        const existing = this.#samplers.get(samplerId);
        if (existing) {
          gl.deleteSampler(existing.sampler);
        }

        const sampler = gl.createSampler();
        if (!sampler) return;

        const glMinFilter = minIsNearest
          ? mipIsNearest
            ? gl.NEAREST_MIPMAP_NEAREST
            : gl.NEAREST_MIPMAP_LINEAR
          : mipIsNearest
            ? gl.LINEAR_MIPMAP_NEAREST
            : gl.LINEAR_MIPMAP_LINEAR;
        gl.samplerParameteri(sampler, gl.TEXTURE_MIN_FILTER, glMinFilter);
        gl.samplerParameteri(
          sampler,
          gl.TEXTURE_MAG_FILTER,
          magIsNearest ? gl.NEAREST : gl.LINEAR,
        );
        gl.samplerParameteri(sampler, gl.TEXTURE_WRAP_S, wrapS);
        gl.samplerParameteri(sampler, gl.TEXTURE_WRAP_T, wrapT);
        gl.samplerParameteri(sampler, gl.TEXTURE_WRAP_R, wrapR);
        gl.samplerParameterf(sampler, gl.TEXTURE_MIN_LOD, lodMin);
        gl.samplerParameterf(sampler, gl.TEXTURE_MAX_LOD, lodMax);
        if (this.#extAniso && maxAniso > 1) {
          gl.samplerParameterf(sampler, this.#extAniso.TEXTURE_MAX_ANISOTROPY_EXT, maxAniso);
        }
        if (compareMode !== 0) {
          gl.samplerParameteri(sampler, gl.TEXTURE_COMPARE_MODE, gl.COMPARE_REF_TO_TEXTURE);
          gl.samplerParameteri(sampler, gl.TEXTURE_COMPARE_FUNC, mapCompareFunc(gl, compareFunc));
        }

        this.#samplers.set(samplerId, { sampler, isComparison: compareMode !== 0 });
        return;
      }

      case GpuCmdOp.DestroySampler: {
        const samplerId = view.getUint32(base + GPU_CMD_OFFSETS.DestroySampler.samplerId, true);
        const entry = this.#samplers.get(samplerId);
        if (entry) {
          gl.deleteSampler(entry.sampler);
          this.#samplers.delete(samplerId);
        }
        return;
      }

      case GpuCmdOp.CreateShaderModule: {
        const o = GPU_CMD_OFFSETS.CreateShaderModule;
        const shaderId = view.getUint32(base + o.shaderId, true);
        const stage = view.getUint32(base + o.stage, true) as GpuShaderStage;
        const wgslByteLen = view.getUint32(base + o.wgslByteLen, true);
        const maybeReserved = view.getUint32(base + o.reserved, true);
        const wgslStart =
          base +
          (o.wgslData + wgslByteLen <= pkt.byteSize && maybeReserved === 0
            ? o.wgslData
            : o.reserved);

        const rawSlice = new Uint8Array(view.buffer, wgslStart, wgslByteLen);
        const wgslCopy = new Uint8Array(wgslByteLen);
        wgslCopy.set(rawSlice);
        const rawWgsl = this.#textDecoder.decode(wgslCopy);

        const prev = this.#shaders.get(shaderId);
        if (prev) {
          if (prev.shader) gl.deleteShader(prev.shader);
          for (const ps of prev.patchedShaders.values()) {
            gl.deleteShader(ps);
          }
          this.#clearProgramsForShader(gl, shaderId);
        }

        const tr = translateWgslToGlsl300(rawWgsl, stage, {
          flipY: stage === GpuShaderStage.Vertex,
        });

        if (!tr.ok) {
          const reason =
            tr.error ?? tr.warnings[0] ?? 'Unsupported WGSL shader for WebGL2 backend';
          this.#reportError(`WebGL2 shader #${shaderId} skipped: ${reason}`);
          this.#shaders.set(shaderId, {
            id: shaderId,
            stage,
            shader: null,
            glsl: '',
            uniformBindings: tr.uniformBindings,
            textureBindings: tr.textureBindings,
            readStorageBindings: tr.readStorageBindings,
            vertexInputs: tr.vertexInputs,
            stageOutputs: tr.stageOutputs,
            stageInputs: tr.stageInputs,
            failed: true,
            patchedShaders: new Map(),
          });
          return;
        }

        const glStage =
          stage === GpuShaderStage.Vertex ? gl.VERTEX_SHADER : gl.FRAGMENT_SHADER;
        const compiled = this.#compileGlShader(gl, glStage, tr.glsl, `shader-${shaderId}-s${stage}`);

        this.#shaders.set(shaderId, {
          id: shaderId,
          stage,
          shader: compiled,
          glsl: tr.glsl,
          uniformBindings: tr.uniformBindings,
          textureBindings: tr.textureBindings,
          readStorageBindings: tr.readStorageBindings,
          vertexInputs: tr.vertexInputs,
          stageOutputs: tr.stageOutputs,
          stageInputs: tr.stageInputs,
          failed: compiled === null,
          patchedShaders: new Map(),
        });
        return;
      }

      case GpuCmdOp.SetRenderTargets: {
        const o = GPU_CMD_OFFSETS.SetRenderTargets;
        const colorCount = Math.min(this.#maxColorAttachments, view.getUint32(base + o.colorCount, true));
        const depthTexId = view.getUint32(base + o.depthTexId, true);
        let width = view.getUint32(base + o.width, true);
        let height = view.getUint32(base + o.height, true);
        const colorTexIds = [0, 0, 0, 0, 0, 0, 0, 0];
        const colorViewFormats = [0, 0, 0, 0, 0, 0, 0, 0];
        const colorViewMips = [0, 0, 0, 0, 0, 0, 0, 0];
        const colorViewLayers = [0, 0, 0, 0, 0, 0, 0, 0];
        const hasViewFormats = pkt.byteSize >= o.colorViewFormats + 8;
        const hasViewSlices = pkt.byteSize >= o.depthViewLayer + 2;
        const depthViewMip = hasViewSlices ? view.getUint16(base + o.depthViewMip, true) : 0;
        const depthViewLayer = hasViewSlices ? view.getUint16(base + o.depthViewLayer, true) : 0;
        for (let i = 0; i < colorCount; i += 1) {
          colorTexIds[i] = view.getUint32(base + o.colorTexIds + i * 4, true);
          if (hasViewFormats) {
            colorViewFormats[i] = view.getUint8(base + o.colorViewFormats + i);
          }
          if (hasViewSlices) {
            colorViewMips[i] = view.getUint8(base + o.colorViewMips + i);
            colorViewLayers[i] = view.getUint16(base + o.colorViewLayers + i * 2, true);
          }
          if ((width === 0 || height === 0) && colorTexIds[i] !== 0) {
            const t = this.#textures.get(colorTexIds[i]!);
            if (t) {
              const mip = Math.min(colorViewMips[i]!, Math.max(0, t.levels - 1));
              width = Math.max(1, t.width >> mip);
              height = Math.max(1, t.height >> mip);
            }
          }
        }
        if ((width === 0 || height === 0) && depthTexId !== 0) {
          const dt = this.#textures.get(depthTexId);
          if (dt) {
            const mip = Math.min(depthViewMip, Math.max(0, dt.levels - 1));
            width = Math.max(1, dt.width >> mip);
            height = Math.max(1, dt.height >> mip);
          }
        }

        this.#rtState = {
          colorCount,
          colorTexIds,
          colorViewFormats,
          colorViewMips,
          colorViewLayers,
          depthTexId,
          depthViewMip,
          depthViewLayer,
          width,
          height,
        };
        this.#fboDirty = true;
        return;
      }

      case GpuCmdOp.SetViewport: {
        const o = GPU_CMD_OFFSETS.SetViewport;
        this.#viewport = {
          x: view.getFloat32(base + o.x, true),
          y: view.getFloat32(base + o.y, true),
          w: view.getFloat32(base + o.w, true),
          h: view.getFloat32(base + o.h, true),
          zNear: view.getFloat32(base + o.zNear, true),
          zFar: view.getFloat32(base + o.zFar, true),
        };
        return;
      }

      case GpuCmdOp.SetScissor: {
        const o = GPU_CMD_OFFSETS.SetScissor;
        this.#scissor = {
          x: view.getInt32(base + o.x, true),
          y: view.getInt32(base + o.y, true),
          w: view.getInt32(base + o.w, true),
          h: view.getInt32(base + o.h, true),
          active: true,
        };
        return;
      }

      case GpuCmdOp.SetPipelineState: {
        const o = GPU_CMD_OFFSETS.SetPipelineState;
        this.#pipelineState = {
          vsId: view.getUint32(base + o.vsId, true),
          fsId: view.getUint32(base + o.fsId, true),
          topology: view.getUint32(base + o.topology, true) as GpuTopology,
          cullMode: view.getUint32(base + o.cullMode, true),
          frontFace: view.getUint32(base + o.frontFace, true),
          depthTest: view.getUint32(base + o.depthTest, true),
          depthWrite: view.getUint32(base + o.depthWrite, true),
          depthFunc: view.getUint32(base + o.depthFunc, true),
          blendEnable: view.getUint32(base + o.blendEnable, true),
          blendSrcRgb: view.getUint32(base + o.blendSrcRgb, true),
          blendDstRgb: view.getUint32(base + o.blendDstRgb, true),
          blendOpRgb: view.getUint32(base + o.blendOpRgb, true),
          blendSrcA: view.getUint32(base + o.blendSrcA, true),
          blendDstA: view.getUint32(base + o.blendDstA, true),
          blendOpA: view.getUint32(base + o.blendOpA, true),
          colorWriteMask: view.getUint32(base + o.colorWriteMask, true),
          perRtWriteMask: (pkt.flags & GPU_PIPELINE_FLAG_PER_RT_WRITE_MASK) !== 0,
          depthBias: view.getFloat32(base + o.depthBias, true),
          depthBiasSlope: view.getFloat32(base + o.depthBiasSlope, true),
          depthBiasClamp: view.getFloat32(base + o.depthBiasClamp, true),
          stencil: view.getUint32(base + o.stencil, true),
          stencilMasks: view.getUint32(base + o.stencilMasks, true),
          stencilRef: view.getUint32(base + o.stencilRef, true),
        };
        return;
      }

      case GpuCmdOp.SetVertexFormat: {
        const o = GPU_CMD_OFFSETS.SetVertexFormat;
        const attribCount = view.getUint32(base + o.attribCount, true);
        const streamCount = view.getUint32(base + o.streamCount, true);
        const attribs: VertexAttribDesc[] = [];
        const streams: VertexStreamDesc[] = [];

        let off = base + o.data;
        for (let i = 0; i < attribCount; i += 1) {
          attribs.push({
            location: view.getUint32(off, true),
            stream: view.getUint32(off + 4, true),
            offset: view.getUint32(off + 8, true),
            format: view.getUint32(off + 12, true) as GpuFormat,
          });
          off += GPU_CMD_SIZES.VertexAttrib;
        }
        for (let i = 0; i < streamCount; i += 1) {
          streams.push({
            stride: view.getUint32(off, true),
            divisor: view.getUint32(off + 4, true),
          });
          off += GPU_CMD_SIZES.VertexStream;
        }
        this.#vertexAttribs = attribs;
        this.#vertexStreams = streams;
        return;
      }

      case GpuCmdOp.BindVertexBuffer: {
        const o = GPU_CMD_OFFSETS.BindBuffer;
        const slot = view.getUint32(base + o.slot, true);
        this.#vertexBuffers.set(slot, {
          poolId: view.getUint32(base + o.poolId, true),
          offset: toSafeNumber(view.getBigUint64(base + o.offset, true)),
          size: toSafeNumber(view.getBigUint64(base + o.size, true)),
        });
        return;
      }

      case GpuCmdOp.BindIndexBuffer: {
        const o = GPU_CMD_OFFSETS.BindBuffer;
        this.#indexBuffer = {
          poolId: view.getUint32(base + o.poolId, true),
          indexType: view.getUint32(base + o.extra, true) as GpuIndexType,
          offset: toSafeNumber(view.getBigUint64(base + o.offset, true)),
          size: toSafeNumber(view.getBigUint64(base + o.size, true)),
        };
        return;
      }

      case GpuCmdOp.BindUniformBuffer: {
        const o = GPU_CMD_OFFSETS.BindBuffer;
        const stage = view.getUint32(base + o.stage, true);
        const slot = view.getUint32(base + o.slot, true);
        this.#uniformBuffers.set((stage << 8) | slot, {
          poolId: view.getUint32(base + o.poolId, true),
          offset: toSafeNumber(view.getBigUint64(base + o.offset, true)),
          size: toSafeNumber(view.getBigUint64(base + o.size, true)),
        });
        return;
      }

      case GpuCmdOp.BindStorageBuffer: {
        const o = GPU_CMD_OFFSETS.BindBuffer;
        const stage = view.getUint32(base + o.stage, true);
        const slot = view.getUint32(base + o.slot, true);
        this.#storageBuffers.set((stage << 8) | slot, {
          poolId: view.getUint32(base + o.poolId, true),
          offset: toSafeNumber(view.getBigUint64(base + o.offset, true)),
          size: toSafeNumber(view.getBigUint64(base + o.size, true)),
        });
        return;
      }

      case GpuCmdOp.BindTextureSampler: {
        const o = GPU_CMD_OFFSETS.BindTextureSampler;
        const stage = view.getUint32(base + o.stage, true);
        const slot = view.getUint32(base + o.slot, true);
        this.#textureSamplers.set((stage << 8) | slot, {
          texId: view.getUint32(base + o.texId, true),
          samplerId: view.getUint32(base + o.samplerId, true),
        });
        return;
      }

      case GpuCmdOp.SetBlendConstant: {
        const o = GPU_CMD_OFFSETS.SetBlendConstant;
        gl.blendColor(
          view.getFloat32(base + o.r, true),
          view.getFloat32(base + o.g, true),
          view.getFloat32(base + o.b, true),
          view.getFloat32(base + o.a, true),
        );
        return;
      }

      case GpuCmdOp.ReportSamples: {
        const o = GPU_CMD_OFFSETS.ReportSamples;
        // WebGL can't count samples
        this.#sampleReportCallback?.(this.#activeSlotId, [
          {
            address: view.getBigUint64(base + o.address, true),
            samples: view.getBigUint64(base + o.estimate, true),
            seq: view.getUint32(base + o.seq, true),
          },
        ]);
        return;
      }

      case GpuCmdOp.ReadTexture:
        // Reading pixels here would stall every frame
        this.#targetPixelsCallback?.(this.#activeSlotId, {
          seq: view.getUint32(base + GPU_CMD_OFFSETS.ReadTexture.seq, true),
          pixels: null,
        });
        return;

      case GpuCmdOp.ClearColor: {
        const o = GPU_CMD_OFFSETS.ClearColor;
        const rtIndex = view.getUint32(base + o.rtIndex, true);
        const rawMask = view.getUint32(base + o.mask, true);
        const mask = rawMask === 0 ? 0xf : rawMask & 0xf;
        const fbo = this.#ensureFramebuffer(gl);
        if (!fbo || rtIndex >= fbo.colorCount) return;
        this.#syncFboDrawBuffers(gl, fbo, fbo.attachedColorMask);
        this.#clearColorScratch[0] = view.getFloat32(base + o.r, true);
        this.#clearColorScratch[1] = view.getFloat32(base + o.g, true);
        this.#clearColorScratch[2] = view.getFloat32(base + o.b, true);
        this.#clearColorScratch[3] = view.getFloat32(base + o.a, true);
        gl.colorMask((mask & 1) !== 0, (mask & 2) !== 0, (mask & 4) !== 0, (mask & 8) !== 0);
        if (this.#scissor.active) {
          gl.enable(gl.SCISSOR_TEST);
          gl.scissor(
            Math.max(0, this.#scissor.x),
            Math.max(0, this.#scissor.y),
            Math.max(0, this.#scissor.w),
            Math.max(0, this.#scissor.h),
          );
        } else {
          gl.disable(gl.SCISSOR_TEST);
        }
        gl.clearBufferfv(gl.COLOR, rtIndex, this.#clearColorScratch);
        gl.colorMask(true, true, true, true);
        gl.disable(gl.SCISSOR_TEST);
        return;
      }

      case GpuCmdOp.ClearDepthStencil: {
        const o = GPU_CMD_OFFSETS.ClearDepthStencil;
        const rawDepth = view.getFloat32(base + o.depth, true);
        const depth = Number.isFinite(rawDepth) ? Math.max(0.0, Math.min(1.0, rawDepth)) : 1.0;
        const stencil = view.getUint32(base + o.stencil, true);
        const mask = view.getUint32(base + o.mask, true);
        const fbo = this.#ensureFramebuffer(gl);
        if (!fbo || !fbo.hasDepth) return;
        const scissor = this.#scissor;
        const partial =
          scissor.active &&
          (scissor.x > 0 ||
            scissor.y > 0 ||
            scissor.x + scissor.w < fbo.width ||
            scissor.y + scissor.h < fbo.height);
        const dt = fbo.depthTexId !== 0 ? this.#textures.get(fbo.depthTexId) : undefined;
        // Copies of this target replay a clear by its value, which only works for a whole one
        if (dt && !partial) {
          const syncTarget = fbo.depthProxy ?? dt;
          if ((mask & 1) !== 0) {
            dt.depthClearGen += 1;
            dt.lastDepthClearValue = depth;
            syncTarget.syncedDepthClearGen = dt.depthClearGen;
          }
          if ((mask & 2) !== 0 && fbo.hasStencil) {
            dt.stencilClearGen += 1;
            dt.lastStencilClearValue = stencil;
            syncTarget.syncedStencilClearGen = dt.stencilClearGen;
          }
        }
        if (partial) {
          gl.enable(gl.SCISSOR_TEST);
          gl.scissor(
            Math.max(0, scissor.x),
            Math.max(0, scissor.y),
            Math.max(0, scissor.w),
            Math.max(0, scissor.h),
          );
        } else {
          gl.disable(gl.SCISSOR_TEST);
        }
        if ((mask & 1) !== 0) {
          gl.depthMask(true);
        }
        gl.stencilMask(0xff);
        if ((mask & 1) !== 0 && (mask & 2) !== 0 && fbo.hasStencil) {
          gl.clearBufferfi(gl.DEPTH_STENCIL, 0, depth, stencil);
        } else if ((mask & 1) !== 0) {
          this.#clearDepthScratch[0] = depth;
          gl.clearBufferfv(gl.DEPTH, 0, this.#clearDepthScratch);
        } else if ((mask & 2) !== 0 && fbo.hasStencil) {
          this.#clearStencilScratch[0] = stencil;
          gl.clearBufferiv(gl.STENCIL, 0, this.#clearStencilScratch);
        }
        gl.disable(gl.SCISSOR_TEST);
        return;
      }

      case GpuCmdOp.DrawArrays: {
        const o = GPU_CMD_OFFSETS.DrawArrays;
        const topology = view.getUint32(base + o.topology, true) as GpuTopology;
        const first = view.getUint32(base + o.first, true);
        const count = view.getUint32(base + o.count, true);
        const instanceCount = Math.max(1, view.getUint32(base + o.instanceCount, true));
        this.#executeDrawArrays(gl, topology, first, count, instanceCount);
        return;
      }

      case GpuCmdOp.DrawElements: {
        const o = GPU_CMD_OFFSETS.DrawElements;
        const topology = view.getUint32(base + o.topology, true) as GpuTopology;
        const indexType = view.getUint32(base + o.indexType, true) as GpuIndexType;
        const count = view.getUint32(base + o.count, true);
        const baseVertex = view.getInt32(base + o.baseVertex, true);
        const instanceCount = Math.max(1, view.getUint32(base + o.instanceCount, true));
        const indexOffset = toSafeNumber(view.getBigUint64(base + o.indexOffset, true));
        this.#executeDrawElements(
          gl,
          topology,
          indexType,
          count,
          baseVertex,
          instanceCount,
          indexOffset,
        );
        return;
      }

      case GpuCmdOp.DispatchCompute: {
        if (!this.#reportedComputeWarn) {
          this.#reportedComputeWarn = true;
          this.#reportError('Compute shaders are not supported by the WebGL2 backend');
        }
        return;
      }

      case GpuCmdOp.CopyBufferToBuffer: {
        const o = GPU_CMD_OFFSETS.CopyBufferToBuffer;
        const srcPool = this.#pools.get(view.getUint32(base + o.srcPool, true));
        const dstPool = this.#pools.get(view.getUint32(base + o.dstPool, true));
        const srcOff = toSafeNumber(view.getBigUint64(base + o.srcOff, true));
        const dstOff = toSafeNumber(view.getBigUint64(base + o.dstOff, true));
        const size = toSafeNumber(view.getBigUint64(base + o.size, true));
        if (!srcPool || !dstPool || size <= 0) return;
        const srcBuf = this.#ensurePoolBuffer(gl, srcPool, guestRam);
        const dstBuf = this.#ensurePoolBuffer(gl, dstPool, guestRam);
        if (
          !srcBuf ||
          !dstBuf ||
          srcOff + size > srcPool.allocatedSize ||
          dstOff + size > dstPool.allocatedSize
        ) {
          return;
        }
        if (srcBuf === dstBuf && srcOff === dstOff) {
          return;
        }
        if (srcBuf === dstBuf && Math.abs(srcOff - dstOff) < size) {
          if (!this.#copyBufferScratch) {
            this.#copyBufferScratch = gl.createBuffer();
          }
          if (!this.#copyBufferScratch) return;
          if (this.#copyBufferScratchSize < size) {
            const nextCap = Math.max(size, this.#copyBufferScratchSize * 2, 65536);
            gl.bindBuffer(gl.COPY_WRITE_BUFFER, this.#copyBufferScratch);
            gl.bufferData(gl.COPY_WRITE_BUFFER, nextCap, gl.DYNAMIC_COPY);
            this.#copyBufferScratchSize = nextCap;
          }
          gl.bindBuffer(gl.COPY_READ_BUFFER, srcBuf);
          gl.bindBuffer(gl.COPY_WRITE_BUFFER, this.#copyBufferScratch);
          gl.copyBufferSubData(gl.COPY_READ_BUFFER, gl.COPY_WRITE_BUFFER, srcOff, 0, size);
          gl.bindBuffer(gl.COPY_READ_BUFFER, this.#copyBufferScratch);
          gl.bindBuffer(gl.COPY_WRITE_BUFFER, dstBuf);
          gl.copyBufferSubData(gl.COPY_READ_BUFFER, gl.COPY_WRITE_BUFFER, 0, dstOff, size);
          gl.bindBuffer(gl.COPY_READ_BUFFER, null);
          gl.bindBuffer(gl.COPY_WRITE_BUFFER, null);
        } else {
          gl.bindBuffer(gl.COPY_READ_BUFFER, srcBuf);
          gl.bindBuffer(gl.COPY_WRITE_BUFFER, dstBuf);
          gl.copyBufferSubData(gl.COPY_READ_BUFFER, gl.COPY_WRITE_BUFFER, srcOff, dstOff, size);
          gl.bindBuffer(gl.COPY_READ_BUFFER, null);
          gl.bindBuffer(gl.COPY_WRITE_BUFFER, null);
        }
        if (srcPool.cpuShadow) {
          if (!dstPool.cpuShadow || dstPool.cpuShadow.byteLength < dstPool.allocatedSize) {
            dstPool.cpuShadow = new Uint8Array(dstPool.allocatedSize);
          }
          dstPool.cpuShadow.set(srcPool.cpuShadow.subarray(srcOff, srcOff + size), dstOff);
        }
        dstPool.mutationGen += 1;
        return;
      }

      case GpuCmdOp.CopyBufferToTexture: {
        const o = GPU_CMD_OFFSETS.CopyBufferToTexture;
        const srcPool = this.#pools.get(view.getUint32(base + o.srcPool, true));
        const dstTex = this.#textures.get(view.getUint32(base + o.dstTex, true));
        if (!srcPool || !dstTex || dstTex.spec.isDepth || (dstTex.spec.isCompressed && dstTex.recompressAstcToBcn === null)) return;
        const srcOff = toSafeNumber(view.getBigUint64(base + o.srcOff, true));
        const x = view.getUint32(base + o.x, true);
        const y = view.getUint32(base + o.y, true);
        const z = view.getUint32(base + o.z, true);
        const w = view.getUint32(base + o.w, true);
        const h = view.getUint32(base + o.h, true);
        const d = Math.max(1, view.getUint32(base + o.d, true));
        const mip = view.getUint32(base + o.mip, true);
        const layer = view.getUint32(base + o.layer, true);
        if (w === 0 || h === 0 || mip >= dstTex.levels || z + layer >= dstTex.layers) return;
        const fmtInfo = getGpuFormatInfo(dstTex.guestFormat);
        const blocksX = Math.ceil(w / fmtInfo.blockWidth);
        const blocksY = Math.ceil(h / fmtInfo.blockHeight);
        const minRowBytes = blocksX * fmtInfo.bytesPerBlock;
        const rawBpr = pkt.byteSize >= 64 ? view.getUint32(base + o.bytesPerRow, true) : 0;
        const rowsPerImage =
          pkt.byteSize >= 64 && view.getUint32(base + o.rowsPerImage, true) > 0
            ? view.getUint32(base + o.rowsPerImage, true)
            : blocksY;
        const srcRowBytes = rawBpr > 0 ? Math.max(minRowBytes, rawBpr) : minRowBytes;
        const sliceBytes = srcRowBytes * rowsPerImage;
        const needSrc = sliceBytes * d;
        const isArrayOr3D =
          dstTex.glTarget === gl.TEXTURE_2D_ARRAY || dstTex.glTarget === gl.TEXTURE_3D;

        if (
          (dstTex.swizzleToRgba8 ||
            dstTex.decodeAstcToRgba8 ||
            fmtInfo.softwareConvert ||
            dstTex.spec.isBgraSwizzle) &&
          (dstTex.glTarget === gl.TEXTURE_2D || isArrayOr3D)
        ) {
          let rawAll: Uint8Array | null = null;
          if (srcPool.cpuShadow && srcOff + needSrc <= srcPool.cpuShadow.byteLength) {
            rawAll = srcPool.cpuShadow.subarray(srcOff, srcOff + needSrc);
          } else if (srcPool.guestRamOffset + srcOff + needSrc <= guestRam.byteLength) {
            rawAll = guestRam.subarray(
              srcPool.guestRamOffset + srcOff,
              srcPool.guestRamOffset + srcOff + needSrc,
            );
          }
          if (rawAll) {
            gl.bindTexture(dstTex.glTarget, dstTex.texture);
            gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
            gl.pixelStorei(gl.UNPACK_ROW_LENGTH, 0);
            for (let slice = 0; slice < d; slice += 1) {
              const dstZ = z + layer + slice;
              if (isArrayOr3D && dstZ >= dstTex.layers) break;
              const raw = rawAll.subarray(slice * sliceBytes, (slice + 1) * sliceBytes);
              let expanded = raw;
              if (dstTex.swizzleToRgba8) {
                if (dstTex.guestFormat === GpuFormat.BC4RUnorm) {
                  expanded = decodeBc4ToRgba8(raw, w, h, dstTex.swizzle);
                } else if (dstTex.guestFormat === GpuFormat.BC5RGUnorm) {
                  expanded = decodeBc5ToRgba8(raw, w, h, dstTex.swizzle);
                } else if (dstTex.swizzle) {
                  const ch: 1 | 2 | 4 =
                    dstTex.guestFormat === GpuFormat.R8Unorm
                      ? 1
                      : dstTex.guestFormat === GpuFormat.RG8Unorm
                        ? 2
                        : 4;
                  const isBgra =
                    dstTex.guestFormat === GpuFormat.BGRA8Unorm ||
                    dstTex.guestFormat === GpuFormat.BGRA8UnormSrgb;
                  expanded = expandUnormToSwizzledRgba8(raw, w, h, srcRowBytes, ch, isBgra, dstTex.swizzle);
                }
              } else if (dstTex.decodeAstcToRgba8 && fmtInfo.astc) {
                expanded = decodeAstcToRgba8(
                  raw,
                  w,
                  h,
                  fmtInfo.astc.blockWidth,
                  fmtInfo.astc.blockHeight,
                  fmtInfo.astc.srgb,
                  dstTex.swizzle,
                  srcRowBytes,
                );
              } else if (fmtInfo.softwareConvert) {
                const tightRow = w * fmtInfo.bytesPerBlock;
                let srcTight = raw;
                if (srcRowBytes > tightRow) {
                  const repacked = new Uint8Array(tightRow * h);
                  for (let row = 0; row < h; row += 1) {
                    const rowOff = row * srcRowBytes;
                    if (rowOff + tightRow <= raw.byteLength) {
                      repacked.set(raw.subarray(rowOff, rowOff + tightRow), row * tightRow);
                    }
                  }
                  srcTight = repacked;
                }
                expanded = convert16BitToRgba8(srcTight, w * h, fmtInfo.softwareConvert);
                if (dstTex.swizzle) {
                  expanded = expandUnormToSwizzledRgba8(expanded, w, h, w * 4, 4, false, dstTex.swizzle);
                }
              } else if (dstTex.spec.isBgraSwizzle) {
                const tightRow = w * 4;
                const swapped = new Uint8Array(tightRow * h);
                for (let row = 0; row < h; row += 1) {
                  const srcRowOff = row * srcRowBytes;
                  const dstRowOff = row * tightRow;
                  const copyLen = Math.min(tightRow, Math.max(0, raw.byteLength - srcRowOff));
                  swapped.set(raw.subarray(srcRowOff, srcRowOff + copyLen), dstRowOff);
                }
                for (let i = 0; i + 3 < swapped.byteLength; i += 4) {
                  const b = swapped[i]!;
                  swapped[i] = swapped[i + 2]!;
                  swapped[i + 2] = b;
                }
                expanded = swapped;
              }
              if (dstTex.recompressAstcToBcn && this.#bcnEncoder) {
                const encoded = this.#bcnEncoder(dstTex.recompressAstcToBcn, expanded, w, h);
                if (encoded) {
                  if (isArrayOr3D) {
                    gl.compressedTexSubImage3D(
                      dstTex.glTarget,
                      mip,
                      x,
                      y,
                      dstZ,
                      w,
                      h,
                      1,
                      dstTex.spec.internalFormat,
                      encoded,
                    );
                  } else {
                    gl.compressedTexSubImage2D(
                      gl.TEXTURE_2D,
                      mip,
                      x,
                      y,
                      w,
                      h,
                      dstTex.spec.internalFormat,
                      encoded,
                    );
                  }
                }
              } else {
                const uploadView = this.#typedTexUploadView(dstTex.spec.type, expanded);
                if (isArrayOr3D) {
                  gl.texSubImage3D(
                    dstTex.glTarget,
                    mip,
                    x,
                    y,
                    dstZ,
                    w,
                    h,
                    1,
                    dstTex.spec.format,
                    dstTex.spec.type,
                    uploadView,
                  );
                } else {
                  gl.texSubImage2D(
                    gl.TEXTURE_2D,
                    mip,
                    x,
                    y,
                    w,
                    h,
                    dstTex.spec.format,
                    dstTex.spec.type,
                    uploadView,
                  );
                }
              }
            }
            if (mip > dstTex.highestUploadedMip) {
              dstTex.highestUploadedMip = mip;
              gl.texParameteri(dstTex.glTarget, gl.TEXTURE_MAX_LEVEL, mip);
            }
            dstTex.contentGen += 1;
            gl.bindTexture(dstTex.glTarget, null);
            return;
          }
        }
        const srcBuf = this.#ensurePoolBuffer(gl, srcPool, guestRam);
        if (!srcBuf || srcOff >= srcPool.allocatedSize) return;
        const rowTexels =
          fmtInfo.bytesPerBlock > 0 && srcRowBytes > minRowBytes
            ? Math.floor(srcRowBytes / fmtInfo.bytesPerBlock)
            : 0;
        gl.bindBuffer(gl.PIXEL_UNPACK_BUFFER, srcBuf);
        gl.bindTexture(dstTex.glTarget, dstTex.texture);
        gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
        gl.pixelStorei(gl.UNPACK_ROW_LENGTH, rowTexels);
        if (dstTex.glTarget === gl.TEXTURE_2D) {
          gl.texSubImage2D(
            gl.TEXTURE_2D,
            mip,
            x,
            y,
            w,
            h,
            dstTex.spec.format,
            dstTex.spec.type,
            srcOff,
          );
        } else if (isArrayOr3D) {
          for (let slice = 0; slice < d; slice += 1) {
            const dstZ = z + layer + slice;
            if (dstZ >= dstTex.layers) break;
            gl.texSubImage3D(
              dstTex.glTarget,
              mip,
              x,
              y,
              dstZ,
              w,
              h,
              1,
              dstTex.spec.format,
              dstTex.spec.type,
              srcOff + slice * sliceBytes,
            );
          }
        }
        gl.pixelStorei(gl.UNPACK_ROW_LENGTH, 0);
        if (mip > dstTex.highestUploadedMip) {
          dstTex.highestUploadedMip = mip;
          gl.texParameteri(dstTex.glTarget, gl.TEXTURE_MAX_LEVEL, mip);
        }
        dstTex.contentGen += 1;
        gl.bindTexture(dstTex.glTarget, null);
        gl.bindBuffer(gl.PIXEL_UNPACK_BUFFER, null);
        return;
      }

      case GpuCmdOp.CopyTextureToTexture: {
        const o = GPU_CMD_OFFSETS.CopyTextureToTexture;
        const srcTex = this.#textures.get(view.getUint32(base + o.srcTex, true));
        const dstTex = this.#textures.get(view.getUint32(base + o.dstTex, true));
        if (!srcTex || !dstTex || !this.#copySrcFbo || !this.#copyDstFbo) return;
        if (srcTex.glTarget !== gl.TEXTURE_2D || dstTex.glTarget !== gl.TEXTURE_2D) return;
        const srcX = view.getUint32(base + o.srcX, true);
        const srcY = view.getUint32(base + o.srcY, true);
        const srcMip = view.getUint32(base + o.srcMip, true);
        const dstX = view.getUint32(base + o.dstX, true);
        const dstY = view.getUint32(base + o.dstY, true);
        const dstMip = view.getUint32(base + o.dstMip, true);
        const w = view.getUint32(base + o.w, true);
        const h = view.getUint32(base + o.h, true);
        if (w === 0 || h === 0 || srcMip >= srcTex.levels || dstMip >= dstTex.levels) return;
        const dstW = view.getUint16(base + o.dstW, true) || w;
        const dstH = view.getUint16(base + o.dstH, true) || h;
        const linear =
          (pkt.flags & GPU_COPY_FLAG_LINEAR_FILTER) !== 0 && !srcTex.spec.isDepth && !srcTex.spec.isInteger;

        const srcAttach = srcTex.spec.isDepth
          ? srcTex.spec.isStencil
            ? gl.DEPTH_STENCIL_ATTACHMENT
            : gl.DEPTH_ATTACHMENT
          : gl.COLOR_ATTACHMENT0;
        const dstAttach = dstTex.spec.isDepth
          ? dstTex.spec.isStencil
            ? gl.DEPTH_STENCIL_ATTACHMENT
            : gl.DEPTH_ATTACHMENT
          : gl.COLOR_ATTACHMENT0;
        const mask = srcTex.spec.isDepth
          ? srcTex.spec.isStencil
            ? gl.DEPTH_BUFFER_BIT | gl.STENCIL_BUFFER_BIT
            : gl.DEPTH_BUFFER_BIT
          : gl.COLOR_BUFFER_BIT;

        gl.bindFramebuffer(gl.READ_FRAMEBUFFER, this.#copySrcFbo);
        gl.framebufferTexture2D(gl.READ_FRAMEBUFFER, srcAttach, gl.TEXTURE_2D, srcTex.texture, srcMip);
        gl.bindFramebuffer(gl.DRAW_FRAMEBUFFER, this.#copyDstFbo);
        gl.framebufferTexture2D(gl.DRAW_FRAMEBUFFER, dstAttach, gl.TEXTURE_2D, dstTex.texture, dstMip);
        gl.disable(gl.SCISSOR_TEST);
        gl.blitFramebuffer(
          srcX,
          srcY,
          srcX + w,
          srcY + h,
          dstX,
          dstY,
          dstX + dstW,
          dstY + dstH,
          mask,
          linear ? gl.LINEAR : gl.NEAREST,
        );
        gl.bindFramebuffer(gl.READ_FRAMEBUFFER, null);
        gl.bindFramebuffer(gl.DRAW_FRAMEBUFFER, null);
        if (dstMip > dstTex.highestUploadedMip) {
          dstTex.highestUploadedMip = dstMip;
          gl.bindTexture(gl.TEXTURE_2D, dstTex.texture);
          gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAX_LEVEL, dstMip);
          gl.bindTexture(gl.TEXTURE_2D, null);
        }
        dstTex.contentGen += 1;
        this.#fboDirty = true;
        return;
      }

      case GpuCmdOp.Present: {
        const o = GPU_CMD_OFFSETS.Present;
        const texId = view.getUint32(base + o.texId, true);
        const cropX = view.getInt32(base + o.cropX, true);
        const cropY = view.getInt32(base + o.cropY, true);
        const cropW = view.getInt32(base + o.cropW, true);
        const cropH = view.getInt32(base + o.cropH, true);
        const flipY = (pkt.flags & GPU_PRESENT_FLAG_FLIP_Y) !== 0;
        this.#presentTexture(gl, texId, cropX, cropY, cropW, cropH, flipY);
        return;
      }

      case GpuCmdOp.SignalSync: {
        const o = GPU_CMD_OFFSETS.SignalSync;
        const syncId = view.getUint32(base + o.syncId, true);
        const value = view.getBigUint64(base + o.value, true);
        if (this.#syncCallback) {
          this.#syncCallback(syncId, value);
        }
        return;
      }
    }
  }

  #typedTexUploadView(glType: number, bytes: Uint8Array): ArrayBufferView {
    const gl = this.#gl!;
    if (glType === gl.FLOAT) {
      return new Float32Array(bytes.buffer, bytes.byteOffset, bytes.byteLength >> 2);
    }
    if (glType === gl.UNSIGNED_SHORT || glType === gl.HALF_FLOAT) {
      return new Uint16Array(bytes.buffer, bytes.byteOffset, bytes.byteLength >> 1);
    }
    if (glType === gl.SHORT) {
      return new Int16Array(bytes.buffer, bytes.byteOffset, bytes.byteLength >> 1);
    }
    if (
      glType === gl.UNSIGNED_INT ||
      glType === gl.UNSIGNED_INT_2_10_10_10_REV ||
      glType === gl.UNSIGNED_INT_10F_11F_11F_REV ||
      glType === gl.UNSIGNED_INT_24_8
    ) {
      return new Uint32Array(bytes.buffer, bytes.byteOffset, bytes.byteLength >> 2);
    }
    if (glType === gl.INT) {
      return new Int32Array(bytes.buffer, bytes.byteOffset, bytes.byteLength >> 2);
    }
    if (glType === gl.BYTE) {
      return new Int8Array(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    }
    return bytes;
  }

  #getOrCreateDepthProxy(
    gl: WebGL2RenderingContext,
    dt: GlTextureEntry,
    width: number,
    height: number,
  ): GlDepthProxyEntry | null {
    if (!dt.depthProxies) {
      dt.depthProxies = new Map();
    }
    const key = `${width}x${height}`;
    const existing = dt.depthProxies.get(key);
    if (existing) {
      return existing;
    }
    if (dt.depthProxies.size >= 4) {
      const oldestKey = dt.depthProxies.keys().next().value;
      if (oldestKey !== undefined) {
        const oldest = dt.depthProxies.get(oldestKey);
        if (oldest) {
          this.#invalidateFramebuffersForTexture(gl, dt.id);
          gl.deleteTexture(oldest.texture);
        }
        dt.depthProxies.delete(oldestKey);
      }
    }
    const texture = gl.createTexture();
    if (!texture) return null;
    gl.bindTexture(gl.TEXTURE_2D, texture);
    gl.texStorage2D(gl.TEXTURE_2D, 1, dt.spec.internalFormat, width, height);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    gl.bindTexture(gl.TEXTURE_2D, null);
    const proxy: GlDepthProxyEntry = {
      texture,
      width,
      height,
      syncedDepthClearGen: dt.depthClearGen > 0 ? -1 : 0,
      syncedStencilClearGen: dt.stencilClearGen > 0 ? -1 : 0,
    };
    dt.depthProxies.set(key, proxy);
    return proxy;
  }

  #syncFramebufferDepthClears(gl: WebGL2RenderingContext, entry: GlFramebufferEntry): void {
    if (!entry.hasDepth || entry.depthTexId === 0) return;
    const dt = this.#textures.get(entry.depthTexId);
    if (!dt) return;
    const syncTarget = entry.depthProxy ?? dt;
    const needDepth = syncTarget.syncedDepthClearGen !== dt.depthClearGen;
    const needStencil =
      entry.hasStencil && syncTarget.syncedStencilClearGen !== dt.stencilClearGen;
    if (!needDepth && !needStencil) return;
    gl.disable(gl.SCISSOR_TEST);
    if (needDepth) {
      gl.depthMask(true);
    }
    gl.stencilMask(0xff);
    if (needDepth && needStencil) {
      gl.clearBufferfi(gl.DEPTH_STENCIL, 0, dt.lastDepthClearValue, dt.lastStencilClearValue);
    } else if (needDepth) {
      this.#clearDepthScratch[0] = dt.lastDepthClearValue;
      gl.clearBufferfv(gl.DEPTH, 0, this.#clearDepthScratch);
    } else if (needStencil) {
      this.#clearStencilScratch[0] = dt.lastStencilClearValue;
      gl.clearBufferiv(gl.STENCIL, 0, this.#clearStencilScratch);
    }
    if (needDepth) syncTarget.syncedDepthClearGen = dt.depthClearGen;
    if (needStencil) syncTarget.syncedStencilClearGen = dt.stencilClearGen;
  }

  /** One face of the packed stencil state in GpuCmdSetPipelineState. */
  #applyStencilFace(
    gl: WebGL2RenderingContext,
    face: number,
    ps: PipelineStateSnapshot,
    funcShift: number,
    opShift: number,
  ): void {
    const op = (index: number) => mapStencilOp(gl, (ps.stencil >>> (opShift + index * 3)) & 7);
    const func = mapCompareFunc(gl, (ps.stencil >>> funcShift) & 7);
    gl.stencilFuncSeparate(face, func, ps.stencilRef, ps.stencilMasks & 0xff);
    gl.stencilOpSeparate(face, op(0), op(1), op(2));
  }

  #ensureFramebuffer(gl: WebGL2RenderingContext): GlFramebufferEntry | null {
    if (!this.#fboDirty && this.#activeFbo) {
      gl.bindFramebuffer(gl.FRAMEBUFFER, this.#activeFbo.fbo);
      this.#syncFramebufferDepthClears(gl, this.#activeFbo);
      return this.#activeFbo;
    }

    const colorIds: number[] = [];
    const colorMips: number[] = [];
    const colorLayers: number[] = [];
    const colorTextures: Array<GlTextureEntry | null> = [];
    let passW = 0;
    let passH = 0;

    for (let i = 0; i < this.#rtState.colorCount; i += 1) {
      const tid = this.#rtState.colorTexIds[i] ?? 0;
      const tex = this.#textures.get(tid);
      const isAttachableTarget =
        tex !== undefined &&
        (tex.glTarget === gl.TEXTURE_2D ||
          tex.glTarget === gl.TEXTURE_CUBE_MAP ||
          tex.glTarget === gl.TEXTURE_2D_ARRAY);
      if (!tex || !tex.spec.renderable || tex.spec.isDepth || !isAttachableTarget) {
        colorTextures.push(null);
        colorIds.push(0);
        colorMips.push(0);
        colorLayers.push(0);
        continue;
      }
      const mip = Math.min(this.#rtState.colorViewMips[i] ?? 0, Math.max(0, tex.levels - 1));
      const maxLayer =
        tex.glTarget === gl.TEXTURE_CUBE_MAP ? 5 : Math.max(0, tex.layers - 1);
      const layer = Math.min(this.#rtState.colorViewLayers[i] ?? 0, maxLayer);
      const mipW = Math.max(1, tex.width >> mip);
      const mipH = Math.max(1, tex.height >> mip);
      if (passW === 0) {
        passW = mipW;
        passH = mipH;
      } else if (mipW !== passW || mipH !== passH) {
        colorTextures.push(null);
        colorIds.push(0);
        colorMips.push(0);
        colorLayers.push(0);
        continue;
      }
      colorTextures.push(tex);
      colorIds.push(tid);
      colorMips.push(mip);
      colorLayers.push(layer);
    }

    while (colorTextures.length > 0 && colorTextures[colorTextures.length - 1] === null) {
      colorTextures.pop();
      colorIds.pop();
      colorMips.pop();
      colorLayers.pop();
    }

    let depthTex: GlTextureEntry | null = null;
    let depthProxy: GlDepthProxyEntry | null = null;
    let depthMip = 0;
    let depthLayer = 0;
    if (this.#rtState.depthTexId !== 0) {
      const dt = this.#textures.get(this.#rtState.depthTexId);
      const isAttachableDepth =
        dt !== undefined &&
        (dt.glTarget === gl.TEXTURE_2D ||
          dt.glTarget === gl.TEXTURE_CUBE_MAP ||
          dt.glTarget === gl.TEXTURE_2D_ARRAY);
      if (dt && dt.spec.isDepth && isAttachableDepth) {
        depthMip = Math.min(this.#rtState.depthViewMip, Math.max(0, dt.levels - 1));
        const maxDLayer =
          dt.glTarget === gl.TEXTURE_CUBE_MAP ? 5 : Math.max(0, dt.layers - 1);
        depthLayer = Math.min(this.#rtState.depthViewLayer, maxDLayer);
        const dW = Math.max(1, dt.width >> depthMip);
        const dH = Math.max(1, dt.height >> depthMip);
        if (passW === 0) {
          passW = dW;
          passH = dH;
          depthTex = dt;
        } else if (dW === passW && dH === passH) {
          depthTex = dt;
        } else {
          depthProxy = this.#getOrCreateDepthProxy(gl, dt, passW, passH);
          if (depthProxy) {
            depthTex = dt;
            depthMip = 0;
            depthLayer = 0;
          }
        }
      }
    }

    if (colorTextures.length === 0 && !depthTex) {
      this.#activeFbo = null;
      this.#fboDirty = false;
      return null;
    }

    const colorKey = colorIds
      .map((id, i) => (id ? `${id}m${colorMips[i]}l${colorLayers[i]}` : '0'))
      .join(',');
    const key = `${colorKey}|d:${depthTex ? `${depthTex.id}m${depthMip}l${depthLayer}` : 0}:${passW}x${passH}`;
    let entry = this.#framebuffers.get(key);
    if (!entry) {
      const fbo = gl.createFramebuffer();
      if (!fbo) return null;
      gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
      const drawBufs: number[] = [];
      let attachedColorMask = 0;
      for (let i = 0; i < colorTextures.length; i += 1) {
        const tex = colorTextures[i];
        if (tex) {
          const mip = colorMips[i] ?? 0;
          const layer = colorLayers[i] ?? 0;
          if (tex.glTarget === gl.TEXTURE_CUBE_MAP) {
            gl.framebufferTexture2D(
              gl.FRAMEBUFFER,
              gl.COLOR_ATTACHMENT0 + i,
              gl.TEXTURE_CUBE_MAP_POSITIVE_X + (layer % 6),
              tex.texture,
              mip,
            );
          } else if (tex.glTarget === gl.TEXTURE_2D_ARRAY) {
            gl.framebufferTextureLayer(
              gl.FRAMEBUFFER,
              gl.COLOR_ATTACHMENT0 + i,
              tex.texture,
              mip,
              layer,
            );
          } else {
            gl.framebufferTexture2D(
              gl.FRAMEBUFFER,
              gl.COLOR_ATTACHMENT0 + i,
              gl.TEXTURE_2D,
              tex.texture,
              mip,
            );
          }
          drawBufs.push(gl.COLOR_ATTACHMENT0 + i);
          attachedColorMask |= 1 << i;
        } else {
          drawBufs.push(gl.NONE);
        }
      }
      if (depthTex) {
        const attach = depthTex.spec.isStencil
          ? gl.DEPTH_STENCIL_ATTACHMENT
          : gl.DEPTH_ATTACHMENT;
        const depthGlTex = depthProxy ? depthProxy.texture : depthTex.texture;
        if (!depthProxy && depthTex.glTarget === gl.TEXTURE_CUBE_MAP) {
          gl.framebufferTexture2D(
            gl.FRAMEBUFFER,
            attach,
            gl.TEXTURE_CUBE_MAP_POSITIVE_X + (depthLayer % 6),
            depthGlTex,
            depthMip,
          );
        } else if (!depthProxy && depthTex.glTarget === gl.TEXTURE_2D_ARRAY) {
          gl.framebufferTextureLayer(
            gl.FRAMEBUFFER,
            attach,
            depthGlTex,
            depthMip,
            depthLayer,
          );
        } else {
          gl.framebufferTexture2D(gl.FRAMEBUFFER, attach, gl.TEXTURE_2D, depthGlTex, depthMip);
        }
      }
      gl.drawBuffers(drawBufs.length > 0 ? drawBufs : [gl.NONE]);

      entry = {
        key,
        fbo,
        colorTexIds: colorIds,
        depthTexId: depthTex ? depthTex.id : 0,
        depthProxy,
        colorCount: colorTextures.length,
        attachedColorMask,
        activeDrawBuffersMask: attachedColorMask,
        hasDepth: depthTex !== null,
        hasStencil: depthTex !== null && depthTex.spec.isStencil,
        width: passW,
        height: passH,
      };
      this.#framebuffers.set(key, entry);
    } else {
      gl.bindFramebuffer(gl.FRAMEBUFFER, entry.fbo);
    }
    this.#syncFramebufferDepthClears(gl, entry);

    this.#activeFbo = entry;
    this.#fboDirty = false;
    return entry;
  }

  #getOrCreateProgram(
    gl: WebGL2RenderingContext,
    vs: GlShaderEntry,
    fs: GlShaderEntry,
  ): GlProgramEntry | null {
    // Maxwell shaders declare vertex attributes as float vectors even when the vertex format
    // is integer (*Uint/*Sint) and bitcast via floatBitsToUint. Patch those inputs to uvec/ivec
    // so WebGL2 uses vertexAttribIPointer instead of int-to-float conversion.
    const intInputPatches: GlIntVertexInputPatch[] = [];
    if (this.#vertexAttribs.length > 0 && vs.vertexInputs.length > 0) {
      const attribByLoc = new Map<number, VertexAttribDesc>();
      for (const a of this.#vertexAttribs) {
        attribByLoc.set(a.location, a);
      }
      for (const inp of vs.vertexInputs) {
        const isFloatInput =
          inp.glslType === 'float' ||
          inp.glslType === 'vec2' ||
          inp.glslType === 'vec3' ||
          inp.glslType === 'vec4';
        if (!isFloatInput) continue;
        const desc = attribByLoc.get(inp.location);
        if (!desc) continue;
        const fmt = mapVertexAttribFormat(gl, desc.format);
        if (!fmt.integer) continue;
        const unpack =
          desc.format === GpuFormat.RGB10A2Uint
            ? 'uint10x3a2'
            : desc.format === GpuFormat.RGB10A2Sint
              ? 'sint10x3a2'
              : undefined;
        intInputPatches.push({
          location: inp.location,
          signed: isSignedIntGpuFormat(desc.format),
          unpack,
        });
      }
      intInputPatches.sort((a, b) => a.location - b.location);
    }

    const intSig =
      intInputPatches.length > 0
        ? `|vi:${intInputPatches.map((p) => `${p.location}${p.unpack ?? (p.signed ? 'i' : 'u')}`).join(',')}`
        : '';
    const key = `v${vs.id}-f${fs.id}${intSig}`;
    const cached = this.#programs.get(key);
    if (cached) {
      return cached.failed ? null : cached;
    }

    if (!vs.shader || !fs.shader) {
      return null;
    }

    // Patch VS if FS reads varying locations not emitted by VS, or integer vertex inputs need bitcast
    const vsOutLocs = new Set(vs.stageOutputs.map((o) => o.location));
    const missing = fs.stageInputs.filter((inp) => !vsOutLocs.has(inp.location));
    let vsShader = vs.shader;
    let effectiveVsInputs = vs.vertexInputs;
    if (missing.length > 0 || intInputPatches.length > 0) {
      const patchKey = [
        missing.map((m) => `${m.location}:${m.glslType}:${m.flat ? 1 : 0}`).join(','),
        intSig,
      ].join('|');
      let patched = vs.patchedShaders.get(patchKey);
      if (!patched) {
        let patchedGlsl = vs.glsl;
        if (missing.length > 0) {
          patchedGlsl = patchVertexGlslForMissingOutputs(patchedGlsl, missing);
        }
        if (intInputPatches.length > 0) {
          patchedGlsl = patchVertexGlslForIntInputs(patchedGlsl, intInputPatches);
        }
        patched =
          this.#compileGlShader(gl, gl.VERTEX_SHADER, patchedGlsl, `vs-${vs.id}-patch`) ??
          undefined;
        if (patched) {
          vs.patchedShaders.set(patchKey, patched);
        }
      }
      if (patched) {
        vsShader = patched;
        if (intInputPatches.length > 0) {
          const patchByLoc = new Map(intInputPatches.map((p) => [p.location, p]));
          effectiveVsInputs = vs.vertexInputs.map((inp) => {
            const p = patchByLoc.get(inp.location);
            if (!p) return inp;
            return {
              ...inp,
              glslType: p.unpack ? 'uint' : glslIntInputType(inp.glslType, p.signed),
            };
          });
        }
      }
    }

    const program = gl.createProgram();
    if (!program) return null;
    gl.attachShader(program, vsShader);
    gl.attachShader(program, fs.shader);
    gl.linkProgram(program);

    if (!gl.getProgramParameter(program, gl.LINK_STATUS)) {
      const log = gl.getProgramInfoLog(program) || 'Unknown GLSL link error';
      this.#reportError(`WebGL2 link error (${key}): ${log.trim()}`);
      gl.deleteProgram(program);
      const failedEntry: GlProgramEntry = {
        key,
        program: null,
        failed: true,
        vsInputs: vs.vertexInputs,
        fsOutputMask: 0,
        uniformBindings: [],
        textureBindings: [],
        readStorageBindings: [],
      };
      this.#programs.set(key, failedEntry);
      return null;
    }

    // Assign WebGL2 UBO binding points per (stage, guestSlot) so VS and FS can
    // use different UBO layouts or buffer bindings for the same NVN cbuf slot.
    const usedGlBindings = new Set<number>();
    const allocGlBinding = (preferred: number): number => {
      if (preferred >= 0 && preferred < this.#maxUniformBindings && !usedGlBindings.has(preferred)) {
        usedGlBindings.add(preferred);
        return preferred;
      }
      for (let i = 0; i < this.#maxUniformBindings; i += 1) {
        if (!usedGlBindings.has(i)) {
          usedGlBindings.add(i);
          return i;
        }
      }
      return 0;
    };

    const uniformBindings: MergedUniformBinding[] = [];
    const addUbo = (ub: GlslUniformBinding, stage: GpuShaderStage) => {
      const glBinding = allocGlBinding(ub.binding);
      uniformBindings.push({
        guestSlot: uniformBank(ub.binding),
        glBinding,
        blockName: ub.blockName,
        minBytes: ub.minBytes,
        stage,
      });
    };
    for (const ub of vs.uniformBindings) addUbo(ub, GpuShaderStage.Vertex);
    for (const ub of fs.uniformBindings) addUbo(ub, GpuShaderStage.Fragment);

    for (const ub of uniformBindings) {
      const idx = gl.getUniformBlockIndex(program, ub.blockName);
      if (idx !== gl.INVALID_INDEX && idx !== 0xffffffff) {
        gl.uniformBlockBinding(program, idx, ub.glBinding);
      }
    }

    // Merge sampler bindings across VS and FS and assign texture units
    const texBindings: MergedTextureBinding[] = [];
    const seenSamplerNames = new Map<string, MergedTextureBinding>();
    let nextUnit = 0;
    const addTex = (tb: GlslTextureBinding, stage: GpuShaderStage) => {
      const existing = seenSamplerNames.get(tb.name);
      if (existing) {
        if (!existing.stages.includes(stage)) existing.stages.push(stage);
        return;
      }
      if (nextUnit >= this.#maxTextureUnits) return;
      const merged: MergedTextureBinding = {
        unit: nextUnit++,
        slot: tb.slot,
        name: tb.name,
        samplerType: tb.samplerType,
        isDepth: tb.isDepth,
        stages: [stage],
      };
      seenSamplerNames.set(tb.name, merged);
      texBindings.push(merged);
    };
    for (const tb of vs.textureBindings) addTex(tb, GpuShaderStage.Vertex);
    for (const tb of fs.textureBindings) addTex(tb, GpuShaderStage.Fragment);

    const readStorageBindings: MergedReadStorageBinding[] = [];
    const addReadStorage = (rb: GlslReadStorageBinding, stage: GpuShaderStage) => {
      if (nextUnit >= this.#maxTextureUnits) return;
      readStorageBindings.push({
        unit: nextUnit++,
        slot: rb.slot,
        name: rb.name,
        stage,
      });
    };
    for (const rb of vs.readStorageBindings) addReadStorage(rb, GpuShaderStage.Vertex);
    for (const rb of fs.readStorageBindings) addReadStorage(rb, GpuShaderStage.Fragment);

    gl.useProgram(program);
    for (const tb of texBindings) {
      const loc = gl.getUniformLocation(program, tb.name);
      if (loc !== null) {
        gl.uniform1i(loc, tb.unit);
      }
    }
    for (const rb of readStorageBindings) {
      const loc = gl.getUniformLocation(program, rb.name);
      if (loc !== null) {
        gl.uniform1i(loc, rb.unit);
      }
    }

    let fsOutputMask = 0;
    for (const stageOut of fs.stageOutputs) {
      if (stageOut.location >= 0 && stageOut.location < 8) {
        fsOutputMask |= 1 << stageOut.location;
      }
    }

    const entry: GlProgramEntry = {
      key,
      program,
      failed: false,
      vsInputs: effectiveVsInputs,
      fsOutputMask,
      uniformBindings,
      textureBindings: texBindings,
      readStorageBindings,
    };
    this.#programs.set(key, entry);
    return entry;
  }

  #lookupStorageBufferBinding(
    stage: GpuShaderStage,
    slot: number,
  ): BufferBinding | undefined {
    const exact = this.#storageBuffers.get((stage << 8) | slot);
    if (exact) return exact;
    const alt =
      stage === GpuShaderStage.Vertex ? GpuShaderStage.Fragment : GpuShaderStage.Vertex;
    return this.#storageBuffers.get((alt << 8) | slot);
  }

  #bindReadStorageAsTexture(
    gl: WebGL2RenderingContext,
    rb: MergedReadStorageBinding,
  ): WebGLTexture | null {
    const binding = this.#lookupStorageBufferBinding(rb.stage, rb.slot);
    const pool = binding ? this.#pools.get(binding.poolId) : undefined;
    const poolBuf = pool ? this.#ensurePoolBuffer(gl, pool) : null;
    if (!binding || !pool || !poolBuf || binding.offset >= pool.allocatedSize) {
      return this.#dummySsboTexture;
    }

    const avail = pool.allocatedSize - binding.offset;
    const maxBytes = MAX_SSBO_TEX_ROWS * SSBO_ROW_BYTES;
    const rawBytes = binding.size > 0 ? Math.min(binding.size, avail) : Math.min(avail, maxBytes);
    const byteLen = Math.min(rawBytes, maxBytes);
    if (byteLen <= 0) {
      return this.#dummySsboTexture;
    }

    const wordCount = Math.max(1, Math.ceil(byteLen / 4));
    const neededRows = Math.max(1, Math.min(MAX_SSBO_TEX_ROWS, Math.ceil(wordCount / SSBO_TEX_WIDTH)));
    const key = `${rb.stage}:${rb.slot}`;
    let backing = this.#ssboBackingTextures.get(key);
    if (!backing || backing.rows < neededRows) {
      if (backing) {
        gl.deleteTexture(backing.texture);
      }
      const allocRows = Math.min(
        MAX_SSBO_TEX_ROWS,
        Math.max(neededRows, backing ? backing.rows * 2 : 16),
      );
      const tex = gl.createTexture();
      if (!tex) {
        return this.#dummySsboTexture;
      }
      gl.bindTexture(gl.TEXTURE_2D, tex);
      gl.texStorage2D(gl.TEXTURE_2D, 1, gl.R32UI, SSBO_TEX_WIDTH, allocRows);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAX_LEVEL, 0);
      backing = {
        texture: tex,
        rows: allocRows,
        lastSlotId: '',
        lastPoolId: -1,
        lastOffset: -1,
        lastBytes: -1,
        lastMutationGen: -1,
      };
      this.#ssboBackingTextures.set(key, backing);
    }

    const cacheHit =
      backing.lastSlotId === this.#activeSlotId &&
      backing.lastPoolId === pool.id &&
      backing.lastOffset === binding.offset &&
      backing.lastBytes === byteLen &&
      backing.lastMutationGen === pool.mutationGen;
    if (cacheHit) {
      return backing.texture;
    }

    gl.bindTexture(gl.TEXTURE_2D, backing.texture);
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 4);
    gl.pixelStorei(gl.UNPACK_ROW_LENGTH, 0);

    const wholeWords = Math.floor(Math.min(byteLen, avail) / 4);
    if ((binding.offset & 3) === 0 && wholeWords > 0) {
      const fullRows = Math.floor(wholeWords / SSBO_TEX_WIDTH);
      const remWords = wholeWords - fullRows * SSBO_TEX_WIDTH;
      gl.bindBuffer(gl.PIXEL_UNPACK_BUFFER, poolBuf);
      if (fullRows > 0) {
        gl.texSubImage2D(
          gl.TEXTURE_2D,
          0,
          0,
          0,
          SSBO_TEX_WIDTH,
          fullRows,
          gl.RED_INTEGER,
          gl.UNSIGNED_INT,
          binding.offset,
        );
      }
      if (remWords > 0) {
        gl.texSubImage2D(
          gl.TEXTURE_2D,
          0,
          0,
          fullRows,
          remWords,
          1,
          gl.RED_INTEGER,
          gl.UNSIGNED_INT,
          binding.offset + fullRows * SSBO_ROW_BYTES,
        );
      }
      gl.bindBuffer(gl.PIXEL_UNPACK_BUFFER, null);
    } else {
      // Unaligned offset fallback via CPU shadow / guest RAM.
      const neededWords = neededRows * SSBO_TEX_WIDTH;
      if (this.#ssboUploadScratch.length < neededWords) {
        this.#ssboUploadScratch = new Uint32Array(neededWords);
      }
      const scratchBytes = new Uint8Array(
        this.#ssboUploadScratch.buffer,
        0,
        neededWords * 4,
      );
      scratchBytes.fill(0);
      if (pool.cpuShadow && binding.offset < pool.cpuShadow.byteLength) {
        const len = Math.min(byteLen, pool.cpuShadow.byteLength - binding.offset);
        scratchBytes.set(pool.cpuShadow.subarray(binding.offset, binding.offset + len), 0);
      } else if (
        this.#currentGuestRam &&
        pool.guestRamOffset + binding.offset < this.#currentGuestRam.byteLength
      ) {
        const start = pool.guestRamOffset + binding.offset;
        const len = Math.min(byteLen, this.#currentGuestRam.byteLength - start);
        scratchBytes.set(this.#currentGuestRam.subarray(start, start + len), 0);
      }
      gl.texSubImage2D(
        gl.TEXTURE_2D,
        0,
        0,
        0,
        SSBO_TEX_WIDTH,
        neededRows,
        gl.RED_INTEGER,
        gl.UNSIGNED_INT,
        this.#ssboUploadScratch.subarray(0, neededWords),
      );
    }

    backing.lastSlotId = this.#activeSlotId;
    backing.lastPoolId = pool.id;
    backing.lastOffset = binding.offset;
    backing.lastBytes = byteLen;
    backing.lastMutationGen = pool.mutationGen;
    return backing.texture;
  }

  #lookupBufferBinding(
    stages: readonly GpuShaderStage[],
    slot: number,
  ): BufferBinding | undefined {
    for (const st of stages) {
      const hit = this.#uniformBuffers.get((st << 8) | slot);
      if (hit) return hit;
    }
    const ordered: GpuShaderStage[] = [GpuShaderStage.Fragment, GpuShaderStage.Vertex];
    for (const st of ordered) {
      const hit = this.#uniformBuffers.get((st << 8) | slot);
      if (hit) return hit;
    }
    return undefined;
  }

  #lookupTextureSamplerBinding(
    stages: readonly GpuShaderStage[],
    slot: number,
  ): TextureSamplerBinding | undefined {
    for (const st of stages) {
      const hit = this.#textureSamplers.get((st << 8) | slot);
      if (hit) return hit;
    }
    const ordered: GpuShaderStage[] = [GpuShaderStage.Fragment, GpuShaderStage.Vertex];
    for (const st of ordered) {
      const hit = this.#textureSamplers.get((st << 8) | slot);
      if (hit) return hit;
    }
    return undefined;
  }

  #stageUnalignedUniform(
    gl: WebGL2RenderingContext,
    srcBuf: WebGLBuffer,
    srcAllocSize: number,
    srcOffset: number,
    copyBytes: number,
    desiredSize: number,
  ): number {
    const slotSize = alignUp(Math.max(16, desiredSize), this.#uboAlign);
    let dstOffset = this.#uniformStagingCursor;
    if (dstOffset + slotSize > this.#uniformStagingCapacity) {
      if (slotSize <= this.#uniformStagingCapacity && dstOffset > 0) {
        // Grow staging buffer if below cap, else wrap to 0
        const nextCap = Math.min(
          MAX_UNIFORM_STAGING_BYTES,
          Math.max(this.#uniformStagingCapacity * 2, alignUp(dstOffset + slotSize, this.#uboAlign)),
        );
        if (nextCap > this.#uniformStagingCapacity) {
          if (this.#uniformStagingBuffer) {
            gl.deleteBuffer(this.#uniformStagingBuffer);
          }
          this.#uniformStagingBuffer = gl.createBuffer();
          this.#uniformStagingCapacity = nextCap;
          if (this.#uniformStagingBuffer) {
            gl.bindBuffer(gl.COPY_WRITE_BUFFER, this.#uniformStagingBuffer);
            gl.bufferData(gl.COPY_WRITE_BUFFER, nextCap, gl.DYNAMIC_COPY);
            gl.bindBuffer(gl.COPY_WRITE_BUFFER, null);
          }
          dstOffset = 0;
        } else {
          dstOffset = 0;
        }
      } else {
        const nextCap = Math.min(
          MAX_UNIFORM_STAGING_BYTES,
          alignUp(
            Math.max(slotSize, INITIAL_UNIFORM_STAGING_BYTES, this.#uniformStagingCapacity * 2),
            this.#uboAlign,
          ),
        );
        if (this.#uniformStagingBuffer) {
          gl.deleteBuffer(this.#uniformStagingBuffer);
        }
        this.#uniformStagingBuffer = gl.createBuffer();
        this.#uniformStagingCapacity = nextCap;
        if (this.#uniformStagingBuffer) {
          gl.bindBuffer(gl.COPY_WRITE_BUFFER, this.#uniformStagingBuffer);
          gl.bufferData(gl.COPY_WRITE_BUFFER, nextCap, gl.DYNAMIC_COPY);
          gl.bindBuffer(gl.COPY_WRITE_BUFFER, null);
        }
        dstOffset = 0;
      }
    }
    this.#uniformStagingCursor = dstOffset + slotSize;

    const staging = this.#uniformStagingBuffer;
    if (!staging) return 0;

    const safeCopy = Math.min(copyBytes, Math.max(0, srcAllocSize - srcOffset), slotSize);
    if (safeCopy > 0) {
      gl.bindBuffer(gl.COPY_READ_BUFFER, srcBuf);
      gl.bindBuffer(gl.COPY_WRITE_BUFFER, staging);
      gl.copyBufferSubData(gl.COPY_READ_BUFFER, gl.COPY_WRITE_BUFFER, srcOffset, dstOffset, safeCopy);
      if (safeCopy < desiredSize) {
        const tailLen = Math.min(desiredSize - safeCopy, this.#zeroScratch.byteLength);
        gl.bufferSubData(
          gl.COPY_WRITE_BUFFER,
          dstOffset + safeCopy,
          this.#zeroScratch.subarray(0, tailLen),
        );
      }
      gl.bindBuffer(gl.COPY_READ_BUFFER, null);
      gl.bindBuffer(gl.COPY_WRITE_BUFFER, null);
    }

    return dstOffset;
  }

  #syncFboDrawBuffers(
    gl: WebGL2RenderingContext,
    fbo: GlFramebufferEntry,
    wantedMask: number,
  ): void {
    const effectiveMask = fbo.attachedColorMask & wantedMask;
    if (fbo.activeDrawBuffersMask === effectiveMask) return;
    if (fbo.colorCount === 0) {
      fbo.activeDrawBuffersMask = 0;
      return;
    }
    const drawBufs: number[] = [];
    for (let i = 0; i < fbo.colorCount; i += 1) {
      drawBufs.push((effectiveMask & (1 << i)) !== 0 ? gl.COLOR_ATTACHMENT0 + i : gl.NONE);
    }
    gl.drawBuffers(drawBufs);
    fbo.activeDrawBuffersMask = effectiveMask;
  }

  #applyPipelineState(
    gl: WebGL2RenderingContext,
    fbo: GlFramebufferEntry,
    fsOutputMask: number,
  ): void {
    const ps = this.#pipelineState;
    let drawColorMask = fsOutputMask;
    if (ps.perRtWriteMask) {
      for (let i = 0; i < fbo.colorCount; i += 1) {
        if (((ps.colorWriteMask >>> (i * 4)) & 0xf) === 0) {
          drawColorMask &= ~(1 << i);
        }
      }
    }
    this.#syncFboDrawBuffers(gl, fbo, drawColorMask);

    // Viewport & scissor
    const vpX = Math.max(0, Math.round(this.#viewport.x));
    const vpY = Math.max(0, Math.round(this.#viewport.y));
    const vpW = Math.max(1, Math.min(fbo.width, Math.round(this.#viewport.w || fbo.width)));
    const vpH = Math.max(1, Math.min(fbo.height, Math.round(this.#viewport.h || fbo.height)));
    gl.viewport(vpX, vpY, vpW, vpH);
    const zNear = Number.isFinite(this.#viewport.zNear)
      ? Math.max(0, Math.min(1, this.#viewport.zNear))
      : 0;
    const zFar = Number.isFinite(this.#viewport.zFar)
      ? Math.max(0, Math.min(1, this.#viewport.zFar))
      : 1;
    gl.depthRange(zNear, zFar);

    if (this.#scissor.active) {
      gl.enable(gl.SCISSOR_TEST);
      gl.scissor(
        Math.max(0, this.#scissor.x),
        Math.max(0, this.#scissor.y),
        Math.max(0, this.#scissor.w),
        Math.max(0, this.#scissor.h),
      );
    } else {
      gl.disable(gl.SCISSOR_TEST);
    }

    // Culling (frontFace flipped because vertex shaders invert gl_Position.y to match WebGPU top-left FBOs)
    if (ps.cullMode === 1) {
      gl.enable(gl.CULL_FACE);
      gl.cullFace(gl.FRONT);
    } else if (ps.cullMode === 2) {
      gl.enable(gl.CULL_FACE);
      gl.cullFace(gl.BACK);
    } else {
      gl.disable(gl.CULL_FACE);
    }
    gl.frontFace(ps.frontFace === 1 ? gl.CCW : gl.CW);

    // Depth test
    if (ps.depthTest !== 0 && fbo.hasDepth) {
      gl.enable(gl.DEPTH_TEST);
      gl.depthFunc(mapCompareFunc(gl, ps.depthFunc));
    } else {
      gl.disable(gl.DEPTH_TEST);
    }
    gl.depthMask(ps.depthTest !== 0 && ps.depthWrite !== 0 && fbo.hasDepth);
    if (ps.stencil !== 0 && fbo.hasStencil) {
      gl.enable(gl.STENCIL_TEST);
      this.#applyStencilFace(gl, gl.FRONT, ps, 1, 7);
      this.#applyStencilFace(gl, gl.BACK, ps, 4, 16);
      gl.stencilMask((ps.stencilMasks >>> 8) & 0xff);
    } else {
      gl.disable(gl.STENCIL_TEST);
    }
    if (ps.depthBias !== 0 || ps.depthBiasSlope !== 0) {
      gl.enable(gl.POLYGON_OFFSET_FILL);
      gl.polygonOffset(ps.depthBiasSlope, ps.depthBias);
    } else {
      gl.disable(gl.POLYGON_OFFSET_FILL);
    }

    // Blend
    if (ps.blendEnable !== 0) {
      gl.enable(gl.BLEND);
      gl.blendFuncSeparate(
        mapBlendFactor(gl, ps.blendSrcRgb),
        mapBlendFactor(gl, ps.blendDstRgb),
        mapBlendFactor(gl, ps.blendSrcA),
        mapBlendFactor(gl, ps.blendDstA),
      );
      gl.blendEquationSeparate(mapBlendOp(gl, ps.blendOpRgb), mapBlendOp(gl, ps.blendOpA));
    } else {
      gl.disable(gl.BLEND);
    }

    // Color write mask
    let m = ps.colorWriteMask & 0xf;
    if (ps.perRtWriteMask) {
      let activeMask = 0;
      for (let i = 0; i < fbo.colorCount; i += 1) {
        if ((drawColorMask & (1 << i)) !== 0) {
          activeMask |= (ps.colorWriteMask >>> (i * 4)) & 0xf;
        }
      }
      m = activeMask;
    }
    gl.colorMask((m & 1) !== 0, (m & 2) !== 0, (m & 4) !== 0, (m & 8) !== 0);
  }

  #bindResourcesForProgram(
    gl: WebGL2RenderingContext,
    prog: GlProgramEntry,
    fbo: GlFramebufferEntry,
  ): void {
    // 1. Bind UBOs
    for (const ub of prog.uniformBindings) {
      const minBytes = alignUp(Math.max(16, ub.minBytes), 16);
      const binding = this.#lookupBufferBinding([ub.stage], ub.guestSlot);
      const pool = binding ? this.#pools.get(binding.poolId) : undefined;
      const poolBuf = pool ? this.#ensurePoolBuffer(gl, pool) : null;

      if (!binding || !pool || !poolBuf || binding.offset >= pool.allocatedSize) {
        if (this.#dummyUniformBuffer) {
          gl.bindBufferRange(
            gl.UNIFORM_BUFFER,
            ub.glBinding,
            this.#dummyUniformBuffer,
            0,
            Math.min(DUMMY_UNIFORM_BYTES, minBytes),
          );
        }
        continue;
      }

      const avail = pool.allocatedSize - binding.offset;
      const rawSize = binding.size > 0 ? Math.min(binding.size, avail) : avail;
      const desiredSize = Math.min(
        MAX_UNIFORM_BINDING_BYTES,
        Math.max(alignUp(rawSize, 16), minBytes),
      );

      if (binding.offset % this.#uboAlign === 0 && desiredSize <= avail) {
        gl.bindBufferRange(gl.UNIFORM_BUFFER, ub.glBinding, poolBuf, binding.offset, desiredSize);
      } else {
        const stagedOff = this.#stageUnalignedUniform(
          gl,
          poolBuf,
          pool.allocatedSize,
          binding.offset,
          rawSize,
          desiredSize,
        );
        if (this.#uniformStagingBuffer) {
          gl.bindBufferRange(
            gl.UNIFORM_BUFFER,
            ub.glBinding,
            this.#uniformStagingBuffer,
            stagedOff,
            desiredSize,
          );
        }
      }
    }

    // 2. Bind textures & samplers
    let copiedFeedbackIds: Set<number> | null = null;
    for (const tb of prog.textureBindings) {
      gl.activeTexture(gl.TEXTURE0 + tb.unit);
      const binding = this.#lookupTextureSamplerBinding(tb.stages, tb.slot);
      const tex = binding ? this.#textures.get(binding.texId) : undefined;

      const wantedTarget =
        tb.samplerType === 'samplerCube' || tb.samplerType === 'samplerCubeShadow'
          ? gl.TEXTURE_CUBE_MAP
          : tb.samplerType === 'sampler3D' ||
              tb.samplerType === 'isampler3D' ||
              tb.samplerType === 'usampler3D'
            ? gl.TEXTURE_3D
            : tb.samplerType === 'sampler2DArray' ||
                tb.samplerType === 'isampler2DArray' ||
                tb.samplerType === 'usampler2DArray' ||
                tb.samplerType === 'sampler2DArrayShadow'
              ? gl.TEXTURE_2D_ARRAY
              : gl.TEXTURE_2D;

      const isDepthSampledAsColor =
        tex !== undefined &&
        tex.spec.isDepth &&
        !tb.isDepth &&
        tex.glTarget === gl.TEXTURE_2D &&
        wantedTarget === gl.TEXTURE_2D;
      if (tex && tex.glTarget === wantedTarget && (tex.spec.isDepth === tb.isDepth || isDepthSampledAsColor)) {
        const isColorFeedback = !tex.spec.isDepth && fbo.colorTexIds.includes(tex.id);
        const isDepthFeedback =
          tex.spec.isDepth && fbo.depthTexId === tex.id && fbo.depthProxy === null;
        if (isColorFeedback) {
          if (
            wantedTarget === gl.TEXTURE_2D &&
            this.#copySrcFbo &&
            this.#copyDstFbo &&
            typeof gl.blitFramebuffer === 'function'
          ) {
            if (!copiedFeedbackIds) {
              copiedFeedbackIds = new Set();
            }
            if (!copiedFeedbackIds.has(tex.id)) {
              if (!tex.feedbackCopy) {
                const fbTex = gl.createTexture();
                if (fbTex) {
                  gl.bindTexture(gl.TEXTURE_2D, fbTex);
                  gl.texStorage2D(gl.TEXTURE_2D, 1, tex.spec.internalFormat, tex.width, tex.height);
                  const filter = tex.spec.isInteger ? gl.NEAREST : gl.LINEAR;
                  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, filter);
                  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, filter);
                  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
                  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
                  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAX_LEVEL, 0);
                  gl.bindTexture(gl.TEXTURE_2D, null);
                  tex.feedbackCopy = fbTex;
                }
              }
              if (tex.feedbackCopy) {
                gl.bindFramebuffer(gl.READ_FRAMEBUFFER, this.#copySrcFbo);
                gl.framebufferTexture2D(
                  gl.READ_FRAMEBUFFER,
                  gl.COLOR_ATTACHMENT0,
                  gl.TEXTURE_2D,
                  tex.texture,
                  0,
                );
                gl.bindFramebuffer(gl.DRAW_FRAMEBUFFER, this.#copyDstFbo);
                gl.framebufferTexture2D(
                  gl.DRAW_FRAMEBUFFER,
                  gl.COLOR_ATTACHMENT0,
                  gl.TEXTURE_2D,
                  tex.feedbackCopy,
                  0,
                );
                gl.disable(gl.SCISSOR_TEST);
                gl.blitFramebuffer(
                  0,
                  0,
                  tex.width,
                  tex.height,
                  0,
                  0,
                  tex.width,
                  tex.height,
                  gl.COLOR_BUFFER_BIT,
                  gl.NEAREST,
                );
                gl.bindFramebuffer(gl.FRAMEBUFFER, fbo.fbo);
                if (this.#scissor.active) {
                  gl.enable(gl.SCISSOR_TEST);
                }
                copiedFeedbackIds.add(tex.id);
              }
            }
            gl.bindTexture(gl.TEXTURE_2D, tex.feedbackCopy ?? this.#dummyTexture2D);
          } else {
            gl.bindTexture(wantedTarget, this.#dummyTexture2D);
          }
        } else if (isDepthFeedback) {
          gl.bindTexture(wantedTarget, this.#dummyDepthTexture2D);
        } else {
          gl.bindTexture(wantedTarget, tex.texture);
        }
      } else if (
        tex &&
        wantedTarget === gl.TEXTURE_2D_ARRAY &&
        tex.glTarget === gl.TEXTURE_2D &&
        tex.spec.isDepth === tb.isDepth &&
        !tex.spec.isDepth &&
        tex.spec.renderable &&
        this.#copySrcFbo &&
        this.#copyDstFbo &&
        typeof gl.blitFramebuffer === 'function' &&
        typeof gl.framebufferTextureLayer === 'function'
      ) {
        // Shaders such as Horizon's nn::font/ui2d glyph shader sample 1-layer 2D textures
        // (e.g. the 1024x6144 font atlas) through a sampler2DArray uniform. WebGL2 forbids
        // binding GL_TEXTURE_2D to sampler2DArray, so mirror into a 1-layer TEXTURE_2D_ARRAY
        // proxy via GPU-to-GPU blit whenever the source texture's content generation changes.
        if (!tex.array2dProxy) {
          const proxy = gl.createTexture();
          if (proxy) {
            gl.bindTexture(gl.TEXTURE_2D_ARRAY, proxy);
            gl.texStorage3D(
              gl.TEXTURE_2D_ARRAY,
              1,
              tex.spec.internalFormat,
              tex.width,
              tex.height,
              1,
            );
            const filter = tex.spec.isInteger ? gl.NEAREST : gl.LINEAR;
            gl.texParameteri(gl.TEXTURE_2D_ARRAY, gl.TEXTURE_MIN_FILTER, filter);
            gl.texParameteri(gl.TEXTURE_2D_ARRAY, gl.TEXTURE_MAG_FILTER, filter);
            gl.texParameteri(gl.TEXTURE_2D_ARRAY, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
            gl.texParameteri(gl.TEXTURE_2D_ARRAY, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
            gl.texParameteri(gl.TEXTURE_2D_ARRAY, gl.TEXTURE_MAX_LEVEL, 0);
            gl.bindTexture(gl.TEXTURE_2D_ARRAY, null);
            tex.array2dProxy = proxy;
            tex.array2dProxySyncedGen = -1;
          }
        }
        if (tex.array2dProxy && tex.array2dProxySyncedGen !== tex.contentGen) {
          gl.bindFramebuffer(gl.READ_FRAMEBUFFER, this.#copySrcFbo);
          gl.framebufferTexture2D(
            gl.READ_FRAMEBUFFER,
            gl.COLOR_ATTACHMENT0,
            gl.TEXTURE_2D,
            tex.texture,
            0,
          );
          gl.bindFramebuffer(gl.DRAW_FRAMEBUFFER, this.#copyDstFbo);
          gl.framebufferTextureLayer(
            gl.DRAW_FRAMEBUFFER,
            gl.COLOR_ATTACHMENT0,
            tex.array2dProxy,
            0,
            0,
          );
          gl.disable(gl.SCISSOR_TEST);
          gl.blitFramebuffer(
            0,
            0,
            tex.width,
            tex.height,
            0,
            0,
            tex.width,
            tex.height,
            gl.COLOR_BUFFER_BIT,
            gl.NEAREST,
          );
          gl.bindFramebuffer(gl.FRAMEBUFFER, fbo.fbo);
          if (this.#scissor.active) {
            gl.enable(gl.SCISSOR_TEST);
          }
          tex.array2dProxySyncedGen = tex.contentGen;
        }
        gl.bindTexture(gl.TEXTURE_2D_ARRAY, tex.array2dProxy ?? this.#dummyTexture2DArray);
      } else {
        const dummy =
          wantedTarget === gl.TEXTURE_CUBE_MAP
            ? this.#dummyTextureCube
            : wantedTarget === gl.TEXTURE_3D
              ? this.#dummyTexture3D
              : wantedTarget === gl.TEXTURE_2D_ARRAY
                ? this.#dummyTexture2DArray
                : tb.isDepth
                  ? this.#dummyDepthTexture2D
                  : this.#dummyTexture2D;
        gl.bindTexture(wantedTarget, dummy);
      }

      const sampEntry = binding ? this.#samplers.get(binding.samplerId) : undefined;
      if (isDepthSampledAsColor) {
        // WebGL2 depth textures sampled without comparison require NEAREST filtering.
        gl.bindSampler(tb.unit, this.#ssboSampler ?? this.#defaultSampler);
      } else if (sampEntry && sampEntry.isComparison === tb.isDepth) {
        gl.bindSampler(tb.unit, sampEntry.sampler);
      } else {
        gl.bindSampler(
          tb.unit,
          tb.isDepth ? this.#dummyComparisonSampler : this.#defaultSampler,
        );
      }
    }

    // 3. Bind read-only storage buffers backed by R32UI textures
    for (const rb of prog.readStorageBindings) {
      gl.activeTexture(gl.TEXTURE0 + rb.unit);
      const ssboTex = this.#bindReadStorageAsTexture(gl, rb);
      gl.bindTexture(gl.TEXTURE_2D, ssboTex ?? this.#dummySsboTexture);
      gl.bindSampler(rb.unit, this.#ssboSampler);
    }
  }

  #bindVertexAttributes(
    gl: WebGL2RenderingContext,
    vsInputs: readonly GlslStageVarInfo[],
    baseVertex: number,
  ): void {
    gl.bindVertexArray(this.#drawVao);

    const nextEnabled = new Set<number>();
    const attribByLoc = new Map<number, VertexAttribDesc>();
    for (const a of this.#vertexAttribs) {
      attribByLoc.set(a.location, a);
    }

    for (const inp of vsInputs) {
      const loc = inp.location;
      if (loc >= this.#maxVertexAttribs) continue;

      const desc = attribByLoc.get(loc);
      const vb = desc ? this.#vertexBuffers.get(desc.stream) : undefined;
      const pool = vb ? this.#pools.get(vb.poolId) : undefined;
      const buf = pool ? this.#ensurePoolBuffer(gl, pool) : null;

      if (!desc || !vb || !pool || !buf) {
        gl.disableVertexAttribArray(loc);
        if (inp.glslType.startsWith('uvec') || inp.glslType === 'uint') {
          gl.vertexAttribI4ui(loc, 0, 0, 0, 1);
        } else if (inp.glslType.startsWith('ivec') || inp.glslType === 'int') {
          gl.vertexAttribI4i(loc, 0, 0, 0, 1);
        } else {
          gl.vertexAttrib4f(loc, 0, 0, 0, 1);
        }
        continue;
      }

      const streamDesc = this.#vertexStreams[desc.stream];
      const stride = streamDesc ? streamDesc.stride : 0;
      const divisor = streamDesc ? streamDesc.divisor : 0;
      const fmt = mapVertexAttribFormat(gl, desc.format);
      const byteOffset = Math.max(
        0,
        vb.offset + desc.offset + (divisor === 0 ? baseVertex * stride : 0),
      );

      gl.bindBuffer(gl.ARRAY_BUFFER, buf);
      gl.enableVertexAttribArray(loc);
      nextEnabled.add(loc);

      const shaderExpectsInt =
        inp.glslType === 'int' ||
        inp.glslType === 'uint' ||
        inp.glslType.startsWith('ivec') ||
        inp.glslType.startsWith('uvec');
      if (fmt.integer && shaderExpectsInt) {
        gl.vertexAttribIPointer(loc, fmt.size, fmt.type, stride, byteOffset);
      } else {
        gl.vertexAttribPointer(loc, fmt.size, fmt.type, fmt.normalized, stride, byteOffset);
      }
      gl.vertexAttribDivisor(loc, divisor);
    }

    for (const prevLoc of this.#enabledAttribs) {
      if (!nextEnabled.has(prevLoc)) {
        gl.disableVertexAttribArray(prevLoc);
        gl.vertexAttribDivisor(prevLoc, 0);
      }
    }
    this.#enabledAttribs = nextEnabled;
  }

  #executeDrawArrays(
    gl: WebGL2RenderingContext,
    topology: GpuTopology,
    first: number,
    count: number,
    instanceCount: number,
  ): void {
    if (count === 0) return;
    const vs = this.#shaders.get(this.#pipelineState.vsId);
    const fs = this.#shaders.get(this.#pipelineState.fsId);
    if (!vs || vs.failed || !fs || fs.failed) return;

    const fbo = this.#ensureFramebuffer(gl);
    if (!fbo) return;

    const prog = this.#getOrCreateProgram(gl, vs, fs);
    if (!prog || !prog.program) return;

    gl.useProgram(prog.program);
    this.#applyPipelineState(gl, fbo, prog.fsOutputMask);
    this.#bindResourcesForProgram(gl, prog, fbo);
    this.#bindVertexAttributes(gl, prog.vsInputs, 0);

    const mode = mapTopology(gl, topology);
    if (instanceCount > 1) {
      gl.drawArraysInstanced(mode, first, count, instanceCount);
    } else {
      gl.drawArrays(mode, first, count);
    }
    this.#markFboColorTexturesModified(fbo);
    this.#drawsCurrentFrame += 1;
    this.#totalDraws += 1;
  }

  #ensureIndexStagingBuffer(
    gl: WebGL2RenderingContext,
    idxPool: GlPoolEntry,
    offset: number,
    byteLen: number,
  ): WebGLBuffer | null {
    if (byteLen <= 0) return null;
    if (!this.#indexStagingBuffer) {
      this.#indexStagingBuffer = gl.createBuffer();
      this.#indexStagingSize = 0;
    }
    if (!this.#indexStagingBuffer) return null;

    let srcSlice: Uint8Array | null = null;
    if (idxPool.cpuShadow && offset + byteLen <= idxPool.cpuShadow.byteLength) {
      srcSlice = idxPool.cpuShadow.subarray(offset, offset + byteLen);
    } else if (
      this.#currentGuestRam &&
      idxPool.guestRamOffset + offset + byteLen <= this.#currentGuestRam.byteLength
    ) {
      srcSlice = this.#currentGuestRam.subarray(
        idxPool.guestRamOffset + offset,
        idxPool.guestRamOffset + offset + byteLen,
      );
    } else if (idxPool.cpuShadow && offset < idxPool.cpuShadow.byteLength) {
      srcSlice = idxPool.cpuShadow.subarray(offset);
    }
    if (!srcSlice) return null;

    if (this.#indexUploadScratch.byteLength < byteLen) {
      this.#indexUploadScratch = new Uint8Array(Math.max(byteLen, 65536));
    }
    const upload = this.#indexUploadScratch.subarray(0, byteLen);
    const copyLen = Math.min(srcSlice.byteLength, byteLen);
    upload.set(srcSlice.subarray(0, copyLen), 0);
    if (copyLen < byteLen) {
      upload.fill(0, copyLen, byteLen);
    }

    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, this.#indexStagingBuffer);
    if (byteLen > this.#indexStagingSize) {
      const nextCap = Math.max(65536, 1 << Math.ceil(Math.log2(byteLen)));
      gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, nextCap, gl.DYNAMIC_DRAW);
      this.#indexStagingSize = nextCap;
    }
    gl.bufferSubData(gl.ELEMENT_ARRAY_BUFFER, 0, upload);
    return this.#indexStagingBuffer;
  }

  #executeDrawElements(
    gl: WebGL2RenderingContext,
    topology: GpuTopology,
    indexType: GpuIndexType,
    count: number,
    baseVertex: number,
    instanceCount: number,
    indexOffset: number,
  ): void {
    if (count === 0 || !this.#indexBuffer) return;
    const idxPool = this.#pools.get(this.#indexBuffer.poolId);
    const idxBuf = idxPool ? this.#ensurePoolBuffer(gl, idxPool) : null;
    if (!idxPool || !idxBuf) return;

    const vs = this.#shaders.get(this.#pipelineState.vsId);
    const fs = this.#shaders.get(this.#pipelineState.fsId);
    if (!vs || vs.failed || !fs || fs.failed) return;

    const fbo = this.#ensureFramebuffer(gl);
    if (!fbo) return;

    const prog = this.#getOrCreateProgram(gl, vs, fs);
    if (!prog || !prog.program) return;

    const glIdxType =
      indexType === GpuIndexType.Uint32
        ? gl.UNSIGNED_INT
        : indexType === GpuIndexType.Uint8
          ? gl.UNSIGNED_BYTE
          : gl.UNSIGNED_SHORT;
    const elemBytes =
      indexType === GpuIndexType.Uint32 ? 4 : indexType === GpuIndexType.Uint8 ? 1 : 2;
    const totalOffset = this.#indexBuffer.offset + indexOffset;
    if (totalOffset < 0 || totalOffset >= idxPool.allocatedSize) return;

    const indexBytes = count * elemBytes;
    const stagedIdxBuf = this.#ensureIndexStagingBuffer(gl, idxPool, totalOffset, indexBytes);
    if (!stagedIdxBuf) return;

    gl.useProgram(prog.program);
    this.#applyPipelineState(gl, fbo, prog.fsOutputMask);
    this.#bindResourcesForProgram(gl, prog, fbo);
    this.#bindVertexAttributes(gl, prog.vsInputs, baseVertex);
    // Dedicated ELEMENT_ARRAY_BUFFER-only staging buffer avoids WebGL2 target-mismatch INVALID_OPERATION
    // when vertex, uniform, and index data share a single NVN memory pool.
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, stagedIdxBuf);

    const mode = mapTopology(gl, topology);
    if (instanceCount > 1) {
      gl.drawElementsInstanced(mode, count, glIdxType, 0, instanceCount);
    } else {
      gl.drawElements(mode, count, glIdxType, 0);
    }
    this.#markFboColorTexturesModified(fbo);
    this.#drawsCurrentFrame += 1;
    this.#totalDraws += 1;
  }

  #markFboColorTexturesModified(fbo: GlFramebufferEntry): void {
    for (let i = 0; i < fbo.colorTexIds.length; i += 1) {
      const tid = fbo.colorTexIds[i];
      if (tid) {
        const t = this.#textures.get(tid);
        if (t && t.array2dProxy) {
          t.contentGen += 1;
        }
      }
    }
  }

  #resolveSlotPresentTexture(
    gl: WebGL2RenderingContext,
    slotId: string | null,
  ): { slot: GlProcessSlot; src: GlTextureEntry } | null {
    if (!slotId) {
      return null;
    }
    const slot = this.#slots.get(slotId);
    if (!slot || slot.lastPresentedTexId === 0) {
      return null;
    }
    const src = slot.textures.get(slot.lastPresentedTexId);
    if (!src || src.spec.isDepth || src.glTarget !== gl.TEXTURE_2D) {
      return null;
    }
    return { slot, src };
  }

  #blitSlotToDefaultFbo(
    gl: WebGL2RenderingContext,
    slot: GlProcessSlot,
    src: GlTextureEntry,
  ): void {
    const cropX = slot.lastPresentedCropX;
    const cropY = slot.lastPresentedCropY;
    const cropW = slot.lastPresentedCropW;
    const cropH = slot.lastPresentedCropH;
    const flipY = slot.lastPresentedFlipY;
    const u0 = cropW > 0 ? cropX / src.width : 0;
    const v0 = cropH > 0 ? cropY / src.height : 0;
    const uw = cropW > 0 ? cropW / src.width : 1;
    const vh = cropH > 0 ? cropH / src.height : 1;

    if (this.#blitUvRectLoc !== null) {
      gl.uniform4f(this.#blitUvRectLoc, u0, flipY ? v0 + vh : v0, uw, flipY ? -vh : vh);
    }
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, src.texture);
    gl.bindSampler(0, this.#defaultSampler);
    if (this.#blitTexLoc !== null) {
      gl.uniform1i(this.#blitTexLoc, 0);
    }
    if (this.#blitEncodeSrgbLoc !== null) {
      gl.uniform1i(this.#blitEncodeSrgbLoc, src.spec.isSrgb ? 1 : 0);
    }
    gl.drawArrays(gl.TRIANGLES, 0, 3);
  }

  #compositeToCanvas(gl: WebGL2RenderingContext): boolean {
    if (!this.#blitProgram) {
      return false;
    }
    const fg = this.#resolveSlotPresentTexture(gl, this.#foregroundSlotId);
    const partial =
      this.#partialVisible &&
      this.#partialSlotId !== null &&
      this.#partialSlotId !== this.#foregroundSlotId
        ? this.#resolveSlotPresentTexture(gl, this.#partialSlotId)
        : null;
    const ov =
      this.#overlayVisible &&
      this.#overlaySlotId !== null &&
      this.#overlaySlotId !== this.#foregroundSlotId &&
      this.#overlaySlotId !== this.#partialSlotId
        ? this.#resolveSlotPresentTexture(gl, this.#overlaySlotId)
        : null;
    if (!fg && !partial && !ov) {
      return false;
    }

    const canvasW = Math.max(1, gl.drawingBufferWidth || this.#canvas.width || 1280);
    const canvasH = Math.max(1, gl.drawingBufferHeight || this.#canvas.height || 720);

    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    this.#fboDirty = true;
    gl.disable(gl.SCISSOR_TEST);
    gl.disable(gl.DEPTH_TEST);
    gl.disable(gl.STENCIL_TEST);
    gl.disable(gl.CULL_FACE);
    gl.disable(gl.BLEND);
    gl.colorMask(true, true, true, true);
    gl.viewport(0, 0, canvasW, canvasH);
    gl.clearColor(0.04, 0.05, 0.06, 1.0);
    gl.clear(gl.COLOR_BUFFER_BIT);

    gl.useProgram(this.#blitProgram);
    gl.bindVertexArray(this.#blitVao);

    if (fg) {
      this.#blitSlotToDefaultFbo(gl, fg.slot, fg.src);
    }
    if (partial) {
      gl.enable(gl.BLEND);
      gl.blendFuncSeparate(gl.ONE, gl.ONE_MINUS_SRC_ALPHA, gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
      gl.blendEquationSeparate(gl.FUNC_ADD, gl.FUNC_ADD);
      this.#blitSlotToDefaultFbo(gl, partial.slot, partial.src);
      gl.disable(gl.BLEND);
    }
    if (ov) {
      gl.enable(gl.BLEND);
      // Horizon's vi display controller composites layers as premultiplied alpha.
      gl.blendFuncSeparate(gl.ONE, gl.ONE_MINUS_SRC_ALPHA, gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
      gl.blendEquationSeparate(gl.FUNC_ADD, gl.FUNC_ADD);
      this.#blitSlotToDefaultFbo(gl, ov.slot, ov.src);
      gl.disable(gl.BLEND);
    }

    gl.bindVertexArray(null);
    return true;
  }

  #presentTexture(
    gl: WebGL2RenderingContext,
    texId: number,
    cropX: number,
    cropY: number,
    cropW: number,
    cropH: number,
    flipY: boolean,
  ): void {
    const src = this.#textures.get(texId);
    if (!src || src.spec.isDepth || src.glTarget !== gl.TEXTURE_2D || !this.#blitProgram) {
      return;
    }

    const activeSlot = this.#ensureActiveSlotRegistered();
    activeSlot.lastPresentedTexId = texId;
    activeSlot.lastPresentedFlipY = flipY;
    activeSlot.lastPresentedCropX = cropX;
    activeSlot.lastPresentedCropY = cropY;
    activeSlot.lastPresentedCropW = cropW;
    activeSlot.lastPresentedCropH = cropH;

    const isForeground = this.#activeSlotId === this.#foregroundSlotId;
    const isVisiblePartial =
      this.#partialVisible &&
      this.#partialSlotId !== null &&
      this.#activeSlotId === this.#partialSlotId;
    const isVisibleOverlay =
      this.#overlayVisible &&
      this.#overlaySlotId !== null &&
      this.#activeSlotId === this.#overlaySlotId;
    if (!isForeground && !isVisiblePartial && !isVisibleOverlay) {
      return;
    }

    if (!this.#compositeToCanvas(gl)) {
      return;
    }

    this.#frameCount += 1;
    this.#drawsLastFrame = this.#drawsCurrentFrame;
    this.#drawsCurrentFrame = 0;
  }

  blitExternalVideoFrame(
    dstTexId: number,
    frame: VideoFrame,
    crop: VideoCropRect,
    dstWidth: number,
    dstHeight: number,
  ): boolean {
    const gl = this.#gl;
    const dstTex = this.#textures.get(dstTexId);
    if (!gl || !dstTex || dstTex.spec.isDepth || dstTex.spec.isStencil || dstTex.glTarget !== gl.TEXTURE_2D) {
      return false;
    }

    const srcW = Math.max(1, frame.displayWidth || frame.codedWidth || 1);
    const srcH = Math.max(1, frame.displayHeight || frame.codedHeight || 1);
    const cropX = Math.max(0, Math.min(crop.x, srcW));
    const cropY = Math.max(0, Math.min(crop.y, srcH));
    const cropW = crop.width > 0 ? Math.min(crop.width, srcW - cropX) : srcW;
    const cropH = crop.height > 0 ? Math.min(crop.height, srcH - cropY) : srcH;

    try {
      const fullUnscaled =
        cropX === 0 &&
        cropY === 0 &&
        cropW === srcW &&
        cropH === srcH &&
        srcW === dstTex.width &&
        srcH === dstTex.height;

      if (fullUnscaled) {
        gl.bindTexture(gl.TEXTURE_2D, dstTex.texture);
        gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, gl.RGBA, gl.UNSIGNED_BYTE, frame);
        gl.bindTexture(gl.TEXTURE_2D, null);
        return true;
      }

      if (!this.#videoTempTex || !this.#videoFbo || !this.#blitProgram) {
        return false;
      }

      gl.bindTexture(gl.TEXTURE_2D, this.#videoTempTex);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, frame);

      gl.bindFramebuffer(gl.FRAMEBUFFER, this.#videoFbo);
      gl.framebufferTexture2D(
        gl.FRAMEBUFFER,
        gl.COLOR_ATTACHMENT0,
        gl.TEXTURE_2D,
        dstTex.texture,
        0,
      );
      gl.drawBuffers([gl.COLOR_ATTACHMENT0]);
      const vpW = Math.max(1, Math.min(dstWidth || dstTex.width, dstTex.width));
      const vpH = Math.max(1, Math.min(dstHeight || dstTex.height, dstTex.height));
      gl.disable(gl.SCISSOR_TEST);
      gl.disable(gl.DEPTH_TEST);
      gl.disable(gl.STENCIL_TEST);
      gl.disable(gl.CULL_FACE);
      gl.disable(gl.BLEND);
      gl.colorMask(true, true, true, true);
      gl.viewport(0, 0, vpW, vpH);

      gl.useProgram(this.#blitProgram);
      if (this.#blitUvRectLoc !== null) {
        // Flip Y into top-left FBO storage so row 0 matches WebGPU video blit orientation
        gl.uniform4f(
          this.#blitUvRectLoc,
          cropX / srcW,
          (cropY + cropH) / srcH,
          cropW / srcW,
          -cropH / srcH,
        );
      }
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, this.#videoTempTex);
      gl.bindSampler(0, this.#defaultSampler);
      if (this.#blitTexLoc !== null) {
        gl.uniform1i(this.#blitTexLoc, 0);
      }
      if (this.#blitEncodeSrgbLoc !== null) {
        gl.uniform1i(this.#blitEncodeSrgbLoc, 0);
      }
      gl.bindVertexArray(this.#blitVao);
      gl.drawArrays(gl.TRIANGLES, 0, 3);
      gl.bindVertexArray(null);
      gl.bindFramebuffer(gl.FRAMEBUFFER, null);
      this.#fboDirty = true;
      return true;
    } catch {
      return false;
    }
  }

  async readbackTexture(
    slotId: string,
    texId: number,
    x: number,
    y: number,
    width: number,
    height: number,
    mipLevel: number,
    arrayLayer: number,
  ): Promise<Uint8Array | null> {
    const gl = this.#gl;
    if (!gl || this.#contextLost || width <= 0 || height <= 0) {
      return null;
    }
    const texMap =
      slotId === this.#activeSlotId ? this.#textures : this.#slots.get(slotId)?.textures;
    const tex = texMap?.get(texId);
    if (!tex || tex.spec.isDepth || tex.spec.isStencil) {
      return null;
    }

    const clampedMip = Math.max(0, Math.min(mipLevel | 0, tex.levels - 1));
    const clampedLayer = Math.max(0, Math.min(arrayLayer | 0, Math.max(1, tex.layers) - 1));
    const mipW = Math.max(1, tex.width >> clampedMip);
    const mipH = Math.max(1, tex.height >> clampedMip);
    const rx = Math.max(0, Math.min(x | 0, mipW - 1));
    const ry = Math.max(0, Math.min(y | 0, mipH - 1));
    const rw = Math.max(1, Math.min(width | 0, mipW - rx));
    const rh = Math.max(1, Math.min(height | 0, mipH - ry));

    const fbo = this.#copySrcFbo ?? gl.createFramebuffer();
    const ownsFbo = fbo !== this.#copySrcFbo;
    if (!fbo) {
      return null;
    }

    try {
      gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
      if (tex.glTarget === gl.TEXTURE_2D) {
        gl.framebufferTexture2D(
          gl.FRAMEBUFFER,
          gl.COLOR_ATTACHMENT0,
          gl.TEXTURE_2D,
          tex.texture,
          clampedMip,
        );
      } else if (tex.glTarget === gl.TEXTURE_2D_ARRAY || tex.glTarget === gl.TEXTURE_3D) {
        gl.framebufferTextureLayer(
          gl.FRAMEBUFFER,
          gl.COLOR_ATTACHMENT0,
          tex.texture,
          clampedMip,
          clampedLayer,
        );
      } else if (tex.glTarget === gl.TEXTURE_CUBE_MAP) {
        gl.framebufferTexture2D(
          gl.FRAMEBUFFER,
          gl.COLOR_ATTACHMENT0,
          gl.TEXTURE_CUBE_MAP_POSITIVE_X + Math.min(5, clampedLayer),
          tex.texture,
          clampedMip,
        );
      } else {
        return null;
      }

      if (gl.checkFramebufferStatus(gl.FRAMEBUFFER) !== gl.FRAMEBUFFER_COMPLETE) {
        return null;
      }

      const rgba = new Uint8Array(rw * rh * 4);
      gl.pixelStorei(gl.PACK_ALIGNMENT, 1);
      gl.readBuffer(gl.COLOR_ATTACHMENT0);
      gl.readPixels(rx, ry, rw, rh, gl.RGBA, gl.UNSIGNED_BYTE, rgba);
      gl.pixelStorei(gl.PACK_ALIGNMENT, 4);

      if (tex.spec.isBgraSwizzle) {
        for (let i = 0; i + 3 < rgba.byteLength; i += 4) {
          const tmp = rgba[i]!;
          rgba[i] = rgba[i + 2]!;
          rgba[i + 2] = tmp;
        }
      }

      if (
        tex.guestFormat === GpuFormat.R8Unorm ||
        tex.guestFormat === GpuFormat.R8Snorm
      ) {
        const out = new Uint8Array(rw * rh);
        for (let i = 0; i < out.byteLength; i += 1) {
          out[i] = rgba[i * 4]!;
        }
        return out;
      }
      if (
        tex.guestFormat === GpuFormat.RG8Unorm ||
        tex.guestFormat === GpuFormat.RG8Snorm
      ) {
        const out = new Uint8Array(rw * rh * 2);
        for (let i = 0, j = 0; j < out.byteLength; i += 4, j += 2) {
          out[j] = rgba[i]!;
          out[j + 1] = rgba[i + 1]!;
        }
        return out;
      }

      return rgba;
    } catch {
      return null;
    } finally {
      try {
        gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, null, 0);
      } catch {
        // Ignore detach errors.
      }
      if (ownsFbo) {
        gl.deleteFramebuffer(fbo);
      }
      gl.bindFramebuffer(gl.FRAMEBUFFER, null);
      this.#fboDirty = true;
    }
  }

  runSelfTest(phaseRadians = 0): GpuExecutorStats {
    const ram = this.#selfTestRam;
    const verts = new Float32Array(ram.buffer, 0, 15);
    const radius = 0.62;
    const aspect = 720 / 1280;
    const colors: ReadonlyArray<[number, number, number]> = [
      [0.95, 0.39, 0.31],
      [0.24, 0.84, 0.55],
      [0.95, 0.72, 0.29],
    ];

    for (let i = 0; i < 3; i += 1) {
      const angle = phaseRadians + (Math.PI * 2 * i) / 3 + Math.PI / 2;
      const base = i * 5;
      verts[base] = Math.cos(angle) * radius * aspect;
      verts[base + 1] = Math.sin(angle) * radius;
      verts[base + 2] = colors[i]![0];
      verts[base + 3] = colors[i]![1];
      verts[base + 4] = colors[i]![2];
    }

    const builder = new GpuCmdStreamBuilder(4096, true);
    if (!this.#selfTestInitialized) {
      builder
        .createBufferPool(1, 0n, 1024n, 0)
        .createTexture({
          texId: 1,
          poolId: 1,
          poolOffset: 0n,
          width: 1280,
          height: 720,
          format: GpuFormat.RGBA8Unorm,
          target: GpuTextureTarget.Tex2D,
        })
        .createShaderModule(1, GpuShaderStage.Vertex, SELF_TEST_VS_WGSL)
        .createShaderModule(2, GpuShaderStage.Fragment, SELF_TEST_FS_WGSL);
      this.#selfTestInitialized = true;
    } else {
      builder.uploadBufferData(1, 0n, 64n, 0n);
    }

    builder
      .setRenderTargets([1], 0, 1280, 720)
      .setViewport(0, 0, 1280, 720, 0, 1)
      .setScissor(0, 0, 1280, 720)
      .setVertexFormat(
        [
          { location: 0, stream: 0, offset: 0, format: GpuFormat.RG32Float },
          { location: 1, stream: 0, offset: 8, format: GpuFormat.Unknown },
        ],
        [{ stride: 20, divisor: 0 }],
      )
      .setPipelineState({
        vsId: 1,
        fsId: 2,
        topology: GpuTopology.TriangleList,
        cullMode: 0,
        frontFace: 0,
        colorWriteMask: 0xf,
      })
      .bindBuffer(GpuCmdOp.BindVertexBuffer, 0, 0, 1, 0n, 60n)
      .clearColor(0, 0.055, 0.063, 0.075, 1.0)
      .drawArrays(GpuTopology.TriangleList, 0, 3, 0, 1)
      .present(1, 0, 0, 1280, 720, 1)
      .signalSync(1, BigInt(this.#frameCount + 1));

    const stream = builder.finish();
    this.executeStream(stream.buffer, ram, stream.byteOffset, stream.byteLength);
    return this.getStats();
  }

  resetGuestResources(): void {
    this.#saveActiveSlot();
    const gl = this.#gl;
    for (const slot of this.#slots.values()) {
      this.#destroySlotGlResources(gl, slot);
    }
    if (gl && this.#copyBufferScratch) {
      gl.deleteBuffer(this.#copyBufferScratch);
    }
    this.#copyBufferScratch = null;
    this.#copyBufferScratchSize = 0;
    if (gl && this.#uniformStagingBuffer) {
      gl.deleteBuffer(this.#uniformStagingBuffer);
    }
    this.#uniformStagingBuffer = null;
    this.#uniformStagingCapacity = 0;
    if (gl && this.#indexStagingBuffer) {
      gl.deleteBuffer(this.#indexStagingBuffer);
    }
    this.#indexStagingBuffer = null;
    this.#indexStagingSize = 0;
    if (gl) {
      for (const backing of this.#ssboBackingTextures.values()) {
        gl.deleteTexture(backing.texture);
      }
    }
    this.#ssboBackingTextures.clear();
    this.#ssboUploadScratch = new Uint32Array(0);
    this.#uploadScratch = new Uint8Array(0);
    this.#texUploadScratch = new Uint8Array(0);
    this.#indexUploadScratch = new Uint8Array(0);
    this.#currentGuestRam = null;
    this.#slots.clear();
    const defaultSlot = this.#createEmptySlot('default');
    this.#slots.set('default', defaultSlot);
    this.#loadSlot(defaultSlot);
    this.#foregroundSlotId = 'default';
    this.#partialSlotId = null;
    this.#partialVisible = false;
    this.#overlaySlotId = null;
    this.#overlayVisible = false;
    this.#activeFbo = null;
    this.#fboDirty = true;
    this.#uniformStagingCursor = 0;
    this.#reportedComputeWarn = false;
    this.#selfTestInitialized = false;
    if (gl && !this.#contextLost) {
      gl.bindFramebuffer(gl.FRAMEBUFFER, null);
      gl.disable(gl.SCISSOR_TEST);
      gl.colorMask(true, true, true, true);
      gl.clearColor(0.04, 0.05, 0.06, 1.0);
      gl.clear(gl.COLOR_BUFFER_BIT);
    }
  }

  async capturePresentedFrameRgba(
    slotId: string,
    width = 1280,
    height = 720,
  ): Promise<Uint8Array | null> {
    const gl = this.#gl;
    if (!gl || this.#contextLost || !this.#blitProgram || width <= 0 || height <= 0) {
      return null;
    }
    if (slotId === this.#activeSlotId) {
      this.#saveActiveSlot();
    }
    const resolved = this.#resolveSlotPresentTexture(gl, slotId);
    if (!resolved) {
      return null;
    }
    const tex = gl.createTexture();
    const fbo = gl.createFramebuffer();
    if (!tex || !fbo) {
      if (tex) gl.deleteTexture(tex);
      if (fbo) gl.deleteFramebuffer(fbo);
      return null;
    }
    try {
      gl.bindTexture(gl.TEXTURE_2D, tex);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, width, height, 0, gl.RGBA, gl.UNSIGNED_BYTE, null);
      gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
      gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, tex, 0);
      if (gl.checkFramebufferStatus(gl.FRAMEBUFFER) !== gl.FRAMEBUFFER_COMPLETE) {
        return null;
      }
      gl.disable(gl.SCISSOR_TEST);
      gl.disable(gl.DEPTH_TEST);
      gl.disable(gl.STENCIL_TEST);
      gl.disable(gl.CULL_FACE);
      gl.disable(gl.BLEND);
      gl.colorMask(true, true, true, true);
      gl.viewport(0, 0, width, height);
      gl.useProgram(this.#blitProgram);
      gl.bindVertexArray(this.#blitVao);
      const savedFlip = resolved.slot.lastPresentedFlipY;
      resolved.slot.lastPresentedFlipY = !savedFlip;
      this.#blitSlotToDefaultFbo(gl, resolved.slot, resolved.src);
      resolved.slot.lastPresentedFlipY = savedFlip;
      gl.bindVertexArray(null);
      const out = new Uint8Array(width * height * 4);
      gl.pixelStorei(gl.PACK_ALIGNMENT, 1);
      gl.readBuffer(gl.COLOR_ATTACHMENT0);
      gl.readPixels(0, 0, width, height, gl.RGBA, gl.UNSIGNED_BYTE, out);
      gl.pixelStorei(gl.PACK_ALIGNMENT, 4);
      // Force opaque alpha on display captures (qlaunch uses RT destination alpha as a UI clip mask).
      for (let i = 3; i < out.byteLength; i += 4) {
        out[i] = 255;
      }
      return out;
    } catch {
      return null;
    } finally {
      gl.bindFramebuffer(gl.FRAMEBUFFER, null);
      this.#fboDirty = true;
      gl.deleteFramebuffer(fbo);
      gl.deleteTexture(tex);
    }
  }

  destroy(): void {
    this.resetGuestResources();
    const gl = this.#gl;
    if (gl) {
      if (this.#blitProgram) gl.deleteProgram(this.#blitProgram);
      if (this.#blitVao) gl.deleteVertexArray(this.#blitVao);
      if (this.#drawVao) gl.deleteVertexArray(this.#drawVao);
      if (this.#indexStagingBuffer) gl.deleteBuffer(this.#indexStagingBuffer);
      this.#indexStagingBuffer = null;
      this.#indexStagingSize = 0;
      if (this.#copyBufferScratch) gl.deleteBuffer(this.#copyBufferScratch);
      this.#copyBufferScratch = null;
      this.#copyBufferScratchSize = 0;
      if (this.#dummyTexture2D) gl.deleteTexture(this.#dummyTexture2D);
      if (this.#dummyDepthTexture2D) gl.deleteTexture(this.#dummyDepthTexture2D);
      if (this.#dummyTextureCube) gl.deleteTexture(this.#dummyTextureCube);
      if (this.#dummyTexture2DArray) gl.deleteTexture(this.#dummyTexture2DArray);
      if (this.#dummyTexture3D) gl.deleteTexture(this.#dummyTexture3D);
      if (this.#dummySsboTexture) gl.deleteTexture(this.#dummySsboTexture);
      if (this.#dummyUniformBuffer) gl.deleteBuffer(this.#dummyUniformBuffer);
      if (this.#uniformStagingBuffer) gl.deleteBuffer(this.#uniformStagingBuffer);
      if (this.#defaultSampler) gl.deleteSampler(this.#defaultSampler);
      if (this.#dummyComparisonSampler) gl.deleteSampler(this.#dummyComparisonSampler);
      if (this.#ssboSampler) gl.deleteSampler(this.#ssboSampler);
      if (this.#copySrcFbo) gl.deleteFramebuffer(this.#copySrcFbo);
      if (this.#copyDstFbo) gl.deleteFramebuffer(this.#copyDstFbo);
      if (this.#videoFbo) gl.deleteFramebuffer(this.#videoFbo);
      if (this.#videoTempTex) gl.deleteTexture(this.#videoTempTex);
    }

    if (
      this.#contextLostHandler &&
      typeof this.#canvas.removeEventListener === 'function'
    ) {
      this.#canvas.removeEventListener('webglcontextlost', this.#contextLostHandler);
      this.#contextLostHandler = null;
    }

    this.#blitProgram = null;
    this.#blitUvRectLoc = null;
    this.#blitTexLoc = null;
    this.#blitVao = null;
    this.#drawVao = null;
    this.#dummyTexture2D = null;
    this.#dummyDepthTexture2D = null;
    this.#dummyTextureCube = null;
    this.#dummyTexture2DArray = null;
    this.#dummyTexture3D = null;
    this.#dummySsboTexture = null;
    this.#dummyUniformBuffer = null;
    this.#uniformStagingBuffer = null;
    this.#uniformStagingCapacity = 0;
    this.#uniformStagingCursor = 0;
    this.#defaultSampler = null;
    this.#dummyComparisonSampler = null;
    this.#ssboSampler = null;
    this.#copySrcFbo = null;
    this.#copyDstFbo = null;
    this.#videoFbo = null;
    this.#videoTempTex = null;
    this.#enabledAttribs.clear();
    this.#uploadScratch = new Uint8Array(0);
    this.#texUploadScratch = new Uint8Array(0);
    this.#currentGuestRam = null;
    this.#bcnEncoder = null;
    this.#gl = null;
  }
}
