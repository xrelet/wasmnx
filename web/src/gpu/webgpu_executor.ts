import {
  GPU_CMD_OFFSETS,
  GPU_CMD_SIZES,
  GpuCmdOp,
  GpuCmdStreamBuilder,
  GpuCmdStreamReader,
  GpuFormat,
  GpuIndexType,
  GpuShaderStage,
  GpuTextureTarget,
  GpuTopology,
  getGpuFormatInfo,
  gpuFormatToVertexFormat,
  gpuTopologyToWebGpu,
  type StreamPacketCursor,
} from './gpu_cmd_types';
import { convert16BitToRgba8, deswizzleTegraBlockLinear } from './tegra_swizzle';

export interface GpuExecutorStats {
  initialized: boolean;
  adapterDescription: string;
  canvasFormat: string;
  supportsBc: boolean;
  supportsAstc: boolean;
  frameCount: number;
  drawsLastFrame: number;
  totalDraws: number;
  packetsLastStream: number;
  bufferPools: number;
  textures: number;
  samplers: number;
  shaders: number;
  renderPipelines: number;
  computePipelines: number;
  lastError: string | null;
}

export interface GpuSyncCallback {
  (syncId: number, value: bigint): void;
}

export interface VideoCropRect {
  x: number;
  y: number;
  width: number;
  height: number;
}

interface PoolEntry {
  id: number;
  buffer: GPUBuffer;
  guestRamOffset: number;
  size: number;
  flags: number;
}

interface TextureEntry {
  id: number;
  texture: GPUTexture;
  view: GPUTextureView;
  width: number;
  height: number;
  depth: number;
  levels: number;
  layers: number;
  guestFormat: GpuFormat;
  webgpuFormat: GPUTextureFormat;
  target: GpuTextureTarget;
  isDepth: boolean;
  isStencil: boolean;
}

interface ShaderEntry {
  id: number;
  stage: GpuShaderStage;
  module: GPUShaderModule;
  wgsl: string;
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
}

interface RenderTargetState {
  colorCount: number;
  colorTexIds: number[];
  depthTexId: number;
  width: number;
  height: number;
}

interface PendingClearColor {
  r: number;
  g: number;
  b: number;
  a: number;
}

interface PendingClearDepth {
  depth: number;
  stencil: number;
  mask: number;
}

const BLIT_WGSL = /* wgsl */ `
struct BlitParams {
  uv_rect: vec4<f32>,
};

@group(0) @binding(0) var<uniform> params: BlitParams;
@group(0) @binding(1) var src_tex: texture_2d<f32>;
@group(0) @binding(2) var src_sampler: sampler;

struct VsOut {
  @builtin(position) pos: vec4<f32>,
  @location(0) uv: vec2<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> VsOut {
  var positions = array<vec2<f32>, 3>(
    vec2<f32>(-1.0, -1.0),
    vec2<f32>(3.0, -1.0),
    vec2<f32>(-1.0, 3.0),
  );
  var uvs = array<vec2<f32>, 3>(
    vec2<f32>(0.0, 1.0),
    vec2<f32>(2.0, 1.0),
    vec2<f32>(0.0, -1.0),
  );
  var out: VsOut;
  out.pos = vec4<f32>(positions[vid], 0.0, 1.0);
  out.uv = params.uv_rect.xy + uvs[vid] * params.uv_rect.zw;
  return out;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
  return textureSample(src_tex, src_sampler, clamp(in.uv, vec2<f32>(0.0), vec2<f32>(1.0)));
}
`;

const EXTERNAL_VIDEO_BLIT_WGSL = /* wgsl */ `
struct VideoBlitParams {
  uv_rect: vec4<f32>,
};

@group(0) @binding(0) var<uniform> params: VideoBlitParams;
@group(0) @binding(1) var src_video: texture_external;
@group(0) @binding(2) var src_sampler: sampler;

struct VsOut {
  @builtin(position) pos: vec4<f32>,
  @location(0) uv: vec2<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> VsOut {
  var positions = array<vec2<f32>, 3>(
    vec2<f32>(-1.0, -1.0),
    vec2<f32>(3.0, -1.0),
    vec2<f32>(-1.0, 3.0),
  );
  var uvs = array<vec2<f32>, 3>(
    vec2<f32>(0.0, 1.0),
    vec2<f32>(2.0, 1.0),
    vec2<f32>(0.0, -1.0),
  );
  var out: VsOut;
  out.pos = vec4<f32>(positions[vid], 0.0, 1.0);
  out.uv = params.uv_rect.xy + uvs[vid] * params.uv_rect.zw;
  return out;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
  return textureSampleBaseClampToEdge(src_video, src_sampler, in.uv);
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

const COMPARE_FUNCS: readonly GPUCompareFunction[] = [
  'never',
  'less',
  'equal',
  'less-equal',
  'greater',
  'not-equal',
  'greater-equal',
  'always',
];

const BLEND_FACTORS: readonly GPUBlendFactor[] = [
  'zero',
  'one',
  'src',
  'one-minus-src',
  'src-alpha',
  'one-minus-src-alpha',
  'dst-alpha',
  'one-minus-dst-alpha',
  'dst',
  'one-minus-dst',
  'src-alpha-saturated',
  'constant',
  'one-minus-constant',
];

const BLEND_OPS: readonly GPUBlendOperation[] = [
  'add',
  'subtract',
  'reverse-subtract',
  'min',
  'max',
];

const ADDRESS_MODES: readonly GPUAddressMode[] = [
  'repeat',
  'mirror-repeat',
  'clamp-to-edge',
];

function mapCompareFunc(code: number): GPUCompareFunction {
  return COMPARE_FUNCS[code] ?? 'less';
}

function mapBlendFactor(code: number): GPUBlendFactor {
  return BLEND_FACTORS[code] ?? 'one';
}

function mapBlendOp(code: number): GPUBlendOperation {
  return BLEND_OPS[code] ?? 'add';
}

function mapAddressMode(code: number): GPUAddressMode {
  return ADDRESS_MODES[code] ?? 'clamp-to-edge';
}

function toSafeNumber(value: bigint): number {
  return Number(value);
}

export class WebGpuExecutor {
  #canvas: HTMLCanvasElement;
  #context: GPUCanvasContext | null = null;
  #device: GPUDevice | null = null;
  #canvasFormat: GPUTextureFormat = 'bgra8unorm';
  #adapterDescription = 'Uninitialized';
  #supportsBc = false;
  #supportsAstc = false;
  #lastError: string | null = null;

  #pools = new Map<number, PoolEntry>();
  #textures = new Map<number, TextureEntry>();
  #samplers = new Map<number, GPUSampler>();
  #shaders = new Map<number, ShaderEntry>();
  #renderPipelines = new Map<string, GPURenderPipeline>();
  #computePipelines = new Map<number, GPUComputePipeline>();
  #bindGroupCache = new Map<string, GPUBindGroup>();

  #defaultSampler: GPUSampler | null = null;
  #blitPipeline: GPURenderPipeline | null = null;
  #blitUniformBuffer: GPUBuffer | null = null;
  #blitSampler: GPUSampler | null = null;
  #blitParamsScratch = new Float32Array(4);
  #videoBlitModule: GPUShaderModule | null = null;
  #videoBlitUniformBuffer: GPUBuffer | null = null;
  #videoBlitPipelines = new Map<GPUTextureFormat, GPURenderPipeline>();
  #videoBlitParamsScratch = new Float32Array(4);
  #uploadScratch = new Uint8Array(0);
  #textDecoder = new TextDecoder('utf-8');

  #rtState: RenderTargetState = {
    colorCount: 0,
    colorTexIds: [0, 0, 0, 0, 0, 0, 0, 0],
    depthTexId: 0,
    width: 1280,
    height: 720,
  };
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
  };

  #vertexAttribs: VertexAttribDesc[] = [];
  #vertexStreams: VertexStreamDesc[] = [];
  #vertexBuffers = new Map<number, BufferBinding>();
  #indexBuffer: (BufferBinding & { indexType: GpuIndexType }) | null = null;
  #uniformBuffers = new Map<number, BufferBinding>();
  #storageBuffers = new Map<number, BufferBinding>();
  #textureSamplers = new Map<number, TextureSamplerBinding>();

  #pendingColorClears = new Map<number, PendingClearColor>();
  #pendingDepthClear: PendingClearDepth | null = null;
  #activeEncoder: GPUCommandEncoder | null = null;
  #activePass: GPURenderPassEncoder | null = null;
  #activePassTargetKey = '';
  #boundPipelineKey = '';
  #encoderHasCommands = false;

  #frameCount = 0;
  #drawsCurrentFrame = 0;
  #drawsLastFrame = 0;
  #totalDraws = 0;
  #packetsLastStream = 0;
  #syncCallback: GpuSyncCallback | null = null;

  #selfTestInitialized = false;
  #selfTestRam = new Uint8Array(64 * 1024);

  constructor(canvas: HTMLCanvasElement, onSync?: GpuSyncCallback) {
    this.#canvas = canvas;
    this.#syncCallback = onSync ?? null;
  }

  async initialize(): Promise<GpuExecutorStats> {
    if (!('gpu' in navigator) || !navigator.gpu) {
      this.#lastError = 'WebGPU is not available in this browser.';
      throw new Error(this.#lastError);
    }

    const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
    if (!adapter) {
      this.#lastError = 'No WebGPU graphics adapter was returned by the browser.';
      throw new Error(this.#lastError);
    }

    this.#supportsBc = adapter.features.has('texture-compression-bc');
    this.#supportsAstc = adapter.features.has('texture-compression-astc');

    const requiredFeatures: GPUFeatureName[] = [];
    if (this.#supportsBc) {
      requiredFeatures.push('texture-compression-bc');
    }
    if (this.#supportsAstc) {
      requiredFeatures.push('texture-compression-astc');
    }

    const device = await adapter.requestDevice({ requiredFeatures });
    device.lost.then((info) => {
      this.#lastError = `WebGPU device lost: ${info.message || info.reason}`;
    });

    const ctx = this.#canvas.getContext('webgpu');
    if (!ctx) {
      this.#lastError = 'Failed to acquire WebGPU canvas context.';
      throw new Error(this.#lastError);
    }

    this.#canvasFormat = navigator.gpu.getPreferredCanvasFormat();
    ctx.configure({
      device,
      format: this.#canvasFormat,
      alphaMode: 'opaque',
    });

    const adapterInfo = adapter.info;
    const parts = [adapterInfo.vendor, adapterInfo.architecture, adapterInfo.description].filter(
      (part) => typeof part === 'string' && part.length > 0,
    );
    this.#adapterDescription = parts.length > 0 ? parts.join(' / ') : 'WebGPU Adapter';

    this.#device = device;
    this.#context = ctx;
    this.#lastError = null;
    this.#initInternalResources(device);
    return this.getStats();
  }

  #initInternalResources(device: GPUDevice): void {
    this.#defaultSampler = device.createSampler({
      minFilter: 'linear',
      magFilter: 'linear',
      mipmapFilter: 'linear',
      addressModeU: 'clamp-to-edge',
      addressModeV: 'clamp-to-edge',
      addressModeW: 'clamp-to-edge',
    });

    this.#blitSampler = device.createSampler({
      minFilter: 'linear',
      magFilter: 'linear',
      addressModeU: 'clamp-to-edge',
      addressModeV: 'clamp-to-edge',
    });

    this.#blitUniformBuffer = device.createBuffer({
      label: 'wasmnx-blit-params',
      size: 16,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });

    this.#videoBlitUniformBuffer = device.createBuffer({
      label: 'wasmnx-video-blit-params',
      size: 16,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });

    this.#videoBlitModule = device.createShaderModule({
      label: 'wasmnx-external-video-blit',
      code: EXTERNAL_VIDEO_BLIT_WGSL,
    });

    const blitModule = device.createShaderModule({
      label: 'wasmnx-present-blit',
      code: BLIT_WGSL,
    });

    this.#blitPipeline = device.createRenderPipeline({
      label: 'wasmnx-present-blit-pipeline',
      layout: 'auto',
      vertex: {
        module: blitModule,
        entryPoint: 'vs_main',
      },
      fragment: {
        module: blitModule,
        entryPoint: 'fs_main',
        targets: [{ format: this.#canvasFormat }],
      },
      primitive: {
        topology: 'triangle-list',
      },
    });
  }

  get isReady(): boolean {
    return this.#device !== null && this.#context !== null;
  }

  getStats(): GpuExecutorStats {
    return {
      initialized: this.isReady,
      adapterDescription: this.#adapterDescription,
      canvasFormat: this.#canvasFormat,
      supportsBc: this.#supportsBc,
      supportsAstc: this.#supportsAstc,
      frameCount: this.#frameCount,
      drawsLastFrame: this.#drawsLastFrame,
      totalDraws: this.#totalDraws,
      packetsLastStream: this.#packetsLastStream,
      bufferPools: this.#pools.size,
      textures: this.#textures.size,
      samplers: this.#samplers.size,
      shaders: this.#shaders.size,
      renderPipelines: this.#renderPipelines.size,
      computePipelines: this.#computePipelines.size,
      lastError: this.#lastError,
    };
  }

  executeStream(
    streamBuffer: ArrayBufferLike,
    guestRam: Uint8Array,
    byteOffset = 0,
    byteLength = streamBuffer.byteLength - byteOffset,
  ): number {
    const device = this.#device;
    if (!device) {
      throw new Error('WebGpuExecutor is not initialized.');
    }

    const reader = new GpuCmdStreamReader(streamBuffer, byteOffset, byteLength);
    const view = reader.view;
    const cursor: StreamPacketCursor = { op: GpuCmdOp.Nop, flags: 0, byteSize: 0, offset: 0 };

    this.#activeEncoder = device.createCommandEncoder({ label: 'wasmnx-stream' });
    this.#activePass = null;
    this.#activePassTargetKey = '';
    this.#boundPipelineKey = '';
    this.#encoderHasCommands = false;

    try {
      while (reader.next(cursor)) {
        this.#dispatchPacket(device, view, guestRam, cursor);
      }
      this.#flushPendingClears(device);
      this.#endActiveRenderPass();
      device.queue.submit([this.#activeEncoder.finish()]);
    } finally {
      this.#activePass = null;
      this.#activeEncoder = null;
      this.#encoderHasCommands = false;
    }

    this.#packetsLastStream = reader.packetCount;
    return reader.packetCount;
  }

  #dispatchPacket(
    device: GPUDevice,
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
        const alignedSize = Math.max(256, Math.ceil(rawSize / 4) * 4);

        const existing = this.#pools.get(poolId);
        if (existing) {
          existing.buffer.destroy();
          this.#bindGroupCache.clear();
        }

        const buffer = device.createBuffer({
          label: `pool-${poolId}`,
          size: alignedSize,
          usage:
            GPUBufferUsage.VERTEX |
            GPUBufferUsage.INDEX |
            GPUBufferUsage.UNIFORM |
            GPUBufferUsage.STORAGE |
            GPUBufferUsage.COPY_SRC |
            GPUBufferUsage.COPY_DST,
        });

        if (rawSize > 0 && guestRamOffset + rawSize <= guestRam.byteLength) {
          const uploadBytes = Math.min(rawSize, alignedSize) & ~3;
          if (uploadBytes > 0) {
            this.#writeBufferFromGuestRam(device, buffer, 0, guestRam, guestRamOffset, uploadBytes);
          }
        }

        this.#pools.set(poolId, {
          id: poolId,
          buffer,
          guestRamOffset,
          size: alignedSize,
          flags,
        });
        return;
      }

      case GpuCmdOp.DestroyBufferPool: {
        const poolId = view.getUint32(base + GPU_CMD_OFFSETS.DestroyBufferPool.poolId, true);
        const entry = this.#pools.get(poolId);
        if (entry) {
          entry.buffer.destroy();
          this.#pools.delete(poolId);
          this.#bindGroupCache.clear();
        }
        return;
      }

      case GpuCmdOp.UploadBufferData: {
        this.#flushEncoderBeforeQueueWrite(device);
        const o = GPU_CMD_OFFSETS.UploadBufferData;
        const poolId = view.getUint32(base + o.poolId, true);
        const poolOffset = toSafeNumber(view.getBigUint64(base + o.offset, true));
        const size = toSafeNumber(view.getBigUint64(base + o.size, true));
        const ramOffset = toSafeNumber(view.getBigUint64(base + o.guestRamOffset, true));
        const pool = this.#pools.get(poolId);
        if (!pool || size <= 0 || ramOffset + size > guestRam.byteLength) {
          return;
        }
        const copyLen = Math.min(size, pool.size - poolOffset) & ~3;
        if (copyLen > 0) {
          this.#writeBufferFromGuestRam(device, pool.buffer, poolOffset, guestRam, ramOffset, copyLen);
        }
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

        const existing = this.#textures.get(texId);
        if (existing) {
          existing.texture.destroy();
          this.#bindGroupCache.clear();
        }

        const fmtInfo = getGpuFormatInfo(guestFormat);
        const unsupportedCompressed =
          (fmtInfo.requiresFeature === 'texture-compression-bc' && !this.#supportsBc) ||
          (fmtInfo.requiresFeature === 'texture-compression-astc' && !this.#supportsAstc);
        const webgpuFormat: GPUTextureFormat = unsupportedCompressed
          ? 'rgba8unorm'
          : fmtInfo.webgpuFormat;

        const dimension: GPUTextureDimension =
          target === GpuTextureTarget.Tex1D
            ? '1d'
            : target === GpuTextureTarget.Tex3D
              ? '3d'
              : '2d';
        const depthOrArrayLayers =
          target === GpuTextureTarget.Tex3D
            ? depth
            : target === GpuTextureTarget.TexCube
              ? Math.max(6, layers)
              : layers;

        const isCompressed = !unsupportedCompressed && fmtInfo.requiresFeature !== undefined;
        let usage =
          GPUTextureUsage.TEXTURE_BINDING |
          GPUTextureUsage.COPY_DST |
          GPUTextureUsage.COPY_SRC;
        if (!isCompressed) {
          usage |= GPUTextureUsage.RENDER_ATTACHMENT;
        }

        const texture = device.createTexture({
          label: `tex-${texId}`,
          size: { width, height, depthOrArrayLayers },
          mipLevelCount: levels,
          dimension,
          format: webgpuFormat,
          usage,
        });

        const viewDimension: GPUTextureViewDimension =
          target === GpuTextureTarget.Tex1D
            ? '1d'
            : target === GpuTextureTarget.Tex3D
              ? '3d'
              : target === GpuTextureTarget.TexCube
                ? 'cube'
                : target === GpuTextureTarget.Tex2DArray
                  ? '2d-array'
                  : target === GpuTextureTarget.TexCubeArray
                    ? 'cube-array'
                    : '2d';

        this.#textures.set(texId, {
          id: texId,
          texture,
          view: texture.createView({ dimension: viewDimension }),
          width,
          height,
          depth,
          levels,
          layers: depthOrArrayLayers,
          guestFormat,
          webgpuFormat,
          target,
          isDepth: fmtInfo.isDepth,
          isStencil: fmtInfo.isStencil,
        });
        return;
      }

      case GpuCmdOp.DestroyTexture: {
        const texId = view.getUint32(base + GPU_CMD_OFFSETS.DestroyTexture.texId, true);
        const entry = this.#textures.get(texId);
        if (entry) {
          entry.texture.destroy();
          this.#textures.delete(texId);
          this.#bindGroupCache.clear();
        }
        return;
      }

      case GpuCmdOp.UploadTexture: {
        this.#flushEncoderBeforeQueueWrite(device);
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
        if (!tex || byteSize <= 0 || ramOffset + byteSize > guestRam.byteLength) {
          return;
        }

        const mipW = Math.max(1, tex.width >> mipLevel);
        const mipH = Math.max(1, tex.height >> mipLevel);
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

        if (fmtInfo.softwareConvert) {
          data = convert16BitToRgba8(data, mipW * mipH, fmtInfo.softwareConvert);
          bytesPerRow = mipW * 4;
        }

        const uploadBytes = new Uint8Array(data.byteLength);
        uploadBytes.set(data);
        device.queue.writeTexture(
          { texture: tex.texture, mipLevel, origin: { x: 0, y: 0, z: arrayLayer } },
          uploadBytes,
          { bytesPerRow, rowsPerImage: blocksY },
          { width: mipW, height: mipH, depthOrArrayLayers: 1 },
        );
        return;
      }

      case GpuCmdOp.CreateSampler: {
        const o = GPU_CMD_OFFSETS.CreateSampler;
        const samplerId = view.getUint32(base + o.samplerId, true);
        const minFilter = view.getUint32(base + o.minFilter, true) === 0 ? 'nearest' : 'linear';
        const magFilter = view.getUint32(base + o.magFilter, true) === 0 ? 'nearest' : 'linear';
        const wrapS = mapAddressMode(view.getUint32(base + o.wrapS, true));
        const wrapT = mapAddressMode(view.getUint32(base + o.wrapT, true));
        const wrapR = mapAddressMode(view.getUint32(base + o.wrapR, true));
        const lodMin = Math.max(0, view.getFloat32(base + o.lodMin, true));
        const lodMax = Math.max(lodMin, view.getFloat32(base + o.lodMax, true));
        const maxAniso = Math.min(16, Math.max(1, Math.round(view.getFloat32(base + o.maxAniso, true))));
        const compareMode = view.getUint32(base + o.compareMode, true);
        const compareFunc = view.getUint32(base + o.compareFunc, true);
        const mipFilter =
          pkt.byteSize >= GPU_CMD_SIZES.CreateSampler && view.getUint32(base + o.mipFilter, true) === 0
            ? 'nearest'
            : 'linear';

        const desc: GPUSamplerDescriptor = {
          label: `sampler-${samplerId}`,
          minFilter,
          magFilter,
          mipmapFilter: mipFilter,
          addressModeU: wrapS,
          addressModeV: wrapT,
          addressModeW: wrapR,
          lodMinClamp: lodMin,
          lodMaxClamp: lodMax,
          maxAnisotropy: minFilter === 'linear' && magFilter === 'linear' ? maxAniso : 1,
        };
        if (compareMode !== 0) {
          desc.compare = mapCompareFunc(compareFunc);
        }

        this.#samplers.set(samplerId, device.createSampler(desc));
        this.#bindGroupCache.clear();
        return;
      }

      case GpuCmdOp.DestroySampler: {
        const samplerId = view.getUint32(base + GPU_CMD_OFFSETS.DestroySampler.samplerId, true);
        this.#samplers.delete(samplerId);
        this.#bindGroupCache.clear();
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
        const wgsl = this.#textDecoder.decode(wgslCopy);

        const module = device.createShaderModule({
          label: `shader-${shaderId}-s${stage}`,
          code: wgsl,
        });

        this.#shaders.set(shaderId, { id: shaderId, stage, module, wgsl });
        this.#renderPipelines.clear();
        this.#computePipelines.delete(shaderId);
        this.#bindGroupCache.clear();
        return;
      }

      case GpuCmdOp.SetRenderTargets: {
        const o = GPU_CMD_OFFSETS.SetRenderTargets;
        const colorCount = Math.min(8, view.getUint32(base + o.colorCount, true));
        const depthTexId = view.getUint32(base + o.depthTexId, true);
        const width = view.getUint32(base + o.width, true);
        const height = view.getUint32(base + o.height, true);
        const colorTexIds = [0, 0, 0, 0, 0, 0, 0, 0];
        for (let i = 0; i < colorCount; i += 1) {
          colorTexIds[i] = view.getUint32(base + o.colorTexIds + i * 4, true);
        }

        const nextKey = this.#buildRenderTargetKey(colorCount, colorTexIds, depthTexId);
        if (nextKey !== this.#activePassTargetKey) {
          this.#endActiveRenderPass();
        }

        this.#rtState = { colorCount, colorTexIds, depthTexId, width, height };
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
        if (this.#activePass) {
          this.#applyViewport(this.#activePass);
        }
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
        if (this.#activePass) {
          this.#applyScissor(this.#activePass);
        }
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

      case GpuCmdOp.ClearColor: {
        this.#endActiveRenderPass();
        const o = GPU_CMD_OFFSETS.ClearColor;
        const rtIndex = view.getUint32(base + o.rtIndex, true);
        this.#pendingColorClears.set(rtIndex, {
          r: view.getFloat32(base + o.r, true),
          g: view.getFloat32(base + o.g, true),
          b: view.getFloat32(base + o.b, true),
          a: view.getFloat32(base + o.a, true),
        });
        return;
      }

      case GpuCmdOp.ClearDepthStencil: {
        this.#endActiveRenderPass();
        const o = GPU_CMD_OFFSETS.ClearDepthStencil;
        this.#pendingDepthClear = {
          depth: view.getFloat32(base + o.depth, true),
          stencil: view.getUint32(base + o.stencil, true),
          mask: view.getUint32(base + o.mask, true),
        };
        return;
      }

      case GpuCmdOp.DrawArrays: {
        const o = GPU_CMD_OFFSETS.DrawArrays;
        const topology = view.getUint32(base + o.topology, true) as GpuTopology;
        const first = view.getUint32(base + o.first, true);
        const count = view.getUint32(base + o.count, true);
        const baseInstance = view.getUint32(base + o.baseInstance, true);
        const instanceCount = Math.max(1, view.getUint32(base + o.instanceCount, true));
        this.#executeDrawArrays(device, topology, first, count, baseInstance, instanceCount);
        return;
      }

      case GpuCmdOp.DrawElements: {
        const o = GPU_CMD_OFFSETS.DrawElements;
        const topology = view.getUint32(base + o.topology, true) as GpuTopology;
        const indexType = view.getUint32(base + o.indexType, true) as GpuIndexType;
        const count = view.getUint32(base + o.count, true);
        const baseVertex = view.getInt32(base + o.baseVertex, true);
        const baseInstance = view.getUint32(base + o.baseInstance, true);
        const instanceCount = Math.max(1, view.getUint32(base + o.instanceCount, true));
        const indexOffset = toSafeNumber(view.getBigUint64(base + o.indexOffset, true));
        this.#executeDrawElements(
          device,
          topology,
          indexType,
          count,
          baseVertex,
          baseInstance,
          instanceCount,
          indexOffset,
        );
        return;
      }

      case GpuCmdOp.DispatchCompute: {
        this.#endActiveRenderPass();
        const o = GPU_CMD_OFFSETS.DispatchCompute;
        const csId = view.getUint32(base + o.csId, true);
        const groupsX = view.getUint32(base + o.groupsX, true);
        const groupsY = view.getUint32(base + o.groupsY, true);
        const groupsZ = view.getUint32(base + o.groupsZ, true);
        this.#executeDispatchCompute(device, csId, groupsX, groupsY, groupsZ);
        return;
      }

      case GpuCmdOp.CopyBufferToBuffer: {
        this.#endActiveRenderPass();
        const o = GPU_CMD_OFFSETS.CopyBufferToBuffer;
        const srcPool = this.#pools.get(view.getUint32(base + o.srcPool, true));
        const dstPool = this.#pools.get(view.getUint32(base + o.dstPool, true));
        const srcOff = toSafeNumber(view.getBigUint64(base + o.srcOff, true));
        const dstOff = toSafeNumber(view.getBigUint64(base + o.dstOff, true));
        const size = toSafeNumber(view.getBigUint64(base + o.size, true)) & ~3;
        if (srcPool && dstPool && size > 0 && this.#activeEncoder) {
          this.#activeEncoder.copyBufferToBuffer(srcPool.buffer, srcOff, dstPool.buffer, dstOff, size);
          this.#encoderHasCommands = true;
        }
        return;
      }

      case GpuCmdOp.CopyBufferToTexture: {
        this.#endActiveRenderPass();
        const o = GPU_CMD_OFFSETS.CopyBufferToTexture;
        const srcPool = this.#pools.get(view.getUint32(base + o.srcPool, true));
        const dstTex = this.#textures.get(view.getUint32(base + o.dstTex, true));
        if (!srcPool || !dstTex || !this.#activeEncoder) {
          return;
        }
        const srcOff = toSafeNumber(view.getBigUint64(base + o.srcOff, true));
        const x = view.getUint32(base + o.x, true);
        const y = view.getUint32(base + o.y, true);
        const z = view.getUint32(base + o.z, true);
        const w = view.getUint32(base + o.w, true);
        const h = view.getUint32(base + o.h, true);
        const d = Math.max(1, view.getUint32(base + o.d, true));
        const mip = view.getUint32(base + o.mip, true);
        const layer = view.getUint32(base + o.layer, true);
        const fmtInfo = getGpuFormatInfo(dstTex.guestFormat);
        const minBytesPerRow = Math.ceil(w / fmtInfo.blockWidth) * fmtInfo.bytesPerBlock;
        const bytesPerRow =
          pkt.byteSize >= GPU_CMD_SIZES.CopyBufferToTexture
            ? Math.max(256, view.getUint32(base + o.bytesPerRow, true))
            : Math.ceil(minBytesPerRow / 256) * 256;
        const rowsPerImage =
          pkt.byteSize >= GPU_CMD_SIZES.CopyBufferToTexture && view.getUint32(base + o.rowsPerImage, true) > 0
            ? view.getUint32(base + o.rowsPerImage, true)
            : Math.ceil(h / fmtInfo.blockHeight);

        this.#activeEncoder.copyBufferToTexture(
          { buffer: srcPool.buffer, offset: srcOff, bytesPerRow, rowsPerImage },
          { texture: dstTex.texture, mipLevel: mip, origin: { x, y, z: z + layer } },
          { width: w, height: h, depthOrArrayLayers: d },
        );
        this.#encoderHasCommands = true;
        return;
      }

      case GpuCmdOp.CopyTextureToTexture: {
        this.#endActiveRenderPass();
        const o = GPU_CMD_OFFSETS.CopyTextureToTexture;
        const srcTex = this.#textures.get(view.getUint32(base + o.srcTex, true));
        const dstTex = this.#textures.get(view.getUint32(base + o.dstTex, true));
        if (!srcTex || !dstTex || !this.#activeEncoder) {
          return;
        }
        this.#activeEncoder.copyTextureToTexture(
          {
            texture: srcTex.texture,
            mipLevel: view.getUint32(base + o.srcMip, true),
            origin: {
              x: view.getUint32(base + o.srcX, true),
              y: view.getUint32(base + o.srcY, true),
              z: view.getUint32(base + o.srcZ, true) + view.getUint32(base + o.srcLayer, true),
            },
          },
          {
            texture: dstTex.texture,
            mipLevel: view.getUint32(base + o.dstMip, true),
            origin: {
              x: view.getUint32(base + o.dstX, true),
              y: view.getUint32(base + o.dstY, true),
              z: view.getUint32(base + o.dstZ, true) + view.getUint32(base + o.dstLayer, true),
            },
          },
          {
            width: view.getUint32(base + o.w, true),
            height: view.getUint32(base + o.h, true),
            depthOrArrayLayers: Math.max(1, view.getUint32(base + o.d, true)),
          },
        );
        this.#encoderHasCommands = true;
        return;
      }

      case GpuCmdOp.Present: {
        this.#flushPendingClears(device);
        this.#endActiveRenderPass();
        const o = GPU_CMD_OFFSETS.Present;
        const texId = view.getUint32(base + o.texId, true);
        const cropX = view.getInt32(base + o.cropX, true);
        const cropY = view.getInt32(base + o.cropY, true);
        const cropW = view.getInt32(base + o.cropW, true);
        const cropH = view.getInt32(base + o.cropH, true);
        this.#presentTexture(device, texId, cropX, cropY, cropW, cropH);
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

  #buildRenderTargetKey(colorCount: number, colorTexIds: readonly number[], depthTexId: number): string {
    const ids: string[] = [];
    for (let i = 0; i < colorCount; i += 1) {
      ids.push(String(colorTexIds[i] ?? 0));
    }
    return `${ids.join(',')}|d:${depthTexId}`;
  }

  #ensureRenderPass(): GPURenderPassEncoder | null {
    if (this.#activePass) {
      return this.#activePass;
    }
    const encoder = this.#activeEncoder;
    if (!encoder) {
      return null;
    }

    const colorAttachments: Array<GPURenderPassColorAttachment | null> = [];
    for (let i = 0; i < this.#rtState.colorCount; i += 1) {
      const tex = this.#textures.get(this.#rtState.colorTexIds[i] ?? 0);
      if (!tex) {
        colorAttachments.push(null);
        continue;
      }
      const clear = this.#pendingColorClears.get(i);
      colorAttachments.push({
        view: tex.view,
        loadOp: clear ? 'clear' : 'load',
        storeOp: 'store',
        clearValue: clear ? { r: clear.r, g: clear.g, b: clear.b, a: clear.a } : undefined,
      });
    }

    let depthStencilAttachment: GPURenderPassDepthStencilAttachment | undefined;
    if (this.#rtState.depthTexId !== 0) {
      const depthTex = this.#textures.get(this.#rtState.depthTexId);
      if (depthTex && depthTex.isDepth) {
        const clear = this.#pendingDepthClear;
        depthStencilAttachment = {
          view: depthTex.view,
          depthLoadOp: clear && (clear.mask & 1) !== 0 ? 'clear' : 'load',
          depthStoreOp: 'store',
          depthClearValue: clear ? clear.depth : 1.0,
          stencilLoadOp: depthTex.isStencil
            ? clear && (clear.mask & 2) !== 0
              ? 'clear'
              : 'load'
            : undefined,
          stencilStoreOp: depthTex.isStencil ? 'store' : undefined,
          stencilClearValue: depthTex.isStencil && clear ? clear.stencil : undefined,
        };
      }
    }

    if (colorAttachments.length === 0 && !depthStencilAttachment) {
      return null;
    }

    this.#pendingColorClears.clear();
    this.#pendingDepthClear = null;

    const pass = encoder.beginRenderPass({
      colorAttachments,
      depthStencilAttachment,
    });
    this.#encoderHasCommands = true;
    this.#activePass = pass;
    this.#activePassTargetKey = this.#buildRenderTargetKey(
      this.#rtState.colorCount,
      this.#rtState.colorTexIds,
      this.#rtState.depthTexId,
    );
    this.#boundPipelineKey = '';
    this.#applyViewport(pass);
    if (this.#scissor.active) {
      this.#applyScissor(pass);
    }
    return pass;
  }

  #flushPendingClears(_device: GPUDevice): void {
    if (this.#pendingColorClears.size > 0 || this.#pendingDepthClear !== null) {
      this.#ensureRenderPass();
    }
  }

  #endActiveRenderPass(): void {
    if (this.#activePass) {
      this.#activePass.end();
      this.#activePass = null;
      this.#activePassTargetKey = '';
      this.#boundPipelineKey = '';
    }
  }

  #flushEncoderBeforeQueueWrite(device: GPUDevice): void {
    this.#endActiveRenderPass();
    if (this.#activeEncoder && this.#encoderHasCommands) {
      device.queue.submit([this.#activeEncoder.finish()]);
      this.#activeEncoder = device.createCommandEncoder({ label: 'wasmnx-stream' });
      this.#encoderHasCommands = false;
    }
  }

  #applyViewport(pass: GPURenderPassEncoder): void {
    const w = Math.max(1, Math.min(this.#viewport.w, this.#rtState.width));
    const h = Math.max(1, Math.min(this.#viewport.h, this.#rtState.height));
    const x = Math.max(0, Math.min(this.#viewport.x, Math.max(0, this.#rtState.width - w)));
    const y = Math.max(0, Math.min(this.#viewport.y, Math.max(0, this.#rtState.height - h)));
    pass.setViewport(x, y, w, h, Math.max(0, this.#viewport.zNear), Math.min(1, this.#viewport.zFar));
  }

  #applyScissor(pass: GPURenderPassEncoder): void {
    const x = Math.max(0, this.#scissor.x);
    const y = Math.max(0, this.#scissor.y);
    const maxW = Math.max(0, this.#rtState.width - x);
    const maxH = Math.max(0, this.#rtState.height - y);
    const w = Math.max(0, Math.min(this.#scissor.w, maxW));
    const h = Math.max(0, Math.min(this.#scissor.h, maxH));
    if (w > 0 && h > 0) {
      pass.setScissorRect(x, y, w, h);
    }
  }

  #getOrCreateRenderPipeline(device: GPUDevice, topology: GpuTopology): {
    pipeline: GPURenderPipeline;
    key: string;
  } | null {
    const ps = this.#pipelineState;
    const vs = this.#shaders.get(ps.vsId);
    const fs = this.#shaders.get(ps.fsId);
    if (!vs) {
      return null;
    }

    const webgpuTopo = gpuTopologyToWebGpu(topology);
    const colorFormats: GPUTextureFormat[] = [];
    for (let i = 0; i < this.#rtState.colorCount; i += 1) {
      const tex = this.#textures.get(this.#rtState.colorTexIds[i] ?? 0);
      colorFormats.push(tex ? tex.webgpuFormat : 'rgba8unorm');
    }
    const depthTex = this.#rtState.depthTexId !== 0 ? this.#textures.get(this.#rtState.depthTexId) : undefined;
    const depthFormat = depthTex && depthTex.isDepth ? depthTex.webgpuFormat : '';

    const attribSig = this.#vertexAttribs
      .map((a) => `${a.location}:${a.stream}:${a.offset}:${a.format}`)
      .join(';');
    const streamSig = this.#vertexStreams.map((s) => `${s.stride}:${s.divisor}`).join(';');
    const key = [
      ps.vsId,
      ps.fsId,
      webgpuTopo,
      ps.cullMode,
      ps.frontFace,
      ps.depthTest,
      ps.depthWrite,
      ps.depthFunc,
      ps.blendEnable,
      ps.blendSrcRgb,
      ps.blendDstRgb,
      ps.blendOpRgb,
      ps.blendSrcA,
      ps.blendDstA,
      ps.blendOpA,
      ps.colorWriteMask,
      colorFormats.join(','),
      depthFormat,
      attribSig,
      streamSig,
    ].join('|');

    const cached = this.#renderPipelines.get(key);
    if (cached) {
      return { pipeline: cached, key };
    }

    const vertexBuffers: GPUVertexBufferLayout[] = this.#vertexStreams.map((stream, streamIdx) => {
      const attributes: GPUVertexAttribute[] = [];
      for (const attrib of this.#vertexAttribs) {
        if (attrib.stream === streamIdx) {
          attributes.push({
            shaderLocation: attrib.location,
            offset: attrib.offset,
            format: gpuFormatToVertexFormat(attrib.format),
          });
        }
      }
      return {
        arrayStride: stream.stride,
        stepMode: stream.divisor > 0 ? 'instance' : 'vertex',
        attributes,
      };
    });

    const targets: GPUColorTargetState[] = colorFormats.map((format, idx) => {
      const target: GPUColorTargetState = {
        format,
        writeMask: ps.colorWriteMask & 0xf,
      };
      if ((ps.blendEnable & (1 << idx)) !== 0) {
        target.blend = {
          color: {
            srcFactor: mapBlendFactor(ps.blendSrcRgb),
            dstFactor: mapBlendFactor(ps.blendDstRgb),
            operation: mapBlendOp(ps.blendOpRgb),
          },
          alpha: {
            srcFactor: mapBlendFactor(ps.blendSrcA),
            dstFactor: mapBlendFactor(ps.blendDstA),
            operation: mapBlendOp(ps.blendOpA),
          },
        };
      }
      return target;
    });

    const cullMode: GPUCullMode =
      ps.cullMode === 1 ? 'front' : ps.cullMode === 2 ? 'back' : 'none';
    const frontFace: GPUFrontFace = ps.frontFace === 1 ? 'cw' : 'ccw';

    const desc: GPURenderPipelineDescriptor = {
      label: `rp-v${ps.vsId}-f${ps.fsId}`,
      layout: 'auto',
      vertex: {
        module: vs.module,
        entryPoint: 'main',
        buffers: vertexBuffers,
      },
      fragment: fs
        ? {
            module: fs.module,
            entryPoint: 'main',
            targets,
          }
        : undefined,
      primitive: {
        topology: webgpuTopo,
        cullMode,
        frontFace,
      },
    };

    if (depthFormat) {
      desc.depthStencil = {
        format: depthFormat,
        depthWriteEnabled: ps.depthWrite !== 0,
        depthCompare: ps.depthTest !== 0 ? mapCompareFunc(ps.depthFunc) : 'always',
      };
    }

    const pipeline = device.createRenderPipeline(desc);
    this.#renderPipelines.set(key, pipeline);
    return { pipeline, key };
  }

  #bindResourcesForPipeline(
    device: GPUDevice,
    pass: GPURenderPassEncoder | GPUComputePassEncoder,
    pipeline: GPURenderPipeline | GPUComputePipeline,
    pipelineKey: string,
  ): void {
    // @group(0): uniform and storage buffers; @group(1): textures and samplers.
    const group0Entries: GPUBindGroupEntry[] = [];
    const group0KeyParts: string[] = [pipelineKey, 'g0'];

    for (const [key, binding] of this.#uniformBuffers) {
      const pool = this.#pools.get(binding.poolId);
      if (!pool) {
        continue;
      }
      const slot = key & 0xff;
      group0Entries.push({
        binding: slot,
        resource: {
          buffer: pool.buffer,
          offset: binding.offset,
          size: binding.size > 0 ? binding.size : undefined,
        },
      });
      group0KeyParts.push(`u${slot}:${binding.poolId}:${binding.offset}:${binding.size}`);
    }

    for (const [key, binding] of this.#storageBuffers) {
      const pool = this.#pools.get(binding.poolId);
      if (!pool) {
        continue;
      }
      const slot = (key & 0xff) + 16;
      group0Entries.push({
        binding: slot,
        resource: {
          buffer: pool.buffer,
          offset: binding.offset,
          size: binding.size > 0 ? binding.size : undefined,
        },
      });
      group0KeyParts.push(`s${slot}:${binding.poolId}:${binding.offset}:${binding.size}`);
    }

    if (group0Entries.length > 0) {
      try {
        const layout0 = pipeline.getBindGroupLayout(0);
        const cacheKey = group0KeyParts.join('|');
        let bg = this.#bindGroupCache.get(cacheKey);
        if (!bg) {
          bg = device.createBindGroup({ layout: layout0, entries: group0Entries });
          this.#bindGroupCache.set(cacheKey, bg);
        }
        pass.setBindGroup(0, bg);
      } catch {
        // Shader does not reference @group(0).
      }
    }

    const group1Entries: GPUBindGroupEntry[] = [];
    const group1KeyParts: string[] = [pipelineKey, 'g1'];

    for (const [key, binding] of this.#textureSamplers) {
      const tex = this.#textures.get(binding.texId);
      const sampler = this.#samplers.get(binding.samplerId) ?? this.#defaultSampler;
      if (!tex || !sampler) {
        continue;
      }
      const slot = key & 0xff;
      group1Entries.push({ binding: slot * 2, resource: tex.view });
      group1Entries.push({ binding: slot * 2 + 1, resource: sampler });
      group1KeyParts.push(`t${slot}:${binding.texId}:${binding.samplerId}`);
    }

    if (group1Entries.length > 0) {
      try {
        const layout1 = pipeline.getBindGroupLayout(1);
        const cacheKey = group1KeyParts.join('|');
        let bg = this.#bindGroupCache.get(cacheKey);
        if (!bg) {
          bg = device.createBindGroup({ layout: layout1, entries: group1Entries });
          this.#bindGroupCache.set(cacheKey, bg);
        }
        pass.setBindGroup(1, bg);
      } catch {
        // Shader does not reference @group(1).
      }
    }
  }

  #bindVertexBuffers(pass: GPURenderPassEncoder): void {
    for (let slot = 0; slot < this.#vertexStreams.length; slot += 1) {
      const binding = this.#vertexBuffers.get(slot);
      if (!binding) {
        continue;
      }
      const pool = this.#pools.get(binding.poolId);
      if (!pool) {
        continue;
      }
      pass.setVertexBuffer(
        slot,
        pool.buffer,
        binding.offset,
        binding.size > 0 ? binding.size : undefined,
      );
    }
  }

  #executeDrawArrays(
    device: GPUDevice,
    topology: GpuTopology,
    first: number,
    count: number,
    baseInstance: number,
    instanceCount: number,
  ): void {
    if (count === 0) {
      return;
    }
    const pass = this.#ensureRenderPass();
    if (!pass) {
      return;
    }
    const rp = this.#getOrCreateRenderPipeline(device, topology);
    if (!rp) {
      return;
    }
    if (this.#boundPipelineKey !== rp.key) {
      pass.setPipeline(rp.pipeline);
      this.#boundPipelineKey = rp.key;
    }
    this.#bindVertexBuffers(pass);
    this.#bindResourcesForPipeline(device, pass, rp.pipeline, rp.key);
    pass.draw(count, instanceCount, first, baseInstance);
    this.#drawsCurrentFrame += 1;
    this.#totalDraws += 1;
  }

  #executeDrawElements(
    device: GPUDevice,
    topology: GpuTopology,
    indexType: GpuIndexType,
    count: number,
    baseVertex: number,
    baseInstance: number,
    instanceCount: number,
    indexOffset: number,
  ): void {
    if (count === 0 || !this.#indexBuffer) {
      return;
    }
    const pool = this.#pools.get(this.#indexBuffer.poolId);
    if (!pool) {
      return;
    }
    const pass = this.#ensureRenderPass();
    if (!pass) {
      return;
    }
    const rp = this.#getOrCreateRenderPipeline(device, topology);
    if (!rp) {
      return;
    }
    if (this.#boundPipelineKey !== rp.key) {
      pass.setPipeline(rp.pipeline);
      this.#boundPipelineKey = rp.key;
    }
    this.#bindVertexBuffers(pass);
    this.#bindResourcesForPipeline(device, pass, rp.pipeline, rp.key);

    const effectiveType = indexType === GpuIndexType.Uint32 ? 'uint32' : 'uint16';
    const elemSize = effectiveType === 'uint32' ? 4 : 2;
    const totalOffset = this.#indexBuffer.offset + indexOffset;
    pass.setIndexBuffer(pool.buffer, effectiveType, totalOffset);
    pass.drawIndexed(
      count,
      instanceCount,
      0,
      baseVertex,
      baseInstance,
    );
    void elemSize;
    this.#drawsCurrentFrame += 1;
    this.#totalDraws += 1;
  }

  #executeDispatchCompute(
    device: GPUDevice,
    csId: number,
    groupsX: number,
    groupsY: number,
    groupsZ: number,
  ): void {
    const encoder = this.#activeEncoder;
    const cs = this.#shaders.get(csId);
    if (!encoder || !cs || groupsX === 0 || groupsY === 0 || groupsZ === 0) {
      return;
    }
    let pipeline = this.#computePipelines.get(csId);
    if (!pipeline) {
      pipeline = device.createComputePipeline({
        label: `cp-${csId}`,
        layout: 'auto',
        compute: { module: cs.module, entryPoint: 'main' },
      });
      this.#computePipelines.set(csId, pipeline);
    }

    const pass = encoder.beginComputePass();
    this.#encoderHasCommands = true;
    pass.setPipeline(pipeline);
    this.#bindResourcesForPipeline(device, pass, pipeline, `cp-${csId}`);
    pass.dispatchWorkgroups(groupsX, groupsY, groupsZ);
    pass.end();
  }

  #presentTexture(
    device: GPUDevice,
    texId: number,
    cropX: number,
    cropY: number,
    cropW: number,
    cropH: number,
  ): void {
    const ctx = this.#context;
    const encoder = this.#activeEncoder;
    const blitPipeline = this.#blitPipeline;
    const blitUniformBuffer = this.#blitUniformBuffer;
    const blitSampler = this.#blitSampler;
    const src = this.#textures.get(texId);
    if (!ctx || !encoder || !blitPipeline || !blitUniformBuffer || !blitSampler || !src) {
      return;
    }

    const u0 = cropW > 0 ? cropX / src.width : 0;
    const v0 = cropH > 0 ? cropY / src.height : 0;
    const uw = cropW > 0 ? cropW / src.width : 1;
    const vh = cropH > 0 ? cropH / src.height : 1;
    this.#blitParamsScratch[0] = u0;
    this.#blitParamsScratch[1] = v0;
    this.#blitParamsScratch[2] = uw;
    this.#blitParamsScratch[3] = vh;
    device.queue.writeBuffer(blitUniformBuffer, 0, this.#blitParamsScratch);

    const bindGroup = device.createBindGroup({
      layout: blitPipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: blitUniformBuffer } },
        { binding: 1, resource: src.view },
        { binding: 2, resource: blitSampler },
      ],
    });

    const swapView = ctx.getCurrentTexture().createView();
    const pass = encoder.beginRenderPass({
      colorAttachments: [
        {
          view: swapView,
          loadOp: 'clear',
          storeOp: 'store',
          clearValue: { r: 0.04, g: 0.05, b: 0.06, a: 1.0 },
        },
      ],
    });
    this.#encoderHasCommands = true;
    pass.setPipeline(blitPipeline);
    pass.setBindGroup(0, bindGroup);
    pass.draw(3, 1, 0, 0);
    pass.end();

    this.#frameCount += 1;
    this.#drawsLastFrame = this.#drawsCurrentFrame;
    this.#drawsCurrentFrame = 0;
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

  #writeBufferFromGuestRam(
    device: GPUDevice,
    dstBuffer: GPUBuffer,
    dstOffset: number,
    guestRam: Uint8Array,
    srcOffset: number,
    byteLength: number,
  ): void {
    if (typeof SharedArrayBuffer !== 'undefined' && guestRam.buffer instanceof SharedArrayBuffer) {
      if (this.#uploadScratch.byteLength < byteLength) {
        this.#uploadScratch = new Uint8Array(Math.max(byteLength, 65536));
      }
      this.#uploadScratch.set(guestRam.subarray(srcOffset, srcOffset + byteLength), 0);
      device.queue.writeBuffer(dstBuffer, dstOffset, this.#uploadScratch, 0, byteLength);
    } else {
      device.queue.writeBuffer(
        dstBuffer,
        dstOffset,
        guestRam.buffer,
        guestRam.byteOffset + srcOffset,
        byteLength,
      );
    }
  }

  blitExternalVideoFrame(
    dstTexId: number,
    frame: VideoFrame,
    crop: VideoCropRect,
    dstWidth: number,
    dstHeight: number,
  ): boolean {
    const device = this.#device;
    const dstTex = this.#textures.get(dstTexId);
    if (!device || !dstTex || dstTex.isDepth || dstTex.isStencil) {
      return false;
    }

    const srcW = Math.max(1, frame.displayWidth || frame.codedWidth || 1);
    const srcH = Math.max(1, frame.displayHeight || frame.codedHeight || 1);
    const cropX = Math.max(0, Math.min(crop.x, srcW));
    const cropY = Math.max(0, Math.min(crop.y, srcH));
    const cropW = crop.width > 0 ? Math.min(crop.width, srcW - cropX) : srcW;
    const cropH = crop.height > 0 ? Math.min(crop.height, srcH - cropY) : srcH;

    // Zero-copy external texture render pass (supports arbitrary crop + GPU YUV->RGB + scaling)
    if (
      typeof device.importExternalTexture === 'function' &&
      this.#videoBlitModule &&
      this.#videoBlitUniformBuffer &&
      this.#blitSampler
    ) {
      try {
        let pipeline = this.#videoBlitPipelines.get(dstTex.webgpuFormat);
        if (!pipeline) {
          pipeline = device.createRenderPipeline({
            label: `wasmnx-vic-blit-${dstTex.webgpuFormat}`,
            layout: 'auto',
            vertex: {
              module: this.#videoBlitModule,
              entryPoint: 'vs_main',
            },
            fragment: {
              module: this.#videoBlitModule,
              entryPoint: 'fs_main',
              targets: [{ format: dstTex.webgpuFormat }],
            },
            primitive: {
              topology: 'triangle-list',
            },
          });
          this.#videoBlitPipelines.set(dstTex.webgpuFormat, pipeline);
        }

        const externalTex = device.importExternalTexture({ source: frame });
        this.#videoBlitParamsScratch[0] = cropX / srcW;
        this.#videoBlitParamsScratch[1] = cropY / srcH;
        this.#videoBlitParamsScratch[2] = cropW / srcW;
        this.#videoBlitParamsScratch[3] = cropH / srcH;
        device.queue.writeBuffer(this.#videoBlitUniformBuffer, 0, this.#videoBlitParamsScratch);

        const bindGroup = device.createBindGroup({
          layout: pipeline.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: this.#videoBlitUniformBuffer } },
            { binding: 1, resource: externalTex },
            { binding: 2, resource: this.#blitSampler },
          ],
        });

        const encoder = device.createCommandEncoder({ label: 'wasmnx-vic-blit' });
        const pass = encoder.beginRenderPass({
          colorAttachments: [
            {
              view: dstTex.view,
              loadOp: 'clear',
              storeOp: 'store',
              clearValue: { r: 0, g: 0, b: 0, a: 1 },
            },
          ],
        });
        const vpW = Math.max(1, Math.min(dstWidth || dstTex.width, dstTex.width));
        const vpH = Math.max(1, Math.min(dstHeight || dstTex.height, dstTex.height));
        pass.setViewport(0, 0, vpW, vpH, 0, 1);
        pass.setPipeline(pipeline);
        pass.setBindGroup(0, bindGroup);
        pass.draw(3, 1, 0, 0);
        pass.end();
        device.queue.submit([encoder.finish()]);
        return true;
      } catch {
        // Fall through to copyExternalImageToTexture fallback
      }
    }

    if (typeof device.queue.copyExternalImageToTexture === 'function') {
      try {
        const copyW = Math.max(1, Math.min(cropW, dstWidth || dstTex.width, dstTex.width));
        const copyH = Math.max(1, Math.min(cropH, dstHeight || dstTex.height, dstTex.height));
        device.queue.copyExternalImageToTexture(
          { source: frame, origin: { x: cropX, y: cropY } },
          { texture: dstTex.texture, origin: { x: 0, y: 0, z: 0 } },
          { width: copyW, height: copyH },
        );
        return true;
      } catch {
        return false;
      }
    }

    return false;
  }

  destroy(): void {
    for (const pool of this.#pools.values()) {
      pool.buffer.destroy();
    }
    for (const tex of this.#textures.values()) {
      tex.texture.destroy();
    }
    this.#blitUniformBuffer?.destroy();
    this.#videoBlitUniformBuffer?.destroy();
    this.#pools.clear();
    this.#textures.clear();
    this.#samplers.clear();
    this.#shaders.clear();
    this.#renderPipelines.clear();
    this.#computePipelines.clear();
    this.#videoBlitPipelines.clear();
    this.#bindGroupCache.clear();
    this.#selfTestInitialized = false;
  }
}
