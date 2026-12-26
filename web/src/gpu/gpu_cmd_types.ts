export const GPU_CMD_STREAM_MAGIC = 0x574e5847; // "WNXG"
export const GPU_CMD_STREAM_VERSION = 1;
export const GPU_CMD_STREAM_HEADER_SIZE = 16;
export const GPU_PRESENT_FLAG_FLIP_Y = 1;
export const GPU_PIPELINE_FLAG_PER_RT_WRITE_MASK = 1;
export const GPU_PIPELINE_FLAG_DEPTH_CLAMP = 2;
export const GPU_COPY_FLAG_APPLY_DST_SWIZZLE = 1;
export const GPU_COPY_FLAG_LINEAR_FILTER = 2;

export const GpuCmdOp = {
  Nop: 0,
  CreateBufferPool: 1,
  DestroyBufferPool: 2,
  UploadBufferData: 3,
  CreateTexture: 4,
  DestroyTexture: 5,
  UploadTexture: 6,
  CreateSampler: 7,
  DestroySampler: 8,
  CreateShaderModule: 9,
  SetRenderTargets: 10,
  SetViewport: 11,
  SetScissor: 12,
  SetPipelineState: 13,
  SetVertexFormat: 14,
  BindVertexBuffer: 15,
  BindIndexBuffer: 16,
  BindUniformBuffer: 17,
  BindStorageBuffer: 18,
  BindTextureSampler: 19,
  ClearColor: 20,
  ClearDepthStencil: 21,
  DrawArrays: 22,
  DrawElements: 23,
  DispatchCompute: 24,
  CopyBufferToBuffer: 25,
  CopyBufferToTexture: 26,
  CopyTextureToTexture: 27,
  Present: 28,
  SignalSync: 29,
  SetBlendConstant: 30,
  ResetSamples: 31,
  ReportSamples: 32,
  ReadTexture: 33,
} as const;
export type GpuCmdOp = (typeof GpuCmdOp)[keyof typeof GpuCmdOp];

export const GPU_CMD_OP_MAX = GpuCmdOp.ReadTexture;

export const GpuFormat = {
  Unknown: 0,
  R8Unorm: 1,
  R8Snorm: 2,
  R8Uint: 3,
  R8Sint: 4,
  R16Float: 5,
  R16Unorm: 6,
  R16Uint: 7,
  R16Sint: 8,
  RG8Unorm: 9,
  RG8Snorm: 10,
  R32Float: 11,
  R32Uint: 12,
  R32Sint: 13,
  RG16Float: 14,
  RG16Unorm: 15,
  RGBA8Unorm: 16,
  RGBA8UnormSrgb: 17,
  RGBA8Snorm: 18,
  RGBA8Uint: 19,
  RGBA8Sint: 20,
  BGRA8Unorm: 21,
  BGRA8UnormSrgb: 22,
  RGB10A2Unorm: 23,
  RG11B10Float: 24,
  RG32Float: 25,
  RGBA16Float: 26,
  RGBA16Unorm: 27,
  RGBA32Float: 28,
  RGBA32Uint: 29,
  D16Unorm: 30,
  D24UnormS8Uint: 31,
  D32Float: 32,
  D32FloatS8Uint: 33,
  BC1RgbaUnorm: 34,
  BC1RgbaSrgb: 35,
  BC2RgbaUnorm: 36,
  BC2RgbaSrgb: 37,
  BC3RgbaUnorm: 38,
  BC3RgbaSrgb: 39,
  BC4RUnorm: 40,
  BC4RSnorm: 41,
  BC5RGUnorm: 42,
  BC5RGSnorm: 43,
  BC6HRgbUfloat: 44,
  BC6HRgbFloat: 45,
  BC7RgbaUnorm: 46,
  BC7RgbaSrgb: 47,
  ASTC4x4Unorm: 48,
  ASTC4x4Srgb: 49,
  ASTC5x5Unorm: 50,
  ASTC6x6Unorm: 51,
  ASTC8x8Unorm: 52,
  RGB565Unorm: 53,
  RGBA4Unorm: 54,
  RGB5A1Unorm: 55,
  RGB32Float: 56,
  RGB32Uint: 57,
  RGB32Sint: 58,
  RG32Uint: 59,
  RG32Sint: 60,
  RGBA32Sint: 61,
  RG8Uint: 62,
  RG8Sint: 63,
  R16Snorm: 64,
  RG16Snorm: 65,
  RG16Uint: 66,
  RG16Sint: 67,
  RGBA16Snorm: 68,
  RGBA16Uint: 69,
  RGBA16Sint: 70,
  ASTC5x4Unorm: 71,
  ASTC6x5Unorm: 72,
  ASTC8x5Unorm: 73,
  ASTC8x6Unorm: 74,
  ASTC10x5Unorm: 75,
  ASTC10x6Unorm: 76,
  ASTC10x8Unorm: 77,
  ASTC10x10Unorm: 78,
  ASTC12x10Unorm: 79,
  ASTC12x12Unorm: 80,
  ASTC5x4Srgb: 81,
  ASTC5x5Srgb: 82,
  ASTC6x5Srgb: 83,
  ASTC6x6Srgb: 84,
  ASTC8x5Srgb: 85,
  ASTC8x6Srgb: 86,
  ASTC8x8Srgb: 87,
  ASTC10x5Srgb: 88,
  ASTC10x6Srgb: 89,
  ASTC10x8Srgb: 90,
  ASTC10x10Srgb: 91,
  ASTC12x10Srgb: 92,
  ASTC12x12Srgb: 93,
  RGB10A2Snorm: 94,
  RGB9E5Ufloat: 95,
  BGR565Unorm: 96,
  BGR5A1Unorm: 97,
  A1BGR5Unorm: 98,
  RGB8Unorm: 99,
  RGB8Snorm: 100,
  RGB8Uint: 101,
  RGB8Sint: 102,
  RGB16Float: 103,
  RGB16Unorm: 104,
  RGB16Snorm: 105,
  RGB16Uint: 106,
  RGB16Sint: 107,
  R8Uscaled: 108,
  R8Sscaled: 109,
  RG8Uscaled: 110,
  RG8Sscaled: 111,
  RGB8Uscaled: 112,
  RGB8Sscaled: 113,
  RGBA8Uscaled: 114,
  RGBA8Sscaled: 115,
  R16Uscaled: 116,
  R16Sscaled: 117,
  RG16Uscaled: 118,
  RG16Sscaled: 119,
  RGB16Uscaled: 120,
  RGB16Sscaled: 121,
  RGBA16Uscaled: 122,
  RGBA16Sscaled: 123,
  R32Uscaled: 124,
  R32Sscaled: 125,
  RG32Uscaled: 126,
  RG32Sscaled: 127,
  RGB32Uscaled: 128,
  RGB32Sscaled: 129,
  RGBA32Uscaled: 130,
  RGBA32Sscaled: 131,
  RGB10A2Uint: 132,
  RGB10A2Sint: 133,
  RGB10A2Uscaled: 134,
  RGB10A2Sscaled: 135,
  ABGR4Unorm: 136,
} as const;
export type GpuFormat = (typeof GpuFormat)[keyof typeof GpuFormat];

export const GpuTopology = {
  PointList: 0,
  LineList: 1,
  LineStrip: 2,
  TriangleList: 3,
  TriangleStrip: 4,
  TriangleFan: 5,
  Quads: 6,
} as const;
export type GpuTopology = (typeof GpuTopology)[keyof typeof GpuTopology];

/** Constant buffer bank of a uniform binding. Banks 16 and 17 come after the storage buffers' 16 to 31. */
export function uniformBank(binding: number): number {
  return binding >= 32 ? binding - 16 : binding;
}

export const GpuShaderStage = {
  Vertex: 0,
  Fragment: 1,
  Compute: 2,
  Geometry: 3,
  TessControl: 4,
  TessEval: 5,
} as const;
export type GpuShaderStage = (typeof GpuShaderStage)[keyof typeof GpuShaderStage];

export const GpuTextureTarget = {
  Tex1D: 0,
  Tex2D: 1,
  Tex3D: 2,
  TexCube: 3,
  Tex2DArray: 4,
  TexCubeArray: 5,
} as const;
export type GpuTextureTarget = (typeof GpuTextureTarget)[keyof typeof GpuTextureTarget];

export const GpuIndexType = {
  Uint8: 0,
  Uint16: 1,
  Uint32: 2,
} as const;
export type GpuIndexType = (typeof GpuIndexType)[keyof typeof GpuIndexType];

export const GPU_CMD_SIZES = {
  Header: 8,
  VertexAttrib: 16,
  VertexStream: 8,
  CreateBufferPool: 32,
  DestroyBufferPool: 16,
  UploadBufferData: 40,
  CreateTexture: 56,
  DestroyTexture: 16,
  UploadTexture: 48,
  CreateSampler: 56,
  DestroySampler: 16,
  CreateShaderModuleHeader: 24,
  SetRenderTargets: 96,
  SetViewport: 32,
  SetScissor: 24,
  SetPipelineState: 96,
  SetVertexFormatHeader: 16,
  BindBuffer: 40,
  BindTextureSampler: 24,
  ClearColor: 32,
  ClearDepthStencil: 24,
  DrawArrays: 32,
  DrawElements: 40,
  DispatchCompute: 24,
  CopyBufferToBuffer: 40,
  CopyBufferToTexture: 56,
  CopyTextureToTexture: 72,
  Present: 32,
  SignalSync: 24,
  SetBlendConstant: 24,
  ResetSamples: 8,
  ReportSamples: 32,
  ReadTexture: 24,
} as const;

export const GPU_CMD_OFFSETS = {
  Header: { op: 0x00, flags: 0x02, byteSize: 0x04 },
  CreateBufferPool: { poolId: 0x08, flags: 0x0c, guestRamOffset: 0x10, size: 0x18 },
  DestroyBufferPool: { poolId: 0x08 },
  UploadBufferData: { poolId: 0x08, offset: 0x10, size: 0x18, guestRamOffset: 0x20 },
  CreateTexture: {
    texId: 0x08,
    poolId: 0x0c,
    poolOffset: 0x10,
    width: 0x18,
    height: 0x1c,
    depth: 0x20,
    levels: 0x24,
    layers: 0x28,
    format: 0x2c,
    target: 0x30,
    flags: 0x34,
  },
  DestroyTexture: { texId: 0x08 },
  UploadTexture: {
    texId: 0x08,
    mipLevel: 0x0c,
    arrayLayer: 0x10,
    isBlockLinear: 0x14,
    gobHeightLog2: 0x18,
    rowStride: 0x1c,
    guestRamOffset: 0x20,
    byteSize: 0x28,
  },
  CreateSampler: {
    samplerId: 0x08,
    minFilter: 0x0c,
    magFilter: 0x10,
    wrapS: 0x14,
    wrapT: 0x18,
    wrapR: 0x1c,
    lodMin: 0x20,
    lodMax: 0x24,
    maxAniso: 0x28,
    compareMode: 0x2c,
    compareFunc: 0x30,
    mipFilter: 0x34,
  },
  DestroySampler: { samplerId: 0x08 },
  CreateShaderModule: {
    shaderId: 0x08,
    stage: 0x0c,
    wgslByteLen: 0x10,
    reserved: 0x14,
    wgslData: 0x18,
  },
  SetRenderTargets: {
    colorCount: 0x08,
    depthTexId: 0x0c,
    width: 0x10,
    height: 0x14,
    colorTexIds: 0x18,
    colorViewFormats: 0x38,
    colorViewMips: 0x40,
    colorViewLayers: 0x48,
    depthViewMip: 0x58,
    depthViewLayer: 0x5a,
  },
  SetViewport: { x: 0x08, y: 0x0c, w: 0x10, h: 0x14, zNear: 0x18, zFar: 0x1c },
  SetScissor: { x: 0x08, y: 0x0c, w: 0x10, h: 0x14 },
  SetPipelineState: {
    vsId: 0x08,
    fsId: 0x0c,
    topology: 0x10,
    cullMode: 0x14,
    frontFace: 0x18,
    depthTest: 0x1c,
    depthWrite: 0x20,
    depthFunc: 0x24,
    blendEnable: 0x28,
    blendSrcRgb: 0x2c,
    blendDstRgb: 0x30,
    blendOpRgb: 0x34,
    blendSrcA: 0x38,
    blendDstA: 0x3c,
    blendOpA: 0x40,
    colorWriteMask: 0x44,
    depthBias: 0x48,
    depthBiasSlope: 0x4c,
    depthBiasClamp: 0x50,
    stencil: 0x54,
    stencilMasks: 0x58,
    stencilRef: 0x5c,
  },
  SetVertexFormat: { attribCount: 0x08, streamCount: 0x0c, data: 0x10 },
  BindBuffer: { stage: 0x08, slot: 0x0c, poolId: 0x10, extra: 0x14, offset: 0x18, size: 0x20 },
  BindTextureSampler: { stage: 0x08, slot: 0x0c, texId: 0x10, samplerId: 0x14 },
  ClearColor: { rtIndex: 0x08, mask: 0x0c, r: 0x10, g: 0x14, b: 0x18, a: 0x1c },
  ClearDepthStencil: { depth: 0x08, stencil: 0x0c, mask: 0x10 },
  DrawArrays: { topology: 0x08, first: 0x0c, count: 0x10, baseInstance: 0x14, instanceCount: 0x18 },
  DrawElements: {
    topology: 0x08,
    indexType: 0x0c,
    count: 0x10,
    baseVertex: 0x14,
    baseInstance: 0x18,
    instanceCount: 0x1c,
    indexOffset: 0x20,
  },
  DispatchCompute: { csId: 0x08, groupsX: 0x0c, groupsY: 0x10, groupsZ: 0x14 },
  CopyBufferToBuffer: { srcPool: 0x08, dstPool: 0x0c, srcOff: 0x10, dstOff: 0x18, size: 0x20 },
  CopyBufferToTexture: {
    srcPool: 0x08,
    dstTex: 0x0c,
    srcOff: 0x10,
    x: 0x18,
    y: 0x1c,
    z: 0x20,
    w: 0x24,
    h: 0x28,
    d: 0x2c,
    mip: 0x30,
    layer: 0x34,
    bytesPerRow: 0x38,
    rowsPerImage: 0x3c,
  },
  CopyTextureToTexture: {
    srcTex: 0x08,
    dstTex: 0x0c,
    srcX: 0x10,
    srcY: 0x14,
    srcZ: 0x18,
    srcMip: 0x1c,
    srcLayer: 0x20,
    dstX: 0x24,
    dstY: 0x28,
    dstZ: 0x2c,
    dstMip: 0x30,
    dstLayer: 0x34,
    w: 0x38,
    h: 0x3c,
    d: 0x40,
    dstW: 0x44,
    dstH: 0x46,
  },
  Present: { texId: 0x08, swapInterval: 0x0c, cropX: 0x10, cropY: 0x14, cropW: 0x18, cropH: 0x1c },
  SignalSync: { syncId: 0x08, value: 0x10 },
  SetBlendConstant: { r: 0x08, g: 0x0c, b: 0x10, a: 0x14 },
  ReportSamples: { address: 0x08, estimate: 0x10, seq: 0x18 },
  ReadTexture: { texId: 0x08, width: 0x0c, height: 0x10, seq: 0x14 },
} as const;

export interface GpuFormatInfo {
  webgpuFormat: GpuTextureFormatName;
  bytesPerBlock: number;
  blockWidth: number;
  blockHeight: number;
  isDepth: boolean;
  isStencil: boolean;
  requiresFeature?: 'texture-compression-bc' | 'texture-compression-astc';
  softwareConvert?: 'rgb565' | 'bgr565' | 'rgba4' | 'abgr4' | 'rgb5a1' | 'bgr5a1' | 'a1bgr5';
  astc?: { readonly blockWidth: number; readonly blockHeight: number; readonly srgb: boolean };
}

export type GpuTextureFormatName = GPUTextureFormat;

const FORMAT_TABLE: Readonly<Record<number, GpuFormatInfo>> = {
  [GpuFormat.R8Unorm]: { webgpuFormat: 'r8unorm', bytesPerBlock: 1, blockWidth: 1, blockHeight: 1, isDepth: false, isStencil: false },
  [GpuFormat.R8Snorm]: { webgpuFormat: 'r8snorm', bytesPerBlock: 1, blockWidth: 1, blockHeight: 1, isDepth: false, isStencil: false },
  [GpuFormat.R8Uint]: { webgpuFormat: 'r8uint', bytesPerBlock: 1, blockWidth: 1, blockHeight: 1, isDepth: false, isStencil: false },
  [GpuFormat.R8Sint]: { webgpuFormat: 'r8sint', bytesPerBlock: 1, blockWidth: 1, blockHeight: 1, isDepth: false, isStencil: false },
  [GpuFormat.R16Float]: { webgpuFormat: 'r16float', bytesPerBlock: 2, blockWidth: 1, blockHeight: 1, isDepth: false, isStencil: false },
  [GpuFormat.R16Unorm]: { webgpuFormat: 'r16float', bytesPerBlock: 2, blockWidth: 1, blockHeight: 1, isDepth: false, isStencil: false },
  [GpuFormat.R16Uint]: { webgpuFormat: 'r16uint', bytesPerBlock: 2, blockWidth: 1, blockHeight: 1, isDepth: false, isStencil: false },
  [GpuFormat.R16Sint]: { webgpuFormat: 'r16sint', bytesPerBlock: 2, blockWidth: 1, blockHeight: 1, isDepth: false, isStencil: false },
  [GpuFormat.RG8Unorm]: { webgpuFormat: 'rg8unorm', bytesPerBlock: 2, blockWidth: 1, blockHeight: 1, isDepth: false, isStencil: false },
  [GpuFormat.RG8Snorm]: { webgpuFormat: 'rg8snorm', bytesPerBlock: 2, blockWidth: 1, blockHeight: 1, isDepth: false, isStencil: false },
  [GpuFormat.R32Float]: { webgpuFormat: 'r32float', bytesPerBlock: 4, blockWidth: 1, blockHeight: 1, isDepth: false, isStencil: false },
  [GpuFormat.R32Uint]: { webgpuFormat: 'r32uint', bytesPerBlock: 4, blockWidth: 1, blockHeight: 1, isDepth: false, isStencil: false },
  [GpuFormat.R32Sint]: { webgpuFormat: 'r32sint', bytesPerBlock: 4, blockWidth: 1, blockHeight: 1, isDepth: false, isStencil: false },
  [GpuFormat.RG16Float]: { webgpuFormat: 'rg16float', bytesPerBlock: 4, blockWidth: 1, blockHeight: 1, isDepth: false, isStencil: false },
  [GpuFormat.RG16Unorm]: { webgpuFormat: 'rg16float', bytesPerBlock: 4, blockWidth: 1, blockHeight: 1, isDepth: false, isStencil: false },
  [GpuFormat.RGBA8Unorm]: { webgpuFormat: 'rgba8unorm', bytesPerBlock: 4, blockWidth: 1, blockHeight: 1, isDepth: false, isStencil: false },
  [GpuFormat.RGBA8UnormSrgb]: { webgpuFormat: 'rgba8unorm-srgb', bytesPerBlock: 4, blockWidth: 1, blockHeight: 1, isDepth: false, isStencil: false },
  [GpuFormat.RGBA8Snorm]: { webgpuFormat: 'rgba8snorm', bytesPerBlock: 4, blockWidth: 1, blockHeight: 1, isDepth: false, isStencil: false },
  [GpuFormat.RGBA8Uint]: { webgpuFormat: 'rgba8uint', bytesPerBlock: 4, blockWidth: 1, blockHeight: 1, isDepth: false, isStencil: false },
  [GpuFormat.RGBA8Sint]: { webgpuFormat: 'rgba8sint', bytesPerBlock: 4, blockWidth: 1, blockHeight: 1, isDepth: false, isStencil: false },
  [GpuFormat.BGRA8Unorm]: { webgpuFormat: 'bgra8unorm', bytesPerBlock: 4, blockWidth: 1, blockHeight: 1, isDepth: false, isStencil: false },
  [GpuFormat.BGRA8UnormSrgb]: { webgpuFormat: 'bgra8unorm-srgb', bytesPerBlock: 4, blockWidth: 1, blockHeight: 1, isDepth: false, isStencil: false },
  [GpuFormat.RGB10A2Unorm]: { webgpuFormat: 'rgb10a2unorm', bytesPerBlock: 4, blockWidth: 1, blockHeight: 1, isDepth: false, isStencil: false },
  [GpuFormat.RGB10A2Uint]: { webgpuFormat: 'rgb10a2uint', bytesPerBlock: 4, blockWidth: 1, blockHeight: 1, isDepth: false, isStencil: false },
  [GpuFormat.RGB10A2Sint]: { webgpuFormat: 'rgb10a2uint', bytesPerBlock: 4, blockWidth: 1, blockHeight: 1, isDepth: false, isStencil: false },
  [GpuFormat.RGB10A2Snorm]: { webgpuFormat: 'rgb10a2unorm', bytesPerBlock: 4, blockWidth: 1, blockHeight: 1, isDepth: false, isStencil: false },
  [GpuFormat.RGB10A2Uscaled]: { webgpuFormat: 'rgb10a2uint', bytesPerBlock: 4, blockWidth: 1, blockHeight: 1, isDepth: false, isStencil: false },
  [GpuFormat.RGB10A2Sscaled]: { webgpuFormat: 'rgb10a2uint', bytesPerBlock: 4, blockWidth: 1, blockHeight: 1, isDepth: false, isStencil: false },
  [GpuFormat.RG11B10Float]: { webgpuFormat: 'rg11b10ufloat', bytesPerBlock: 4, blockWidth: 1, blockHeight: 1, isDepth: false, isStencil: false },
  [GpuFormat.RGB9E5Ufloat]: { webgpuFormat: 'rgb9e5ufloat', bytesPerBlock: 4, blockWidth: 1, blockHeight: 1, isDepth: false, isStencil: false },
  [GpuFormat.RG32Float]: { webgpuFormat: 'rg32float', bytesPerBlock: 8, blockWidth: 1, blockHeight: 1, isDepth: false, isStencil: false },
  [GpuFormat.RGBA16Float]: { webgpuFormat: 'rgba16float', bytesPerBlock: 8, blockWidth: 1, blockHeight: 1, isDepth: false, isStencil: false },
  [GpuFormat.RGBA16Unorm]: { webgpuFormat: 'rgba16float', bytesPerBlock: 8, blockWidth: 1, blockHeight: 1, isDepth: false, isStencil: false },
  [GpuFormat.RGBA32Float]: { webgpuFormat: 'rgba32float', bytesPerBlock: 16, blockWidth: 1, blockHeight: 1, isDepth: false, isStencil: false },
  [GpuFormat.RGBA32Uint]: { webgpuFormat: 'rgba32uint', bytesPerBlock: 16, blockWidth: 1, blockHeight: 1, isDepth: false, isStencil: false },
  [GpuFormat.D16Unorm]: { webgpuFormat: 'depth16unorm', bytesPerBlock: 2, blockWidth: 1, blockHeight: 1, isDepth: true, isStencil: false },
  [GpuFormat.D24UnormS8Uint]: { webgpuFormat: 'depth24plus-stencil8', bytesPerBlock: 4, blockWidth: 1, blockHeight: 1, isDepth: true, isStencil: true },
  [GpuFormat.D32Float]: { webgpuFormat: 'depth32float', bytesPerBlock: 4, blockWidth: 1, blockHeight: 1, isDepth: true, isStencil: false },
  [GpuFormat.D32FloatS8Uint]: { webgpuFormat: 'depth32float-stencil8', bytesPerBlock: 8, blockWidth: 1, blockHeight: 1, isDepth: true, isStencil: true },
  [GpuFormat.BC1RgbaUnorm]: { webgpuFormat: 'bc1-rgba-unorm', bytesPerBlock: 8, blockWidth: 4, blockHeight: 4, isDepth: false, isStencil: false, requiresFeature: 'texture-compression-bc' },
  [GpuFormat.BC1RgbaSrgb]: { webgpuFormat: 'bc1-rgba-unorm-srgb', bytesPerBlock: 8, blockWidth: 4, blockHeight: 4, isDepth: false, isStencil: false, requiresFeature: 'texture-compression-bc' },
  [GpuFormat.BC2RgbaUnorm]: { webgpuFormat: 'bc2-rgba-unorm', bytesPerBlock: 16, blockWidth: 4, blockHeight: 4, isDepth: false, isStencil: false, requiresFeature: 'texture-compression-bc' },
  [GpuFormat.BC2RgbaSrgb]: { webgpuFormat: 'bc2-rgba-unorm-srgb', bytesPerBlock: 16, blockWidth: 4, blockHeight: 4, isDepth: false, isStencil: false, requiresFeature: 'texture-compression-bc' },
  [GpuFormat.BC3RgbaUnorm]: { webgpuFormat: 'bc3-rgba-unorm', bytesPerBlock: 16, blockWidth: 4, blockHeight: 4, isDepth: false, isStencil: false, requiresFeature: 'texture-compression-bc' },
  [GpuFormat.BC3RgbaSrgb]: { webgpuFormat: 'bc3-rgba-unorm-srgb', bytesPerBlock: 16, blockWidth: 4, blockHeight: 4, isDepth: false, isStencil: false, requiresFeature: 'texture-compression-bc' },
  [GpuFormat.BC4RUnorm]: { webgpuFormat: 'bc4-r-unorm', bytesPerBlock: 8, blockWidth: 4, blockHeight: 4, isDepth: false, isStencil: false, requiresFeature: 'texture-compression-bc' },
  [GpuFormat.BC4RSnorm]: { webgpuFormat: 'bc4-r-snorm', bytesPerBlock: 8, blockWidth: 4, blockHeight: 4, isDepth: false, isStencil: false, requiresFeature: 'texture-compression-bc' },
  [GpuFormat.BC5RGUnorm]: { webgpuFormat: 'bc5-rg-unorm', bytesPerBlock: 16, blockWidth: 4, blockHeight: 4, isDepth: false, isStencil: false, requiresFeature: 'texture-compression-bc' },
  [GpuFormat.BC5RGSnorm]: { webgpuFormat: 'bc5-rg-snorm', bytesPerBlock: 16, blockWidth: 4, blockHeight: 4, isDepth: false, isStencil: false, requiresFeature: 'texture-compression-bc' },
  [GpuFormat.BC6HRgbUfloat]: { webgpuFormat: 'bc6h-rgb-ufloat', bytesPerBlock: 16, blockWidth: 4, blockHeight: 4, isDepth: false, isStencil: false, requiresFeature: 'texture-compression-bc' },
  [GpuFormat.BC6HRgbFloat]: { webgpuFormat: 'bc6h-rgb-float', bytesPerBlock: 16, blockWidth: 4, blockHeight: 4, isDepth: false, isStencil: false, requiresFeature: 'texture-compression-bc' },
  [GpuFormat.BC7RgbaUnorm]: { webgpuFormat: 'bc7-rgba-unorm', bytesPerBlock: 16, blockWidth: 4, blockHeight: 4, isDepth: false, isStencil: false, requiresFeature: 'texture-compression-bc' },
  [GpuFormat.BC7RgbaSrgb]: { webgpuFormat: 'bc7-rgba-unorm-srgb', bytesPerBlock: 16, blockWidth: 4, blockHeight: 4, isDepth: false, isStencil: false, requiresFeature: 'texture-compression-bc' },
  [GpuFormat.ASTC4x4Unorm]: { webgpuFormat: 'astc-4x4-unorm', bytesPerBlock: 16, blockWidth: 4, blockHeight: 4, isDepth: false, isStencil: false, requiresFeature: 'texture-compression-astc', astc: { blockWidth: 4, blockHeight: 4, srgb: false } },
  [GpuFormat.ASTC4x4Srgb]: { webgpuFormat: 'astc-4x4-unorm-srgb', bytesPerBlock: 16, blockWidth: 4, blockHeight: 4, isDepth: false, isStencil: false, requiresFeature: 'texture-compression-astc', astc: { blockWidth: 4, blockHeight: 4, srgb: true } },
  [GpuFormat.ASTC5x4Unorm]: { webgpuFormat: 'astc-5x4-unorm', bytesPerBlock: 16, blockWidth: 5, blockHeight: 4, isDepth: false, isStencil: false, requiresFeature: 'texture-compression-astc', astc: { blockWidth: 5, blockHeight: 4, srgb: false } },
  [GpuFormat.ASTC5x4Srgb]: { webgpuFormat: 'astc-5x4-unorm-srgb', bytesPerBlock: 16, blockWidth: 5, blockHeight: 4, isDepth: false, isStencil: false, requiresFeature: 'texture-compression-astc', astc: { blockWidth: 5, blockHeight: 4, srgb: true } },
  [GpuFormat.ASTC5x5Unorm]: { webgpuFormat: 'astc-5x5-unorm', bytesPerBlock: 16, blockWidth: 5, blockHeight: 5, isDepth: false, isStencil: false, requiresFeature: 'texture-compression-astc', astc: { blockWidth: 5, blockHeight: 5, srgb: false } },
  [GpuFormat.ASTC5x5Srgb]: { webgpuFormat: 'astc-5x5-unorm-srgb', bytesPerBlock: 16, blockWidth: 5, blockHeight: 5, isDepth: false, isStencil: false, requiresFeature: 'texture-compression-astc', astc: { blockWidth: 5, blockHeight: 5, srgb: true } },
  [GpuFormat.ASTC6x5Unorm]: { webgpuFormat: 'astc-6x5-unorm', bytesPerBlock: 16, blockWidth: 6, blockHeight: 5, isDepth: false, isStencil: false, requiresFeature: 'texture-compression-astc', astc: { blockWidth: 6, blockHeight: 5, srgb: false } },
  [GpuFormat.ASTC6x5Srgb]: { webgpuFormat: 'astc-6x5-unorm-srgb', bytesPerBlock: 16, blockWidth: 6, blockHeight: 5, isDepth: false, isStencil: false, requiresFeature: 'texture-compression-astc', astc: { blockWidth: 6, blockHeight: 5, srgb: true } },
  [GpuFormat.ASTC6x6Unorm]: { webgpuFormat: 'astc-6x6-unorm', bytesPerBlock: 16, blockWidth: 6, blockHeight: 6, isDepth: false, isStencil: false, requiresFeature: 'texture-compression-astc', astc: { blockWidth: 6, blockHeight: 6, srgb: false } },
  [GpuFormat.ASTC6x6Srgb]: { webgpuFormat: 'astc-6x6-unorm-srgb', bytesPerBlock: 16, blockWidth: 6, blockHeight: 6, isDepth: false, isStencil: false, requiresFeature: 'texture-compression-astc', astc: { blockWidth: 6, blockHeight: 6, srgb: true } },
  [GpuFormat.ASTC8x5Unorm]: { webgpuFormat: 'astc-8x5-unorm', bytesPerBlock: 16, blockWidth: 8, blockHeight: 5, isDepth: false, isStencil: false, requiresFeature: 'texture-compression-astc', astc: { blockWidth: 8, blockHeight: 5, srgb: false } },
  [GpuFormat.ASTC8x5Srgb]: { webgpuFormat: 'astc-8x5-unorm-srgb', bytesPerBlock: 16, blockWidth: 8, blockHeight: 5, isDepth: false, isStencil: false, requiresFeature: 'texture-compression-astc', astc: { blockWidth: 8, blockHeight: 5, srgb: true } },
  [GpuFormat.ASTC8x6Unorm]: { webgpuFormat: 'astc-8x6-unorm', bytesPerBlock: 16, blockWidth: 8, blockHeight: 6, isDepth: false, isStencil: false, requiresFeature: 'texture-compression-astc', astc: { blockWidth: 8, blockHeight: 6, srgb: false } },
  [GpuFormat.ASTC8x6Srgb]: { webgpuFormat: 'astc-8x6-unorm-srgb', bytesPerBlock: 16, blockWidth: 8, blockHeight: 6, isDepth: false, isStencil: false, requiresFeature: 'texture-compression-astc', astc: { blockWidth: 8, blockHeight: 6, srgb: true } },
  [GpuFormat.ASTC8x8Unorm]: { webgpuFormat: 'astc-8x8-unorm', bytesPerBlock: 16, blockWidth: 8, blockHeight: 8, isDepth: false, isStencil: false, requiresFeature: 'texture-compression-astc', astc: { blockWidth: 8, blockHeight: 8, srgb: false } },
  [GpuFormat.ASTC8x8Srgb]: { webgpuFormat: 'astc-8x8-unorm-srgb', bytesPerBlock: 16, blockWidth: 8, blockHeight: 8, isDepth: false, isStencil: false, requiresFeature: 'texture-compression-astc', astc: { blockWidth: 8, blockHeight: 8, srgb: true } },
  [GpuFormat.ASTC10x5Unorm]: { webgpuFormat: 'astc-10x5-unorm', bytesPerBlock: 16, blockWidth: 10, blockHeight: 5, isDepth: false, isStencil: false, requiresFeature: 'texture-compression-astc', astc: { blockWidth: 10, blockHeight: 5, srgb: false } },
  [GpuFormat.ASTC10x5Srgb]: { webgpuFormat: 'astc-10x5-unorm-srgb', bytesPerBlock: 16, blockWidth: 10, blockHeight: 5, isDepth: false, isStencil: false, requiresFeature: 'texture-compression-astc', astc: { blockWidth: 10, blockHeight: 5, srgb: true } },
  [GpuFormat.ASTC10x6Unorm]: { webgpuFormat: 'astc-10x6-unorm', bytesPerBlock: 16, blockWidth: 10, blockHeight: 6, isDepth: false, isStencil: false, requiresFeature: 'texture-compression-astc', astc: { blockWidth: 10, blockHeight: 6, srgb: false } },
  [GpuFormat.ASTC10x6Srgb]: { webgpuFormat: 'astc-10x6-unorm-srgb', bytesPerBlock: 16, blockWidth: 10, blockHeight: 6, isDepth: false, isStencil: false, requiresFeature: 'texture-compression-astc', astc: { blockWidth: 10, blockHeight: 6, srgb: true } },
  [GpuFormat.ASTC10x8Unorm]: { webgpuFormat: 'astc-10x8-unorm', bytesPerBlock: 16, blockWidth: 10, blockHeight: 8, isDepth: false, isStencil: false, requiresFeature: 'texture-compression-astc', astc: { blockWidth: 10, blockHeight: 8, srgb: false } },
  [GpuFormat.ASTC10x8Srgb]: { webgpuFormat: 'astc-10x8-unorm-srgb', bytesPerBlock: 16, blockWidth: 10, blockHeight: 8, isDepth: false, isStencil: false, requiresFeature: 'texture-compression-astc', astc: { blockWidth: 10, blockHeight: 8, srgb: true } },
  [GpuFormat.ASTC10x10Unorm]: { webgpuFormat: 'astc-10x10-unorm', bytesPerBlock: 16, blockWidth: 10, blockHeight: 10, isDepth: false, isStencil: false, requiresFeature: 'texture-compression-astc', astc: { blockWidth: 10, blockHeight: 10, srgb: false } },
  [GpuFormat.ASTC10x10Srgb]: { webgpuFormat: 'astc-10x10-unorm-srgb', bytesPerBlock: 16, blockWidth: 10, blockHeight: 10, isDepth: false, isStencil: false, requiresFeature: 'texture-compression-astc', astc: { blockWidth: 10, blockHeight: 10, srgb: true } },
  [GpuFormat.ASTC12x10Unorm]: { webgpuFormat: 'astc-12x10-unorm', bytesPerBlock: 16, blockWidth: 12, blockHeight: 10, isDepth: false, isStencil: false, requiresFeature: 'texture-compression-astc', astc: { blockWidth: 12, blockHeight: 10, srgb: false } },
  [GpuFormat.ASTC12x10Srgb]: { webgpuFormat: 'astc-12x10-unorm-srgb', bytesPerBlock: 16, blockWidth: 12, blockHeight: 10, isDepth: false, isStencil: false, requiresFeature: 'texture-compression-astc', astc: { blockWidth: 12, blockHeight: 10, srgb: true } },
  [GpuFormat.ASTC12x12Unorm]: { webgpuFormat: 'astc-12x12-unorm', bytesPerBlock: 16, blockWidth: 12, blockHeight: 12, isDepth: false, isStencil: false, requiresFeature: 'texture-compression-astc', astc: { blockWidth: 12, blockHeight: 12, srgb: false } },
  [GpuFormat.ASTC12x12Srgb]: { webgpuFormat: 'astc-12x12-unorm-srgb', bytesPerBlock: 16, blockWidth: 12, blockHeight: 12, isDepth: false, isStencil: false, requiresFeature: 'texture-compression-astc', astc: { blockWidth: 12, blockHeight: 12, srgb: true } },
  [GpuFormat.RGB565Unorm]: { webgpuFormat: 'rgba8unorm', bytesPerBlock: 2, blockWidth: 1, blockHeight: 1, isDepth: false, isStencil: false, softwareConvert: 'rgb565' },
  [GpuFormat.BGR565Unorm]: { webgpuFormat: 'rgba8unorm', bytesPerBlock: 2, blockWidth: 1, blockHeight: 1, isDepth: false, isStencil: false, softwareConvert: 'bgr565' },
  [GpuFormat.RGBA4Unorm]: { webgpuFormat: 'rgba8unorm', bytesPerBlock: 2, blockWidth: 1, blockHeight: 1, isDepth: false, isStencil: false, softwareConvert: 'rgba4' },
  [GpuFormat.ABGR4Unorm]: { webgpuFormat: 'rgba8unorm', bytesPerBlock: 2, blockWidth: 1, blockHeight: 1, isDepth: false, isStencil: false, softwareConvert: 'abgr4' },
  [GpuFormat.RGB5A1Unorm]: { webgpuFormat: 'rgba8unorm', bytesPerBlock: 2, blockWidth: 1, blockHeight: 1, isDepth: false, isStencil: false, softwareConvert: 'rgb5a1' },
  [GpuFormat.BGR5A1Unorm]: { webgpuFormat: 'rgba8unorm', bytesPerBlock: 2, blockWidth: 1, blockHeight: 1, isDepth: false, isStencil: false, softwareConvert: 'bgr5a1' },
  [GpuFormat.A1BGR5Unorm]: { webgpuFormat: 'rgba8unorm', bytesPerBlock: 2, blockWidth: 1, blockHeight: 1, isDepth: false, isStencil: false, softwareConvert: 'a1bgr5' },
  [GpuFormat.RGB8Unorm]: { webgpuFormat: 'rgba8unorm', bytesPerBlock: 3, blockWidth: 1, blockHeight: 1, isDepth: false, isStencil: false },
  [GpuFormat.RGB8Snorm]: { webgpuFormat: 'rgba8snorm', bytesPerBlock: 3, blockWidth: 1, blockHeight: 1, isDepth: false, isStencil: false },
  [GpuFormat.RGB8Uint]: { webgpuFormat: 'rgba8uint', bytesPerBlock: 3, blockWidth: 1, blockHeight: 1, isDepth: false, isStencil: false },
  [GpuFormat.RGB8Sint]: { webgpuFormat: 'rgba8sint', bytesPerBlock: 3, blockWidth: 1, blockHeight: 1, isDepth: false, isStencil: false },
  [GpuFormat.RGB16Float]: { webgpuFormat: 'rgba16float', bytesPerBlock: 6, blockWidth: 1, blockHeight: 1, isDepth: false, isStencil: false },
  [GpuFormat.RGB16Unorm]: { webgpuFormat: 'rgba16float', bytesPerBlock: 6, blockWidth: 1, blockHeight: 1, isDepth: false, isStencil: false },
  [GpuFormat.RGB16Snorm]: { webgpuFormat: 'rgba16float', bytesPerBlock: 6, blockWidth: 1, blockHeight: 1, isDepth: false, isStencil: false },
  [GpuFormat.RGB16Uint]: { webgpuFormat: 'rgba16uint', bytesPerBlock: 6, blockWidth: 1, blockHeight: 1, isDepth: false, isStencil: false },
  [GpuFormat.RGB16Sint]: { webgpuFormat: 'rgba16sint', bytesPerBlock: 6, blockWidth: 1, blockHeight: 1, isDepth: false, isStencil: false },
  [GpuFormat.RGB32Float]: { webgpuFormat: 'rgba32float', bytesPerBlock: 12, blockWidth: 1, blockHeight: 1, isDepth: false, isStencil: false },
  [GpuFormat.RGB32Uint]: { webgpuFormat: 'rgba32uint', bytesPerBlock: 12, blockWidth: 1, blockHeight: 1, isDepth: false, isStencil: false },
  [GpuFormat.RGB32Sint]: { webgpuFormat: 'rgba32sint', bytesPerBlock: 12, blockWidth: 1, blockHeight: 1, isDepth: false, isStencil: false },
  [GpuFormat.RG32Uint]: { webgpuFormat: 'rg32uint', bytesPerBlock: 8, blockWidth: 1, blockHeight: 1, isDepth: false, isStencil: false },
  [GpuFormat.RG32Sint]: { webgpuFormat: 'rg32sint', bytesPerBlock: 8, blockWidth: 1, blockHeight: 1, isDepth: false, isStencil: false },
  [GpuFormat.RGBA32Sint]: { webgpuFormat: 'rgba32sint', bytesPerBlock: 16, blockWidth: 1, blockHeight: 1, isDepth: false, isStencil: false },
  [GpuFormat.RG8Uint]: { webgpuFormat: 'rg8uint', bytesPerBlock: 2, blockWidth: 1, blockHeight: 1, isDepth: false, isStencil: false },
  [GpuFormat.RG8Sint]: { webgpuFormat: 'rg8sint', bytesPerBlock: 2, blockWidth: 1, blockHeight: 1, isDepth: false, isStencil: false },
  [GpuFormat.R16Snorm]: { webgpuFormat: 'r16float', bytesPerBlock: 2, blockWidth: 1, blockHeight: 1, isDepth: false, isStencil: false },
  [GpuFormat.RG16Snorm]: { webgpuFormat: 'rg16float', bytesPerBlock: 4, blockWidth: 1, blockHeight: 1, isDepth: false, isStencil: false },
  [GpuFormat.RG16Uint]: { webgpuFormat: 'rg16uint', bytesPerBlock: 4, blockWidth: 1, blockHeight: 1, isDepth: false, isStencil: false },
  [GpuFormat.RG16Sint]: { webgpuFormat: 'rg16sint', bytesPerBlock: 4, blockWidth: 1, blockHeight: 1, isDepth: false, isStencil: false },
  [GpuFormat.RGBA16Snorm]: { webgpuFormat: 'rgba16float', bytesPerBlock: 8, blockWidth: 1, blockHeight: 1, isDepth: false, isStencil: false },
  [GpuFormat.RGBA16Uint]: { webgpuFormat: 'rgba16uint', bytesPerBlock: 8, blockWidth: 1, blockHeight: 1, isDepth: false, isStencil: false },
  [GpuFormat.RGBA16Sint]: { webgpuFormat: 'rgba16sint', bytesPerBlock: 8, blockWidth: 1, blockHeight: 1, isDepth: false, isStencil: false },
};

const FALLBACK_FORMAT_INFO: GpuFormatInfo = {
  webgpuFormat: 'rgba8unorm',
  bytesPerBlock: 4,
  blockWidth: 1,
  blockHeight: 1,
  isDepth: false,
  isStencil: false,
};

export function getGpuFormatInfo(format: GpuFormat): GpuFormatInfo {
  return FORMAT_TABLE[format] ?? FALLBACK_FORMAT_INFO;
}

export function gpuFormatToVertexFormat(format: GpuFormat): GPUVertexFormat {
  switch (format) {
    case GpuFormat.R8Unorm:
    case GpuFormat.RG8Unorm:
      return 'unorm8x2';
    case GpuFormat.R8Snorm:
    case GpuFormat.RG8Snorm:
      return 'snorm8x2';
    case GpuFormat.R8Uint:
    case GpuFormat.RG8Uint:
    case GpuFormat.R8Uscaled:
    case GpuFormat.RG8Uscaled:
      return 'uint8x2';
    case GpuFormat.R8Sint:
    case GpuFormat.RG8Sint:
    case GpuFormat.R8Sscaled:
    case GpuFormat.RG8Sscaled:
      return 'sint8x2';
    case GpuFormat.RGB8Unorm:
    case GpuFormat.RGBA8Unorm:
    case GpuFormat.RGBA8UnormSrgb:
    case GpuFormat.BGRA8Unorm:
    case GpuFormat.BGRA8UnormSrgb:
      return 'unorm8x4';
    case GpuFormat.RGB8Snorm:
    case GpuFormat.RGBA8Snorm:
      return 'snorm8x4';
    case GpuFormat.RGB8Uint:
    case GpuFormat.RGBA8Uint:
    case GpuFormat.RGB8Uscaled:
    case GpuFormat.RGBA8Uscaled:
      return 'uint8x4';
    case GpuFormat.RGB8Sint:
    case GpuFormat.RGBA8Sint:
    case GpuFormat.RGB8Sscaled:
    case GpuFormat.RGBA8Sscaled:
      return 'sint8x4';
    case GpuFormat.R16Unorm:
    case GpuFormat.RG16Unorm:
      return 'unorm16x2';
    case GpuFormat.R16Snorm:
    case GpuFormat.RG16Snorm:
      return 'snorm16x2';
    case GpuFormat.R16Uint:
    case GpuFormat.RG16Uint:
    case GpuFormat.R16Uscaled:
    case GpuFormat.RG16Uscaled:
      return 'uint16x2';
    case GpuFormat.R16Sint:
    case GpuFormat.RG16Sint:
    case GpuFormat.R16Sscaled:
    case GpuFormat.RG16Sscaled:
      return 'sint16x2';
    case GpuFormat.R16Float:
    case GpuFormat.RG16Float:
      return 'float16x2';
    case GpuFormat.RGB16Unorm:
    case GpuFormat.RGBA16Unorm:
      return 'unorm16x4';
    case GpuFormat.RGB16Snorm:
    case GpuFormat.RGBA16Snorm:
      return 'snorm16x4';
    case GpuFormat.RGB16Uint:
    case GpuFormat.RGBA16Uint:
    case GpuFormat.RGB16Uscaled:
    case GpuFormat.RGBA16Uscaled:
      return 'uint16x4';
    case GpuFormat.RGB16Sint:
    case GpuFormat.RGBA16Sint:
    case GpuFormat.RGB16Sscaled:
    case GpuFormat.RGBA16Sscaled:
      return 'sint16x4';
    case GpuFormat.RGB16Float:
    case GpuFormat.RGBA16Float:
      return 'float16x4';
    case GpuFormat.RGB10A2Unorm:
      return 'unorm10-10-10-2';
    case GpuFormat.RGB10A2Snorm:
    case GpuFormat.RGB10A2Uint:
    case GpuFormat.RGB10A2Sint:
    case GpuFormat.RGB10A2Uscaled:
    case GpuFormat.RGB10A2Sscaled:
      return 'uint32';
    case GpuFormat.R32Float:
      return 'float32';
    case GpuFormat.R32Uint:
    case GpuFormat.R32Uscaled:
      return 'uint32';
    case GpuFormat.R32Sint:
    case GpuFormat.R32Sscaled:
      return 'sint32';
    case GpuFormat.RG32Float:
      return 'float32x2';
    case GpuFormat.RG32Uint:
    case GpuFormat.RG32Uscaled:
      return 'uint32x2';
    case GpuFormat.RG32Sint:
    case GpuFormat.RG32Sscaled:
      return 'sint32x2';
    case GpuFormat.RGB32Float:
      return 'float32x3';
    case GpuFormat.RGB32Uint:
    case GpuFormat.RGB32Uscaled:
      return 'uint32x3';
    case GpuFormat.RGB32Sint:
    case GpuFormat.RGB32Sscaled:
      return 'sint32x3';
    case GpuFormat.RGBA32Float:
      return 'float32x4';
    case GpuFormat.RGBA32Uint:
    case GpuFormat.RGBA32Uscaled:
      return 'uint32x4';
    case GpuFormat.RGBA32Sint:
    case GpuFormat.RGBA32Sscaled:
      return 'sint32x4';
    case GpuFormat.Unknown:
    default:
      return 'float32x3';
  }
}

export function gpuFormatRawVertexBytes(format: GpuFormat): number {
  switch (format) {
    case GpuFormat.R8Unorm:
    case GpuFormat.R8Snorm:
    case GpuFormat.R8Uint:
    case GpuFormat.R8Sint:
    case GpuFormat.R8Uscaled:
    case GpuFormat.R8Sscaled:
      return 1;
    case GpuFormat.RG8Unorm:
    case GpuFormat.RG8Snorm:
    case GpuFormat.RG8Uint:
    case GpuFormat.RG8Sint:
    case GpuFormat.RG8Uscaled:
    case GpuFormat.RG8Sscaled:
    case GpuFormat.R16Float:
    case GpuFormat.R16Unorm:
    case GpuFormat.R16Snorm:
    case GpuFormat.R16Uint:
    case GpuFormat.R16Sint:
    case GpuFormat.R16Uscaled:
    case GpuFormat.R16Sscaled:
      return 2;
    case GpuFormat.RGB8Unorm:
    case GpuFormat.RGB8Snorm:
    case GpuFormat.RGB8Uint:
    case GpuFormat.RGB8Sint:
    case GpuFormat.RGB8Uscaled:
    case GpuFormat.RGB8Sscaled:
      return 3;
    case GpuFormat.RGB16Float:
    case GpuFormat.RGB16Unorm:
    case GpuFormat.RGB16Snorm:
    case GpuFormat.RGB16Uint:
    case GpuFormat.RGB16Sint:
    case GpuFormat.RGB16Uscaled:
    case GpuFormat.RGB16Sscaled:
      return 6;
    case GpuFormat.RG32Float:
    case GpuFormat.RG32Uint:
    case GpuFormat.RG32Sint:
    case GpuFormat.RG32Uscaled:
    case GpuFormat.RG32Sscaled:
    case GpuFormat.RGBA16Float:
    case GpuFormat.RGBA16Unorm:
    case GpuFormat.RGBA16Snorm:
    case GpuFormat.RGBA16Uint:
    case GpuFormat.RGBA16Sint:
    case GpuFormat.RGBA16Uscaled:
    case GpuFormat.RGBA16Sscaled:
      return 8;
    case GpuFormat.RGB32Float:
    case GpuFormat.RGB32Uint:
    case GpuFormat.RGB32Sint:
    case GpuFormat.RGB32Uscaled:
    case GpuFormat.RGB32Sscaled:
      return 12;
    case GpuFormat.RGBA32Float:
    case GpuFormat.RGBA32Uint:
    case GpuFormat.RGBA32Sint:
    case GpuFormat.RGBA32Uscaled:
    case GpuFormat.RGBA32Sscaled:
      return 16;
    default:
      return 4;
  }
}

export function gpuFormatVertexComponents(format: GpuFormat): 1 | 2 | 3 | 4 {
  switch (format) {
    case GpuFormat.R8Unorm:
    case GpuFormat.R8Snorm:
    case GpuFormat.R8Uint:
    case GpuFormat.R8Sint:
    case GpuFormat.R8Uscaled:
    case GpuFormat.R8Sscaled:
    case GpuFormat.R16Float:
    case GpuFormat.R16Unorm:
    case GpuFormat.R16Snorm:
    case GpuFormat.R16Uint:
    case GpuFormat.R16Sint:
    case GpuFormat.R16Uscaled:
    case GpuFormat.R16Sscaled:
    case GpuFormat.R32Float:
    case GpuFormat.R32Uint:
    case GpuFormat.R32Sint:
    case GpuFormat.R32Uscaled:
    case GpuFormat.R32Sscaled:
      return 1;
    case GpuFormat.RG8Unorm:
    case GpuFormat.RG8Snorm:
    case GpuFormat.RG8Uint:
    case GpuFormat.RG8Sint:
    case GpuFormat.RG8Uscaled:
    case GpuFormat.RG8Sscaled:
    case GpuFormat.RG16Float:
    case GpuFormat.RG16Unorm:
    case GpuFormat.RG16Snorm:
    case GpuFormat.RG16Uint:
    case GpuFormat.RG16Sint:
    case GpuFormat.RG16Uscaled:
    case GpuFormat.RG16Sscaled:
    case GpuFormat.RG32Float:
    case GpuFormat.RG32Uint:
    case GpuFormat.RG32Sint:
    case GpuFormat.RG32Uscaled:
    case GpuFormat.RG32Sscaled:
      return 2;
    case GpuFormat.RGB8Unorm:
    case GpuFormat.RGB8Snorm:
    case GpuFormat.RGB8Uint:
    case GpuFormat.RGB8Sint:
    case GpuFormat.RGB8Uscaled:
    case GpuFormat.RGB8Sscaled:
    case GpuFormat.RGB16Float:
    case GpuFormat.RGB16Unorm:
    case GpuFormat.RGB16Snorm:
    case GpuFormat.RGB16Uint:
    case GpuFormat.RGB16Sint:
    case GpuFormat.RGB16Uscaled:
    case GpuFormat.RGB16Sscaled:
    case GpuFormat.RGB32Float:
    case GpuFormat.RGB32Uint:
    case GpuFormat.RGB32Sint:
    case GpuFormat.RGB32Uscaled:
    case GpuFormat.RGB32Sscaled:
      return 3;
    default:
      return 4;
  }
}

export function isGpuFormatScaledToFloat(format: GpuFormat): 'uscaled' | 'sscaled' | null {
  switch (format) {
    case GpuFormat.R8Uscaled:
    case GpuFormat.RG8Uscaled:
    case GpuFormat.RGB8Uscaled:
    case GpuFormat.RGBA8Uscaled:
    case GpuFormat.R16Uscaled:
    case GpuFormat.RG16Uscaled:
    case GpuFormat.RGB16Uscaled:
    case GpuFormat.RGBA16Uscaled:
    case GpuFormat.R32Uscaled:
    case GpuFormat.RG32Uscaled:
    case GpuFormat.RGB32Uscaled:
    case GpuFormat.RGBA32Uscaled:
    case GpuFormat.RGB10A2Uscaled:
      return 'uscaled';
    case GpuFormat.R8Sscaled:
    case GpuFormat.RG8Sscaled:
    case GpuFormat.RGB8Sscaled:
    case GpuFormat.RGBA8Sscaled:
    case GpuFormat.R16Sscaled:
    case GpuFormat.RG16Sscaled:
    case GpuFormat.RGB16Sscaled:
    case GpuFormat.RGBA16Sscaled:
    case GpuFormat.R32Sscaled:
    case GpuFormat.RG32Sscaled:
    case GpuFormat.RGB32Sscaled:
    case GpuFormat.RGBA32Sscaled:
    case GpuFormat.RGB10A2Sscaled:
      return 'sscaled';
    default:
      return null;
  }
}

export function gpuTopologyToWebGpu(topology: GpuTopology): GPUPrimitiveTopology {
  switch (topology) {
    case GpuTopology.PointList:
      return 'point-list';
    case GpuTopology.LineList:
      return 'line-list';
    case GpuTopology.LineStrip:
      return 'line-strip';
    case GpuTopology.TriangleStrip:
      return 'triangle-strip';
    case GpuTopology.TriangleList:
    case GpuTopology.TriangleFan:
    case GpuTopology.Quads:
    default:
      return 'triangle-list';
  }
}

export function alignUp8(value: number): number {
  return (value + 7) & ~7;
}

export interface StreamPacketCursor {
  op: GpuCmdOp;
  flags: number;
  byteSize: number;
  offset: number;
}

export class GpuCmdStreamReader {
  #view: DataView;
  #start: number;
  #end: number;
  #cursor: number;
  #packetCount = 0;

  constructor(buffer: ArrayBufferLike, byteOffset = 0, byteLength = buffer.byteLength - byteOffset) {
    this.#view = new DataView(buffer);
    this.#start = byteOffset;
    this.#end = byteOffset + byteLength;
    this.#cursor = byteOffset;
    this.#skipOptionalStreamHeader();
  }

  #isPlausiblePacket(offset: number): boolean {
    if (offset + GPU_CMD_SIZES.Header > this.#end) {
      return false;
    }
    const op = this.#view.getUint16(offset, true);
    const size = this.#view.getUint32(offset + 4, true);
    return op <= GPU_CMD_OP_MAX && size >= GPU_CMD_SIZES.Header && (size & 7) === 0 && offset + size <= this.#end;
  }

  #skipOptionalStreamHeader(): void {
    const remaining = this.#end - this.#start;
    if (remaining < 8) {
      return;
    }
    const magic = this.#view.getUint32(this.#start, true);
    if (magic !== GPU_CMD_STREAM_MAGIC) {
      return;
    }
    const version = this.#view.getUint32(this.#start + 4, true);
    if (version !== GPU_CMD_STREAM_VERSION) {
      throw new Error(`Unsupported GPU command stream version: ${version}`);
    }

    if (remaining >= GPU_CMD_STREAM_HEADER_SIZE) {
      // Canonical C++ GpuCmdStreamHeader (gpu_cmd_writer.hpp):
      //   +0: magic, +4: version, +8: packet_count, +12: total_bytes (multiple of 8)
      const packetCount = this.#view.getUint32(this.#start + 8, true);
      const totalBytes = this.#view.getUint32(this.#start + 12, true);
      const after16 = this.#start + GPU_CMD_STREAM_HEADER_SIZE;
      const payloadOk = after16 === this.#end || this.#isPlausiblePacket(after16);

      if (
        payloadOk &&
        (totalBytes & 7) === 0 &&
        totalBytes === remaining &&
        packetCount <= (totalBytes - GPU_CMD_STREAM_HEADER_SIZE) / GPU_CMD_SIZES.Header
      ) {
        this.#cursor = after16;
        return;
      }

      // Compatibility with legacy 16-byte headers that stored byte length at +8 and count at +12.
      if (
        payloadOk &&
        (packetCount & 7) === 0 &&
        (packetCount === remaining || packetCount === remaining - GPU_CMD_STREAM_HEADER_SIZE)
      ) {
        this.#cursor = after16;
        if (packetCount === remaining - GPU_CMD_STREAM_HEADER_SIZE) {
          this.#end = after16 + packetCount;
        }
        return;
      }

      // 8-byte minimal header (magic + version followed directly by packets).
      if (this.#isPlausiblePacket(this.#start + 8)) {
        this.#cursor = this.#start + 8;
        return;
      }

      // Canonical C++ 16-byte header embedded inside an oversized backing buffer.
      if (
        payloadOk &&
        (totalBytes & 7) === 0 &&
        totalBytes >= GPU_CMD_STREAM_HEADER_SIZE &&
        totalBytes < remaining &&
        packetCount <= (totalBytes - GPU_CMD_STREAM_HEADER_SIZE) / GPU_CMD_SIZES.Header
      ) {
        this.#cursor = after16;
        this.#end = this.#start + totalBytes;
        return;
      }

      this.#cursor = after16;
      return;
    }

    if (this.#isPlausiblePacket(this.#start + 8)) {
      this.#cursor = this.#start + 8;
    }
  }

  get view(): DataView {
    return this.#view;
  }

  get packetCount(): number {
    return this.#packetCount;
  }

  next(out: StreamPacketCursor): boolean {
    if (this.#cursor + GPU_CMD_SIZES.Header > this.#end) {
      return false;
    }
    const offset = this.#cursor;
    const op = this.#view.getUint16(offset, true) as GpuCmdOp;
    const flags = this.#view.getUint16(offset + 2, true);
    const byteSize = this.#view.getUint32(offset + 4, true);

    if (byteSize < GPU_CMD_SIZES.Header || (byteSize & 7) !== 0 || offset + byteSize > this.#end) {
      throw new Error(
        `Malformed GPU command packet at offset 0x${offset.toString(16)}: op=${op}, byteSize=${byteSize}`,
      );
    }

    out.op = op;
    out.flags = flags;
    out.byteSize = byteSize;
    out.offset = offset;
    this.#cursor = offset + byteSize;
    this.#packetCount += 1;
    return true;
  }
}

export class GpuCmdStreamBuilder {
  #buffer: ArrayBuffer;
  #bytes: Uint8Array;
  #view: DataView;
  #cursor: number;
  #packetCount = 0;
  #withHeader: boolean;
  #encoder = new TextEncoder();

  constructor(initialCapacity = 4096, withHeader = true) {
    this.#buffer = new ArrayBuffer(Math.max(initialCapacity, 64));
    this.#bytes = new Uint8Array(this.#buffer);
    this.#view = new DataView(this.#buffer);
    this.#withHeader = withHeader;
    this.#cursor = withHeader ? GPU_CMD_STREAM_HEADER_SIZE : 0;
  }

  #ensure(extraBytes: number): void {
    const needed = this.#cursor + extraBytes;
    if (needed <= this.#buffer.byteLength) {
      return;
    }
    let nextCap = this.#buffer.byteLength * 2;
    while (nextCap < needed) {
      nextCap *= 2;
    }
    const nextBuf = new ArrayBuffer(nextCap);
    new Uint8Array(nextBuf).set(this.#bytes.subarray(0, this.#cursor));
    this.#buffer = nextBuf;
    this.#bytes = new Uint8Array(nextBuf);
    this.#view = new DataView(nextBuf);
  }

  #beginPacket(op: GpuCmdOp, byteSize: number, flags = 0): number {
    const aligned = alignUp8(byteSize);
    this.#ensure(aligned);
    const base = this.#cursor;
    this.#bytes.fill(0, base, base + aligned);
    this.#view.setUint16(base, op, true);
    this.#view.setUint16(base + 2, flags, true);
    this.#view.setUint32(base + 4, aligned, true);
    this.#cursor += aligned;
    this.#packetCount += 1;
    return base;
  }

  createBufferPool(poolId: number, guestRamOffset: bigint, size: bigint, flags = 0): this {
    const base = this.#beginPacket(GpuCmdOp.CreateBufferPool, GPU_CMD_SIZES.CreateBufferPool);
    this.#view.setUint32(base + GPU_CMD_OFFSETS.CreateBufferPool.poolId, poolId, true);
    this.#view.setUint32(base + GPU_CMD_OFFSETS.CreateBufferPool.flags, flags, true);
    this.#view.setBigUint64(base + GPU_CMD_OFFSETS.CreateBufferPool.guestRamOffset, guestRamOffset, true);
    this.#view.setBigUint64(base + GPU_CMD_OFFSETS.CreateBufferPool.size, size, true);
    return this;
  }

  destroyBufferPool(poolId: number): this {
    const base = this.#beginPacket(GpuCmdOp.DestroyBufferPool, GPU_CMD_SIZES.DestroyBufferPool);
    this.#view.setUint32(base + GPU_CMD_OFFSETS.DestroyBufferPool.poolId, poolId, true);
    return this;
  }

  uploadBufferData(poolId: number, offset: bigint, size: bigint, guestRamOffset: bigint): this {
    const base = this.#beginPacket(GpuCmdOp.UploadBufferData, GPU_CMD_SIZES.UploadBufferData);
    this.#view.setUint32(base + GPU_CMD_OFFSETS.UploadBufferData.poolId, poolId, true);
    this.#view.setBigUint64(base + GPU_CMD_OFFSETS.UploadBufferData.offset, offset, true);
    this.#view.setBigUint64(base + GPU_CMD_OFFSETS.UploadBufferData.size, size, true);
    this.#view.setBigUint64(base + GPU_CMD_OFFSETS.UploadBufferData.guestRamOffset, guestRamOffset, true);
    return this;
  }

  createTexture(params: {
    texId: number;
    poolId: number;
    poolOffset: bigint;
    width: number;
    height: number;
    depth?: number;
    levels?: number;
    layers?: number;
    format: GpuFormat;
    target?: GpuTextureTarget;
    flags?: number;
  }): this {
    const base = this.#beginPacket(GpuCmdOp.CreateTexture, GPU_CMD_SIZES.CreateTexture);
    const o = GPU_CMD_OFFSETS.CreateTexture;
    this.#view.setUint32(base + o.texId, params.texId, true);
    this.#view.setUint32(base + o.poolId, params.poolId, true);
    this.#view.setBigUint64(base + o.poolOffset, params.poolOffset, true);
    this.#view.setUint32(base + o.width, params.width, true);
    this.#view.setUint32(base + o.height, params.height, true);
    this.#view.setUint32(base + o.depth, params.depth ?? 1, true);
    this.#view.setUint32(base + o.levels, params.levels ?? 1, true);
    this.#view.setUint32(base + o.layers, params.layers ?? 1, true);
    this.#view.setUint32(base + o.format, params.format, true);
    this.#view.setUint32(base + o.target, params.target ?? GpuTextureTarget.Tex2D, true);
    this.#view.setUint32(base + o.flags, params.flags ?? 0, true);
    return this;
  }

  destroyTexture(texId: number): this {
    const base = this.#beginPacket(GpuCmdOp.DestroyTexture, GPU_CMD_SIZES.DestroyTexture);
    this.#view.setUint32(base + GPU_CMD_OFFSETS.DestroyTexture.texId, texId, true);
    return this;
  }

  uploadTexture(params: {
    texId: number;
    mipLevel?: number;
    arrayLayer?: number;
    isBlockLinear?: boolean;
    gobHeightLog2?: number;
    rowStride?: number;
    guestRamOffset: bigint;
    byteSize: bigint;
  }): this {
    const base = this.#beginPacket(GpuCmdOp.UploadTexture, GPU_CMD_SIZES.UploadTexture);
    const o = GPU_CMD_OFFSETS.UploadTexture;
    this.#view.setUint32(base + o.texId, params.texId, true);
    this.#view.setUint32(base + o.mipLevel, params.mipLevel ?? 0, true);
    this.#view.setUint32(base + o.arrayLayer, params.arrayLayer ?? 0, true);
    this.#view.setUint32(base + o.isBlockLinear, params.isBlockLinear ? 1 : 0, true);
    this.#view.setUint32(base + o.gobHeightLog2, params.gobHeightLog2 ?? 4, true);
    this.#view.setUint32(base + o.rowStride, params.rowStride ?? 0, true);
    this.#view.setBigUint64(base + o.guestRamOffset, params.guestRamOffset, true);
    this.#view.setBigUint64(base + o.byteSize, params.byteSize, true);
    return this;
  }

  createSampler(params: {
    samplerId: number;
    minFilter?: number;
    magFilter?: number;
    wrapS?: number;
    wrapT?: number;
    wrapR?: number;
    lodMin?: number;
    lodMax?: number;
    maxAniso?: number;
    compareMode?: number;
    compareFunc?: number;
    mipFilter?: number;
  }): this {
    const base = this.#beginPacket(GpuCmdOp.CreateSampler, GPU_CMD_SIZES.CreateSampler);
    const o = GPU_CMD_OFFSETS.CreateSampler;
    this.#view.setUint32(base + o.samplerId, params.samplerId, true);
    this.#view.setUint32(base + o.minFilter, params.minFilter ?? 1, true);
    this.#view.setUint32(base + o.magFilter, params.magFilter ?? 1, true);
    this.#view.setUint32(base + o.wrapS, params.wrapS ?? 2, true);
    this.#view.setUint32(base + o.wrapT, params.wrapT ?? 2, true);
    this.#view.setUint32(base + o.wrapR, params.wrapR ?? 2, true);
    this.#view.setFloat32(base + o.lodMin, params.lodMin ?? 0, true);
    this.#view.setFloat32(base + o.lodMax, params.lodMax ?? 32, true);
    this.#view.setFloat32(base + o.maxAniso, params.maxAniso ?? 1, true);
    this.#view.setUint32(base + o.compareMode, params.compareMode ?? 0, true);
    this.#view.setUint32(base + o.compareFunc, params.compareFunc ?? 0, true);
    this.#view.setUint32(base + o.mipFilter, params.mipFilter ?? 1, true);
    return this;
  }

  destroySampler(samplerId: number): this {
    const base = this.#beginPacket(GpuCmdOp.DestroySampler, GPU_CMD_SIZES.DestroySampler);
    this.#view.setUint32(base + GPU_CMD_OFFSETS.DestroySampler.samplerId, samplerId, true);
    return this;
  }

  createShaderModule(shaderId: number, stage: GpuShaderStage, wgslSource: string): this {
    const utf8 = this.#encoder.encode(wgslSource);
    const base = this.#beginPacket(
      GpuCmdOp.CreateShaderModule,
      GPU_CMD_SIZES.CreateShaderModuleHeader + utf8.byteLength,
    );
    const o = GPU_CMD_OFFSETS.CreateShaderModule;
    this.#view.setUint32(base + o.shaderId, shaderId, true);
    this.#view.setUint32(base + o.stage, stage, true);
    this.#view.setUint32(base + o.wgslByteLen, utf8.byteLength, true);
    this.#view.setUint32(base + o.reserved, 0, true);
    this.#bytes.set(utf8, base + o.wgslData);
    return this;
  }

  setRenderTargets(
    colorTexIds: readonly number[],
    depthTexId: number,
    width: number,
    height: number,
    colorViewFormats?: readonly number[],
    colorViewMips?: readonly number[],
    colorViewLayers?: readonly number[],
    depthViewMip = 0,
    depthViewLayer = 0,
  ): this {
    const base = this.#beginPacket(GpuCmdOp.SetRenderTargets, GPU_CMD_SIZES.SetRenderTargets);
    const o = GPU_CMD_OFFSETS.SetRenderTargets;
    const count = Math.min(colorTexIds.length, 8);
    this.#view.setUint32(base + o.colorCount, count, true);
    this.#view.setUint32(base + o.depthTexId, depthTexId, true);
    this.#view.setUint32(base + o.width, width, true);
    this.#view.setUint32(base + o.height, height, true);
    for (let i = 0; i < count; i += 1) {
      this.#view.setUint32(base + o.colorTexIds + i * 4, colorTexIds[i]!, true);
      if (colorViewFormats && i < colorViewFormats.length) {
        this.#view.setUint8(base + o.colorViewFormats + i, (colorViewFormats[i] ?? 0) & 0xff);
      }
      if (colorViewMips && i < colorViewMips.length) {
        this.#view.setUint8(base + o.colorViewMips + i, (colorViewMips[i] ?? 0) & 0xff);
      }
      if (colorViewLayers && i < colorViewLayers.length) {
        this.#view.setUint16(base + o.colorViewLayers + i * 2, (colorViewLayers[i] ?? 0) & 0xffff, true);
      }
    }
    this.#view.setUint8(base + o.depthViewMip, depthViewMip & 0xff);
    this.#view.setUint16(base + o.depthViewLayer, depthViewLayer & 0xffff, true);
    return this;
  }

  setViewport(x: number, y: number, w: number, h: number, zNear = 0, zFar = 1): this {
    const base = this.#beginPacket(GpuCmdOp.SetViewport, GPU_CMD_SIZES.SetViewport);
    const o = GPU_CMD_OFFSETS.SetViewport;
    this.#view.setFloat32(base + o.x, x, true);
    this.#view.setFloat32(base + o.y, y, true);
    this.#view.setFloat32(base + o.w, w, true);
    this.#view.setFloat32(base + o.h, h, true);
    this.#view.setFloat32(base + o.zNear, zNear, true);
    this.#view.setFloat32(base + o.zFar, zFar, true);
    return this;
  }

  setScissor(x: number, y: number, w: number, h: number): this {
    const base = this.#beginPacket(GpuCmdOp.SetScissor, GPU_CMD_SIZES.SetScissor);
    const o = GPU_CMD_OFFSETS.SetScissor;
    this.#view.setInt32(base + o.x, x, true);
    this.#view.setInt32(base + o.y, y, true);
    this.#view.setInt32(base + o.w, w, true);
    this.#view.setInt32(base + o.h, h, true);
    return this;
  }

  setPipelineState(params: {
    vsId: number;
    fsId: number;
    topology?: GpuTopology;
    cullMode?: number;
    frontFace?: number;
    depthTest?: number;
    depthWrite?: number;
    depthFunc?: number;
    blendEnable?: number;
    blendSrcRgb?: number;
    blendDstRgb?: number;
    blendOpRgb?: number;
    blendSrcA?: number;
    blendDstA?: number;
    blendOpA?: number;
    colorWriteMask?: number;
    depthBias?: number;
    depthBiasSlope?: number;
    depthBiasClamp?: number;
    stencil?: number;
    stencilMasks?: number;
    stencilRef?: number;
    flags?: number;
  }): this {
    const base = this.#beginPacket(
      GpuCmdOp.SetPipelineState,
      GPU_CMD_SIZES.SetPipelineState,
      params.flags ?? 0,
    );
    const o = GPU_CMD_OFFSETS.SetPipelineState;
    this.#view.setUint32(base + o.vsId, params.vsId, true);
    this.#view.setUint32(base + o.fsId, params.fsId, true);
    this.#view.setUint32(base + o.topology, params.topology ?? GpuTopology.TriangleList, true);
    this.#view.setUint32(base + o.cullMode, params.cullMode ?? 0, true);
    this.#view.setUint32(base + o.frontFace, params.frontFace ?? 0, true);
    this.#view.setUint32(base + o.depthTest, params.depthTest ?? 0, true);
    this.#view.setUint32(base + o.depthWrite, params.depthWrite ?? 0, true);
    this.#view.setUint32(base + o.depthFunc, params.depthFunc ?? 1, true);
    this.#view.setUint32(base + o.blendEnable, params.blendEnable ?? 0, true);
    this.#view.setUint32(base + o.blendSrcRgb, params.blendSrcRgb ?? 1, true);
    this.#view.setUint32(base + o.blendDstRgb, params.blendDstRgb ?? 0, true);
    this.#view.setUint32(base + o.blendOpRgb, params.blendOpRgb ?? 0, true);
    this.#view.setUint32(base + o.blendSrcA, params.blendSrcA ?? 1, true);
    this.#view.setUint32(base + o.blendDstA, params.blendDstA ?? 0, true);
    this.#view.setUint32(base + o.blendOpA, params.blendOpA ?? 0, true);
    this.#view.setUint32(base + o.colorWriteMask, params.colorWriteMask ?? 0xf, true);
    this.#view.setFloat32(base + o.depthBias, params.depthBias ?? 0, true);
    this.#view.setFloat32(base + o.depthBiasSlope, params.depthBiasSlope ?? 0, true);
    this.#view.setFloat32(base + o.depthBiasClamp, params.depthBiasClamp ?? 0, true);
    this.#view.setUint32(base + o.stencil, params.stencil ?? 0, true);
    this.#view.setUint32(base + o.stencilMasks, params.stencilMasks ?? 0xffff, true);
    this.#view.setUint32(base + o.stencilRef, params.stencilRef ?? 0, true);
    return this;
  }

  setVertexFormat(
    attribs: ReadonlyArray<{ location: number; stream: number; offset: number; format: GpuFormat }>,
    streams: ReadonlyArray<{ stride: number; divisor?: number }>,
  ): this {
    const byteSize =
      GPU_CMD_SIZES.SetVertexFormatHeader +
      attribs.length * GPU_CMD_SIZES.VertexAttrib +
      streams.length * GPU_CMD_SIZES.VertexStream;
    const base = this.#beginPacket(GpuCmdOp.SetVertexFormat, byteSize);
    const o = GPU_CMD_OFFSETS.SetVertexFormat;
    this.#view.setUint32(base + o.attribCount, attribs.length, true);
    this.#view.setUint32(base + o.streamCount, streams.length, true);

    let cursor = base + o.data;
    for (const attrib of attribs) {
      this.#view.setUint32(cursor, attrib.location, true);
      this.#view.setUint32(cursor + 4, attrib.stream, true);
      this.#view.setUint32(cursor + 8, attrib.offset, true);
      this.#view.setUint32(cursor + 12, attrib.format, true);
      cursor += GPU_CMD_SIZES.VertexAttrib;
    }
    for (const stream of streams) {
      this.#view.setUint32(cursor, stream.stride, true);
      this.#view.setUint32(cursor + 4, stream.divisor ?? 0, true);
      cursor += GPU_CMD_SIZES.VertexStream;
    }
    return this;
  }

  bindBuffer(
    op:
      | typeof GpuCmdOp.BindVertexBuffer
      | typeof GpuCmdOp.BindIndexBuffer
      | typeof GpuCmdOp.BindUniformBuffer
      | typeof GpuCmdOp.BindStorageBuffer,
    stage: number,
    slot: number,
    poolId: number,
    offset: bigint,
    size: bigint,
    extra = 0,
  ): this {
    const base = this.#beginPacket(op, GPU_CMD_SIZES.BindBuffer);
    const o = GPU_CMD_OFFSETS.BindBuffer;
    this.#view.setUint32(base + o.stage, stage, true);
    this.#view.setUint32(base + o.slot, slot, true);
    this.#view.setUint32(base + o.poolId, poolId, true);
    this.#view.setUint32(base + o.extra, extra, true);
    this.#view.setBigUint64(base + o.offset, offset, true);
    this.#view.setBigUint64(base + o.size, size, true);
    return this;
  }

  bindTextureSampler(stage: number, slot: number, texId: number, samplerId: number): this {
    const base = this.#beginPacket(GpuCmdOp.BindTextureSampler, GPU_CMD_SIZES.BindTextureSampler);
    const o = GPU_CMD_OFFSETS.BindTextureSampler;
    this.#view.setUint32(base + o.stage, stage, true);
    this.#view.setUint32(base + o.slot, slot, true);
    this.#view.setUint32(base + o.texId, texId, true);
    this.#view.setUint32(base + o.samplerId, samplerId, true);
    return this;
  }

  clearColor(rtIndex: number, r: number, g: number, b: number, a: number, mask = 0xf): this {
    const base = this.#beginPacket(GpuCmdOp.ClearColor, GPU_CMD_SIZES.ClearColor);
    const o = GPU_CMD_OFFSETS.ClearColor;
    this.#view.setUint32(base + o.rtIndex, rtIndex, true);
    this.#view.setUint32(base + o.mask, mask & 0xf, true);
    this.#view.setFloat32(base + o.r, r, true);
    this.#view.setFloat32(base + o.g, g, true);
    this.#view.setFloat32(base + o.b, b, true);
    this.#view.setFloat32(base + o.a, a, true);
    return this;
  }

  clearDepthStencil(depth: number, stencil: number, mask: number): this {
    const base = this.#beginPacket(GpuCmdOp.ClearDepthStencil, GPU_CMD_SIZES.ClearDepthStencil);
    const o = GPU_CMD_OFFSETS.ClearDepthStencil;
    this.#view.setFloat32(base + o.depth, depth, true);
    this.#view.setUint32(base + o.stencil, stencil, true);
    this.#view.setUint32(base + o.mask, mask, true);
    return this;
  }

  drawArrays(
    topology: GpuTopology,
    first: number,
    count: number,
    baseInstance = 0,
    instanceCount = 1,
  ): this {
    const base = this.#beginPacket(GpuCmdOp.DrawArrays, GPU_CMD_SIZES.DrawArrays);
    const o = GPU_CMD_OFFSETS.DrawArrays;
    this.#view.setUint32(base + o.topology, topology, true);
    this.#view.setUint32(base + o.first, first, true);
    this.#view.setUint32(base + o.count, count, true);
    this.#view.setUint32(base + o.baseInstance, baseInstance, true);
    this.#view.setUint32(base + o.instanceCount, instanceCount, true);
    return this;
  }

  drawElements(
    topology: GpuTopology,
    indexType: GpuIndexType,
    count: number,
    indexOffset: bigint,
    baseVertex = 0,
    baseInstance = 0,
    instanceCount = 1,
  ): this {
    const base = this.#beginPacket(GpuCmdOp.DrawElements, GPU_CMD_SIZES.DrawElements);
    const o = GPU_CMD_OFFSETS.DrawElements;
    this.#view.setUint32(base + o.topology, topology, true);
    this.#view.setUint32(base + o.indexType, indexType, true);
    this.#view.setUint32(base + o.count, count, true);
    this.#view.setInt32(base + o.baseVertex, baseVertex, true);
    this.#view.setUint32(base + o.baseInstance, baseInstance, true);
    this.#view.setUint32(base + o.instanceCount, instanceCount, true);
    this.#view.setBigUint64(base + o.indexOffset, indexOffset, true);
    return this;
  }

  dispatchCompute(csId: number, groupsX: number, groupsY: number, groupsZ: number): this {
    const base = this.#beginPacket(GpuCmdOp.DispatchCompute, GPU_CMD_SIZES.DispatchCompute);
    const o = GPU_CMD_OFFSETS.DispatchCompute;
    this.#view.setUint32(base + o.csId, csId, true);
    this.#view.setUint32(base + o.groupsX, groupsX, true);
    this.#view.setUint32(base + o.groupsY, groupsY, true);
    this.#view.setUint32(base + o.groupsZ, groupsZ, true);
    return this;
  }

  copyBufferToBuffer(
    srcPool: number,
    srcOff: bigint,
    dstPool: number,
    dstOff: bigint,
    size: bigint,
  ): this {
    const base = this.#beginPacket(GpuCmdOp.CopyBufferToBuffer, GPU_CMD_SIZES.CopyBufferToBuffer);
    const o = GPU_CMD_OFFSETS.CopyBufferToBuffer;
    this.#view.setUint32(base + o.srcPool, srcPool, true);
    this.#view.setUint32(base + o.dstPool, dstPool, true);
    this.#view.setBigUint64(base + o.srcOff, srcOff, true);
    this.#view.setBigUint64(base + o.dstOff, dstOff, true);
    this.#view.setBigUint64(base + o.size, size, true);
    return this;
  }

  copyTextureToTexture(params: {
    srcTex: number;
    dstTex: number;
    srcX?: number;
    srcY?: number;
    srcZ?: number;
    srcMip?: number;
    srcLayer?: number;
    dstX?: number;
    dstY?: number;
    dstZ?: number;
    dstMip?: number;
    dstLayer?: number;
    w: number;
    h: number;
    d?: number;
  }): this {
    const base = this.#beginPacket(GpuCmdOp.CopyTextureToTexture, GPU_CMD_SIZES.CopyTextureToTexture);
    const o = GPU_CMD_OFFSETS.CopyTextureToTexture;
    this.#view.setUint32(base + o.srcTex, params.srcTex, true);
    this.#view.setUint32(base + o.dstTex, params.dstTex, true);
    this.#view.setUint32(base + o.srcX, params.srcX ?? 0, true);
    this.#view.setUint32(base + o.srcY, params.srcY ?? 0, true);
    this.#view.setUint32(base + o.srcZ, params.srcZ ?? 0, true);
    this.#view.setUint32(base + o.srcMip, params.srcMip ?? 0, true);
    this.#view.setUint32(base + o.srcLayer, params.srcLayer ?? 0, true);
    this.#view.setUint32(base + o.dstX, params.dstX ?? 0, true);
    this.#view.setUint32(base + o.dstY, params.dstY ?? 0, true);
    this.#view.setUint32(base + o.dstZ, params.dstZ ?? 0, true);
    this.#view.setUint32(base + o.dstMip, params.dstMip ?? 0, true);
    this.#view.setUint32(base + o.dstLayer, params.dstLayer ?? 0, true);
    this.#view.setUint32(base + o.w, params.w, true);
    this.#view.setUint32(base + o.h, params.h, true);
    this.#view.setUint32(base + o.d, params.d ?? 1, true);
    return this;
  }

  present(
    texId: number,
    cropX = 0,
    cropY = 0,
    cropW = 0,
    cropH = 0,
    swapInterval = 1,
    flags = 0,
  ): this {
    const base = this.#beginPacket(GpuCmdOp.Present, GPU_CMD_SIZES.Present, flags);
    const o = GPU_CMD_OFFSETS.Present;
    this.#view.setUint32(base + o.texId, texId, true);
    this.#view.setUint32(base + o.swapInterval, swapInterval, true);
    this.#view.setInt32(base + o.cropX, cropX, true);
    this.#view.setInt32(base + o.cropY, cropY, true);
    this.#view.setInt32(base + o.cropW, cropW, true);
    this.#view.setInt32(base + o.cropH, cropH, true);
    return this;
  }

  signalSync(syncId: number, value: bigint): this {
    const base = this.#beginPacket(GpuCmdOp.SignalSync, GPU_CMD_SIZES.SignalSync);
    const o = GPU_CMD_OFFSETS.SignalSync;
    this.#view.setUint32(base + o.syncId, syncId, true);
    this.#view.setBigUint64(base + o.value, value, true);
    return this;
  }

  setBlendConstant(r: number, g: number, b: number, a: number): this {
    const base = this.#beginPacket(GpuCmdOp.SetBlendConstant, GPU_CMD_SIZES.SetBlendConstant);
    const o = GPU_CMD_OFFSETS.SetBlendConstant;
    this.#view.setFloat32(base + o.r, r, true);
    this.#view.setFloat32(base + o.g, g, true);
    this.#view.setFloat32(base + o.b, b, true);
    this.#view.setFloat32(base + o.a, a, true);
    return this;
  }

  resetSamples(): this {
    this.#beginPacket(GpuCmdOp.ResetSamples, GPU_CMD_SIZES.ResetSamples);
    return this;
  }

  reportSamples(address: bigint, estimate: bigint, seq: number): this {
    const base = this.#beginPacket(GpuCmdOp.ReportSamples, GPU_CMD_SIZES.ReportSamples);
    const o = GPU_CMD_OFFSETS.ReportSamples;
    this.#view.setBigUint64(base + o.address, address, true);
    this.#view.setBigUint64(base + o.estimate, estimate, true);
    this.#view.setUint32(base + o.seq, seq, true);
    return this;
  }

  readTexture(texId: number, width: number, height: number, seq: number): this {
    const base = this.#beginPacket(GpuCmdOp.ReadTexture, GPU_CMD_SIZES.ReadTexture);
    const o = GPU_CMD_OFFSETS.ReadTexture;
    this.#view.setUint32(base + o.texId, texId, true);
    this.#view.setUint32(base + o.width, width, true);
    this.#view.setUint32(base + o.height, height, true);
    this.#view.setUint32(base + o.seq, seq, true);
    return this;
  }

  finish(): Uint8Array {
    if (this.#withHeader) {
      this.#view.setUint32(0, GPU_CMD_STREAM_MAGIC, true);
      this.#view.setUint32(4, GPU_CMD_STREAM_VERSION, true);
      this.#view.setUint32(8, this.#packetCount, true);
      this.#view.setUint32(12, this.#cursor, true);
    }
    return this.#bytes.slice(0, this.#cursor);
  }
}
