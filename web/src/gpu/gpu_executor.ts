import type { PipelineCache } from './pipeline_cache.ts';
import type { SampleReportCallback } from './sample_counter.ts';
import type { TargetPixelsCallback } from './target_reader.ts';

export type GpuBackendKind = 'webgpu' | 'webgl2';
export type AstcRecompressMode = 'off' | 'bc3' | 'bc7';
export type BcnEncodeFn = (
  mode: 'bc3' | 'bc7',
  rgba: Uint8Array,
  width: number,
  height: number,
) => Uint8Array | null;

/** What a BC texture is stored as on a GPU that can't read BC. */
export type BcStorage =
  | { kind: 'astc'; format: 1 | 2 | 3 | 4 | 7 }
  | { kind: 'unpacked'; channels: 1 | 2; signed: boolean }
  /** A texture that a game renders blocks into, which only works uncompressed. */
  | { kind: 'rgba8'; format: 1 | 2 | 3 | 4 | 7 };
export type BcTranscodeFn = (
  storage: Exclude<BcStorage, { kind: 'rgba8' }>,
  data: Uint8Array,
  rowBytes: number,
  blocksX: number,
  blocksY: number,
  swizzle: number,
) => Uint8Array | null;

export interface VideoCropRect {
  x: number;
  y: number;
  width: number;
  height: number;
}

export interface GpuExecutorStats {
  backend: GpuBackendKind;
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

export interface GpuErrorCallback {
  (message: string): void;
}

export interface GpuExecutor {
  readonly backend: GpuBackendKind;
  readonly isReady: boolean;
  setErrorCallback(onError: GpuErrorCallback | null): void;
  initialize(): Promise<GpuExecutorStats>;
  ensureDeviceReady(): Promise<boolean>;
  /** Receives the sample counts games ask for. */
  setSampleReportCallback(onReports: SampleReportCallback | null): void;
  /** Receives what games drew into textures that they read with the CPU. */
  setTargetPixelsCallback(onPixels: TargetPixelsCallback | null): void;
  /** Resolves once every count and target the slot has asked for so far was handed to its callback. */
  finishReports(slotId: string): Promise<void>;
  setActiveSlot(slotId: string): void;
  setForegroundSlot(slotId: string): void;
  setPartialSlot(slotId: string | null, visible: boolean): void;
  setOverlaySlot(slotId: string | null, visible: boolean): void;
  setAstcRecompression(mode: AstcRecompressMode, encoder: BcnEncodeFn | null): void;
  setBcTranscoder?(transcode: BcTranscodeFn | null): void;
  /** Leaves the largest level out of big compressed textures created from now on. */
  setReducedTextures?(reduced: boolean): void;
  attachPipelineCache?(slotId: string, cache: PipelineCache): Promise<number>;
  resetSlot(slotId: string): void;
  compositeNow(): void;
  resetGuestResources(): void;
  getStats(): GpuExecutorStats;
  executeStream(
    streamBuffer: ArrayBufferLike,
    guestRam: Uint8Array,
    byteOffset?: number,
    byteLength?: number,
  ): number;
  blitExternalVideoFrame(
    dstTexId: number,
    frame: VideoFrame,
    crop: VideoCropRect,
    dstWidth: number,
    dstHeight: number,
  ): boolean;
  readbackTexture(
    slotId: string,
    texId: number,
    x: number,
    y: number,
    width: number,
    height: number,
    mipLevel: number,
    arrayLayer: number,
  ): Promise<Uint8Array | null>;
  capturePresentedFrameRgba(
    slotId: string,
    width?: number,
    height?: number,
  ): Promise<Uint8Array | null>;
  runSelfTest(phaseRadians?: number): GpuExecutorStats;
  destroy(): void;
}
