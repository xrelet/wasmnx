// Hardware-accelerated browser WebCodecs NVDEC decoder + zero-copy WebGPU VIC blit bridge.

export interface VideoCropRect {
  x: number;
  y: number;
  width: number;
  height: number;
}

export interface VideoDecodeJobPayload {
  kind: 'decode';
  codec: 'h264' | 'vp8' | 'unknown';
  codec_str: string;
  is_keyframe: boolean;
  surface_key: string;
  luma_va: string;
  chroma_va: string;
  width: number;
  height: number;
  output_surface_index: number;
  frame_index: number;
  data_ptr: number;
  data_size: number;
}

export interface VicBlitJobPayload {
  kind: 'vic_blit';
  surface_key: string;
  src_luma_va: string;
  src_chroma_va: string;
  src_width: number;
  src_height: number;
  crop_x: number;
  crop_y: number;
  crop_w: number;
  crop_h: number;
  dst_tex_id: number;
  dst_va: string;
  dst_chroma_va: string;
  dst_width: number;
  dst_height: number;
  dst_stride: number;
  dst_pixel_format: number;
  dst_block_linear: boolean;
  dst_gob_height_log2: number;
}

export type VideoJobPayload = VideoDecodeJobPayload | VicBlitJobPayload;

export interface VideoEmulatorModule {
  wasmMemory: WebAssembly.Memory;
  _malloc(size: number): number;
  _free(ptr: number): void;
  UTF8ToString(ptr: number): string;
  _wasmnx_emu_video_pending_count(): number;
  _wasmnx_emu_video_pop_job_json(): bigint;
  _wasmnx_emu_video_write_guest_bytes(guestVa: bigint, srcPtr: bigint, size: number): number;
}

export interface VideoBlitExecutor {
  readonly isReady: boolean;
  blitExternalVideoFrame(
    dstTexId: number,
    frame: VideoFrame,
    crop: VideoCropRect,
    dstWidth: number,
    dstHeight: number,
  ): boolean;
}

export type VideoBridgeLogger = (level: 'info' | 'warn' | 'error', message: string) => void;

interface AvcVideoDecoderConfig extends VideoDecoderConfig {
  avc?: { format: 'annexb' | 'avc' };
}

interface PendingDecodeEntry {
  surfaceKey: string;
  resolve: () => void;
  promise: Promise<void>;
}

interface CodecDecoderState {
  decoder: VideoDecoder;
  codecFamily: 'h264' | 'vp8';
  configuredCodecStr: string;
  configuredWidth: number;
  configuredHeight: number;
  needsKeyframe: boolean;
  pendingTimestamps: Map<number, PendingDecodeEntry>;
  lastError: string | null;
}

export interface VideoBridgeStats {
  decodedFrames: number;
  gpuBlits: number;
  cpuFallbacks: number;
  cachedSurfaces: number;
  available: boolean;
}

const MAX_CACHED_SURFACES = 32;
const VIC_FMT_A8R8G8B8 = 32;
const VIC_FMT_B8G8R8A8 = 33;
const VIC_FMT_X8R8G8B8 = 36;
const VIC_FMT_B8G8R8X8 = 37;
const VIC_FMT_NV12_UV = 67;
const VIC_FMT_NV12_VU = 68;

const GOB_WIDTH_BYTES = 64;
const GOB_HEIGHT_ROWS = 8;
const GOB_SIZE_BYTES = GOB_WIDTH_BYTES * GOB_HEIGHT_ROWS;

function swizzleBlockLinear(
  linear: Uint8Array,
  width: number,
  height: number,
  bytesPerPixel: number,
  gobHeightLog2: number,
  srcRowStride: number,
): Uint8Array {
  const rowBytes = width * bytesPerPixel;
  const clampedGobLog2 = Math.min(Math.max(gobHeightLog2, 0), 5);
  let blockHeightGobs = 1 << clampedGobLog2;
  while (blockHeightGobs > 1 && (blockHeightGobs >> 1) * GOB_HEIGHT_ROWS >= height) {
    blockHeightGobs >>= 1;
  }

  const gobsX = Math.ceil(rowBytes / GOB_WIDTH_BYTES);
  const blockHeightRows = blockHeightGobs * GOB_HEIGHT_ROWS;
  const blocksY = Math.ceil(height / blockHeightRows);
  const blockSizeBytes = blockHeightGobs * GOB_SIZE_BYTES;
  const rowOfBlocksBytes = gobsX * blockSizeBytes;
  const out = new Uint8Array(blocksY * rowOfBlocksBytes);

  for (let y = 0; y < height; y += 1) {
    const blockY = Math.floor(y / blockHeightRows);
    const inBlockY = y % blockHeightRows;
    const gobY = inBlockY >> 3;
    const yInGob = y & 7;
    const rowSrcOffset = y * srcRowStride;

    for (let x = 0; x < width; x += 1) {
      const byteX = x * bytesPerPixel;
      const gobX = byteX >> 6;
      const xInGob = byteX & 63;

      const intraGob =
        ((xInGob & 0x3f) >> 5) * 256 +
        ((yInGob & 7) >> 1) * 64 +
        ((xInGob & 0x1f) >> 4) * 32 +
        (yInGob & 1) * 16 +
        (xInGob & 0x0f);

      const dstOffset =
        blockY * rowOfBlocksBytes + gobX * blockSizeBytes + gobY * GOB_SIZE_BYTES + intraGob;
      const srcOffset = rowSrcOffset + byteX;

      if (srcOffset + bytesPerPixel <= linear.byteLength && dstOffset + bytesPerPixel <= out.byteLength) {
        for (let b = 0; b < bytesPerPixel; b += 1) {
          out[dstOffset + b] = linear[srcOffset + b]!;
        }
      }
    }
  }

  return out;
}

export class NvdecWebCodecsBridge {
  #decoders = new Map<'h264' | 'vp8', CodecDecoderState>();
  #surfaces = new Map<string, VideoFrame>();
  #logger: VideoBridgeLogger | null;
  #unavailableWarned = false;
  #nextTimestampUs = 16667;
  #decodedFrames = 0;
  #gpuBlits = 0;
  #cpuFallbacks = 0;
  #readbackCanvas: OffscreenCanvas | null = null;

  constructor(logger?: VideoBridgeLogger) {
    this.#logger = logger ?? null;
  }

  get isAvailable(): boolean {
    return (
      typeof globalThis.VideoDecoder === 'function' &&
      typeof globalThis.EncodedVideoChunk === 'function'
    );
  }

  getStats(): VideoBridgeStats {
    return {
      decodedFrames: this.#decodedFrames,
      gpuBlits: this.#gpuBlits,
      cpuFallbacks: this.#cpuFallbacks,
      cachedSurfaces: this.#surfaces.size,
      available: this.isAvailable,
    };
  }

  getSurfaceFrame(surfaceKey: string): VideoFrame | undefined {
    return this.#surfaces.get(surfaceKey);
  }

  async drainPending(
    emu: VideoEmulatorModule,
    gpu: VideoBlitExecutor | null,
    flushGpuCommands?: () => void,
  ): Promise<number> {
    let processed = 0;
    while (emu._wasmnx_emu_video_pending_count() > 0) {
      const jsonPtr = Number(emu._wasmnx_emu_video_pop_job_json());
      if (jsonPtr === 0) {
        break;
      }
      const jsonStr = emu.UTF8ToString(jsonPtr);
      if (!jsonStr || jsonStr === '{}') {
        break;
      }
      const job = JSON.parse(jsonStr) as VideoJobPayload;
      if (job.kind === 'decode') {
        await this.#handleDecodeJob(emu, job);
      } else if (job.kind === 'vic_blit') {
        await this.#handleVicBlitJob(emu, gpu, job, flushGpuCommands);
      }
      processed += 1;
    }
    return processed;
  }

  #log(level: 'info' | 'warn' | 'error', message: string): void {
    this.#logger?.(level, message);
  }

  #storeSurfaceFrame(surfaceKey: string, frame: VideoFrame): void {
    const existing = this.#surfaces.get(surfaceKey);
    if (existing) {
      existing.close();
      this.#surfaces.delete(surfaceKey);
    }
    this.#surfaces.set(surfaceKey, frame);
    while (this.#surfaces.size > MAX_CACHED_SURFACES) {
      const oldest = this.#surfaces.entries().next();
      if (oldest.done) break;
      const [oldKey, oldFrame] = oldest.value;
      oldFrame.close();
      this.#surfaces.delete(oldKey);
    }
  }

  #getOrCreateDecoder(
    codecFamily: 'h264' | 'vp8',
    codecStr: string,
    width: number,
    height: number,
  ): CodecDecoderState | null {
    if (!this.isAvailable) {
      if (!this.#unavailableWarned) {
        this.#unavailableWarned = true;
        this.#log('warn', 'WebCodecs VideoDecoder is unavailable in this browser; skipping video decode.');
      }
      return null;
    }

    let state = this.#decoders.get(codecFamily);
    const needsRecreate = !state || state.decoder.state === 'closed';

    if (needsRecreate) {
      const pendingTimestamps = new Map<number, PendingDecodeEntry>();
      const created: CodecDecoderState = {
        decoder: null as unknown as VideoDecoder,
        codecFamily,
        configuredCodecStr: '',
        configuredWidth: 0,
        configuredHeight: 0,
        needsKeyframe: true,
        pendingTimestamps,
        lastError: null,
      };

      created.decoder = new globalThis.VideoDecoder({
        output: (frame: VideoFrame) => {
          this.#decodedFrames += 1;
          const ts = frame.timestamp;
          const entry = created.pendingTimestamps.get(ts);
          if (entry) {
            created.pendingTimestamps.delete(ts);
            this.#storeSurfaceFrame(entry.surfaceKey, frame);
            entry.resolve();
            return;
          }
          // Fallback: if decoder emitted a frame whose timestamp was remapped, match oldest pending slot
          const first = created.pendingTimestamps.entries().next();
          if (!first.done) {
            const [firstTs, firstEntry] = first.value;
            created.pendingTimestamps.delete(firstTs);
            this.#storeSurfaceFrame(firstEntry.surfaceKey, frame);
            firstEntry.resolve();
            return;
          }
          frame.close();
        },
        error: (err: DOMException) => {
          created.lastError = err?.message || String(err);
          created.needsKeyframe = true;
          this.#log('error', `VideoDecoder (${codecFamily}) error: ${created.lastError}`);
          for (const pending of created.pendingTimestamps.values()) {
            pending.resolve();
          }
          created.pendingTimestamps.clear();
        },
      });

      this.#decoders.set(codecFamily, created);
      state = created;
    }

    const activeState = state!;
    const dimsChanged =
      activeState.configuredCodecStr !== codecStr ||
      activeState.configuredWidth !== width ||
      activeState.configuredHeight !== height ||
      activeState.decoder.state === 'unconfigured';

    if (dimsChanged) {
      const config: AvcVideoDecoderConfig = {
        codec: codecStr,
        codedWidth: Math.max(16, width),
        codedHeight: Math.max(16, height),
        optimizeForLatency: true,
      };
      if (codecFamily === 'h264') {
        config.avc = { format: 'annexb' };
      }
      try {
        activeState.decoder.configure(config);
        activeState.configuredCodecStr = codecStr;
        activeState.configuredWidth = width;
        activeState.configuredHeight = height;
        activeState.needsKeyframe = true;
      } catch (err) {
        const msg = err instanceof Error ? err.message : String(err);
        this.#log('error', `VideoDecoder.configure(${codecStr}) failed: ${msg}`);
        return null;
      }
    }

    return activeState;
  }

  async #handleDecodeJob(emu: VideoEmulatorModule, job: VideoDecodeJobPayload): Promise<void> {
    if (job.codec !== 'h264' && job.codec !== 'vp8') {
      return;
    }
    if (job.data_ptr === 0 || job.data_size <= 0) {
      return;
    }

    const state = this.#getOrCreateDecoder(job.codec, job.codec_str, job.width, job.height);
    if (!state) {
      return;
    }

    if (state.needsKeyframe && !job.is_keyframe) {
      return;
    }

    // Copy out of shared WASM linear memory so EncodedVideoChunk receives a non-shared view
    const rawView = new Uint8Array(emu.wasmMemory.buffer, job.data_ptr, job.data_size);
    const chunkData = new Uint8Array(job.data_size);
    chunkData.set(rawView);

    const timestampUs = this.#nextTimestampUs;
    this.#nextTimestampUs += 16667;

    let resolveFrame!: () => void;
    const framePromise = new Promise<void>((resolve) => {
      resolveFrame = resolve;
    });

    state.pendingTimestamps.set(timestampUs, {
      surfaceKey: job.surface_key,
      resolve: resolveFrame,
      promise: framePromise,
    });

    try {
      const chunk = new globalThis.EncodedVideoChunk({
        type: job.is_keyframe ? 'key' : 'delta',
        timestamp: timestampUs,
        data: chunkData,
      });
      state.decoder.decode(chunk);
      state.needsKeyframe = false;
    } catch (err) {
      state.pendingTimestamps.delete(timestampUs);
      state.needsKeyframe = true;
      const msg = err instanceof Error ? err.message : String(err);
      this.#log('error', `VideoDecoder.decode failed: ${msg}`);
      return;
    }

    // Yield one microtask so optimizeForLatency decoders that deliver immediately land in #surfaces
    // without paying a pipeline flush stall on continuous streams.
    await Promise.race([framePromise, Promise.resolve()]);
  }

  async #ensureSurfaceReady(surfaceKey: string): Promise<VideoFrame | undefined> {
    // Wait briefly for any in-flight decode targeting this surfaceKey to complete naturally
    // via VideoDecoder's output callback WITHOUT calling flush() mid-GOP (WebCodecs flush()
    // resets the DPB and forces the next decode() chunk to be a keyframe).
    for (const state of this.#decoders.values()) {
      if (state.pendingTimestamps.size === 0 || state.decoder.state !== 'configured') {
        continue;
      }
      let targetEntry: PendingDecodeEntry | null = null;
      for (const entry of state.pendingTimestamps.values()) {
        if (entry.surfaceKey === surfaceKey) {
          targetEntry = entry;
          break;
        }
      }
      if (targetEntry) {
        let timerId: ReturnType<typeof setTimeout> | null = null;
        const timeoutPromise = new Promise<void>((resolve) => {
          timerId = setTimeout(resolve, 40);
        });
        await Promise.race([targetEntry.promise, timeoutPromise]);
        if (timerId !== null) {
          clearTimeout(timerId);
        }

        // Only flush if the frame is still buffered (e.g. B-frame reorder queue or end-of-GOP).
        // Per WebCodecs spec, any flush() requires the next decoded chunk to be a keyframe.
        let stillPending = false;
        for (const entry of state.pendingTimestamps.values()) {
          if (entry.surfaceKey === surfaceKey) {
            stillPending = true;
            break;
          }
        }
        if (stillPending && state.decoder.state === 'configured') {
          try {
            await state.decoder.flush();
            state.needsKeyframe = true;
          } catch (err) {
            state.needsKeyframe = true;
            const msg = err instanceof Error ? err.message : String(err);
            this.#log('warn', `VideoDecoder.flush failed: ${msg}`);
          }
        }
      }
    }

    const cached = this.#surfaces.get(surfaceKey);
    if (cached) {
      return cached;
    }

    // Last resort: flush any remaining non-empty decoder in case timestamp order deferred output
    for (const state of this.#decoders.values()) {
      if (state.pendingTimestamps.size > 0 && state.decoder.state === 'configured') {
        try {
          await state.decoder.flush();
          state.needsKeyframe = true;
        } catch {
          state.needsKeyframe = true;
        }
      }
    }
    return this.#surfaces.get(surfaceKey);
  }

  async #handleVicBlitJob(
    emu: VideoEmulatorModule,
    gpu: VideoBlitExecutor | null,
    job: VicBlitJobPayload,
    flushGpuCommands?: () => void,
  ): Promise<void> {
    const frame = await this.#ensureSurfaceReady(job.surface_key);
    if (!frame) {
      return;
    }

    // 1. Zero-copy WebGPU blit directly into the target NVN GPUTexture
    if (job.dst_tex_id > 0 && gpu && gpu.isReady) {
      flushGpuCommands?.();
      const ok = gpu.blitExternalVideoFrame(
        job.dst_tex_id,
        frame,
        {
          x: job.crop_x,
          y: job.crop_y,
          width: job.crop_w,
          height: job.crop_h,
        },
        job.dst_width,
        job.dst_height,
      );
      if (ok) {
        this.#gpuBlits += 1;
        return;
      }
    }

    // 2. CPU readback fallback into guest RAM
    const dstVa = BigInt(job.dst_va || '0');
    if (dstVa === 0n) {
      return;
    }

    const bytes = await this.#readFramePixelsForGuest(frame, job);
    if (!bytes || bytes.byteLength === 0) {
      return;
    }

    const tmpPtr = emu._malloc(bytes.byteLength);
    if (tmpPtr === 0) {
      return;
    }
    try {
      new Uint8Array(emu.wasmMemory.buffer, tmpPtr, bytes.byteLength).set(bytes);
      emu._wasmnx_emu_video_write_guest_bytes(dstVa, BigInt(tmpPtr), bytes.byteLength);
      this.#cpuFallbacks += 1;
    } finally {
      emu._free(tmpPtr);
    }
  }

  async #readFramePixelsForGuest(
    frame: VideoFrame,
    job: VicBlitJobPayload,
  ): Promise<Uint8Array | null> {
    const dstW = Math.max(1, job.dst_width);
    const dstH = Math.max(1, job.dst_height);
    const isNv12 = job.dst_pixel_format === VIC_FMT_NV12_UV || job.dst_pixel_format === VIC_FMT_NV12_VU;

    if (isNv12) {
      try {
        const allocSz = frame.allocationSize();
        const raw = new Uint8Array(allocSz);
        await frame.copyTo(raw);
        return raw;
      } catch {
        return null;
      }
    }

    // RGBA8 / BGRA8 conversion via OffscreenCanvas 2D (handles YUV->RGB + crop + scale),
    // with direct VideoFrame.copyTo fallback for headless/mock environments.
    let rgba: Uint8Array | null = null;
    if (typeof globalThis.OffscreenCanvas === 'function') {
      try {
        if (
          !this.#readbackCanvas ||
          this.#readbackCanvas.width !== dstW ||
          this.#readbackCanvas.height !== dstH
        ) {
          this.#readbackCanvas = new globalThis.OffscreenCanvas(dstW, dstH);
        }
        const ctx = this.#readbackCanvas.getContext('2d', { willReadFrequently: true });
        if (ctx) {
          const sx = job.crop_x;
          const sy = job.crop_y;
          const sw = job.crop_w > 0 ? job.crop_w : frame.displayWidth || dstW;
          const sh = job.crop_h > 0 ? job.crop_h : frame.displayHeight || dstH;
          ctx.drawImage(frame as unknown as CanvasImageSource, sx, sy, sw, sh, 0, 0, dstW, dstH);
          const img = ctx.getImageData(0, 0, dstW, dstH);
          rgba = new Uint8Array(img.data.buffer, img.data.byteOffset, img.data.byteLength);
        }
      } catch {
        rgba = null;
      }
    }

    if (!rgba && typeof frame.copyTo === 'function') {
      try {
        const size = typeof frame.allocationSize === 'function' ? frame.allocationSize() : dstW * dstH * 4;
        const buf = new Uint8Array(Math.max(size, dstW * dstH * 4));
        await frame.copyTo(buf);
        rgba = buf.subarray(0, dstW * dstH * 4);
      } catch {
        return null;
      }
    }

    if (!rgba) {
      return null;
    }

    // Swap R/B channels if destination VIC format is BGRA/ARGB
    const needsRbSwap =
      job.dst_pixel_format === VIC_FMT_A8R8G8B8 ||
      job.dst_pixel_format === VIC_FMT_B8G8R8A8 ||
      job.dst_pixel_format === VIC_FMT_X8R8G8B8 ||
      job.dst_pixel_format === VIC_FMT_B8G8R8X8;
    if (needsRbSwap) {
      const swapped = new Uint8Array(rgba.byteLength);
      for (let i = 0; i + 3 < rgba.byteLength; i += 4) {
        swapped[i] = rgba[i + 2]!;
        swapped[i + 1] = rgba[i + 1]!;
        swapped[i + 2] = rgba[i]!;
        swapped[i + 3] = rgba[i + 3]!;
      }
      rgba = swapped;
    }

    if (job.dst_block_linear) {
      return swizzleBlockLinear(rgba, dstW, dstH, 4, job.dst_gob_height_log2, dstW * 4);
    }

    const rowBytes = dstW * 4;
    const stride = Math.max(rowBytes, job.dst_stride || rowBytes);
    if (stride === rowBytes) {
      return rgba;
    }
    const pitched = new Uint8Array(stride * dstH);
    for (let y = 0; y < dstH; y += 1) {
      pitched.set(rgba.subarray(y * rowBytes, y * rowBytes + rowBytes), y * stride);
    }
    return pitched;
  }

  dispose(): void {
    for (const frame of this.#surfaces.values()) {
      try {
        frame.close();
      } catch {
        // Ignore double-close errors during teardown
      }
    }
    this.#surfaces.clear();

    for (const state of this.#decoders.values()) {
      for (const pending of state.pendingTimestamps.values()) {
        pending.resolve();
      }
      state.pendingTimestamps.clear();
      try {
        if (state.decoder.state !== 'closed') {
          state.decoder.close();
        }
      } catch {
        // Ignore teardown faults
      }
    }
    this.#decoders.clear();
    this.#readbackCanvas = null;
  }
}
