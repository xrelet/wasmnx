// Hardware-accelerated browser WebCodecs NVDEC decoder + zero-copy WebGPU VIC blit bridge.

export interface VideoCropRect {
  x: number;
  y: number;
  width: number;
  height: number;
}

export interface VideoDecodeJobPayload {
  kind: 'decode';
  codec: 'h264' | 'vp8' | 'vp9' | 'unknown';
  codec_str: string;
  is_keyframe: boolean;
  is_hidden?: boolean;
  reorder_frames?: number;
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
  dst_chroma_stride?: number;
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

type CodecFamily = 'h264' | 'vp8' | 'vp9';

interface PendingDecodeEntry {
  surfaceKey: string;
  queuedAt: number;
  resolve: () => void;
  promise: Promise<void>;
}

interface GopChunk {
  data: Uint8Array<ArrayBuffer>;
  timestamp: number;
}

interface CodecDecoderState {
  decoder: VideoDecoder;
  codecFamily: CodecFamily;
  software: boolean;
  // The decoder reported an error or stopped responding, and has to be replaced.
  failed: boolean;
  configuredCodecStr: string;
  configuredWidth: number;
  configuredHeight: number;
  needsKeyframe: boolean;
  pendingTimestamps: Map<number, PendingDecodeEntry>;
  hiddenTimestamps: Set<number>;
  // The chunks since the last keyframe, or null when there are too many to decode again.
  gop: GopChunk[] | null;
  gopBytes: number;
  reorderFrames: number;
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
const MAX_GOP_CHUNKS = 300;
const MAX_GOP_BYTES = 32 * 1024 * 1024;
const FRAME_INTERVAL_US = 16667;
// The game waits while a decoder finishes, so one that got stuck is given up after this long.
const DECODER_TIMEOUT_MS = 2000;
// Decoders may hold back a few pictures until they get more data, but not this many.
const MAX_HELD_BACK_FRAMES = 8;
// Hardware decoders have a few output buffers and stop until one is returned, while games keep many
// decoded pictures. Only the newest ones stay in the decoder's memory.
const MAX_ATTACHED_FRAMES = 2;
const NAL_START_CODE_BYTES = 3;
const NAL_TYPE_SPS = 7;
const VIC_FMT_A8R8G8B8 = 32;
const VIC_FMT_B8G8R8A8 = 33;
const VIC_FMT_X8R8G8B8 = 36;
const VIC_FMT_B8G8R8X8 = 37;
// Tegra VIC names pixel formats MSB-to-LSB:
// 67 (Y8___U8V8_N420) packs V at byte 0 and U at byte 1 (NV21),
// 68 (Y8___V8U8_N420) packs U at byte 0 and V at byte 1 (standard NV12).
const VIC_FMT_Y8_U8V8_N420 = 67;
const VIC_FMT_Y8_V8U8_N420 = 68;

const GOB_WIDTH_BYTES = 64;
const GOB_HEIGHT_ROWS = 8;
const GOB_SIZE_BYTES = GOB_WIDTH_BYTES * GOB_HEIGHT_ROWS;

/** Whether the promise settled in time. */
async function settlesWithin(promise: Promise<unknown>, ms: number): Promise<boolean> {
  let timer: ReturnType<typeof setTimeout> | undefined;
  const timeout = new Promise<boolean>((resolve) => {
    timer = setTimeout(resolve, ms, false);
  });
  try {
    return await Promise.race([promise.then(() => true), timeout]);
  } finally {
    clearTimeout(timer);
  }
}

/** Copies a frame out of the decoder's memory, or returns null if that isn't possible. */
async function copyFrame(frame: VideoFrame): Promise<VideoFrame | null> {
  const { format, timestamp, displayWidth, displayHeight, colorSpace, visibleRect } = frame;
  try {
    // Opaque frames can't be read, only drawn
    if (!format) {
      const bitmap = await createImageBitmap(frame);
      const drawn = new globalThis.VideoFrame(bitmap, { timestamp });
      bitmap.close();
      return drawn;
    }
    const codedWidth = visibleRect?.width ?? frame.codedWidth;
    const codedHeight = visibleRect?.height ?? frame.codedHeight;
    const data = new Uint8Array(frame.allocationSize());
    const layout = await frame.copyTo(data);
    return new globalThis.VideoFrame(data, {
      format,
      codedWidth,
      codedHeight,
      displayWidth,
      displayHeight,
      timestamp,
      layout,
      colorSpace,
    });
  } catch {
    return null;
  }
}

function isStartCode(data: Uint8Array, at: number): boolean {
  return data[at] === 0 && data[at + 1] === 0 && data[at + 2] === 1;
}

// The SPS the emulator puts at the start of every H.264 packet, or null when the game sent its own.
function leadingSps(packet: Uint8Array): Uint8Array | null {
  if (!isStartCode(packet, 0) || ((packet[NAL_START_CODE_BYTES] ?? 0) & 0x1f) !== NAL_TYPE_SPS) {
    return null;
  }
  for (let i = NAL_START_CODE_BYTES + 1; i + NAL_START_CODE_BYTES <= packet.byteLength; i += 1) {
    if (isStartCode(packet, i)) return packet.subarray(0, i);
  }
  return null;
}

function withSps(packet: Uint8Array<ArrayBuffer>, sps: Uint8Array): Uint8Array<ArrayBuffer> {
  const old = leadingSps(packet);
  if (!old) return packet;
  const out = new Uint8Array(sps.byteLength + packet.byteLength - old.byteLength);
  out.set(sps);
  out.set(packet.subarray(old.byteLength), sps.byteLength);
  return out;
}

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
  #decoders = new Map<CodecFamily, CodecDecoderState>();
  #brokenHardware = new Set<CodecFamily>();
  #support = new Map<string, boolean>();
  // Frames that still use a decoder's output buffers, oldest first.
  #attached: VideoFrame[] = [];
  #surfaces = new Map<string, VideoFrame>();
  #vp9PresentQueue: VideoFrame[] = [];
  #lastVp9Frame: VideoFrame | null = null;
  #nv12RawScratch = new Uint8Array(0);
  #nv12LumaScratch = new Uint8Array(0);
  #nv12ChromaScratch = new Uint8Array(0);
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

  #isHeld(frame: VideoFrame): boolean {
    if (frame === this.#lastVp9Frame || this.#vp9PresentQueue.includes(frame)) return true;
    for (const held of this.#surfaces.values()) {
      if (held === frame) return true;
    }
    return false;
  }

  #limitAttachedFrames(newest: VideoFrame): void {
    this.#attached = this.#attached.filter((frame) => this.#isHeld(frame));
    this.#attached.push(newest);
    while (this.#attached.length > MAX_ATTACHED_FRAMES) {
      void this.#detachFrame(this.#attached.shift()!);
    }
  }

  async #detachFrame(frame: VideoFrame): Promise<void> {
    const copy = await copyFrame(frame);
    if (!copy) return;
    if (this.#replaceHeldFrame(frame, copy)) frame.close();
    else copy.close();
  }

  #replaceHeldFrame(frame: VideoFrame, copy: VideoFrame): boolean {
    if (frame === this.#lastVp9Frame) {
      this.#lastVp9Frame = copy;
      return true;
    }
    const queued = this.#vp9PresentQueue.indexOf(frame);
    if (queued >= 0) {
      this.#vp9PresentQueue[queued] = copy;
      return true;
    }
    for (const [key, held] of this.#surfaces) {
      if (held !== frame) continue;
      this.#surfaces.set(key, copy);
      return true;
    }
    return false;
  }

  async #supports(config: VideoDecoderConfig): Promise<boolean> {
    const key = `${config.codec} ${config.codedWidth}x${config.codedHeight} ${config.hardwareAcceleration}`;
    const known = this.#support.get(key);
    if (known !== undefined) return known;
    let supported = false;
    try {
      supported = (await globalThis.VideoDecoder.isConfigSupported(config)).supported === true;
    } catch {
      // Not supported
    }
    this.#support.set(key, supported);
    return supported;
  }

  async #getOrCreateDecoder(
    codecFamily: CodecFamily,
    codecStr: string,
    width: number,
    height: number,
  ): Promise<CodecDecoderState | null> {
    if (!this.isAvailable) {
      if (!this.#unavailableWarned) {
        this.#unavailableWarned = true;
        this.#log('warn', 'WebCodecs VideoDecoder is unavailable in this browser; skipping video decode.');
      }
      return null;
    }

    let state = this.#decoders.get(codecFamily) ?? null;
    if (state?.failed) state = await this.#recover(state);
    if (!state || state.decoder.state === 'closed') state = this.#createDecoder(codecFamily);

    const configured =
      state.configuredCodecStr === codecStr &&
      state.configuredWidth === width &&
      state.configuredHeight === height &&
      state.decoder.state !== 'unconfigured';
    if (configured || (await this.#configure(state, codecStr, width, height))) return state;
    return null;
  }

  #createDecoder(codecFamily: CodecFamily): CodecDecoderState {
    const created: CodecDecoderState = {
      decoder: null as unknown as VideoDecoder,
      codecFamily,
      software: false,
      failed: false,
      configuredCodecStr: '',
      configuredWidth: 0,
      configuredHeight: 0,
      needsKeyframe: true,
      pendingTimestamps: new Map(),
      hiddenTimestamps: new Set(),
      gop: null,
      gopBytes: 0,
      reorderFrames: 0,
      lastError: null,
    };
    created.decoder = new globalThis.VideoDecoder({
      output: (frame: VideoFrame) => this.#handleOutput(created, frame),
      error: (err: DOMException) => {
        created.lastError = err?.message || String(err);
        created.needsKeyframe = true;
        created.failed = true;
        this.#log('error', `VideoDecoder (${codecFamily}) error: ${created.lastError}`);
        // Browsers take decoders away from pages in the background, which says nothing about the hardware
        if (!created.software && err?.name !== 'QuotaExceededError') this.#brokenHardware.add(codecFamily);
        for (const pending of created.pendingTimestamps.values()) pending.resolve();
      },
    });
    this.#decoders.set(codecFamily, created);
    return created;
  }

  #handleOutput(state: CodecDecoderState, frame: VideoFrame): void {
    const isCurrent = this.#decoders.get(state.codecFamily) === state;
    if (!isCurrent || state.hiddenTimestamps.delete(frame.timestamp)) {
      frame.close();
      return;
    }
    this.#decodedFrames += 1;
    const pending = state.pendingTimestamps;
    // If the decoder changed the timestamp, the frame belongs to the oldest pending slot
    const key = pending.has(frame.timestamp) ? frame.timestamp : pending.keys().next().value;
    const entry = key === undefined ? undefined : pending.get(key);
    if (key !== undefined) pending.delete(key);

    if (state.codecFamily === 'vp9') {
      this.#pushVp9PresentFrame(frame);
    } else if (entry) {
      this.#storeSurfaceFrame(entry.surfaceKey, frame);
    } else {
      frame.close();
      return;
    }
    if (!state.software) this.#limitAttachedFrames(frame);
    entry?.resolve();
  }

  // Decodes in hardware if the browser can, and in software only after the hardware failed.
  async #configure(
    state: CodecDecoderState,
    codecStr: string,
    width: number,
    height: number,
  ): Promise<boolean> {
    const config: AvcVideoDecoderConfig = {
      codec: codecStr,
      codedWidth: Math.max(16, width),
      codedHeight: Math.max(16, height),
      optimizeForLatency: true,
    };
    if (state.codecFamily === 'h264') {
      config.avc = { format: 'annexb' };
    }
    const hardware: AvcVideoDecoderConfig = { ...config, hardwareAcceleration: 'prefer-hardware' };
    const software: AvcVideoDecoderConfig = { ...config, hardwareAcceleration: 'prefer-software' };
    let chosen = config;
    state.software = this.#brokenHardware.has(state.codecFamily) && (await this.#supports(software));
    if (state.software) chosen = software;
    else if (await this.#supports(hardware)) chosen = hardware;
    try {
      state.decoder.configure(chosen);
      state.configuredCodecStr = codecStr;
      state.configuredWidth = width;
      state.configuredHeight = height;
      state.needsKeyframe = true;
      return true;
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      this.#log('error', `VideoDecoder.configure(${codecStr}) failed: ${msg}`);
      return false;
    }
  }

  /**
   * Replaces a failed decoder and decodes the current GOP again, so the video goes on where it stopped.
   * Without that GOP, or when there is no other decoder to try, the next keyframe starts a new one.
   */
  async #recover(state: CodecDecoderState): Promise<CodecDecoderState | null> {
    const lost = new Map(state.pendingTimestamps);
    state.pendingTimestamps.clear();
    this.#dropDecoder(state);

    let next: CodecDecoderState | null = null;
    if (state.gop && !state.software) {
      next = this.#createDecoder(state.codecFamily);
      const { configuredCodecStr, configuredWidth, configuredHeight } = state;
      const configured = await this.#configure(next, configuredCodecStr, configuredWidth, configuredHeight);
      const canRetry = next.software || !this.#brokenHardware.has(state.codecFamily);
      if (configured && canRetry) {
        next.gop = state.gop;
        next.gopBytes = state.gopBytes;
        next.reorderFrames = state.reorderFrames;
        this.#replayGop(next, lost);
      }
      if (next.software) {
        this.#log('warn', `The hardware ${state.codecFamily} decoder failed, so video is decoded in software.`);
      }
    }
    for (const entry of lost.values()) entry.resolve();
    return next;
  }

  #pushVp9PresentFrame(frame: VideoFrame): void {
    this.#vp9PresentQueue.push(frame);
    while (this.#vp9PresentQueue.length > MAX_CACHED_SURFACES) {
      const evicted = this.#vp9PresentQueue.shift();
      evicted?.close();
    }
  }

  async #handleDecodeJob(emu: VideoEmulatorModule, job: VideoDecodeJobPayload): Promise<void> {
    if (job.codec !== 'h264' && job.codec !== 'vp8' && job.codec !== 'vp9') {
      return;
    }
    if (job.data_ptr === 0 || job.data_size <= 0) {
      return;
    }

    const state = await this.#getOrCreateDecoder(job.codec, job.codec_str, job.width, job.height);
    if (!state) {
      return;
    }

    // Copy out of shared WASM linear memory so EncodedVideoChunk receives a non-shared view
    const rawView = new Uint8Array(emu.wasmMemory.buffer, job.data_ptr, job.data_size);
    const chunkData = new Uint8Array(job.data_size);
    chunkData.set(rawView);

    const gopChunk: GopChunk = { data: chunkData, timestamp: 0 };
    this.#trackGop(state, job, gopChunk);
    if (state.needsKeyframe && !job.is_keyframe) {
      return;
    }

    const timestampUs = this.#takeTimestamp();
    gopChunk.timestamp = timestampUs;

    // Hidden VP9 alt-ref frames update decoder DPB state without producing a VideoFrame output.
    if (job.is_hidden) {
      state.hiddenTimestamps.add(timestampUs);
      if (state.hiddenTimestamps.size > 64) {
        const oldestTs = state.hiddenTimestamps.values().next().value;
        if (oldestTs !== undefined) state.hiddenTimestamps.delete(oldestTs);
      }
      try {
        const chunk = new globalThis.EncodedVideoChunk({
          type: job.is_keyframe ? 'key' : 'delta',
          timestamp: timestampUs,
          data: chunkData,
        });
        state.decoder.decode(chunk);
        state.needsKeyframe = false;
      } catch (err) {
        state.hiddenTimestamps.delete(timestampUs);
        state.needsKeyframe = true;
        const msg = err instanceof Error ? err.message : String(err);
        this.#log('error', `VideoDecoder.decode (hidden) failed: ${msg}`);
      }
      return;
    }

    let resolveFrame!: () => void;
    const framePromise = new Promise<void>((resolve) => {
      resolveFrame = resolve;
    });

    state.pendingTimestamps.set(timestampUs, {
      surfaceKey: job.surface_key,
      queuedAt: performance.now(),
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

  #takeTimestamp(): number {
    const timestampUs = this.#nextTimestampUs;
    this.#nextTimestampUs += FRAME_INTERVAL_US;
    return timestampUs;
  }

  // Keeps the chunks a decoder needs to pick up in the middle of a GOP, and restarts it there after a flush
  // or when the stream turns out to reorder frames.
  #trackGop(state: CodecDecoderState, job: VideoDecodeJobPayload, chunk: GopChunk): void {
    const reorderFrames = job.reorder_frames ?? 0;
    if (job.is_keyframe) {
      state.gop = [chunk];
      state.gopBytes = chunk.data.byteLength;
      state.reorderFrames = reorderFrames;
      return;
    }
    const gop = state.gop;
    if (!gop) return;

    if (reorderFrames > state.reorderFrames) {
      state.reorderFrames = reorderFrames;
      const sps = leadingSps(chunk.data);
      if (sps) {
        state.gop = gop.map((earlier) => ({ ...earlier, data: withSps(earlier.data, sps) }));
        void this.#flushDecoder(state);
      }
    }
    if (state.needsKeyframe) {
      this.#replayGop(state);
    }

    state.gop?.push(chunk);
    state.gopBytes += chunk.data.byteLength;
    if (gop.length >= MAX_GOP_CHUNKS || state.gopBytes > MAX_GOP_BYTES) {
      state.gop = null;
    }
  }

  // Frames that were already delivered are dropped. The ones in `lost` still have to reach their surface.
  #replayGop(state: CodecDecoderState, lost?: Map<number, PendingDecodeEntry>): void {
    const gop = state.gop;
    if (!gop || state.decoder.state !== 'configured') return;
    try {
      gop.forEach((chunk, index) => {
        const timestamp = this.#takeTimestamp();
        const entry = lost?.get(chunk.timestamp);
        if (entry) {
          lost?.delete(chunk.timestamp);
          state.pendingTimestamps.set(timestamp, entry);
        } else {
          state.hiddenTimestamps.add(timestamp);
        }
        chunk.timestamp = timestamp;
        const type = index === 0 ? 'key' : 'delta';
        state.decoder.decode(new globalThis.EncodedVideoChunk({ type, timestamp, data: chunk.data }));
      });
      state.needsKeyframe = false;
    } catch (err) {
      state.gop = null;
      const msg = err instanceof Error ? err.message : String(err);
      this.#log('error', `VideoDecoder replay failed: ${msg}`);
    }
  }

  // The next chunk after a flush has to be a keyframe, also while the flush is still running.
  async #flushDecoder(state: CodecDecoderState): Promise<void> {
    if (state.decoder.state === 'configured') {
      state.needsKeyframe = true;
      try {
        if (!(await settlesWithin(state.decoder.flush(), DECODER_TIMEOUT_MS))) this.#giveUpOn(state);
      } catch (err) {
        const msg = err instanceof Error ? err.message : String(err);
        this.#log('warn', `VideoDecoder.flush failed: ${msg}`);
      }
    }
    if (!state.failed || this.#decoders.get(state.codecFamily) !== state) return;
    const next = await this.#recover(state);
    if (next && next.pendingTimestamps.size > 0) await this.#flushDecoder(next);
  }

  #giveUpOn(state: CodecDecoderState): void {
    this.#log('warn', `VideoDecoder (${state.codecFamily}) stopped responding.`);
    state.failed = true;
    if (!state.software) this.#brokenHardware.add(state.codecFamily);
  }

  /** VP9 is never flushed, so a stuck decoder shows by the pictures it owes. */
  #isStuck(state: CodecDecoderState): boolean {
    if (state.pendingTimestamps.size <= MAX_HELD_BACK_FRAMES) return false;
    const oldest = state.pendingTimestamps.values().next().value;
    return oldest !== undefined && performance.now() - oldest.queuedAt > DECODER_TIMEOUT_MS;
  }

  /** Closes a decoder. The next keyframe starts a new one. */
  #dropDecoder(state: CodecDecoderState): void {
    if (this.#decoders.get(state.codecFamily) === state) this.#decoders.delete(state.codecFamily);
    for (const pending of state.pendingTimestamps.values()) pending.resolve();
    state.pendingTimestamps.clear();
    state.hiddenTimestamps.clear();
    try {
      if (state.decoder.state !== 'closed') state.decoder.close();
    } catch {
      // Closed already
    }
  }

  async #ensureSurfaceReady(surfaceKey: string): Promise<VideoFrame | undefined> {
    // Wait briefly for any in-flight decode targeting this surfaceKey (or any pending VP9 frame
    // when the presentation queue is empty) WITHOUT calling flush() mid-GOP.
    for (const state of [...this.#decoders.values()]) {
      if (state.pendingTimestamps.size === 0) continue;
      if (state.failed) {
        await this.#flushDecoder(state);
        continue;
      }
      if (state.decoder.state !== 'configured') continue;
      let targetEntry: PendingDecodeEntry | null = null;
      for (const entry of state.pendingTimestamps.values()) {
        // The game may have decoded into the surface more than once: the newest frame counts.
        if (entry.surfaceKey === surfaceKey) {
          targetEntry = entry;
        }
      }
      if (!targetEntry && state.codecFamily === 'vp9' && this.#vp9PresentQueue.length === 0) {
        const first = state.pendingTimestamps.values().next();
        if (!first.done) {
          targetEntry = first.value;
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
          if (entry === targetEntry) {
            stillPending = true;
            break;
          }
        }
        if (stillPending && state.codecFamily === 'vp9' && this.#isStuck(state)) {
          this.#giveUpOn(state);
        }
        if (state.failed || (stillPending && state.codecFamily !== 'vp9')) {
          await this.#flushDecoder(state);
        }
      }
    }

    const cached = this.#surfaces.get(surfaceKey);
    if (cached) {
      return cached;
    }

    if (this.#vp9PresentQueue.length > 0) {
      const next = this.#vp9PresentQueue.shift()!;
      this.#lastVp9Frame?.close();
      this.#lastVp9Frame = next;
      return next;
    }
    if (this.#lastVp9Frame) {
      return this.#lastVp9Frame;
    }

    // Last resort: flush any remaining non-empty H.264/VP8 decoder in case timestamp order deferred output
    for (const state of [...this.#decoders.values()]) {
      if (
        state.codecFamily !== 'vp9' &&
        state.pendingTimestamps.size > 0 &&
        state.decoder.state === 'configured'
      ) {
        await this.#flushDecoder(state);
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

    const isNv12 =
      job.dst_pixel_format === VIC_FMT_Y8_U8V8_N420 ||
      job.dst_pixel_format === VIC_FMT_Y8_V8U8_N420;

    // 1. Zero-copy WebGPU blit directly into the target NVN GPUTexture (RGBA/BGRA targets only)
    if (!isNv12 && job.dst_tex_id > 0 && gpu && gpu.isReady) {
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

    // 2. CPU readback into guest RAM
    const dstVa = BigInt(job.dst_va || '0');
    if (dstVa === 0n) {
      return;
    }

    if (isNv12) {
      const planes = await this.#readNv12PlanesForGuest(frame, job);
      if (!planes) {
        return;
      }
      const maxLen = Math.max(planes.luma.byteLength, planes.chroma.byteLength);
      if (maxLen === 0) {
        return;
      }
      const tmpPtr = emu._malloc(maxLen);
      if (tmpPtr === 0) {
        return;
      }
      try {
        // Write luma plane first, then chroma plane (handles tight or slightly overlapping layouts)
        new Uint8Array(emu.wasmMemory.buffer, tmpPtr, planes.luma.byteLength).set(planes.luma);
        emu._wasmnx_emu_video_write_guest_bytes(dstVa, BigInt(tmpPtr), planes.luma.byteLength);

        const rawChromaVa = BigInt(job.dst_chroma_va || '0');
        const dstChromaVa = rawChromaVa !== 0n ? rawChromaVa : dstVa + BigInt(planes.luma.byteLength);
        new Uint8Array(emu.wasmMemory.buffer, tmpPtr, planes.chroma.byteLength).set(planes.chroma);
        emu._wasmnx_emu_video_write_guest_bytes(
          dstChromaVa,
          BigInt(tmpPtr),
          planes.chroma.byteLength,
        );
        this.#cpuFallbacks += 1;
      } finally {
        emu._free(tmpPtr);
      }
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

  async #readNv12PlanesForGuest(
    frame: VideoFrame,
    job: VicBlitJobPayload,
  ): Promise<{ luma: Uint8Array; chroma: Uint8Array } | null> {
    const dstW = Math.max(2, job.dst_width);
    const dstH = Math.max(2, job.dst_height);
    const chromaW = Math.ceil(dstW / 2);
    const chromaH = Math.ceil(dstH / 2);
    const lumaStride = Math.max(dstW, job.dst_stride || dstW);
    const chromaStride = Math.max(chromaW * 2, job.dst_chroma_stride || lumaStride);
    // Tegra VIC 67 = Y8___U8V8_N420 (V byte 0, U byte 1); 68 = Y8___V8U8_N420 (U byte 0, V byte 1)
    const swapUv = job.dst_pixel_format === VIC_FMT_Y8_U8V8_N420;

    try {
      const allocSz = frame.allocationSize();
      if (this.#nv12RawScratch.byteLength < allocSz) {
        this.#nv12RawScratch = new Uint8Array(allocSz);
      }
      const raw = this.#nv12RawScratch.subarray(0, allocSz);
      // The frame may be closed once its copy starts
      const fmt = frame.format;
      const srcW = Math.max(2, frame.codedWidth || frame.displayWidth || dstW);
      const srcH = Math.max(2, frame.codedHeight || frame.displayHeight || dstH);
      const layouts = (await frame.copyTo(raw)) as PlaneLayout[] | undefined;

      const copyW = Math.min(dstW, srcW);
      const copyH = Math.min(dstH, srcH);
      const copyChromaW = Math.min(chromaW, Math.ceil(srcW / 2));
      const copyChromaH = Math.min(chromaH, Math.ceil(srcH / 2));

      const lumaBytes = lumaStride * dstH;
      const chromaBytes = chromaStride * chromaH;
      if (this.#nv12LumaScratch.byteLength < lumaBytes) {
        this.#nv12LumaScratch = new Uint8Array(lumaBytes);
      }
      if (this.#nv12ChromaScratch.byteLength < chromaBytes) {
        this.#nv12ChromaScratch = new Uint8Array(chromaBytes);
      }
      const lumaOut = this.#nv12LumaScratch.subarray(0, lumaBytes);
      const chromaOut = this.#nv12ChromaScratch.subarray(0, chromaBytes);

      const hasLayouts = Array.isArray(layouts) && layouts.length >= 2;
      const yOffset = hasLayouts ? layouts[0]!.offset : 0;
      const yStride = hasLayouts ? layouts[0]!.stride : srcW;

      for (let y = 0; y < copyH; y += 1) {
        const srcOff = yOffset + y * yStride;
        if (srcOff + copyW <= raw.byteLength) {
          lumaOut.set(raw.subarray(srcOff, srcOff + copyW), y * lumaStride);
        }
      }

      if (fmt === 'I420' || fmt === 'I420A' || (hasLayouts && layouts.length >= 3 && fmt !== 'NV12')) {
        const uOffset = hasLayouts && layouts.length >= 3 ? layouts[1]!.offset : srcW * srcH;
        const uStride = hasLayouts && layouts.length >= 3 ? layouts[1]!.stride : Math.ceil(srcW / 2);
        const vOffset =
          hasLayouts && layouts.length >= 3
            ? layouts[2]!.offset
            : uOffset + uStride * Math.ceil(srcH / 2);
        const vStride = hasLayouts && layouts.length >= 3 ? layouts[2]!.stride : uStride;

        for (let cy = 0; cy < copyChromaH; cy += 1) {
          const uRow = uOffset + cy * uStride;
          const vRow = vOffset + cy * vStride;
          const dstRow = cy * chromaStride;
          if (uRow + copyChromaW > raw.byteLength || vRow + copyChromaW > raw.byteLength) {
            break;
          }
          if (!swapUv) {
            for (let cx = 0; cx < copyChromaW; cx += 1) {
              chromaOut[dstRow + cx * 2] = raw[uRow + cx]!;
              chromaOut[dstRow + cx * 2 + 1] = raw[vRow + cx]!;
            }
          } else {
            for (let cx = 0; cx < copyChromaW; cx += 1) {
              chromaOut[dstRow + cx * 2] = raw[vRow + cx]!;
              chromaOut[dstRow + cx * 2 + 1] = raw[uRow + cx]!;
            }
          }
        }
      } else {
        const uvOffset = hasLayouts ? layouts[1]!.offset : srcW * srcH;
        const uvStride = hasLayouts ? layouts[1]!.stride : Math.ceil(srcW / 2) * 2;
        const copyUvBytes = copyChromaW * 2;
        for (let cy = 0; cy < copyChromaH; cy += 1) {
          const srcRow = uvOffset + cy * uvStride;
          const dstRow = cy * chromaStride;
          if (srcRow + copyUvBytes > raw.byteLength) {
            break;
          }
          if (!swapUv) {
            chromaOut.set(raw.subarray(srcRow, srcRow + copyUvBytes), dstRow);
          } else {
            for (let cx = 0; cx < copyChromaW; cx += 1) {
              chromaOut[dstRow + cx * 2] = raw[srcRow + cx * 2 + 1]!;
              chromaOut[dstRow + cx * 2 + 1] = raw[srcRow + cx * 2]!;
            }
          }
        }
      }

      if (job.dst_block_linear) {
        return {
          luma: swizzleBlockLinear(lumaOut, dstW, dstH, 1, job.dst_gob_height_log2, lumaStride),
          chroma: swizzleBlockLinear(
            chromaOut,
            chromaW,
            chromaH,
            2,
            job.dst_gob_height_log2,
            chromaStride,
          ),
        };
      }
      return { luma: lumaOut, chroma: chromaOut };
    } catch {
      return null;
    }
  }

  async #readFramePixelsForGuest(
    frame: VideoFrame,
    job: VicBlitJobPayload,
  ): Promise<Uint8Array | null> {
    const dstW = Math.max(1, job.dst_width);
    const dstH = Math.max(1, job.dst_height);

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
    this.#attached = [];

    for (const frame of this.#vp9PresentQueue) {
      try {
        frame.close();
      } catch {
        // Ignore double-close errors during teardown
      }
    }
    this.#vp9PresentQueue = [];
    if (this.#lastVp9Frame) {
      try {
        this.#lastVp9Frame.close();
      } catch {
        // Ignore double-close errors during teardown
      }
      this.#lastVp9Frame = null;
    }

    for (const state of [...this.#decoders.values()]) this.#dropDecoder(state);
    this.#readbackCanvas = null;
    this.#nv12RawScratch = new Uint8Array(0);
    this.#nv12LumaScratch = new Uint8Array(0);
    this.#nv12ChromaScratch = new Uint8Array(0);
  }
}
